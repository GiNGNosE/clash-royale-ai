"""対戦の映像 (CRBOT_VIDEO) に、bot と同じ処理 (表示を探す → 個体を追う → 体力の記録) を掛けて、体力がどれだけ読めたかを数える。

    python tools/hp_replay.py seg/video/<試合>.h264
1 回目は全部の画面から表示とゲージを読んで seg/hp/<試合>.det.pkl に残す (2 分ほど)。2 回目からはそれを使うので、
記録の決まり (crbot/health.py) を変えたときの数え直しはすぐ終わる。
"""
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
sys.path.insert(0, str(Path(__file__).parent))
from crbot import health, levels, menu, units
from video_frames import frames, times


def detections(path):
    cache = Path("seg/hp") / (Path(path).stem + ".det.pkl")
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    t0, out = times(path)[0], []
    for t, full in frames(path):
        if menu.read_elixir(full[::2, ::2]) is None:     # 対戦の画面ではない (始まる前の演出など)。bot もこの画面では何も見ない
            out.append((t - t0, None, None))
            continue
        found = units.find_units(full, classify=False)
        for u in found:
            u["gauge"] = levels.read_gauge(full, u["x"], u["y"], u["side"])
        from crbot.units import ARENA_Y0, ARENA_Y1
        bars = {side: levels.gauges(full, side, y0=ARENA_Y0, y1=ARENA_Y1) for side in ("enemy", "own")}   # 画面じゅうのゲージ (見えない個体を探すのに使う)
        out.append((t - t0, found, bars))
    cache.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(cache, "wb"))
    return out


def replay(det, seek=True, video=None):
    """video を渡すと、倒れたことの確認 (しぶき) も掛ける (画面そのものが要るので、映像を読み直す。1〜2 分)。"""
    trackers = {"enemy": units.EnemyTracker(), "own": units.EnemyTracker()}
    h = health.Health()
    sought = {"enemy": 0, "own": 0}
    pictures = frames(video) if video else None
    dead = {"enemy": [], "own": []}
    for t, found, bars in det:
        full = next(pictures)[1] if pictures else None
        if found is None:
            continue
        for side in ("enemy", "own"):
            us = [dict(u) for u in found if u["side"] == side]
            trackers[side].update(t, us)
            us = [u for u in us if not u.get("fresh")]
            if seek:
                more = trackers[side].seek(t, side, found, lambda x0, y0, x1, y1: [g for g in bars[side] if x0 <= g[0] <= x1 and y0 <= g[1] <= y1])
                sought[side] += len(more)
                us = us + more
            h.update(t, side, us, [u["gauge"] for u in us])
            if full is not None:
                for d in trackers[side].deaths(t, lambda x, y, bar: levels.splash(full, x, y, bar)):
                    h.died(side, d["id"], d["at"])
                    dead[side].append(d)
    return h, trackers, sought, dead


if __name__ == "__main__":
    det = detections(sys.argv[1])
    h, trackers, sought, dead = replay(det, seek="--noseek" not in sys.argv, video=None if "--nodeath" in sys.argv else sys.argv[1])
    print("倒されたと決めた個体:", {side: len(d) for side, d in dead.items()})
    print(f"対戦の画面 {sum(1 for d in det if d[1] is not None)} 枚 (全 {len(det)} 枚)。ゲージで探して見つけた画面: {sought}")
    for side in ("own", "enemy"):
        every = [x for x in h.all() if x["side"] == side]
        r = [x for x in every if x["hp"] is not None]
        hidden = sum(x["hidden"] for x in r)
        g = sum(x["gauge_frames"] for x in r)
        print(f"{side}: 個体 {len(every)} (追跡が付けた番号 {trackers[side]._next_id - 1})、うちゲージの出た個体 {len(r)}。"
              f"ゲージが出てから最後に見えるまでの画面 {g + hidden} 枚: 読めた {sum(x['read'] for x in r)}、"
              f"表示が見えない (隠れていた) {hidden}、表示はあるがゲージが読めない {sum(x['no_bar'] for x in r)}、"
              f"別の長さのゲージ {sum(x['other_bar'] for x in r)}。"
              f" 1 枚だけ違う値 {sum(x['lone'] for x in r)}、体力が増えた {sum(x['rises'] for x in r)}、攻撃を受けた回数 {sum(len(x['hits']) for x in r)}")
