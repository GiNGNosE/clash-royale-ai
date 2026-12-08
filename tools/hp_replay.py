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
from crbot import health, levels, units
from video_frames import frames, times


def detections(path):
    cache = Path("seg/hp") / (Path(path).stem + ".det.pkl")
    if cache.exists():
        return pickle.load(open(cache, "rb"))
    t0, out = times(path)[0], []
    for t, full in frames(path):
        found = units.find_units(full, classify=False)
        for u in found:
            u["gauge"] = levels.read_gauge(full, u["x"], u["y"], u["side"])
        out.append((t - t0, found))
    cache.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(out, open(cache, "wb"))
    return out


def replay(det):
    trackers = {"enemy": units.EnemyTracker(), "own": units.EnemyTracker()}
    h = health.Health()
    for t, found in det:
        for side in ("enemy", "own"):
            us = [dict(u) for u in found if u["side"] == side]
            trackers[side].update(t, us)
            h.update(t, side, us, [u["gauge"] for u in us])
    return h


if __name__ == "__main__":
    det = detections(sys.argv[1])
    h = replay(det)
    print(f"画面 {len(det)} 枚、見失った個体の続きとしてつないだ回数 {h.joined}")
    for side in ("own", "enemy"):
        r = [x for x in h.all() if x["side"] == side and x["hp"] is not None]
        g = sum(x["gauge_frames"] for x in r)
        gap = sum(sum(1 for t, _ in det if a < t < b) for x in r for a, b in x["gaps"])
        print(f"{side}: ゲージの出た個体 {len(r)}。ゲージが出てからの画面 {g + gap} 枚: 読めた {sum(x['read'] for x in r)}、"
              f"表示ごと見失った {gap}、表示はあるがゲージが読めない {sum(x['no_bar'] for x in r)}、"
              f"別の長さのゲージ {sum(x['other_bar'] for x in r)}。"
              f" 1 枚だけ違う値 {sum(x['lone'] for x in r)}、体力が増えた {sum(x['rises'] for x in r)}、攻撃を受けた回数 {sum(len(x['hits']) for x in r)}")
