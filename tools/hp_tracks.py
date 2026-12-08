"""対戦の映像 (CRBOT_VIDEO) の全部の画面で、ユニットの表示と体力ゲージを読み、個体ごとの記録にして、読めなかった画面を数える。

    python tools/hp_tracks.py seg/video/<試合>.h264 [開始秒 終了秒]
出力: seg/hp/<試合>.json (個体ごとの [時刻, col, row, 体力 (読めなければ null), ゲージの長さ]) と、集計。
個体のつなぎ方はここだけの簡単なもの (同じ側で、いちばん近い直前の位置。1.5 マス以内・1 秒以内)。
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np

from crbot import levels, units
from video_frames import frames, times

LINK_TILES, LINK_SEC = 1.5, 1.0
BAR_SAME = 8          # ゲージの長さがこの px 以内なら同じ長さ (読むたびに 2〜3 px ぶれる)


def read(path, start=None, end=None):
    t0 = times(path)[0]
    tracks, live = [], []
    for t, full in frames(path, None if start is None else t0 + start, None if end is None else t0 + end):
        t -= t0
        seen = []
        for u in units.find_units(full, classify=False):
            hp = levels.read_hp(full, u["x"], u["y"], u["side"])
            seen.append({"side": u["side"], "pos": u["pos"], "hp": hp, "bar": u["bar"]})
        live = [k for k in live if t - tracks[k]["obs"][-1][0] <= LINK_SEC]
        # ゲージの長さは個体の種類で決まっていて変わらない: 長さの違う表示は別の個体なので、つながない。
        # 長さの合う相手を先に取る (ゲージの出ている個体の隣に、無傷の別の個体がいることが多い)
        pairs = sorted((0 if s["bar"] and tracks[k].get("bar") else 1,
                        max(abs(s["pos"][0] - tracks[k]["obs"][-1][1]), abs(s["pos"][1] - tracks[k]["obs"][-1][2])), i, k)
                       for i, s in enumerate(seen) for k in live if tracks[k]["side"] == s["side"]
                       and not (s["bar"] and tracks[k].get("bar") and abs(s["bar"] - tracks[k]["bar"]) > BAR_SAME))
        used_s, used_k = set(), set()
        for _, d, i, k in pairs:
            if d > LINK_TILES or i in used_s or k in used_k:
                continue
            used_s.add(i), used_k.add(k)
            if seen[i]["bar"] and seen[i]["hp"] is not None:
                tracks[k].setdefault("bar", seen[i]["bar"])
            tracks[k]["obs"].append([round(t, 3), seen[i]["pos"][0], seen[i]["pos"][1], seen[i]["hp"], seen[i]["bar"]])
        for i, s in enumerate(seen):
            if i not in used_s:
                tracks.append({"side": s["side"], "obs": [[round(t, 3), s["pos"][0], s["pos"][1], s["hp"], s["bar"]]]})
                if s["bar"] and s["hp"] is not None:
                    tracks[-1]["bar"] = s["bar"]
                live.append(len(tracks) - 1)
        yield t, tracks


def summary(tracks, frame_times):
    ft = np.array(frame_times)
    rows = []
    for k, tr in enumerate(tracks):
        o = tr["obs"]
        if o[-1][0] - o[0][0] < 1.0:
            continue
        span = int(((ft >= o[0][0]) & (ft <= o[-1][0])).sum())                       # この個体がいた間の画面の数
        first = next((x[0] for x in o if x[3] is not None), None)                  # ゲージが初めて読めた時刻
        after = [x for x in o if first is not None and x[0] >= first]
        span_after = int(((ft >= first) & (ft <= o[-1][0])).sum()) if first is not None else 0
        hp = [x[3] for x in after if x[3] is not None]
        ups = sum(1 for a, b in zip(hp, hp[1:]) if b > a + 0.03)
        # 1 枚だけ前後と違う値 (殴られて光っている途中の画面など)
        lone = sum(1 for a, b, c in zip(hp, hp[1:], hp[2:]) if abs(b - a) > 0.05 and abs(b - c) > 0.05)
        rows.append({"id": k, "side": tr["side"], "from": o[0][0], "to": o[-1][0], "frames": span, "found": len(o),
                     "gauge_frames": span_after, "gauge_read": len(hp), "rises": ups, "lone": lone, "last_hp": hp[-1] if hp else None})
    return rows


if __name__ == "__main__":
    path = sys.argv[1]
    span = [float(x) for x in sys.argv[2:4]] or [None, None]
    stamps, tracks = [], []
    for t, tracks in read(path, *span):
        stamps.append(t)
    rows = summary(tracks, stamps)
    out = Path("seg/hp")
    out.mkdir(parents=True, exist_ok=True)
    json.dump({"frames": stamps, "tracks": tracks, "summary": rows}, open(out / (Path(path).stem + ".json"), "w"))
    for side in ("own", "enemy"):
        r = [x for x in rows if x["side"] == side]
        f, d = sum(x["frames"] for x in r), sum(x["found"] for x in r)
        g, h = sum(x["gauge_frames"] for x in r), sum(x["gauge_read"] for x in r)
        print(f"{side}: 個体 {len(r)}、いた間の画面 {f} 枚のうち表示を見つけた {d} 枚 ({100 * d / max(f, 1):.0f}%)、"
              f"ゲージが出てからの画面 {g} 枚のうち読めた {h} 枚 ({100 * h / max(g, 1):.0f}%)、体力が増えて読めた回数 {sum(x['rises'] for x in r)}、"
              f"1 枚だけ前後と違う値 {sum(x['lone'] for x in r)}")
