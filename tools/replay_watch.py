"""リプレイを再生している画面を見て、識別器の学習素材を集める。

    .venv/bin/python -m tools.replay_watch <出力ファイル.npz> [秒数]

リプレイ画面では、対戦中には見えない「相手の手札」が上に出ている。そこで再生中の画面から
- 敵ユニット 1 体ずつの連続した切り抜き (動きが分かるよう、見えている間の毎回の画面ぶん)
- 相手の手札 4 枚の絵 (あとで tools/replay_labels の方法で「いつ何を出したか」を読む)
を記録する。名前付けは別の手順 (tools/replay_clips.py) で行う。再生は等倍で行うこと (速度を変えると動きの速さが変わる)。
リプレイ画面は対戦画面より盤面が下にずれて表示されるので、そのぶん画面をずらしてから、対戦中と同じ検出・追跡にかける。
"""
import sys
import time

import numpy as np

from crbot.capture import Capture
from crbot.levels import LevelVotes
from crbot.units import Background, EnemyTracker, find_units, unit_crop
from tools.replay_labels import SLOTS, Y0, Y1, W, H, _norm
from PIL import Image

REPLAY_DY = 196          # リプレイ画面での盤面の下へのずれ (px)
MAX_FRAMES = 30          # 1 体につき残す切り抜きの数の上限 (縮めずに残すので、枚数は半分にする)
STILL_SEC = 4.0          # 画面がこれだけ動かなければ、リプレイの終わり
HAND_EVERY = 0.2         # 相手の手札を読む間隔 (秒)


def _hand(full):
    g = np.asarray(Image.fromarray(full[Y0:Y1]).convert("L"))
    return np.stack([_norm(np.asarray(Image.fromarray(g[:, x0:x1]).resize((W, H)))).ravel() for x0, x1 in SLOTS])


def watch(out, seconds, deck=None, cap=None):
    """deck はバトル履歴で読んだ相手のデッキ (名前の一覧)。cap を渡すと、その画面取り込みを使う (閉じない)。"""
    own_cap = cap is None
    cap = cap or Capture()
    cap.wait_frame()
    background, tracker, levels = Background(), EnemyTracker(), LevelVotes()
    tracks, hand_t, hand_v, last, seen, next_hand = {}, [], [], [], -1, 0.0
    t0 = time.time()
    still_since, small = None, None
    while time.time() - t0 < seconds:
        if cap.count == seen:
            time.sleep(0.005)
            continue
        seen = cap.count
        raw = cap.full_frame()
        if raw is None:
            continue
        now = time.time() - t0
        if now >= next_hand:
            # 画面が止まったまま STILL_SEC 続いたら、リプレイが終わった (結果の表示) とみなして切り上げる
            tiny = raw[::40, ::40].astype(np.int16)
            if small is not None and np.abs(tiny - small).mean() < 1.0:
                still_since = still_since if still_since is not None else now
                if now - still_since > STILL_SEC and now > 30:
                    break
            else:
                still_since = None
            small = tiny
        if now >= next_hand:
            next_hand = now + HAND_EVERY
            hand_t.append(now)
            hand_v.append(_hand(raw).astype(np.float16))
        full = np.zeros_like(raw)
        full[:-REPLAY_DY] = raw[REPLAY_DY:]              # 盤面を対戦画面と同じ位置へ
        background.update(now, full, last)
        units = last = find_units(full, classify=False)
        enemies = tracker.update(now, [u for u in units if u["side"] == "enemy"],
                                 others=[u for u in units if u["side"] == "own"])
        levels.update(full, enemies)
        for u in enemies:
            crop, bg = unit_crop(full, u.get("bx", u["x"]), u["y"]), background.crop(u.get("bx", u["x"]), u["y"])
            if crop is None or bg is None:
                continue
            t = tracks.setdefault(u["id"], {"born": now - u.get("age", 0.0), "t": [], "x": [], "pos": [], "level": None})
            t["level"] = u.get("level", t["level"])
            if len(t["t"]) < MAX_FRAMES:
                t["t"].append(now)
                t["pos"].append(u["pos"])
                t["x"].append(np.concatenate([crop, bg], axis=2))    # 識別器の入力と同じ形 (縮めない 104x96、6 チャンネル)
    if own_cap:
        cap.close()
    ids = [i for i, t in tracks.items() if len(t["t"]) >= 3]
    np.savez_compressed(
        out, hand_t=np.array(hand_t), hand_v=np.array(hand_v), deck=np.array(deck or [], dtype=str),
        ids=np.array(ids), born=np.array([tracks[i]["born"] for i in ids]),
        level=np.array([tracks[i]["level"] or 0 for i in ids]),
        start=np.cumsum([0] + [len(tracks[i]["t"]) for i in ids]),
        t=np.concatenate([tracks[i]["t"] for i in ids]) if ids else np.zeros(0),
        pos=np.concatenate([tracks[i]["pos"] for i in ids]) if ids else np.zeros((0, 2)),
        x=np.concatenate([tracks[i]["x"] for i in ids]) if ids else np.zeros((0, 104, 96, 6), np.uint8))
    print(f"{out}: 敵 {len(ids)} 体、切り抜き {sum(len(tracks[i]['t']) for i in ids)} 枚、手札の読み {len(hand_t)} 回、{seen and round(now, 1)} 秒")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    else:
        watch(sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 200.0)
