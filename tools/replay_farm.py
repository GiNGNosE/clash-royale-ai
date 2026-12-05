"""バトル履歴のリプレイを順番に再生して、識別器の学習素材 (replays/*.npz) を集める。

    .venv/bin/python -m tools.replay_farm [本数]

メイン画面 → メニュー → バトル履歴 と進み、1 件ずつ「みる」を押して等倍で再生し、tools/replay_watch で記録する。
相手のデッキは、バトル履歴の画面に並んでいる絵から読む。画面が想定どおりでないときは、何も押さずに止まる。
"""
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from crbot import menu
from crbot.capture import Capture
from crbot.controller import ADB
from tools import replay_labels as R
from tools.replay_watch import watch

MENU_XY, HISTORY_XY, OK_XY = (984, 294), (645, 222), (540, 1995)
WATCH_X = 909                  # 「みる」ボタンの横位置
WATCH_Y0 = 1177                # 1 件目の「みる」ボタンの縦位置 (相手のデッキの位置はここからの相対)
DECK_SCORE = 0.62              # バトル履歴の絵がこの一致度以上なら、相手のデッキのカードとして使う
SAME_ENTRY = 0.8               # 相手の名前の形がこれ以上似ていたら、同じ対戦 (別の名前どうしは 0.55 以下だった)
FULLY_VISIBLE_Y = 1100         # 「みる」ボタンがこれより下にある件だけ、名前まで全部見えている
SEEN = Path("replays/seen.npy")
MAX_SEC = 330.0                # 1 本の再生を待つ上限 (延長戦まで入る長さ)


def tap(x, y):
    subprocess.run([ADB, "shell", "input", "tap", str(x), str(y)], stdin=subprocess.DEVNULL)


def swipe_up(px):
    subprocess.run([ADB, "shell", "input", "swipe", "540", "1500", "540", str(1500 - px), "900"], stdin=subprocess.DEVNULL)


def watch_buttons(full):
    """バトル履歴に見えている「みる」ボタン (緑) の縦位置の一覧。"""
    r, g, b = (full[..., i].astype(int) for i in range(3))
    rows = np.nonzero(((g > 170) & (r < 120) & (b < 110))[:, 820:1000].mean(1) > 0.5)[0]
    runs = []
    for y in rows:
        if runs and y - runs[-1][1] <= 3:
            runs[-1][1] = y
        else:
            runs.append([y, y])
    return [int((a + b) // 2) for a, b in runs if 35 <= b - a <= 70]


def deck_at(full, button_y):
    """「みる」ボタンが button_y にある対戦の、相手のデッキ (はっきり読めたカードの名前だけ)。"""
    shifted = np.roll(full, WATCH_Y0 - button_y, axis=0)
    return [name for name, score in R.deck_from_history(shifted, 0) if score >= DECK_SCORE]


def main(count):
    Path("replays").mkdir(exist_ok=True)
    done = len(list(Path("replays").glob("r*.npz")))
    with Capture() as cap:
        cap.wait_frame()
        time.sleep(1.0)
        if menu.identify(cap.frame) != "main":
            print("メイン画面ではないので、何もせずに終わります")
            return
        tap(*MENU_XY)
        time.sleep(1.5)
        tap(*HISTORY_XY)
        time.sleep(2.5)
        seen = list(np.load(SEEN)) if SEEN.exists() else []     # これまでに記録した対戦 (同じ試合を二度見ない)
        watched, stuck = 0, 0
        while watched < count:
            full = cap.full_frame()
            buttons = watch_buttons(full)
            if not buttons:
                print("バトル履歴の「みる」ボタンが見つからないので止めます")
                return
            visible = [b for b in buttons if b >= FULLY_VISIBLE_Y]      # 上の端で隠れかけている件は使わない
            if not visible:
                swipe_up(-200)
                time.sleep(1.5)
                continue
            y = visible[0]
            sig = _entry(full, y)
            if any(float(sig @ s) > SAME_ENTRY for s in seen):       # もう見た対戦: 次の件へ送る
                swipe_up(300)
                time.sleep(1.5)
                stuck += 1
                if stuck > 40:
                    print("履歴の終わりまで来たので止めます")
                    return
                continue
            stuck = 0
            seen.append(sig)
            np.save(SEEN, np.array(seen))
            deck = deck_at(full, y)
            done += 1
            watched += 1
            out = f"replays/r{done:03d}.npz"
            print(f"{len(seen)} 件目: 相手のデッキ (読めた分) {deck}", flush=True)
            tap(WATCH_X, y)
            time.sleep(4.0)                                # 読み込みと開始の演出
            watch(out, MAX_SEC, deck=deck, cap=cap)
            for _ in range(12):                            # 結果の表示を閉じる → バトル履歴へ戻る (演出が終わるまで押し直す)
                time.sleep(2.0)
                if watch_buttons(cap.full_frame()):
                    break
                tap(*OK_XY)


def _entry(full, button_y):
    """「みる」ボタンが button_y にある対戦を見分けるための特徴: 相手の名前の文字 (ピンク色) の形。"""
    part = full[button_y - 442:button_y - 392, 590:1000].astype(int)
    r, g, b = part[..., 0], part[..., 1], part[..., 2]
    ink = (r > 190) & (g < 110) & (b > 100)
    a = np.asarray(Image.fromarray((ink * 255).astype(np.uint8)).resize((164, 20)), dtype=np.float32)
    a -= a.mean()
    return (a / (np.linalg.norm(a) + 1e-6)).ravel()


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 3)
