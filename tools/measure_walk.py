"""実機で、出した場所から川 (橋) に着くまでの時間を測る。模擬戦の数字ではなく、実際の画面から読む。

    .venv/bin/python -m tools.measure_walk giant 8,31 0,30        # 訓練を 1 試合ずつ始めて、その場所から 1 回ずつ出して測る
    .venv/bin/python -m tools.measure_walk read                   # 貯めた記録から、川に着いた時刻を読み直す

1 回の計測 = 訓練 1 試合。カードが手札に来てエリクサーが足りたら、指定の場所に出し、その後 SEC 秒のあいだ画面を
細かく保存する (measure/<カード>_<列>_<行>/<出してからの秒>.jpg)。計測が終わったら、残りの試合は bot に任せる。
カードが最初の手札に無い試合では測らず、bot に任せて次の試合でやり直す。
時刻は、出したユニットの体の動きを画面ごとに追い、川の中心の線を越えた最初の画面から読む (read の説明を参照)。
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from crbot import bot, menu
from crbot.capture import Capture
from crbot.cards import read_hand
from crbot.controller import Controller, ROWS
from crbot.state import read_elixir
from crbot.units import find_units

OUT = Path("measure")
SEC = 30.0                 # 出してから、画面を保存し続ける秒数
WAIT = 15.0                # 手札とエリクサーが読めるのを待つ上限
TRIES = 5                  # カードが最初の手札に無かったときに、試合をやり直す回数の上限
RIVER_ROW = ROWS / 2       # 川の中心の行 (16)。レベル表示の足元の推定がここを越えたら「川に着いた」
CARDS = json.loads(Path("crbot/carddata.json").read_text())


def measure(cap, ctl, card, col, row):
    """訓練を始めて、card が最初の手札にあれば (col, row) に出して記録する。測れたら True。
    手札に無ければ測らない (ほかのカードを出して回すと、自分のユニットが増えて取り違える)。どちらの場合も、残りは bot に任せる。"""
    folder = OUT / f"{card}_{col}_{row}"
    folder.mkdir(parents=True, exist_ok=True)
    if not menu.start_battle(cap, ctl, ranked=False, log=print):
        raise SystemExit("訓練を始められませんでした (画面を見分けられません)")
    end, slots = time.time() + WAIT, []
    while time.time() < end:
        hand, elixir = read_hand(cap.frame), read_elixir(cap.frame)
        slots = [i for i, (name, _) in enumerate(hand) if name == card]
        known = sum(1 for name, _ in hand if name)
        if slots and elixir is not None and elixir >= CARDS[card]["cost"]:
            break
        if known == 4 and not slots:
            break                                  # 手札 4 枚が読めて、その中に無い
        time.sleep(0.1)
    done = False
    if slots and read_elixir(cap.frame) is not None and read_elixir(cap.frame) >= CARDS[card]["cost"]:
        for old in folder.glob("*.jpg"):
            old.unlink()
        ctl.play_card(slots[0], col, row)
        t0, seen = time.time(), cap.count
        while time.time() - t0 < SEC:
            if cap.count != seen:                     # 新しい画面が来たときだけ保存する
                seen = cap.count
                Image.fromarray(cap.full_frame()).save(folder / f"{time.time() - t0:06.2f}.jpg", quality=85)
            time.sleep(0.02)
        print(f"{card} ({col}, {row}): 画面 {len(list(folder.glob('*.jpg')))} 枚を {folder} に保存", flush=True)
        done = True
    else:
        print(f"{card} が最初の手札にありません。この試合では測りません", flush=True)
    bot.run(cap, ctl, log=lambda s: None)        # 残りの試合は bot に任せる
    menu.wait_result(cap)
    return done


LANE_X = (0, 540)          # 追う範囲 (左のレーン。画面の左半分)
ARENA_BOTTOM = 1800        # これより下は手札の欄
MOVED = 40                 # 「何もいないときの絵」との違いがこれを超えた画素を、動いている物とみなす (0〜255)
MIN_PIXELS = 300           # 動いている画素がこれより少ない画面は、見失ったものとして飛ばす


def read():
    """保存した画面から、出したユニットの体を追って、川に着いた時刻を出す。
    体力が満タンの味方にはレベル表示が出ないので、表示ではなく体そのものを追う: 記録ぜんたいの中央値を
    「何もいないときの絵」とし、それと違う画素の重心をユニットの位置とする。追うのは左のレーンの、川より手前
    (川を越えた先は敵が出てくるので見ない)。重心が川の中心の線を越えた最初の画面が「川に着いた時刻」。"""
    from crbot.controller import RIVER_Y, TILE_H, TILE_W
    for folder in sorted(OUT.iterdir()):
        files = sorted(folder.glob("*.jpg"))
        if not files:
            print(f"{folder.name}: 記録なし")
            continue
        small = [(float(f.stem), np.asarray(Image.open(f).convert("L").resize((270, 585)), dtype=np.int16)) for f in files[::3]]
        ground = np.median(np.stack([g for _, g in small[::4]]), axis=0)
        k = 4.0                                        # 縮めた倍率 (1080 → 270)
        x0, x1, y1 = int(LANE_X[0] / k), int(LANE_X[1] / k), int(ARENA_BOTTOM / k)
        track = []
        for t, g in small:
            y0 = int((RIVER_Y - 3 * TILE_H) / k)       # 川の少し先まで見る (越えた瞬間を取るため)
            moved = np.abs(g - ground)[y0:y1, x0:x1] > MOVED
            ys, xs = np.nonzero(moved)
            if len(ys) >= MIN_PIXELS / (k * k) * 4:
                track.append((t, (xs.mean() + x0) * k, (ys.mean() + y0) * k))
        if len(track) < 5:
            print(f"{folder.name}: ユニットを追えませんでした")
            continue
        crossed = next((t for t, _, y in track if y <= RIVER_Y), None)
        start = track[0]
        going = [p for p in track if p[2] < start[2] - TILE_H]           # 歩き出してからの点
        speed = None
        if len(going) >= 2:
            pts = [p for p in track if going[0][0] <= p[0] <= (crossed or going[-1][0])]
            dist = sum((((b[1] - a[1]) / TILE_W) ** 2 + ((b[2] - a[2]) / TILE_H) ** 2) ** 0.5 for a, b in zip(pts, pts[1:]))
            speed = dist / max(pts[-1][0] - pts[0][0], 1e-9)
        print(f"{folder.name}: 追えた画面 {len(track)} 枚、最初に見えた時刻 {start[0]:.2f} 秒、"
              f"川に着いた時刻 {crossed if crossed is not None else '記録の中では着かず'} 秒"
              + (f"、歩く速さ 約 {speed:.2f} マス/秒" if speed else ""))
        print("  位置の推移 (秒: 列, 行):", "  ".join(
            f"{t:.0f}: {(x - 22.5) / TILE_W:.1f}, {(y - RIVER_Y) / TILE_H + 16:.1f}" for t, x, y in track[::max(len(track) // 10, 1)]))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "read":
        read()
    elif len(sys.argv) > 2:
        card = sys.argv[1]
        spots = [tuple(int(v) for v in a.split(",")) for a in sys.argv[2:]]
        with Capture() as cap, Controller() as ctl:
            cap.wait_frame()
            for col, row in spots:
                for attempt in range(TRIES):          # カードが最初の手札に来る試合まで繰り返す
                    if menu.is_replay(cap.full_frame()):
                        raise SystemExit("リプレイの再生画面です。何も押さずに止まります")
                    if measure(cap, ctl, card, col, row):
                        break
        read()
    else:
        print(__doc__)
