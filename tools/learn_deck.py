"""新しいデッキの手札の絵を、訓練試合 1 回で集める。

    .venv/bin/python -m tools.learn_deck [保存先フォルダ] [集める枚数]

知らないカードばかりのデッキだとボットは何も出せず、手札が回らないので絵も 4 枚しか見えない。
そこで訓練キャンプの対戦を始め、エリクサーが貯まるたびに手札を左から順に自陣の中央へ出して回し、
まだ絵を持っていないカードの、色の付いた状態の絵を 1 種類ずつ保存する (art_0.png, art_1.png, ...)。
デッキ (crbot/deck.json) の 8 枚ぶんがそろったら終わる。
保存された絵に名前を付けて crbot/templates/<カード名>.png に置けば、そのカードを見分けられるようになる。
対戦は途中のまま残るので、続けて python -m crbot.farm 1 を回せば、残りをボットが打つ。
"""
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

from crbot import menu
from crbot.capture import Capture
from crbot.cards import DECK, READY_SATURATION, _TEMPLATES, _signature, read_slot, slot_art
from crbot.controller import Controller
from crbot.state import read_elixir

DECK_SIZE = 8
SAME_CARD = 0.8          # 絵の一致度がこれ以上なら同じカード
PLAY_ELIXIR = 9          # ここまで貯まれば、どのカードも色付きで表示されて出せる
DUMP_TILE = (8, 25)      # 出す場所: 自陣の中央、キングタワーの前
TIMEOUT = 240.0


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "unknown_cards")
    out.mkdir(parents=True, exist_ok=True)
    found = []           # 集めた絵の特徴
    with Capture() as cap, Controller() as ctl:
        cap.wait_frame()
        if not menu.start_training(cap, ctl, log=print):
            raise SystemExit("訓練対戦を始められませんでした (画面を見分けられません)")
        end, slot, previous = time.time() + TIMEOUT, 0, {}
        # 集める枚数: 2 つ目の引数で指定できる (絵が変わったカードがあるときなど)。省略時は、まだ絵が無いカードの枚数
        missing = int(sys.argv[2]) if len(sys.argv) > 2 else DECK_SIZE - len(_TEMPLATES) - ("mirror" in DECK)
        while len(found) < missing and time.time() < end:
            frame = cap.frame
            elixir = read_elixir(frame)
            if elixir is None:
                time.sleep(0.2)
                continue
            for s in range(4):
                art = slot_art(frame, s)
                a = art.astype(int)
                if (a.max(axis=2) - a.min(axis=2)).mean() < READY_SATURATION:
                    continue                      # 灰色表示 (エリクサー不足) は見本にしない
                if ((a[:, :, 2] > a[:, :, 0] + 40) & (a[:, :, 2] > a[:, :, 1] + 20)).mean() > 0.8:
                    continue                      # 一面が青い = カードが配られる前の空きスロット
                if read_slot(frame, s)[0]:
                    continue                      # もう絵を持っているカード
                sig = _signature(art)
                # 配られる途中のアニメーションを拾わないよう、同じ絵が 2 回続けて見えたときだけ採る
                stable = s in previous and float(sig @ previous[s]) > 0.95
                previous[s] = sig
                if stable and all(float(sig @ f) < SAME_CARD for f in found):
                    found.append(sig)
                    path = out / f"art_{len(found) - 1}.png"
                    Image.fromarray(np.ascontiguousarray(art)).save(path)
                    print(f"{len(found)} 種類目を保存: {path}", flush=True)
            if elixir >= PLAY_ELIXIR:
                ctl.play_card(slot, *DUMP_TILE)
                slot = (slot + 1) % 4
                time.sleep(1.0)
            time.sleep(0.3)
    print(f"{len(found)} 種類の絵を集めました")


if __name__ == "__main__":
    main()
