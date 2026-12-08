"""輪郭の検出器の材料集め: 訓練で、手札のカードを 1 枚ずつ出して、そのあとの画面を細かく録画する。

    .venv/bin/python -m tools.seg_record 2          # 訓練を 2 試合

1 回の録画 = カード 1 枚。場に相手のユニットが見えていないときに、まだ録画の少ないカードを、決まった場所のどれかに出し、
REC 秒のあいだ画面 (半分の解像度) を保存する: seg/rec/<試合>/<通し番号>_<カード>/<出してからの秒>.jpg と meta.json。
何を、どこに、いつ出したかが分かっているので、出した場所から動き出すかたまりを追えば、そのユニットの切り抜きが取れる
(bot の位置の見積もりには頼らない)。録画の間は、ほかのカードを出さない。守らないので負けることが多いが、材料集めなので構わない。
相手のユニットが録画の途中で近づいた回も保存はする (meta.json の enemy_seen に、見えた時刻が入る)。切り抜くときに選ぶ。
"""
import json
import sys
import time
from pathlib import Path

from PIL import Image

from crbot import menu
from crbot.capture import Capture
from crbot.cards import read_hand
from crbot.controller import Controller
from crbot.state import read_elixir
from crbot.units import find_units

OUT = Path("seg/rec")
REC = 9.0                  # 1 回の録画の長さ (秒)
FAR = 10                   # 出す場所から、いちばん近い相手のユニットまでの距離の下限 (列の差 + 行の差、マス)
EVERY = 2                  # 届いた画面の何枚に 1 枚を保存するか (30 枚/秒 → 15 枚/秒)
MATCH_SEC = 165.0          # 1 試合で録画を続ける時間
CARDS = json.loads(Path("crbot/carddata.json").read_text())
# 出す場所 (列, 行)。後ろ・中ほど・橋の前を、左右で。カードごとに順番に回す
TILES = [(8, 31), (3, 24), (14, 18), (9, 31), (14, 24), (3, 18), (8, 22), (12, 27), (5, 20)]


def counts():
    """カードごとの、これまでの録画の数。"""
    out = {}
    for meta in OUT.glob("*/*/meta.json"):
        card = json.loads(meta.read_text())["card"]
        out[card] = out.get(card, 0) + 1
    return out


def record(cap, ctl, folder, slot, card, tile):
    folder.mkdir(parents=True, exist_ok=True)
    ctl.play_card(slot, *tile)
    t0, seen, k, enemy_seen, checked = time.time(), cap.count, 0, [], 0.0
    while time.time() - t0 < REC:
        if cap.count == seen:
            time.sleep(0.003)
            continue
        seen = cap.count
        k += 1
        now = time.time() - t0
        if k % EVERY == 0:
            Image.fromarray(cap.frame).save(folder / f"{now:06.3f}.jpg", quality=92)
        if now - checked > 0.5:                # 相手のユニットが見えているかを、0.5 秒おきに記録する
            checked = now
            if any(u["side"] == "enemy" for u in find_units(cap.full_frame(), classify=False)):
                enemy_seen.append(round(now, 2))
    (folder / "meta.json").write_text(json.dumps({"card": card, "tile": list(tile), "level": CARDS[card].get("level"),
                                                  "rec": REC, "enemy_seen": enemy_seen}, ensure_ascii=False))
    return len(list(folder.glob("*.jpg")))


def match(cap, ctl):
    if not menu.start_battle(cap, ctl, ranked=False, log=print):
        raise SystemExit("訓練を始められませんでした (画面を見分けられません)")
    name = time.strftime("%Y%m%d-%H%M%S")
    have, start, n, lost = counts(), None, 0, None
    while True:
        elixir = read_elixir(cap.frame)
        if elixir is None:
            lost = lost or time.time()
            if time.time() - lost > 6 or start is None and time.time() - lost > 60:
                break                            # 試合が終わった
            time.sleep(0.1)
            continue
        lost, start = None, start or time.time()
        if time.time() - start > MATCH_SEC:
            break
        hand = read_hand(cap.frame)
        ready = [(have.get(c, 0), CARDS[c]["cost"], i, c) for i, (c, ok) in enumerate(hand)
                 if c in CARDS and CARDS[c]["type"] != "spell" and CARDS[c]["cost"] <= elixir]
        foes = [u["pos"] for u in find_units(cap.full_frame(), classify=False) if u["side"] == "enemy"]
        tile = None
        if ready:
            _, _, slot, card = min(ready)        # 録画のいちばん少ないカードから
            spots = [(8, 21), (9, 21), (5, 22), (12, 22)] if CARDS[card]["type"] == "building" else TILES
            # 相手のユニットから FAR マス以上離れた場所だけ使う (場のどこかに相手がいても、遠ければ録画する)。順番は録画の数で回す
            k = have.get(card, 0)
            order = spots[k % len(spots):] + spots[:k % len(spots)]
            tile = next((t for t in order if all(abs(t[0] - f[0]) + abs(t[1] - f[1]) >= FAR for f in foes)), None)
        if tile:
            frames = record(cap, ctl, OUT / name / f"{n:02d}_{card}", slot, card, tile)
            have[card] = have.get(card, 0) + 1
            n += 1
            print(f"{card} を {tile} に出して録画: {frames} 枚", flush=True)
        time.sleep(0.05)
    menu.wait_result(cap)
    return n


if __name__ == "__main__":
    if "calib" in sys.argv:
        # 位置の基準を決めるための録画: 出した瞬間から全部の画面を残す (出現している 1 秒のあいだ、ユニットは出したマスに立っている)。
        # 出す場所は、タワーのまわりを避けたマス。短く撮って、1 試合で回数をかせぐ
        OUT, REC, EVERY = Path("seg/cal"), 3.5, 1
        TILES = [(3, 20), (14, 20), (8, 22), (9, 23), (5, 19), (12, 19), (8, 19), (10, 21)]
    total = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    with Capture() as cap, Controller() as ctl:
        cap.wait_frame()
        for _ in range(total):
            if menu.is_replay(cap.full_frame()):
                raise SystemExit("リプレイの再生画面です。何も押さずに止まります")
            print("録画した回数:", match(cap, ctl), flush=True)
    print("カードごとの録画の数:", counts())
