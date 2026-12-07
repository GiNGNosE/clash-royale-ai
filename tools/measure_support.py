"""実機で、タンクのあとに援護を何秒遅らせて出すと、タワーがタンクを先に狙うかを測る。

    .venv/bin/python -m tools.measure_support giant 2,16 bats 0,16 0.8 1.6     # 遅らせる秒数ごとに訓練を 1 試合

1 回の計測 = 訓練 1 試合。タンクと援護の両方が手札にあり、合計コストぶんのエリクサーがあるときに、タンクを出し、
指定の秒数のあとに援護を出して、その後 SEC 秒の画面を細かく保存する
(measure/<タンク>+<援護>_<遅らせた秒>/<タンクを出してからの秒>.jpg)。両方が手札にそろうまでは、ほかの読めているカードを
反対のレーンのいちばん後ろに出して、手札を回す (測るレーンには何も出さない)。計測が終わったら、残りは bot に任せる。
相手のユニットが場にいる間は測らず、測っている間に同じレーンへ相手のユニットが来た回は使わずに取り直す
(相手に妨害された場面は参考にならない)。
どちらが先に狙われたかは、保存した画面で見る (体力ゲージは、ダメージを受けたユニットにだけ出る)。
"""
import json
import sys
import time
from pathlib import Path

from PIL import Image

from crbot import bot, menu
from crbot.capture import Capture
from crbot.cards import read_hand
from crbot.controller import COLS, Controller
from crbot.state import read_elixir
from crbot.units import find_units

OUT = Path("measure")
SEC = 14.0                 # タンクを出してから、画面を保存し続ける秒数
WAIT = 150.0               # 両方が手札にそろうのを待つ上限
CYCLE_ELIXIR = 10          # 手札を回すカードを出すのは、エリクサーがここまで貯まったとき (測るぶんを使い込まない)
CARDS = json.loads(Path("crbot/carddata.json").read_text())


def clean(folder, tank_tile, until=9.0):
    """測っている間 (タンクを出してから until 秒まで)、測るレーンに相手のユニットが出ていなかったか。
    保存した画面を 0.5 秒おきに見て、そのレーンの相手のレベル表示を探す。1 回でも見つかれば、その回は使わない。"""
    import numpy as np
    left = tank_tile[0] < COLS / 2
    last = -1.0
    for f in sorted(folder.glob("*.jpg")):
        t = float(f.stem)
        if t > until or t - last < 0.5:
            continue
        last = t
        for u in find_units(np.asarray(Image.open(f).convert("RGB")), classify=False):
            if u["side"] == "enemy" and (u["pos"][0] < COLS / 2) == left:
                return False
    return True


def measure(cap, ctl, tank, tank_tile, support, support_tile, delay):
    folder = OUT / f"{tank}+{support}_{delay:.1f}"
    folder.mkdir(parents=True, exist_ok=True)
    if not menu.start_battle(cap, ctl, ranked=False, log=print):
        raise SystemExit("訓練を始められませんでした (画面を見分けられません)")
    need = CARDS[tank]["cost"] + CARDS[support]["cost"]
    far = (COLS - 2, 31) if tank_tile[0] < COLS / 2 else (1, 31)      # 手札を回すカードを出す場所: 反対のレーンのいちばん後ろ
    end, done = time.time() + WAIT, False
    while time.time() < end:
        hand, elixir = read_hand(cap.frame), read_elixir(cap.frame)
        names = [name for name, _ in hand]
        if elixir is None:
            time.sleep(0.1)
            continue
        if tank in names and support in names:
            # 相手のユニットが場にいる間は測らない (同じレーンで戦いになったり、呪文を撃たれたりして、参考にならない)
            quiet = not [u for u in find_units(cap.full_frame(), classify=False) if u["side"] == "enemy"]
            if elixir >= need and quiet:
                for old in folder.glob("*.jpg"):
                    old.unlink()
                ctl.play_card(names.index(tank), *tank_tile)
                t0, seen, sent = time.time(), cap.count, False
                while time.time() - t0 < SEC:
                    if not sent and time.time() - t0 >= delay:
                        hand = read_hand(cap.frame)          # タンクを出したあと、援護のスロットを読み直す
                        slots = [i for i, (name, _) in enumerate(hand) if name == support]
                        if slots:
                            ctl.play_card(slots[0], *support_tile)
                            print(f"援護を出した時刻: {time.time() - t0:.2f} 秒", flush=True)
                            sent = True
                    if cap.count != seen:
                        seen = cap.count
                        Image.fromarray(cap.full_frame()).save(folder / f"{time.time() - t0:06.2f}.jpg", quality=85)
                    time.sleep(0.01)
                print(f"{tank} + {support} 遅らせ {delay} 秒: 画面 {len(list(folder.glob('*.jpg')))} 枚を {folder} に保存", flush=True)
                done = clean(folder, tank_tile)
                if not done:
                    print("測っている間に、同じレーンに相手のユニットが来ました。この回は使わず、取り直します", flush=True)
                    folder.rename(folder.with_name(folder.name + f"_spoiled{int(time.time())}"))
                break
        elif elixir >= CYCLE_ELIXIR:
            spare = [(CARDS[name]["cost"], i) for i, (name, _) in enumerate(hand) if name in CARDS and name not in (tank, support)]
            if spare:
                ctl.play_card(min(spare)[1], *far)           # いちばん安いカードを出して回す
                time.sleep(1.5)
        time.sleep(0.1)
    if not done:
        print("両方のカードが手札にそろいませんでした。この試合では測りません", flush=True)
    bot.run(cap, ctl, log=lambda s: None)
    menu.wait_result(cap)
    return done


if __name__ == "__main__":
    if len(sys.argv) < 6:
        print(__doc__)
    else:
        tank, support = sys.argv[1], sys.argv[3]
        tank_tile = tuple(int(v) for v in sys.argv[2].split(","))
        support_tile = tuple(int(v) for v in sys.argv[4].split(","))
        with Capture() as cap, Controller() as ctl:
            cap.wait_frame()
            for delay in [float(v) for v in sys.argv[5:]]:
                for attempt in range(5):
                    if menu.is_replay(cap.full_frame()):
                        raise SystemExit("リプレイの再生画面です。何も押さずに止まります")
                    if measure(cap, ctl, tank, tank_tile, support, support_tile, delay):
                        break
