"""実機で、「カードを出す合図を送ってから、ゲームがエリクサーを減らすまで」の遅れと、エリクサー 1 個が貯まる秒数を測る。

    .venv/bin/python -m tools.measure_play_delay 2        # 訓練を 2 試合。1 試合に N_PER_MATCH 回ずつ測る

何のために: 「10 になるちょうどのところで出す」には、10 になる時刻より、この遅れのぶんだけ前に合図を送ればよい。
バーの紫は 1 目盛りずつ増えるので、目盛りが 9 に上がった時刻 + 1 個が貯まる秒数 = 10 になる時刻。そこから遅れを引く。

測り方: 画面を受け取るたびにエリクサーを読む。目盛りが上がった画面の時刻を記録する (上がる間隔 = 1 個が貯まる秒数)。
エリクサーが足りたら、いちばん安いカードを自陣のいちばん後ろに出す合図を送り、バーが減った最初の画面の時刻との差を取る。
画面が届くまでの遅れは、目盛りの時刻にも、減った時刻にも同じだけ乗るので、「目盛りが 10 になる画面」に合わせる計算では打ち消し合う。
結果は measure/play_delay.json に足していく。測り終わったら、残りの試合は bot に任せる。
"""
import json
import random
import sys
import time
from pathlib import Path

from crbot import bot, menu
from crbot.capture import Capture
from crbot.cards import read_hand
from crbot.controller import Controller
from crbot.state import read_elixir

OUT = Path("measure/play_delay.json")
N_PER_MATCH = 30           # 1 試合で測る回数の上限
WATCH = 1.5                # 合図のあと、バーが減るのを待つ上限 (秒)
MATCH_SEC = 172.0          # 測るのは試合開始からこの秒数まで (2 分で 2 倍になる。そのあとの 2 倍の間も測る)
CARDS = json.loads(Path("crbot/carddata.json").read_text())


def measure(cap, ctl):
    if not menu.start_battle(cap, ctl, ranked=False, log=print):
        raise SystemExit("訓練を始められませんでした (画面を見分けられません)")
    delays, ticks = [], []                     # 遅れ (秒) / 目盛りが上がった [時刻, 上がった先]
    seen, last, start, good = cap.count, None, None, None
    wait_until = 0.0                           # 次に出してよい時刻 (出すタイミングを毎回ずらす)
    while len(delays) < N_PER_MATCH:
        if cap.count == seen:
            time.sleep(0.002)
            continue
        seen, t, frame = cap.count, cap.frame_time, cap.frame
        elixir = read_elixir(frame)
        if elixir is None:
            if good and time.perf_counter() - good > 5:
                break                          # 5 秒続けてバーが読めない: 試合が終わった
            continue
        start, good = start or t, time.perf_counter()
        if t - start > MATCH_SEC:
            break
        if last is not None and elixir == last + 1:
            ticks.append([t, elixir, t - start])
        last = elixir
        if t < wait_until:
            continue
        hand = read_hand(frame)
        can = [(CARDS[name]["cost"], i) for i, (name, _) in enumerate(hand) if name in CARDS and CARDS[name]["cost"] <= elixir - 1]
        if not can:
            continue
        cost, slot = min(can)
        t_cmd = time.perf_counter()
        ctl.play_card(slot, random.choice([7, 8, 9, 10]), 31)
        t_sent = time.perf_counter()
        drop = None
        while time.perf_counter() - t_cmd < WATCH:
            if cap.count == seen:
                time.sleep(0.002)
                continue
            seen, now = cap.count, read_elixir(cap.frame)
            if now is not None and now == last + 1:
                ticks.append([cap.frame_time, now, cap.frame_time - start])
                last = now                     # 待っている間に 1 個貯まった
            elif now is not None and now < last:
                drop, last = cap.frame_time, now
                break
        if drop is None:
            print("バーが減りませんでした (カードが出ていない)。この回は使いません", flush=True)
        else:
            delays.append({"at": t_cmd - start, "delay": drop - t_cmd, "send": t_sent - t_cmd, "frame_age": t_cmd - t, "cost": cost})
            print(f"合図からバーが減るまで {drop - t_cmd:.3f} 秒 (合図を送るのに {t_sent - t_cmd:.3f} 秒、判断に使った画面は {t_cmd - t:.3f} 秒前)", flush=True)
        ticks.append(None)                     # 出した前後の間隔は、つなげて数えない
        wait_until = time.perf_counter() + random.uniform(0.5, 3.0)
    regen = [{"at": b[2], "sec": b[0] - a[0]} for a, b in zip(ticks, ticks[1:]) if a and b and b[1] == a[1] + 1]
    bot.run(cap, ctl, log=lambda s: None)      # 残りの試合は bot に任せる
    menu.wait_result(cap)
    return delays, regen


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    data = json.loads(OUT.read_text()) if OUT.exists() else {"delays": [], "regen": []}
    data["regen"] = [x if isinstance(x, dict) else {"at": 0.0, "sec": x} for x in data["regen"]]      # 前の形 (1 倍の間だけ、秒数のみ)
    with Capture() as cap, Controller() as ctl:
        cap.wait_frame()
        for _ in range(n):
            if menu.is_replay(cap.full_frame()):
                raise SystemExit("リプレイの再生画面です。何も押さずに止まります")
            delays, regen = measure(cap, ctl)
            data["delays"] += delays
            data["regen"] += regen
            OUT.parent.mkdir(exist_ok=True)
            OUT.write_text(json.dumps(data, indent=1))
    for name, lo, hi in (("1 倍", 0, 115), ("2 倍", 125, 999)):       # 切り替わりの前後 5 秒は、どちらか分からないので除く
        d = sorted(x["delay"] for x in data["delays"] if lo <= x.get("at", 0) < hi)
        r = sorted(x["sec"] for x in data["regen"] if lo <= x["at"] < hi)
        if d:
            print(f"{name} 遅れ: {len(d)} 回、最小 {d[0]:.3f} / 中央 {d[len(d) // 2]:.3f} / 最大 {d[-1]:.3f} 秒")
        if r:
            print(f"{name} 1 個が貯まる秒数: {len(r)} 回、最小 {r[0]:.3f} / 中央 {r[len(r) // 2]:.3f} / 最大 {r[-1]:.3f} 秒")
