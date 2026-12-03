"""固定ルールのボット: エリクサーが貯まったら、手札を順番に決まった場所へ出す。

    .venv/bin/python -m crbot.bot

対戦画面になるまで待ち、対戦が終わったら止まる。カードの種類も敵の位置も見ていない。
"""
import time

from .capture import Capture
from .controller import Controller
from .state import read_elixir

PLAY_AT = 7                       # このエリクサー以上で 1 枚出す
SPOTS = [(3, 20), (14, 20)]       # 左右の橋の少し手前を交互に使う
BATTLE_END_SEC = 4.0              # これだけ対戦画面が見えなければ終了とみなす
CONFIRM_SEC = 1.0                 # 出した後、エリクサーが減るのを待つ時間


def wait_battle(cap, timeout=120.0):
    end = time.time() + timeout
    while time.time() < end:
        if read_elixir(cap.frame) is not None:
            return True
        time.sleep(0.05)
    return False


def run(cap, ctl, log=print):
    """1 試合ぶん回す。出した回数と、出せなかった回数を返す。"""
    played = failed = 0
    slot = 0
    last_seen = start = time.time()
    while True:
        elixir = read_elixir(cap.frame)
        now = time.time()
        if elixir is None:
            if now - last_seen > BATTLE_END_SEC:
                break
            time.sleep(0.05)
            continue
        last_seen = now
        if elixir < PLAY_AT:
            time.sleep(0.03)
            continue

        col, row = SPOTS[(played + failed) % len(SPOTS)]
        ctl.play_card(slot, col, row)
        # 減ったことを確認する (呪文を自陣に撃った場合なども減るので「出せた」扱い)
        after = elixir
        deadline = time.time() + CONFIRM_SEC
        while time.time() < deadline:
            after = read_elixir(cap.frame)
            if after is not None and after < elixir:
                break
            time.sleep(0.02)
        ok = after is not None and after < elixir
        played, failed = played + ok, failed + (not ok)
        log(f"{now - start:5.1f}s  slot {slot} -> ({col},{row})  elixir {elixir} -> {after}"
            f"{'' if ok else '  (出せなかった)'}")
        slot = (slot + 1) % 4
    return played, failed


def main():
    with Capture() as cap, Controller() as ctl:
        cap.wait_frame()
        print("対戦画面を待っています...")
        if not wait_battle(cap):
            raise SystemExit("対戦が始まりませんでした")
        print("対戦開始")
        played, failed = run(cap, ctl)
        print(f"対戦終了: {played} 枚出した / {failed} 回出せなかった")


if __name__ == "__main__":
    main()
