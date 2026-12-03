"""固定ルールのボット: エリクサーが貯まったら、手札を見て決まった場所へ出す。

    .venv/bin/python -m crbot.bot

対戦画面になるまで待ち、対戦が終わったら止まる。敵の位置は見ていない。
対戦中の状態 (エリクサー、手札、タワー HP、ユニットの位置) と出したカードを logs/ に記録する。
- ユニットは左レーンに出す (ジャイアントは橋の手前、それ以外はその後ろ)
- 呪文はエリクサーが溢れそうなときだけ、敵の左プリンセスタワーに撃つ
"""
import time

from .capture import Capture
from .cards import SPELLS, read_hand
from .controller import Controller
from .matchlog import MatchLog
from .menu import wait_result
from .state import read_elixir
from .towers import TowerTracker
from .units import find_units

PLAY_AT = 7                       # このエリクサー以上でユニットを 1 枚出す
SPELL_AT = 9                      # 出せるユニットがなく、これ以上貯まったら呪文を撃つ
TANK_SPOT = (3, 17)               # ジャイアント: 左の橋の手前
TROOP_SPOT = (3, 21)              # その他のユニット: その後ろ
SPELL_SPOT = (3, 7)               # 呪文: 敵の左プリンセスタワー
BATTLE_END_SEC = 4.0              # これだけ対戦画面が見えなければ終了とみなす
CONFIRM_SEC = 1.0                 # 出した後、エリクサーが減るのを待つ時間
LOG_EVERY_SEC = 0.5               # 状態をログに書く間隔


def wait_battle(cap, timeout=120.0):
    end = time.time() + timeout
    while time.time() < end:
        if read_elixir(cap.frame) is not None:
            return True
        time.sleep(0.05)
    return False


def choose(hand, elixir):
    """出すカードを (スロット, カード名, タイル) で返す。出すものがなければ None。"""
    ready = [(slot, name) for slot, (name, ok) in enumerate(hand) if name and ok]
    troops = [(s, n) for s, n in ready if n not in SPELLS]
    if troops and elixir >= PLAY_AT:
        slot, name = troops[0]
        return slot, name, TANK_SPOT if name == "giant" else TROOP_SPOT
    spells = [(s, n) for s, n in ready if n in SPELLS]
    if spells and elixir >= SPELL_AT:
        slot, name = spells[0]
        return slot, name, SPELL_SPOT
    return None


def run(cap, ctl, log=print, match_log=None):
    """1 試合ぶん回す。出した回数と、出せなかった回数を返す。"""
    played = failed = 0
    last_seen = start = time.time()
    towers = TowerTracker()
    next_log = 0.0
    while True:
        elixir = read_elixir(cap.frame)
        now = time.time()
        if elixir is None:
            if now - last_seen > BATTLE_END_SEC:
                break
            time.sleep(0.05)
            continue
        last_seen = now
        hand = read_hand(cap.frame)
        if match_log and now >= next_log:
            next_log = now + LOG_EVERY_SEC
            # 続く 2 フレームで読んで、同じ値なら採用される (TowerTracker)。
            # 間隔を空けると、連続してダメージを受けている間ずっと値が合わず更新が遅れる
            towers.update(cap.full_frame())
            seen = cap.count
            while cap.count == seen and time.time() - now < 0.2:
                time.sleep(0.005)
            full = cap.full_frame()
            match_log.state(elixir, hand, towers.update(full), find_units(full))
        choice = choose(hand, elixir) if elixir >= PLAY_AT else None
        if choice is None:
            time.sleep(0.03)
            continue

        slot, name, (col, row) = choice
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
        if match_log:
            match_log.action(name, slot, (col, row), elixir, after, ok)
        log(f"{now - start:5.1f}s  {name} (slot {slot}) -> ({col},{row})  elixir {elixir} -> {after}"
            f"{'' if ok else '  (出せなかった)'}")
    return played, failed


def main():
    with Capture() as cap, Controller() as ctl:
        cap.wait_frame()
        print("対戦画面を待っています...")
        if not wait_battle(cap):
            raise SystemExit("対戦が始まりませんでした")
        print("対戦開始")
        match_log = MatchLog()
        played, failed = run(cap, ctl, match_log=match_log)
        crowns = wait_result(cap)
        match_log.end(crowns)
        print(f"王冠 (自分, 相手): {crowns}")
        print(f"対戦終了: {played} 枚出した / {failed} 回出せなかった")
        print(f"与えたダメージ {match_log.damage('enemy')} / 受けたダメージ {match_log.damage('own')}")
        print(f"ログ: {match_log.path}")


if __name__ == "__main__":
    main()
