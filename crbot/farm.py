"""対戦を自動で繰り返して、対戦ログを貯める。既定は訓練キャンプ。

    .venv/bin/python -m crbot.farm [試合数]
    .venv/bin/python -m crbot.farm [試合数] --ranked    # 実プレイヤーとのランク戦

結果画面・メイン画面・対戦中のどこから始めてもよい。画面を見分けられなくなったら止まる。
試合を始める前に毎回 crbot のコードを読み直すので、回したまま書き換えると次の試合から反映される
(画面の取り込みと入力の capture.py / controller.py、この farm.py だけは、回し直さないと反映されない)。
"""
import importlib
import subprocess
import sys
import time
import traceback

from . import bot, cards, learning, matchlog, menu, state, tactics, towers, units
from .capture import Capture
from .controller import Controller

CONNECTION_ERRORS = (ConnectionError, TimeoutError, OSError, subprocess.SubprocessError)
RECONNECT_SEC = 5.0   # つなぎ直す前に待つ秒数
MAX_CRASHES = 30      # 1 試合の中で、エラーから立ち直るのを試す回数

# 読み直す順番: 他から使われるものを先に
RELOAD = (state, cards, towers, units, learning, matchlog, menu, tactics, bot)


def reload_code(log=print):
    """書き換えられたコードを読み直す。書きかけで壊れているものは、前の版のまま使い続ける。"""
    for module in RELOAD:
        try:
            importlib.reload(module)
        except Exception:
            log(f"{module.__name__} を読み直せませんでした (前の版のまま続けます)")
            traceback.print_exc()


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ranked = "--ranked" in sys.argv
    matches = int(args[0]) if args else 1
    done = 0
    while done < matches:
        try:
            with Capture() as cap, Controller() as ctl:
                cap.wait_frame()
                while done < matches:
                    play_match(cap, ctl, ranked, done + 1, matches)
                    done += 1
        except CONNECTION_ERRORS:
            # USB が一瞬切れるなどして、画面の取り込みか入力の接続が切れた。つなぎ直して続ける
            # (対戦の途中なら、つなぎ直した後に同じ試合の続きを打つ)
            print("端末との接続が切れました。つなぎ直します", flush=True)
            traceback.print_exc()
            time.sleep(RECONNECT_SEC)


def play_match(cap, ctl, ranked, number, matches):
    reload_code()
    if not menu.start_battle(cap, ctl, ranked=ranked, log=print):
        raise SystemExit("対戦を始められませんでした (画面を見分けられません)")
    match_log = matchlog.MatchLog()
    played = failed = 0
    for attempt in range(MAX_CRASHES):
        try:
            p, f = bot.run(cap, ctl, log=lambda s: None, match_log=match_log)
            played, failed = played + p, failed + f
            break
        except CONNECTION_ERRORS:
            raise                    # 接続が切れたのはコードを読み直しても直らない。つなぎ直しに任せる
        except Exception:
            # 対戦中にコードの不具合で落ちても、試合を放り出さない: 読み直して同じ試合を続ける
            print(f"対戦中にエラー ({attempt + 1} 回目)。コードを読み直して続けます", flush=True)
            traceback.print_exc()
            time.sleep(1.0)
            reload_code()
    crowns = menu.wait_result(cap)
    match_log.end(crowns)
    rate = learning.update_exchange(match_log.damage("enemy"), match_log.spent, crowns)
    print(f"[{number}/{matches}] 王冠 {crowns}, {played} 枚配置, 与ダメージ {match_log.damage('enemy')}, "
          f"被ダメージ {match_log.damage('own')}, "
          f"換算 {rate:.0f} ダメージ/エリクサー, ログ {match_log.path}", flush=True)


if __name__ == "__main__":
    main()
