"""対戦を自動で繰り返して、対戦ログを貯める。既定は訓練キャンプ。

    .venv/bin/python -m crbot.farm [試合数]
    .venv/bin/python -m crbot.farm [試合数] --ranked    # 実プレイヤーとのランク戦

結果画面・メイン画面・対戦中のどこから始めてもよい。画面を見分けられなくなったら止まる。
試合を始める前に毎回 tactics.py を読み直すので、回したまま戦術を書き換えると次の試合から反映される。
"""
import importlib
import sys
import traceback

from . import learning, tactics
from .bot import run
from .capture import Capture
from .controller import Controller
from .matchlog import MatchLog
from .menu import start_battle, wait_result


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    ranked = "--ranked" in sys.argv
    matches = int(args[0]) if args else 1
    with Capture() as cap, Controller() as ctl:
        cap.wait_frame()
        for i in range(1, matches + 1):
            try:
                importlib.reload(tactics)      # 戦術の書き換えを次の試合から反映する
            except Exception:
                traceback.print_exc()          # 書きかけで壊れていたら、前の版のまま続ける
            if not start_battle(cap, ctl, ranked=ranked, log=print):
                raise SystemExit("対戦を始められませんでした (画面を見分けられません)")
            match_log = MatchLog()
            played, failed = run(cap, ctl, log=lambda s: None, match_log=match_log)
            crowns = wait_result(cap)
            match_log.end(crowns)
            rate = learning.update_exchange(match_log.damage("enemy"), match_log.spent)
            print(f"[{i}/{matches}] 王冠 {crowns}, {played} 枚配置, 与ダメージ {match_log.damage('enemy')}, "
                  f"被ダメージ {match_log.damage('own')}, "
                  f"換算 {rate:.0f} ダメージ/エリクサー, ログ {match_log.path}", flush=True)


if __name__ == "__main__":
    main()
