"""訓練対戦を自動で繰り返して、対戦ログを貯める。

    .venv/bin/python -m crbot.farm [試合数]

結果画面・メイン画面・対戦中のどこから始めてもよい。画面を見分けられなくなったら止まる。
"""
import sys

from .bot import run
from .capture import Capture
from .controller import Controller
from .matchlog import MatchLog
from .menu import start_training, wait_result


def main():
    matches = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    with Capture() as cap, Controller() as ctl:
        cap.wait_frame()
        for i in range(1, matches + 1):
            if not start_training(cap, ctl, log=print):
                raise SystemExit("訓練対戦を始められませんでした (画面を見分けられません)")
            match_log = MatchLog()
            played, failed = run(cap, ctl, log=lambda s: None, match_log=match_log)
            crowns = wait_result(cap)
            match_log.end(crowns)
            print(f"[{i}/{matches}] 王冠 {crowns}, {played} 枚配置, 与ダメージ {match_log.damage('enemy')}, "
                  f"被ダメージ {match_log.damage('own')}, ログ {match_log.path}", flush=True)


if __name__ == "__main__":
    main()
