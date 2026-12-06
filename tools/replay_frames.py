"""保存してある対戦の画面 (_frames/<試合>/*.jpg、1 秒に 1 枚) を、対戦中と同じ読み取りにかけ直す。

    .venv/bin/python -m tools.replay_frames <試合> [...]        # 敵の組ごとに、いつ・何に確定したかを表示

読み取りの仕組み (検出 → 追跡 → 未確定の個体だけ見た目を判定 → レベル → 組 → 証拠の足し合わせ) を、実機なしで確かめる。
tools/fit_belief.py は、ここで作った組ごとの証拠を、重みの学習に使う。
"""
import glob
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from crbot import belief_new as belief, levels, squads_new as squads
from crbot.units import CLASSES, Background, EnemyTracker, classify_probs, find_units, unit_crop


def run(match, on_look=None, on_frame=None):
    """試合 match の画面を順に読み、(beliefs, 画面ごとの [(秒, 敵の一覧), ...]) を返す。
    on_look(秒, 個体, 切り出し, 背景, 識別器の出力) は、見た目を判定するたびに呼ばれる。"""
    background, tracker = Background(), EnemyTracker()
    lv, sq, bl = levels.LevelVotes(), squads.Squads(), belief.Beliefs()
    last, frames = [], []
    tau = belief.params()["tau"]
    for path in sorted(glob.glob(f"_frames/{match}/*.jpg")):
        now = float(Path(path).stem)
        full = np.asarray(Image.open(path).convert("RGB"))
        background.update(now, full, last)
        if background._busy:                       # 背景の中央値は別スレッドで計算する。再生では、終わるのを待つ
            import time
            while background._busy:
                time.sleep(0.001)
        units = last = find_units(full, None, classify=False)
        enemies = tracker.associate(now, [u for u in units if u["side"] == "enemy"],
                                    others=[u for u in units if u["side"] == "own"])
        look = [u for u in enemies if bl.wants_look(now, u, tracker, sq)]
        pairs = [(unit_crop(full, u["bx"], u["y"]), background.crop(u["bx"], u["y"])) for u in look]
        for u, pair, probs in zip(look, pairs, classify_probs(pairs)):
            if probs is not None:
                tracker.observe_look(now, u, probs, tau)
                u["raw_type"] = CLASSES[int(probs.argmax())]
                if on_look:
                    on_look(now, u, pair[0], pair[1], probs)
        lv.update(full, enemies)
        sq.update(now, enemies, tracker)
        bl.update(now, enemies, tracker, sq, lv)
        lv.settle(enemies, tracker)
        if on_frame:
            on_frame(now, full, enemies)
        frames.append((now, [dict(u) for u in enemies]))
    return bl, frames


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit()
    for match in sys.argv[1:]:
        bl, frames = run(match)
        print(f"{match}: 敵の組 {len(bl.records)}、確かめたデッキ {bl.deck}")
        for sid, rec in sorted(bl.records.items(), key=lambda kv: kv[1]["t"]):
            g = bl.groups[sid]
            state = f"確定 ({rec.get('frozen_at')} 秒後)" if g["frozen"] else "未確定"
            print(f"  {rec['t']:6.1f} 秒 列 {rec['pos'][0]:4.1f} 行 {rec['pos'][1]:4.1f} 体数 {len(rec['ids'])}: "
                  f"{g['type']:16s} {g['p']:.2f} {state}")
