"""クラロワ操作の土台: 手札スロットとアリーナのタイル座標、カード配置。

座標は 1080x2340 (Galaxy A36) の対戦画面から採寸した値。
タイルは (col, row) で指定する。col は 0..17 (左→右)、row は 0..31 (敵陣奥→自陣奥)。
川は row 15, 16。自陣に置けるのは基本 row 17 以降。
"""
import os
import shutil
import subprocess

ADB = shutil.which("adb") or os.path.expanduser(
    "~/Library/Android/sdk/platform-tools/adb"
)

SCREEN_W, SCREEN_H = 1080, 2340

# --- 手札 4 スロットの中心 ---
CARD_Y = 2125
CARD_XS = (337, 538, 742, 946)

# --- アリーナのタイルグリッド ---
COLS, ROWS = 18, 32
ARENA_LEFT = 22.5      # col 0 の左端
TILE_W = 57.5
RIVER_Y = 1010.5       # row 15 と 16 の境界 (川の中心)
TILE_H = 46.6

# よく使う位置
LEFT_BRIDGE = (3, 17)
RIGHT_BRIDGE = (14, 17)
BEHIND_KING_LEFT = (8, 31)
BEHIND_KING_RIGHT = (9, 31)


def card_xy(slot):
    """手札スロット 0..3 の画面座標。"""
    return CARD_XS[slot], CARD_Y


def tile_xy(col, row):
    """タイル (col, row) の中心の画面座標。"""
    if not (0 <= col < COLS and 0 <= row < ROWS):
        raise ValueError(f"tile out of range: ({col}, {row})")
    x = ARENA_LEFT + (col + 0.5) * TILE_W
    y = RIVER_Y + (row + 0.5 - ROWS / 2) * TILE_H
    return round(x), round(y)


class Controller:
    """adb shell を 1 本開きっぱなしにして入力を送る (毎回起動するより速い)。"""

    def __init__(self, serial=None):
        cmd = [ADB] + (["-s", serial] if serial else []) + ["shell"]
        self._sh = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )

    def _run(self, line):
        self._sh.stdin.write(line + "; echo __done__\n")
        self._sh.stdin.flush()
        while self._sh.stdout.readline().strip() != "__done__":
            pass

    def tap(self, x, y):
        self._run(f"input tap {x} {y}")

    def play_card(self, slot, col, row):
        """手札 slot (0..3) のカードをタイル (col, row) に置く。"""
        cx, cy = card_xy(slot)
        tx, ty = tile_xy(col, row)
        self._run(f"input tap {cx} {cy}; input tap {tx} {ty}")

    def close(self):
        self._sh.stdin.close()
        self._sh.terminate()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 4:
        sys.exit("usage: python3 -m crbot.controller <slot 0-3> <col 0-17> <row 0-31>")
    slot, col, row = map(int, sys.argv[1:])
    with Controller() as c:
        c.play_card(slot, col, row)
    print(f"slot {slot} -> tile ({col}, {row}) = {tile_xy(col, row)}")
