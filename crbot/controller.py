"""クラロワ操作の土台: 手札スロットとアリーナのタイル座標、カード配置。

座標は 1080x2340 (Galaxy A36) の対戦画面から採寸した値。
タイルは (col, row) で指定する。col は 0..17 (左→右)、row は 0..31 (敵陣奥→自陣奥)。
川は row 15, 16。自陣に置けるのは基本 row 17 以降。
"""
import os
import shutil
import socket
import struct
import subprocess
import time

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


SCRCPY = shutil.which("scrcpy") or "/opt/homebrew/bin/scrcpy"
SERVER_JAR = "/opt/homebrew/share/scrcpy/scrcpy-server"
TOUCH_JAR = "/data/local/tmp/scrcpy-server-touch.jar"     # 操作用のサーバーの置き場所 (映像用とは別のファイルにして、動いている最中に上書きしない)
TOUCH_PORT = 27184
TOUCH_SCID = "0c0ffee1"     # 操作用のサーバーの名札 (映像用のサーバーと同時に動かすため)
TAP_HOLD = 0.012            # 押してから離すまでの時間 (秒)
TAP_GAP = 0.045             # カードを選んでから、置く場所を押すまでの時間 (秒)。ゲームは 1/60 秒ごとに入力を見るので、2〜3 コマぶん空ける
FAST_FAILS = 2              # 速い送り方でこの回数続けて出せなかったら、遅い送り方に戻す
_DOWN, _UP = 0, 1           # 押す、離す (Android の MotionEvent の値)
_FINGER = -2                # 指 1 本の番号 (scrcpy の SC_POINTER_ID_GENERIC_FINGER)


def scrcpy_version():
    out = subprocess.run([SCRCPY, "--version"], capture_output=True, text=True).stdout
    return out.split()[1]


def touch_message(action, x, y):
    """画面の (x, y) を押す・離す合図 (scrcpy 3.x の INJECT_TOUCH_EVENT、32 バイト)。
    並び: 種類 2、動作、指の番号 (8)、x (4)、y (4)、画面の幅 (2)、高さ (2)、押す強さ (2)、ボタン (4 + 4)。全部ビッグエンディアン。"""
    return struct.pack(">BBqiiHHHII", 2, action, _FINGER, x, y, SCREEN_W, SCREEN_H, 0xFFFF if action == _DOWN else 0, 0, 0)


class Controller:
    """入力を送る。送り方は 2 つある。

    速い送り方: 端末で scrcpy のサーバーを「操作だけ」(映像なし) で動かしておき、画面を押す・離すの合図を直接送る。
        1 回のタップが数ミリ秒で届く。
    遅い送り方: adb shell の input tap。1 回ごとに端末側でプログラムが起動するので、約 0.3 秒かかる
        (実測: 出すと決めてからカードが出るまで、タップ 1 回なら 0.3 秒、2 回なら 0.6 秒。判断 1 周の 0.07 秒よりずっと長い)。
    ふだんは速い送り方を使う。始められなかったとき、送れなくなったとき、続けて出せなかったときは、遅い送り方に戻る。
    CRBOT_SLOW_TAPS=1 で、最初から遅い送り方にできる。
    """

    def __init__(self, serial=None):
        self._adb = [ADB] + (["-s", serial] if serial else [])
        self._sh = subprocess.Popen(
            self._adb + ["shell"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1
        )
        self._touch = self._server = None
        self._fails = 0
        self.fast = False
        if os.environ.get("CRBOT_SLOW_TAPS") != "1":
            try:
                self._start_touch()
                self.fast = True
            except Exception as e:
                self._stop_touch()
                print(f"速いタップの準備ができませんでした ({e!r})。input tap で送ります (1 回 約 0.3 秒)", flush=True)

    def _start_touch(self):
        run = lambda *a: subprocess.run(self._adb + list(a), capture_output=True, text=True, timeout=20)
        size = run("shell", f"stat -c %s {TOUCH_JAR} 2>/dev/null").stdout.strip()
        if size != str(os.path.getsize(SERVER_JAR)):          # まだ置いていない (か、版が違う) ときだけ送る
            subprocess.run(self._adb + ["push", SERVER_JAR, TOUCH_JAR], capture_output=True, check=True, timeout=30)
        name = f"scrcpy_{TOUCH_SCID}"
        if f"@{name}" not in run("shell", "cat /proc/net/unix").stdout:
            self._server = subprocess.Popen(
                self._adb + ["shell", f"CLASSPATH={TOUCH_JAR}", "app_process", "/",
                             "com.genymobile.scrcpy.Server", scrcpy_version(), f"scid={TOUCH_SCID}",
                             "tunnel_forward=true", "video=false", "audio=false", "control=true",
                             "send_dummy_byte=false", "send_device_meta=false",
                             "clipboard_autosync=false",      # クリップボードの中身をパソコンへ送らせない
                             "cleanup=false", "power_on=false"],
                stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            end = time.time() + 10.0
            while f"@{name}" not in run("shell", "cat /proc/net/unix").stdout:
                if time.time() > end:
                    raise TimeoutError("操作用のサーバーが始まりません")
                time.sleep(0.1)
        subprocess.run(self._adb + ["forward", f"tcp:{TOUCH_PORT}", f"localabstract:{name}"], capture_output=True, check=True, timeout=10)
        self._touch = socket.create_connection(("127.0.0.1", TOUCH_PORT), timeout=5)
        self._touch.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def _stop_touch(self):
        self.fast = False
        for close in (lambda: self._touch.close(), lambda: self._server.terminate(),
                      lambda: subprocess.run(self._adb + ["forward", "--remove", f"tcp:{TOUCH_PORT}"], capture_output=True, timeout=10)):
            try:
                close()
            except Exception:
                pass
        self._touch = self._server = None

    def _run(self, line):
        self._sh.stdin.write(line + "; echo __done__\n")
        self._sh.stdin.flush()
        while self._sh.stdout.readline().strip() != "__done__":
            pass

    def _press(self, x, y):
        """速い送り方で (x, y) を 1 回タップする。送れなければ False。"""
        try:
            self._touch.sendall(touch_message(_DOWN, x, y))
            time.sleep(TAP_HOLD)
            self._touch.sendall(touch_message(_UP, x, y))
            return True
        except Exception as e:
            print(f"速いタップが送れませんでした ({e!r})。input tap に戻します", flush=True)
            self._stop_touch()
            return False

    def tap(self, x, y):
        if self.fast and self._press(x, y):
            return
        self._run(f"input tap {x} {y}")

    def play_card(self, slot, col, row):
        """手札 slot (0..3) のカードをタイル (col, row) に置く。"""
        cx, cy = card_xy(slot)
        tx, ty = tile_xy(col, row)
        if self.fast and self._press(cx, cy):
            time.sleep(TAP_GAP)
            if self._press(tx, ty):
                return
            self._run(f"input tap {tx} {ty}")
            return
        self._run(f"input tap {cx} {cy}; input tap {tx} {ty}")

    def result(self, ok):
        """カードを出そうとした結果を知らせる。速い送り方で続けて出せなかったら、合図が届いていないとみなして遅い送り方に戻す。"""
        self._fails = 0 if ok else self._fails + 1
        if self.fast and self._fails >= FAST_FAILS:
            print(f"速いタップで {self._fails} 回続けてカードが出ませんでした。input tap に戻します", flush=True)
            self._stop_touch()

    def close(self):
        self._stop_touch()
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
