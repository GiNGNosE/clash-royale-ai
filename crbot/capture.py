"""scrcpy の映像ストリーム (H.264) から最新フレームを取り続ける。

端末で scrcpy-server を起動 → adb forward → PyAV で 1 パケットずつデコード → numpy 配列。
frame は FRAME_W x FRAME_H (実画面の半分) の RGB。小さい数字を読むときは full_frame() で
実画面と同じ解像度の絵を取る。
画面が変化しない間は端末が新しいフレームを送らないので、frame は最後の絵のまま残る。
"""
import socket
import struct
import subprocess
import threading
import time

import av

from .controller import ADB, SCREEN_H, SCREEN_W, SCRCPY, SERVER_JAR, scrcpy_version as _scrcpy_version

DEVICE_JAR = "/data/local/tmp/scrcpy-server.jar"
PORT = 27183

FRAME_W, FRAME_H = SCREEN_W // 2, SCREEN_H // 2   # 540 x 1170
SCALE = FRAME_W / SCREEN_W                        # 画面座標 → フレーム座標

_FLAG_CONFIG = 1 << 63   # SPS/PPS だけのパケット (絵は入っていない)


class Capture:
    def __init__(self, max_fps=30, bit_rate=8_000_000):
        self.frame = None          # 最新フレーム (H, W, 3) uint8 RGB、半分の解像度
        self._raw = None           # 最新フレーム (デコードしたまま、実画面の解像度)
        self.frame_time = 0.0      # 受け取った時刻 (time.perf_counter)
        self.count = 0
        self._stop = False
        self._lock = threading.Lock()   # フレームの変換は同時に呼ぶと落ちるので 1 つずつ行う
        # 映像をそのまま残すためのもの (start_video)。端末から届いた H.264 を、解像度も枚数も落とさずファイルへ書く
        self._video = None              # (映像のファイル, 時刻のファイル)。録っていない間は None
        self._video_lock = threading.Lock()
        self._header = b""              # ストリームの先頭に 1 度だけ届く設定 (SPS/PPS)。途中から録るファイルの先頭に要る
        self._gop = []                  # 直前のキーフレームから今までのパケット [(受け取った時刻, データ)]。途中から録り始めても絵が出るように

        subprocess.run([ADB, "push", SERVER_JAR, DEVICE_JAR], capture_output=True, check=True)
        subprocess.run([ADB, "forward", f"tcp:{PORT}", "localabstract:scrcpy"],
                       capture_output=True, check=True)
        self._server = subprocess.Popen(
            [ADB, "shell", f"CLASSPATH={DEVICE_JAR}", "app_process", "/",
             "com.genymobile.scrcpy.Server", _scrcpy_version(),
             "tunnel_forward=true", "audio=false", "control=false",
             "send_dummy_byte=false", "send_device_meta=false", "send_codec_meta=false",
             f"max_size={max(SCREEN_W, SCREEN_H)}", f"max_fps={max_fps}",
             f"video_bit_rate={bit_rate}"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        self._wait_server()
        self._sock = socket.create_connection(("127.0.0.1", PORT))
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()

    def _wait_server(self, timeout=10.0):
        """端末側のサーバーがソケットを開くまで待つ (起動に 1.5〜2 秒かかる)。"""
        end = time.time() + timeout
        while time.time() < end:
            out = subprocess.run([ADB, "shell", "cat /proc/net/unix"],
                                 capture_output=True, text=True).stdout
            if "@scrcpy" in out:
                return
            time.sleep(0.1)
        raise TimeoutError("scrcpy server did not start")

    def _recv(self, n):
        buf = bytearray()
        while len(buf) < n:
            chunk = self._sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("video stream closed")
            buf += chunk
        return bytes(buf)

    def _reader(self):
        codec = av.CodecContext.create("h264", "r")
        codec.thread_type = "SLICE"   # フレーム並列だとその分だけ遅延が乗る
        config = b""
        try:
            while not self._stop:
                pts, size = struct.unpack(">QI", self._recv(12))
                data = self._recv(size)
                if pts & _FLAG_CONFIG:
                    config = data
                    self._header = data
                    continue
                key = False
                for f in codec.decode(av.Packet(config + data)):
                    with self._lock:
                        self.frame = f.to_ndarray(width=FRAME_W, height=FRAME_H, format="rgb24")
                        self._raw = f
                    self.frame_time = time.perf_counter()
                    self.count += 1
                    key = key or bool(f.key_frame)
                config = b""
                with self._video_lock:
                    stamp = time.time()
                    if key:
                        self._gop = []
                    self._gop.append((stamp, data))
                    if self._video is not None:
                        self._video[0].write(data)
                        self._video[1].write(f"{stamp:.4f}\n")
        except (ConnectionError, OSError):
            pass

    def full_frame(self):
        """最新フレームを実画面の解像度 (SCREEN_H, SCREEN_W, 3) で返す。"""
        with self._lock:
            return self._raw.to_ndarray(width=SCREEN_W, height=SCREEN_H, format="rgb24")

    def start_video(self, path):
        """届いた映像を、そのまま path (.h264) に書き始める。画面 1 枚ごとの受け取り時刻 (time.time) を path + ".times" に
        1 行ずつ書く。解像度は実画面のまま、枚数も届いたぶん全部 (bot が見ているものと同じ)。tools/video_frames.py で読む。"""
        with self._video_lock:
            if self._video is not None:
                return
            video, times = open(path, "wb"), open(str(path) + ".times", "w")
            video.write(self._header)
            for stamp, data in self._gop:      # 直前のキーフレームから書く (途中から書いたファイルは、次のキーフレームまで絵が出ない)
                video.write(data)
                times.write(f"{stamp:.4f}\n")
            self._video = (video, times)

    def stop_video(self):
        with self._video_lock:
            if self._video is not None:
                for f in self._video:
                    f.close()
                self._video = None

    def wait_frame(self, timeout=10.0):
        """最初のフレームが届くまで待って返す。"""
        end = time.time() + timeout
        while self.frame is None:
            if time.time() > end:
                raise TimeoutError("no video frame received")
            time.sleep(0.01)
        return self.frame

    def close(self):
        self._stop = True
        self.stop_video()
        self._sock.close()
        self._server.terminate()
        subprocess.run([ADB, "forward", "--remove", f"tcp:{PORT}"], capture_output=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
