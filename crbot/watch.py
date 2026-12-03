"""映像を取り続けて、fps とエリクサーの読み取り値を表示する確認用ツール。

    .venv/bin/python -m crbot.watch [秒数] [保存する画像の接頭辞]
"""
import sys
import time

from .capture import Capture
from .state import read_elixir


def main():
    seconds = float(sys.argv[1]) if len(sys.argv) > 1 else 10
    prefix = sys.argv[2] if len(sys.argv) > 2 else None
    with Capture() as cap:
        cap.wait_frame()
        end = time.time() + seconds
        last = cap.count
        i = 0
        while time.time() < end:
            time.sleep(1.0)
            fps, last = cap.count - last, cap.count
            print(f"fps {fps:2d}  elixir {read_elixir(cap.frame)}", flush=True)
            if prefix:
                from PIL import Image
                Image.fromarray(cap.frame).save(f"{prefix}{i}.png")
                i += 1


if __name__ == "__main__":
    main()
