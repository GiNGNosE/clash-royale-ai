"""CRBOT_VIDEO で残した対戦の映像 (.h264 と .times) を、1 枚ずつ読む。

映像は端末から届いたままなので、解像度は実画面と同じ、枚数も bot が受け取ったぶん全部。
    for t, frame in frames("seg/video/20261209-120000.h264"):   # t は time.time() の時刻、frame は (2340, 1080, 3) の RGB (端末の映像は縦 2336 で届くので、bot と同じく 2340 に直す)
使い方 (確かめ用): python tools/video_frames.py <映像> → 枚数と、画面の間隔を表示する
"""
import sys

import av
import numpy as np

SCREEN_W, SCREEN_H = 1080, 2340


def times(path):
    return [float(line) for line in open(str(path) + ".times")]


def frames(path, start=None, end=None):
    """(受け取った時刻, 画面) を順に返す。start / end (time.time の時刻) を渡すと、その間だけ絵に直す (前後は読み飛ばす)。"""
    stamps = times(path)
    with av.open(str(path), format="h264") as container:
        for i, frame in enumerate(container.decode(video=0)):
            if i >= len(stamps):
                break
            t = stamps[i]
            if end is not None and t > end:
                break
            if start is None or t >= start:
                yield t, frame.to_ndarray(width=SCREEN_W, height=SCREEN_H, format="rgb24")      # bot の full_frame と同じ直し方


if __name__ == "__main__":
    stamps = np.array(times(sys.argv[1]))
    gaps = np.diff(stamps)
    n, size = 0, None
    for _, frame in frames(sys.argv[1]):
        n, size = n + 1, frame.shape
    print(f"時刻 {len(stamps)} 行、絵 {n} 枚、大きさ {size}、長さ {stamps[-1] - stamps[0]:.1f} 秒")
    print(f"画面の間隔: 中央 {np.median(gaps) * 1000:.0f} ms、9 割が {np.percentile(gaps, 90) * 1000:.0f} ms 以下、最大 {gaps.max() * 1000:.0f} ms")
