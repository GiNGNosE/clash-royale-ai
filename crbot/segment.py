"""輪郭の検出器 (試作): 画面から、ユニットの輪郭と種類を出す。いまの使い道は、自分のユニットの位置を画面で確かめること。

自分のユニットは、傷つくまでレベル表示が出ないので、bot は「出した場所と歩く速さ」から位置を見積もっている。
見積もりは、足止めされたり向きを変えたりするとずれる。この検出器で画面に写っている体を見つけ、位置を合わせ直す。

網は、訓練でカードを 1 枚ずつ出した録画から切り抜いた絵と、試合中に残した相手ユニットの切り出しを、背景に貼り付けた
合成の画面で学習したもの (tools/seg_record.py → tools/seg_cutouts.py → tools/seg_train.py)。重みは templates/seg_units.pt。
覚えているのは一部の種類だけ。学習していない種類は出ないか、別の種類と答える。
"""
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .controller import ARENA_LEFT, RIVER_Y, ROWS, TILE_H, TILE_W

WEIGHTS = Path(__file__).parent / "templates" / "seg_units.pt"
SCALE = 0.5                # 網に入れる画面の縮め方 (取り込みの画面 cap.frame と同じ: 540 x 1170)
Y0, H, W = 85, 816, 544    # アリーナの範囲 (縮めた画面の行 85 から高さ 816)、幅は 16 の倍数にそろえる
CELL = 4                   # 出力の 1 マスは、縮めた画面の 4 画素
MIN_CELLS = 6              # かたまりとして数える、出力のマス数の下限
# 検出器の種類の名前 → カード名、輪郭の重心から地面の位置 (bot の座標) までの行のずれ (マス)。
# 位置は輪郭の「重心」から求める。下端は、輪郭が少し欠けたりはみ出したりするだけで大きく動く: 録画で正解の体と比べると、
# 0.5 マス以上ずれた画面が、下端ではホグライダー 53 枚中 27 枚・ジャイアント 73 枚中 14 枚、重心では 1 枚・0 枚だった。
# ずれは、実機の訓練で「出したマスの中心」と「出現して立っている体の重心」を比べて測った値 (seg/cal の録画):
#   ナイト +1.28 (10 回)、ジャイアント +1.52 (2 回)、ネクロマンサー +1.70 (2 回)、ホグライダー +1.75 (8 回、ばらつき大)、
#   ベビードラゴン (飛行) +3.23 (8 回)。アーチャーは未計測で、地上ユニットの値に近い +1.5 としている。
#   別の測り方 (体の重心と影の中心の距離) でも、ナイト +1.28、ホグライダー +1.96、ジャイアント +1.97、ベビードラゴン +2.79 で、0.5 マス以内で合う。
# 最初に使っていた「相手のユニットの、bot がレベル表示から求めた位置に合わせる」決め方 (重心の約 0.9 マス下) は、これらと約 1 マス食い違う:
# 相手の位置の決め方のほうが、1 マスほど上 (相手側) にずれている疑いがある。ずれを決めていない種類 (コウモリなど) と建物は、位置の直しに使わない
OWN = {"own_knight": ("knight", 1.28), "own_giant": ("giant", 1.52), "own_hog_rider": ("hog_rider", 1.75),
       "own_witch": ("witch", 1.70), "own_archer": ("archers", 1.5), "own_baby_dragon": ("baby_dragon", 3.23)}


def _block(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Net(nn.Module):
    """小さな符号化・復号の網 (tools/seg_train.py と同じ形)。"""

    def __init__(self, k, w=32):
        super().__init__()
        self.e1 = nn.Sequential(_block(3, w, 2), _block(w, w))
        self.e2 = nn.Sequential(_block(w, 2 * w, 2), _block(2 * w, 2 * w))
        self.e3 = nn.Sequential(_block(2 * w, 4 * w, 2), _block(4 * w, 4 * w))
        self.e4 = nn.Sequential(_block(4 * w, 8 * w, 2), _block(8 * w, 8 * w))
        self.d3, self.d2 = _block(12 * w, 4 * w), _block(6 * w, 2 * w)
        self.head = nn.Conv2d(2 * w, k + 1, 1)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")

    def forward(self, x):
        a = self.e1(x)
        b = self.e2(a)
        c = self.e3(b)
        d = self.e4(c)
        c = self.d3(torch.cat([self.up(d), c], 1))
        b = self.d2(torch.cat([self.up(c), b], 1))
        return self.head(b)


def _components(mask):
    """つながったマスのかたまり: [(マスの行の一覧, 列の一覧), ...]。"""
    left, out = mask.copy(), []
    h, w = mask.shape
    for y0, x0 in zip(*np.nonzero(mask)):
        if not left[y0, x0]:
            continue
        stack, ys, xs = [(y0, x0)], [], []
        left[y0, x0] = False
        while stack:
            y, x = stack.pop()
            ys.append(y)
            xs.append(x)
            for yy in (y - 1, y, y + 1):
                for xx in (x - 1, x, x + 1):
                    if 0 <= yy < h and 0 <= xx < w and left[yy, xx]:
                        left[yy, xx] = False
                        stack.append((yy, xx))
        out.append((np.array(ys), np.array(xs)))
    return out


class Segmenter:
    def __init__(self, weights=WEIGHTS):
        self.dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        ck = torch.load(weights, map_location=self.dev)
        self.classes = ck["classes"]
        self.net = Net(len(self.classes)).to(self.dev).eval()
        self.net.load_state_dict(ck["state"])

    def predict(self, frame):
        """縮めた画面 (高さ 1170、幅 540、RGB) → 出力のマスごとの種類の番号 (0 = 何もいない)。"""
        a = np.pad(frame[Y0:Y0 + H], ((0, 0), (0, W - frame.shape[1]), (0, 0)), mode="edge")
        x = torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1))).float().div(255.0)[None].to(self.dev)
        with torch.no_grad():
            return self.net(x).argmax(1)[0].cpu().numpy()

    def own_units(self, frame):
        """画面に写っている自分のユニット: [{"name": カード名, "pos": (列, 行), "cells": マス数}, ...]。
        pos は bot の座標 (列・行、小数)。位置のずれを測れている種類だけを返す。"""
        pred = self.predict(frame)
        out = []
        for k, cname in enumerate(self.classes, 1):
            if cname not in OWN:
                continue
            name, dy = OWN[cname]
            for ys, xs in _components(pred == k):
                if len(ys) < MIN_CELLS:
                    continue
                px = (xs.mean() + 0.5) * CELL / SCALE                      # 実画面の x
                py = ((ys.mean() + 0.5) * CELL + Y0) / SCALE              # 輪郭の重心の、実画面の y
                out.append({"name": name, "pos": ((px - ARENA_LEFT) / TILE_W, (py - RIVER_Y) / TILE_H + ROWS / 2 + dy),
                            "cells": int(len(ys))})
        return out
