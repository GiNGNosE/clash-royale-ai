"""敵ユニットを形で見分ける小さな畳み込みネットワーク。学習は tools/train_units.py、利用は units.py。"""
import numpy as np
import torch
from torch import nn

SIZE = (52, 48)      # ネットワークに入れる大きさ (高さ, 幅)。切り出し 104x96 を半分にしたもの
# 縮めない 104x96 と比べた結果 (tools/compare_resolution.py、3 回ずつの平均): 人が正解を付けた試験で 77.4% → 80.9%。
# ただし計算が約 3 倍 (12 体で 11 ms → 35 ms) になり、盤面を 1 秒に 15 回見る速さを保てないので、半分のままにしている。


def to_tensor(crop, bg):
    """ユニットの切り出しと背景 (どちらも 104x96 の RGB) を、ネットワークの入力 (6 チャンネル) にする。
    背景も一緒に渡すことで、地面の模様とコマを区別しやすくする (アリーナが変わっても効く)。"""
    both = np.concatenate([crop[::2, ::2], bg[::2, ::2]], axis=2).astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(both.transpose(2, 0, 1)))


class UnitNet(nn.Module):
    def __init__(self, classes, channels=6):
        """channels は入力のチャンネル数: 写真 1 枚なら 6 (切り出し + 背景)、連続 K 枚をまとめて入れるなら 6K。"""
        super().__init__()

        def block(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))

        self.features = nn.Sequential(block(channels, 24), block(24, 48), block(48, 96), block(96, 128))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.3), nn.Linear(128, classes))

    def forward(self, x):
        return self.head(self.features(x))
