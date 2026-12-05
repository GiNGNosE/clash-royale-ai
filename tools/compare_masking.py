"""識別器に「背景ごと」渡すのと、「背景を消してユニットの部分だけ」渡すのとで、正解率がどう変わるかを比べる。

    .venv/bin/python -m tools.compare_masking

同じ見本 (samples/) を同じ分け方で学習用 8 割・試験用 2 割に分け、縮めない解像度で、次の 2 通りを学習する:
- 今の形: ユニットの切り抜きと、同じ場所の背景を並べて渡す (ネットワークが自分で見比べる)
- 背景を消す: 背景と色が違う画素 (= ユニットの部分) だけを残し、ほかは灰色で塗る。どこがユニットかの印 (マスク) も渡す
(1) 取り分けた 2 割、(2) 人が正解を付けた bench/ の両方で正解率を出す。種を変えて SEEDS 回ずつ。
"""
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from crbot.unitnet import UnitNet
from crbot.units import FG_DIFF
from tools.train_units import SAMPLES, MIN_SAMPLES, augment, load

SEEDS = 3
EPOCHS = 20


def both(crop, bg):
    a = np.concatenate([crop, bg], axis=2).astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


def masked(crop, bg):
    fg = np.abs(crop.astype(np.int16) - bg.astype(np.int16)).sum(2) > FG_DIFF
    # 縁が欠けないよう、ユニットの部分を 1 画素ぶん広げる
    grown = fg.copy()
    grown[1:] |= fg[:-1]
    grown[:-1] |= fg[1:]
    grown[:, 1:] |= fg[:, :-1]
    grown[:, :-1] |= fg[:, 1:]
    a = np.where(grown[..., None], crop, 128).astype(np.float32) / 255.0
    a = np.concatenate([a, grown[..., None].astype(np.float32)], axis=2)
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


def train(images, labels, classes, tensor, channels, seed, device):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = UnitNet(len(classes), channels=channels).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    weight = 1.0 / np.sqrt(np.bincount(labels, minlength=len(classes))[labels])
    weight /= weight.sum()
    steps = EPOCHS * (len(images) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    net.train()
    for _ in range(steps):
        idx = rng.choice(len(images), 64, p=weight)
        x = torch.stack([tensor(*augment(*images[i], rng)) for i in idx]).to(device)
        loss = loss_fn(net(x), torch.tensor(labels[idx]).to(device))
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    return net.eval().cpu()


def main():
    classes = sorted(d.name for d in SAMPLES.iterdir() if d.is_dir() and len(list(d.glob("*.png"))) >= MIN_SAMPLES)
    data = [(p, classes.index(d)) for d in classes for p in sorted((SAMPLES / d).glob("*.png"))]
    images = [load(p) for p, _ in data]
    labels = np.array([y for _, y in data])
    held = np.zeros(len(data), bool)
    held[np.random.default_rng(123).permutation(len(data))[::5]] = True
    tr = [images[i] for i in np.nonzero(~held)[0]]
    bench = [(load(Path("bench/crops") / b.get("crop", f"{i:03d}.png")), b["truth"])
             for i, b in enumerate(json.loads(Path("bench/unit_labels.json").read_text()))
             if (Path("bench/crops") / b.get("crop", f"{i:03d}.png")).exists()]
    print(f"見本 {len(data)} 枚 ({len(classes)} 種類)、学習 {len(tr)}、取り分けた試験 {int(held.sum())}、人が正解を付けた試験 {len(bench)}", flush=True)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    for name, tensor, channels in (("今の形 (切り抜き + 背景)", both, 6), ("背景を消してユニットだけ", masked, 4)):
        hold, ben = [], []
        for seed in range(SEEDS):
            net = train(tr, labels[~held], classes, tensor, channels, seed, device)
            with torch.no_grad():
                idx = np.nonzero(held)[0]
                pred = torch.cat([net(torch.stack([tensor(*images[i]) for i in idx[k:k + 64]])).argmax(1)
                                  for k in range(0, len(idx), 64)]).numpy()
                hold.append(float((pred == labels[idx]).mean()))
                pb = net(torch.stack([tensor(*im) for im, _ in bench])).argmax(1).numpy()
                ben.append(float(np.mean([classes[p] == t or (t == "other" and classes[p] == "none") for p, (_, t) in zip(pb, bench)])))
            print(f"  {name} 種 {seed}: 取り分けた試験 {hold[-1] * 100:.1f}%、人が付けた試験 {ben[-1] * 100:.1f}%", flush=True)
        print(f"{name}: 取り分けた試験 平均 {np.mean(hold) * 100:.1f}% / 人が付けた試験 平均 {np.mean(ben) * 100:.1f}%", flush=True)


if __name__ == "__main__":
    main()
