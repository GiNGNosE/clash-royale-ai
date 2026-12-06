"""敵ユニットを「形」で見分ける識別器 (小さな畳み込みネットワーク) を学習する。

    .venv/bin/python -m tools.train_units

見本は samples/<種類名>/*.png (左半分がユニットの切り出し、右半分が同じ場所の背景)。
"none" は「コマではない」(エフェクトだけ、何もいない場所) の見本。
学習した結果は crbot/templates/units_cnn.pt に保存され、crbot/units.py が読み込んで使う。
最後に bench/ の試験用データ (人が正解を付けたもの。学習には使わない) で正解率を出す。
"""
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn

from crbot.unitnet import SIZE, UnitNet, to_tensor

SAMPLES = Path("samples")
OUT = Path("crbot/templates/units_cnn.pt")
EPOCHS = 30
MODELS = 3               # 種を変えて学習する個数 (判定は平均)
MIN_SAMPLES = 2          # これより見本が少ない種類は学習しない


def load(path):
    both = np.asarray(Image.open(path).convert("RGB"))
    w = both.shape[1] // 2
    return both[:, :w], both[:, w:]


def augment(crop, bg, rng):
    """見本を少しずらす・左右反転・明るさを変える (同じコマでも毎回少し違って写るので)。"""
    dx, dy = rng.integers(-6, 7), rng.integers(-6, 7)
    crop, bg = np.roll(crop, (dy, dx), axis=(0, 1)), np.roll(bg, (dy, dx), axis=(0, 1))
    if rng.random() < 0.5:
        crop, bg = crop[:, ::-1], bg[:, ::-1]
    gain = rng.uniform(0.85, 1.15)
    crop = np.clip(crop.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    bg = np.clip(bg.astype(np.float32) * gain, 0, 255).astype(np.uint8)
    return crop, bg


def main():
    random.seed(0)
    rng = np.random.default_rng(0)
    classes = sorted(d.name for d in SAMPLES.iterdir() if d.is_dir() and len(list(d.glob("*.png"))) >= MIN_SAMPLES)
    data = [(p, classes.index(d)) for d in classes for p in sorted((SAMPLES / d).glob("*.png"))]
    images = [load(p) for p, _ in data]
    labels = np.array([y for _, y in data])
    counts = np.bincount(labels, minlength=len(classes))
    print(f"{len(data)} 枚、{len(classes)} 種類")
    # 見本の少ない種類ほど多く引く (多い種類ばかり覚えないように)。対戦中に残した切り出し (K_ / L_ で始まる。同じ 1 体を
    # 0.1 秒おきに撮ったもの) は、ほとんど同じ絵が何十枚も並ぶので、1 体ぶんをまとめて 1 枚として数える
    def individual(path):
        name = path.stem
        return (path.parent.name, name.rsplit("_", 1)[0]) if name[:2] in ("K_", "L_") else (path.parent.name, name)
    keys = [individual(p) for p, _ in data]
    per_individual = {k: keys.count(k) for k in set(keys)}
    individuals = np.zeros(len(classes))
    for k in per_individual:
        individuals[classes.index(k[0])] += 1
    print("個体の数:", {c: int(n) for c, n in zip(classes, individuals)})
    weight = np.array([1.0 / per_individual[k] for k in keys]) / np.sqrt(individuals[labels])
    weight /= weight.sum()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    # 学習のたびに結果が少しぶれるので、種を変えて MODELS 個学習し、判定のときは平均を取る
    states = []
    for k in range(MODELS):
        torch.manual_seed(k)
        rng = np.random.default_rng(k)
        states.append(train_one(classes, images, labels, weight, device, rng))
    nets = []
    for st in states:
        n = UnitNet(len(classes))
        n.load_state_dict(st)
        nets.append(n.eval())
    torch.save({"classes": classes, "states": states, "size": SIZE}, OUT)
    print(f"保存: {OUT}")
    score(nets, classes)


def train_one(classes, images, labels, weight, device, rng):
    data = images
    net = UnitNet(len(classes)).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    steps = EPOCHS * (len(data) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=4e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    net.train()
    for step in range(steps):
        idx = rng.choice(len(data), 64, p=weight)
        x = torch.stack([to_tensor(*augment(*images[i], rng)) for i in idx]).to(device)
        y = torch.tensor(labels[idx]).to(device)
        loss = loss_fn(net(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 200 == 0:
            print(f"  {step}/{steps} loss {loss.item():.3f}", flush=True)
    return {k: v.cpu() for k, v in net.state_dict().items()}


def score(nets, classes):
    # 試験用データで採点
    bench = json.loads(Path("bench/unit_labels.json").read_text())
    ok = total = 0
    wrong = []
    for i, b in enumerate(bench):
        path = Path("bench/crops") / b.get("crop", f"{i:03d}.png")
        if not path.exists():
            continue
        with torch.no_grad():
            x = to_tensor(*load(path))[None]
            p = torch.stack([torch.softmax(n(x), 1)[0] for n in nets]).mean(0)
        pred = classes[int(p.argmax())]
        truth = b["truth"]
        total += 1
        good = pred == truth or (truth == "other" and pred == "none")
        ok += good
        if not good:
            wrong.append(f"{truth}→{pred}({float(p.max()):.2f})")
    print(f"試験用データ: {ok}/{total} = {ok / max(total, 1):.0%}")
    print("  間違い:", ", ".join(wrong))


if __name__ == "__main__":
    main()
