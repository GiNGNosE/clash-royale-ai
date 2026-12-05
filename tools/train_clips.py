"""リプレイから集めた名前つきの連続切り抜き (clips/*.npz) で、「写真 1 枚」と「動画 (連続 K 枚)」の識別器を学習して比べる。

    .venv/bin/python -m tools.train_clips            # 比べるだけ
    .venv/bin/python -m tools.train_clips --save     # 動画の識別器を crbot/templates/clips_cnn.pt に保存

試験には、学習に使わなかったリプレイ (試合単位で分ける) の個体を使う。比べるのは 3 通り:
- 写真: 現れた直後の 1 枚だけで判定
- 写真の多数決: 同じ K 枚をそれぞれ写真で判定して平均
- 動画: K 枚をまとめて 1 回で判定 (動きが見える)
"""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from crbot.unitnet import UnitNet

CLIPS = Path("clips")
OUT = Path("crbot/templates/clips_cnn.pt")
K = 4                    # 動画として入れる枚数
STEP_SEC = 0.13          # その間隔 (秒)。全部で約 0.4 秒ぶん
EPOCHS = 25
MIN_CLIPS = 4            # これより個体数の少ない種類は使わない
TEST_EVERY = 4           # リプレイ 4 本に 1 本を試験用に回す


def windows(x, t, limit=6):
    """1 個体の連続切り抜きから、STEP_SEC おきの K 枚組をいくつか取り出す (始まりをずらして最大 limit 組)。"""
    out, starts = [], np.linspace(0, max(len(t) - 1, 0), limit * 2).astype(int)
    for s in dict.fromkeys(starts.tolist()):
        idx = [int(np.searchsorted(t, t[s] + k * STEP_SEC)) for k in range(K)]
        if idx[-1] < len(t):
            out.append(x[idx])
        if len(out) >= limit:
            break
    return out


def load():
    by = {}
    for path in sorted(CLIPS.glob("*.npz")):
        d = np.load(path)
        ws = windows(d["x"], d["t"])
        if ws:
            by.setdefault(str(d["kind"]), []).append((path.name.split("_")[0], ws))
    return {k: v for k, v in by.items() if len(v) >= MIN_CLIPS}


def tensor(frames):
    """K 枚 (それぞれ 52x48x6) を、チャンネル方向につなげた入力にする。"""
    a = np.concatenate(list(frames), axis=2).astype(np.float32) / 255.0
    return torch.from_numpy(np.ascontiguousarray(a.transpose(2, 0, 1)))


def augment(frames, rng):
    dx, dy = rng.integers(-5, 6), rng.integers(-5, 6)
    f = np.roll(frames, (dy, dx), axis=(1, 2))
    if rng.random() < 0.5:
        f = f[:, :, ::-1]
    return np.clip(f.astype(np.float32) * rng.uniform(0.85, 1.15), 0, 255).astype(np.uint8)


def train(items, classes, video, device, seed=0):
    """items = [(K 枚組, 種類の番号), ...]。video=False なら 1 枚ずつ (写真)、True なら K 枚まとめて (動画)。"""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net = UnitNet(len(classes), channels=6 * K if video else 6).to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-3)
    labels = np.array([y for _, y in items])
    weight = 1.0 / np.sqrt(np.bincount(labels, minlength=len(classes))[labels])
    weight /= weight.sum()
    steps = EPOCHS * max(len(items) // 64, 8)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-3, total_steps=steps)
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.05)
    net.train()
    for _ in range(steps):
        pick = rng.choice(len(items), 64, p=weight)
        xs = []
        for i in pick:
            f = augment(items[i][0], rng)
            xs.append(tensor(f) if video else tensor(f[rng.integers(0, K)][None]))
        x, y = torch.stack(xs).to(device), torch.tensor(labels[pick]).to(device)
        opt.zero_grad()
        loss_fn(net(x), y).backward()
        opt.step()
        sched.step()
    return net.eval().cpu()


def evaluate(by, classes, test_replays, device):
    """test_replays を試験用に取り分けて学習し、(正解の番号, 3 通りの確からしさ) を返す。"""
    train_items, test_items = [], []
    for kind, clips in by.items():
        for replay, ws in clips:
            if replay in test_replays:
                test_items.append((ws[0], classes.index(kind)))          # 試験は 1 個体につき、現れた直後の 1 組
            else:
                train_items += [(w, classes.index(kind)) for w in ws]
    if not test_items or not train_items:
        return None
    photo = train(train_items, classes, False, device)
    video = train(train_items, classes, True, device)
    seen = {y for _, y in train_items}
    test_items = [it for it in test_items if it[1] in seen]             # 学習側に 1 つも無い種類は、当てようがないので除く
    if not test_items:
        return None
    truth = np.array([y for _, y in test_items])
    with torch.no_grad():
        p_first = torch.softmax(photo(torch.stack([tensor(f[:1]) for f, _ in test_items])), 1).numpy()
        p_vote = np.mean([torch.softmax(photo(torch.stack([tensor(f[k:k + 1]) for f, _ in test_items])), 1).numpy()
                          for k in range(K)], axis=0)
        p_video = torch.softmax(video(torch.stack([tensor(f) for f, _ in test_items])), 1).numpy()
    return truth, (p_first, p_vote, p_video), video


def main(save):
    by = load()
    classes = sorted(by)
    replays = sorted({r for v in by.values() for r, _ in v})
    print(f"種類 {len(classes)}: " + ", ".join(f"{k} {len(by[k])}" for k in classes))
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    # リプレイを 1 本ずつ試験用に回して、全部の個体を「学習に使っていない試合」として 1 回ずつ試験する
    truth, probs = [], [[], [], []]
    for replay in replays:
        out = evaluate(by, classes, {replay}, device)
        if out is None:
            continue
        truth.append(out[0])
        for k in range(3):
            probs[k].append(out[1][k])
        print(f"  {replay}: 試験 {len(out[0])} 個体", flush=True)
    truth = np.concatenate(truth)
    print(f"リプレイ {len(replays)} 本、試験 のべ {len(truth)} 個体")
    for name, p in zip(("写真 (最初の 1 枚)", "写真の多数決 (4 枚)", "動画 (4 枚まとめて)"), probs):
        hit = np.concatenate(p).argmax(1) == truth
        per = ", ".join(f"{classes[c]} {int(hit[truth == c].sum())}/{int((truth == c).sum())}" for c in sorted(set(truth)))
        print(f"{name}: {hit.mean() * 100:.0f}% ({int(hit.sum())}/{len(hit)})  [{per}]")
    if save:
        video = evaluate(by, classes, set(), device)
        print("保存は、全部の素材で学習し直してから行います (未実装)")


if __name__ == "__main__":
    main("--save" in sys.argv)
