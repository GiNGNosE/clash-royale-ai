"""輪郭を出す検出器の試作: 切り抜きを背景に貼って学習用の画面を合成し、小さな網を学習させ、実際の録画で確かめる。

    .venv/bin/python -m tools.seg_train train        # 学習 (seg/model.pt に保存)
    .venv/bin/python -m tools.seg_train test         # 学習に使っていない録画で、当たり具合を数える
    .venv/bin/python -m tools.seg_train show         # 実際の画面に、出した輪郭を重ねた絵を作る (seg/show.png)

網の出力は、画面を 1/4 に縮めたマスごとの「何もいない / 種類 (自分・相手の別つき)」。同じ種類でつながったマスの
かたまりを 1 体とみなし、その外形を輪郭とする (同じ種類が重なっていると 1 体にまとまる。試作の限界)。
学習には、録画 1 つを種類ごとに取り分けておき (test 用)、残りの切り抜きだけを使う。
"""
import glob
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from tools import seg_cutouts as sc

ROOT = Path("seg")
Y0, Y1 = round(sc.ARENA_Y[0] * sc.SCALE), round(sc.ARENA_Y[0] * sc.SCALE) + 816      # アリーナの範囲 (縮めた画面の行)。高さ 816
W = 544                    # 幅 (540 を 16 の倍数にそろえる)
DEV = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
# 学習する種類: (切り抜きのフォルダ, 名前)。自分のユニットは録画から、相手のユニットは保存済みの試合から
SOURCES = [("cutouts_rec/own_baby_dragon", "own_baby_dragon"), ("cutouts_rec/own_giant", "own_giant"),
           ("cutouts_rec/own_hog_rider", "own_hog_rider"), ("cutouts_rec/own_knight", "own_knight"),
           ("cutouts_rec/own_witch", "own_witch"), ("cutouts_rec/own_bat", "own_bat"), ("cutouts_rec/own_archer", "own_archer"),
           ("cutouts_rec/own_tombstone", "own_tombstone"), ("cutouts/enemy_goblin", "enemy_goblin"),
           ("cutouts/enemy_skeleton", "enemy_skeleton"), ("cutouts/enemy_wizard", "enemy_wizard")]
CLASSES = [name for _, name in SOURCES]
N_OWN = sum(name.startswith("own_") for name in CLASSES)       # 自分のユニットの種類の数 (一覧の先頭に並んでいる)
SWAP_CLASSES = ["asenemy_" + name[4:] for name in CLASSES[:N_OWN]]      # 色を入れ替えて作った「相手の同じカード」の種類


def block(i, o, s=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class Net(nn.Module):
    """小さな符号化・復号の網。入力: アリーナの絵 (816 x 544)。出力: 1/4 の大きさで、マスごとの種類の点数。"""

    def __init__(self, k, w=32):
        super().__init__()
        self.e1 = nn.Sequential(block(3, w, 2), block(w, w))
        self.e2 = nn.Sequential(block(w, 2 * w, 2), block(2 * w, 2 * w))
        self.e3 = nn.Sequential(block(2 * w, 4 * w, 2), block(4 * w, 4 * w))
        self.e4 = nn.Sequential(block(4 * w, 8 * w, 2), block(8 * w, 8 * w))
        self.d3, self.d2 = block(12 * w, 4 * w), block(6 * w, 2 * w)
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


def held_out():
    """種類ごとに、確かめる用に取り分ける録画: 切り抜きが 8 個以上取れた録画のうち、いちばん新しい 1 つ。
    (切り抜きが取れなかった録画を取り分けても、正解が無くて確かめられない。)"""
    out = set()
    for folder, _ in SOURCES:
        if not folder.startswith("cutouts_rec"):
            continue
        counts = {}
        for f in (ROOT / folder).glob("*.png"):
            key = f.name.rsplit("_", 2)[0]            # 録画の名前 (試合_通し番号_カード)
            counts[key] = counts.get(key, 0) + 1
        good = sorted(k for k, n in counts.items() if n >= 8)
        if len(good) >= 2:                          # 録画が 1 つしか無い種類は、取り分けない (学習に使う)
            out.add(good[-1])
    return out


def load_cutouts():
    hold = held_out()
    cuts, junk = [], []
    for k, (folder, _) in enumerate(SOURCES):
        files = [f for f in sorted((ROOT / folder).glob("*.png")) if not any(h in f.name for h in hold)]
        cuts.append([np.asarray(Image.open(f)) for f in files])
        print(f"{CLASSES[k]}: 切り抜き {len(files)} 個", flush=True)
    for f in sorted((ROOT / "cutouts_rec" / "_rejected").glob("*/*.png")):      # 外した切り抜き (時計、文字、エフェクト): 「何もいない」として貼る
        junk.append(np.asarray(Image.open(f)))
    return cuts, junk


def backgrounds():
    out = []
    for f in sorted(ROOT.glob("bg_*.png")):
        a = np.asarray(Image.open(f).convert("RGB"))
        a = a[Y0:Y0 + 816] if a.shape[0] > 900 else a[:816]            # 訓練の背景は画面ぜんたい、試合の背景はアリーナの範囲だけで保存してある
        out.append(np.pad(a, ((0, 816 - a.shape[0]), (0, W - a.shape[1]), (0, 0)), mode="edge"))
    return out


def to_enemy_colour(a):
    """自分のユニットの切り抜きを、相手の色にする: 青い所 (服や体力の表示) の赤と青を入れ替える。
    盤上では、相手と自分は色が違う (赤と青)。同じカードを相手が出したときにも分かるかを試すための、作り物の「相手の姿」。
    向き (自分は後ろ姿、相手は正面) までは変えられない。"""
    a = a.copy()
    r, g, b = a[..., 0].astype(np.int16), a[..., 1].astype(np.int16), a[..., 2].astype(np.int16)
    blue = (b > r + 25) & (b > g - 10)
    a[..., 0] = np.where(blue, b, r)
    a[..., 2] = np.where(blue, r, b)
    return a


SWAP = False               # True にすると、自分のユニットの切り抜きを半分の確率で相手の色にして、「相手の同じカード」として学習させる


# 相手の正面姿を学習に混ぜる実験で、確かめ用に取り分ける試合 (この試合の切り出しは学習に使わない)
TEST_MATCHES = {"20261206-192148", "20261206-192558", "20261206-193611", "20261206-193219", "20261206-194249"}
FRONT_MIN = 40             # 正面姿の種類として学習に入れるのは、(確かめ用の試合を除いて) 切り抜きがこの数以上あるもの


def front_cutouts(first_cls):
    """相手の正面姿の切り抜き (seg/cutouts_looks。bot が試合中に残した切り出し + 目で確かめた正解) を、種類ごとに読む。
    返すのは、種類の名前の一覧 ("front_<種類>") と、[(種類の番号, 切り抜きの一覧), ...]。"""
    names, out = [], []
    for folder in sorted(p for p in (ROOT / "cutouts_looks").iterdir() if p.is_dir() and not p.name.startswith("_")):
        files = [f for f in sorted(folder.glob("*.png")) if f.name.split("_")[0] not in TEST_MATCHES]
        if len(files) < FRONT_MIN:
            continue
        names.append("front_" + folder.name[len("enemy_"):])
        out.append((first_cls + len(names) - 1, [np.asarray(Image.open(f)) for f in files]))
        print(f"{names[-1]}: 切り抜き {len(files)} 個", flush=True)
    return names, out


def synth(cuts, junk, bgs, rng, extra=None):
    """背景に切り抜きを貼って、絵と正解 (画素ごとの種類。0 = 何もいない) を作る。あとから貼ったものが上になる。"""
    img = bgs[rng.randrange(len(bgs))].astype(np.float32) * rng.uniform(0.85, 1.12)
    lab = np.zeros(img.shape[:2], np.uint8)
    if extra:                 # 種類が多いとき: 種類ごとに何体か貼ると画面が埋まるので、ぜんたいから 4〜14 体を選ぶ
        pool = [(k + 1, c) for k, c in enumerate(cuts) if c] + extra
        items = [(cls, rng.choice(c)) for cls, c in (rng.choice(pool) for _ in range(rng.randint(4, 14)))]
    else:
        items = [(k + 1, rng.choice(c)) for k, c in enumerate(cuts) if c for _ in range(rng.choice([0, 0, 1, 1, 2, 3]))]
    items += [(0, rng.choice(junk)) for _ in range(rng.randrange(0, 4))] if junk else []
    rng.shuffle(items)
    for cls, a in items:
        if SWAP and 0 < cls <= N_OWN and rng.random() < 0.5:      # 相手の色にして、種類の番号を「相手の同じカード」のものにする
            a, cls = to_enemy_colour(a), cls + len(CLASSES)
        # 貼り付けの跡 (切り抜きの縁に残った元の背景) を手がかりに覚えないように: 縁を 1〜2 画素削り、大きさを少し揺らす
        if rng.random() < 0.8:
            scale = rng.uniform(0.88, 1.12)
            im = Image.fromarray(a).resize((max(int(a.shape[1] * scale), 4), max(int(a.shape[0] * scale), 4)), Image.BILINEAR)
            a = np.asarray(im)
        if rng.random() < 0.5:
            a = a[:, ::-1]                        # 左右反転: 右のレーンへ歩く姿は、左のレーンへ歩く姿の鏡写し (録画に片方の向きしか無い種類のため)
        alpha = a[..., 3] > 128
        for _ in range(rng.choice([1, 1, 2])):
            inner = alpha.copy()
            inner[1:] &= alpha[:-1]
            inner[:-1] &= alpha[1:]
            inner[:, 1:] &= alpha[:, :-1]
            inner[:, :-1] &= alpha[:, 1:]
            alpha = inner
        h, w = a.shape[:2]
        if h >= 816 or w >= W:
            continue
        y, x = rng.randrange(0, 816 - h), rng.randrange(0, W - w)
        m = alpha[..., None]
        img[y:y + h, x:x + w] = np.where(m, a[..., :3].astype(np.float32) * rng.uniform(0.9, 1.1), img[y:y + h, x:x + w])
        lab[y:y + h, x:x + w] = np.where(m[..., 0], cls, lab[y:y + h, x:x + w])
    return np.clip(img, 0, 255), lab


def to_tensor(img):
    return torch.from_numpy(np.ascontiguousarray(img.transpose(2, 0, 1))).float().div(255.0)


def train(steps=2400, batch=8, swap=False, front=False):
    global SWAP
    SWAP = swap = swap or front
    rng = random.Random(0)
    cuts, junk, bgs = *load_cutouts(), backgrounds()
    print(f"背景 {len(bgs)} 枚、外した切り抜き {len(junk)} 個", flush=True)
    names = CLASSES + (SWAP_CLASSES if swap else [])
    extra = None
    if front:
        front_names, extra = front_cutouts(len(names) + 1)
        names = names + front_names
        steps = int(steps * 1.5)
    net = Net(len(names)).to(DEV)
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    weight = torch.tensor([0.2] + [1.0] * len(names), device=DEV)
    for step in range(steps):
        xs, ys = [], []
        for _ in range(batch):
            img, lab = synth(cuts, junk, bgs, rng, extra)
            xs.append(to_tensor(img))
            ys.append(torch.from_numpy(lab[2::4, 2::4].astype(np.int64)))       # 1/4 に縮めたマスの中心の種類
        x, y = torch.stack(xs).to(DEV), torch.stack(ys).to(DEV)
        loss = nn.functional.cross_entropy(net(x), y, weight=weight)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step % 150 == 0 or step == steps - 1:
            print(f"{step:5d}  損失 {loss.item():.4f}", flush=True)
    torch.save({"state": net.state_dict(), "classes": names}, ROOT / ("model_front.pt" if front else "model_swap.pt" if swap else "model.pt"))


def load(name="model.pt"):
    ck = torch.load(ROOT / name, map_location=DEV)
    net = Net(len(ck["classes"])).to(DEV).eval()
    net.load_state_dict(ck["state"])
    return net, ck["classes"]


def predict(net, frame):
    """縮めた画面 (高さ 1170、幅 540) → 1/4 のマスごとの種類 (0 = 何もいない)。"""
    a = np.pad(frame[Y0:Y0 + 816], ((0, 0), (0, W - frame.shape[1]), (0, 0)), mode="edge")
    with torch.no_grad():
        return net(to_tensor(a)[None].to(DEV)).argmax(1)[0].cpu().numpy()


def test():
    """取り分けた録画で確かめる: その録画で出したユニットの切り抜き (背景との差分で取ったもの) を正解として、
    網が同じ場所に同じ種類を出しているかを数える。ほかの場所に出した、その種類のかたまりは「余分」として数える。"""
    net, classes = load()
    bg = sc.rec_background()
    zones = sc.zone_mask(bg.shape)
    tw, th = sc.TILE_W * sc.SCALE, sc.TILE_H * sc.SCALE
    for folder in sorted((ROOT / "rec").glob("*/*")):
        key = str(folder.parent.name) + "_" + folder.name
        meta = json.loads((folder / "meta.json").read_text())
        name = "own_" + sc.MULTI.get(meta["card"], (meta["card"],))[0]
        if key not in held_out() or name not in classes or meta["card"] in sc.MULTI:
            continue                              # 何体かで出るカードは、ここでは数えない (test_multi)
        cls = classes.index(name) + 1
        cx, cy = sc.to_px((meta["tile"][0] + 0.5, meta["tile"][1] + 0.5))
        centre, n, hit, ious, extra, other = (cy - th, cx), 0, 0, [], 0, 0
        for f in sorted(folder.glob("*.jpg")):
            t = float(f.stem)
            if t < sc.TRACK_FROM:
                continue
            frame = np.asarray(Image.open(f).convert("RGB"))
            ya, yb = max(int(centre[0] - sc.SINGLE_R * th), Y0), min(int(centre[0] + sc.SINGLE_R * th), Y0 + 816)
            xa, xb = max(int(centre[1] - sc.SINGLE_R * tw), 0), min(int(centre[1] + sc.SINGLE_R * tw), 540)
            if yb - ya < 20 or xb - xa < 20:
                break
            fg = sc.foreground(frame[ya:yb, xa:xb].astype(np.int16), bg[ya:yb, xa:xb])
            comps = sc.components(fg, sc.SINGLE_MIN)
            if not comps:
                continue
            comps.sort(key=lambda c: (ya + np.nonzero(c[1])[0].mean() - centre[0]) ** 2 + (xa + np.nonzero(c[1])[1].mean() - centre[1]) ** 2)
            b = comps[0][1]
            ys, xs = np.nonzero(b)
            centre = (ya + ys.mean(), xa + xs.mean())
            if t < sc.DEPLOY_SKIP or b[0].any() or b[-1].any() or b[:, 0].any() or b[:, -1].any() or (b & zones[ya:yb, xa:xb]).any():
                continue
            truth = np.zeros((816, 540), bool)
            truth[ya - Y0:yb - Y0, xa:xb] = sc.fill(b)
            pred = predict(net, frame)
            big = np.kron(pred, np.ones((4, 4), np.uint8))[:, :540]            # 1/4 のマスを、元の大きさに戻す
            mine = big == cls
            inter, union = (mine & truth).sum(), (mine | truth).sum()
            iou = inter / max(union, 1)
            n += 1
            ious.append(iou)
            hit += iou >= 0.5
            extra += int((mine & ~truth).sum() > 4 * truth.sum() * 0.5)          # 正解の外に、その種類を広く出している
            other += int(((big > 0) & (big != cls) & truth).sum() > 0.5 * truth.sum())     # 正解の場所を、別の種類と言っている
        if n:
            print(f"{name}: {n} 枚のうち、輪郭が半分以上重なった {hit} 枚 ({100 * hit / n:.0f}%)、重なりの平均 {np.mean(ious):.2f}、"
                  f"別の種類と答えた {other} 枚、ほかの場所にも広く出した {extra} 枚", flush=True)


def spill(paths):
    """実際の画面で、網が「ユニットがいる」と答えた広さ (アリーナに占める割合)。知らない物や背景を誤って拾う度合いの目安。"""
    net, _ = load()
    vals = []
    for p in paths:
        frame = np.asarray(Image.open(p).convert("RGB").resize((540, 1170)))
        vals.append(float((predict(net, frame) > 0).mean()))
    return vals


def test_multi():
    """何体かで出るカード: 取り分けた録画の画面ごとに、切り抜けた体 (正解) のうち、網が同じ種類を出した体の割合を数える。"""
    net, classes = load()
    hold = held_out()
    for card, (name, _, _) in sc.MULTI.items():
        if "own_" + name not in classes:
            continue
        cls = classes.index("own_" + name) + 1
        files = [f for f in sorted((ROOT / "cutouts_rec" / ("own_" + name)).glob("*.png")) if any(h in f.name for h in hold)]
        by_frame = {}
        for f in files:
            by_frame.setdefault(f.name.rsplit("_", 1)[0], []).append(f)
        found = total = 0
        for key, group in list(by_frame.items())[::3]:
            rec, t = key.rsplit("_", 1)
            folder = ROOT / "rec" / rec.split("_", 1)[0] / rec.split("_", 1)[1]
            frame = np.asarray(Image.open(folder / f"{t}.jpg").convert("RGB"))
            pred = np.kron(predict(net, frame), np.ones((4, 4), np.uint8))[:, :540]
            total += len(group)
            found += min(len(group), len(sc.components(pred == cls, 30)))
        if total:
            print(f"own_{name}: 切り抜けた {total} 体のうち、網が出したかたまり {found} 個 ({100 * found / total:.0f}%)", flush=True)


# bot の記録の種類の名前 → 検出器の種類の名前 (自分のユニットで覚えたもの)
ENEMY_AS = {"witch": "witch", "archers": "archer", "baby_dragon": "baby_dragon", "giant": "giant", "bat": "bat",
            "hog_rider": "hog_rider", "knight": "knight"}
FLYING = {"baby_dragon", "bat"}


def test_enemy(model="model.pt", per_type=60):
    """相手が出した同じカードを見分けられるか: 保存済みの試合の画面で、bot が相手のユニットと認識した場所 (レベル表示から。位置は確か) を見て、
    検出器がそこに何と答えたかを数える。「同じカード」= 自分のユニットとして覚えた種類か、色を入れ替えて作った「相手の同じカード」の種類。
    bot の種類の名前は間違っていることもあるので、目安。"""
    import collections
    import os
    net, classes = load(model)
    tw, th = sc.TILE_W * sc.SCALE, sc.TILE_H * sc.SCALE
    todo = collections.defaultdict(list)
    for f in sorted(glob.glob("logs/*.jsonl")):
        m = Path(f).stem
        if not os.path.isdir(f"_frames/{m}"):
            continue
        frames = {round(float(Path(p).stem)): p for p in glob.glob(f"_frames/{m}/*.jpg")}
        for line in open(f):
            r = json.loads(line)
            if r["type"] != "state" or abs(r["t"] - round(r["t"])) > 0.25 or round(r["t"]) not in frames:
                continue
            for u in r.get("units", []):
                if u.get("side") == "enemy" and u.get("conf", 0) >= 0.85 and u["type"] in ENEMY_AS:
                    todo[u["type"]].append((frames[round(r["t"])], u["pos"]))
    rng = random.Random(1)
    cache = {}
    for kind, items in todo.items():
        rng.shuffle(items)
        want = ENEMY_AS[kind]
        tally = collections.Counter()
        for path, pos in items[:per_type]:
            if path not in cache:
                frame = np.asarray(Image.open(path).convert("RGB").resize((540, 1170)))
                cache[path] = np.kron(predict(net, frame), np.ones((4, 4), np.uint8))[:, :540]
            pred = cache[path]
            cx, cy = sc.to_px(pos)
            up = 4.2 if want in FLYING else 2.6          # 飛んでいるユニットは、地面の位置よりずっと上に描かれる
            ya, yb = int(cy - up * th) - Y0, int(cy + 0.6 * th) - Y0
            xa, xb = int(cx - 1.2 * tw), int(cx + 1.2 * tw)
            win = pred[max(ya, 0):max(yb, 0), max(xa, 0):max(xb, 0)]
            labs = np.bincount(win[win > 0].ravel(), minlength=len(classes) + 1) if (win > 0).any() else None
            if labs is None or labs.max() < 40:
                tally["何も出さない"] += 1
                continue
            got = classes[int(labs.argmax()) - 1]
            tally["同じカード" if got in ("own_" + want, "asenemy_" + want) else "別の種類 (" + got + ")"] += 1
        n = sum(tally.values())
        print(f"相手の {kind} ({n} 体): " + "、".join(f"{k} {v} ({100 * v / n:.0f}%)" for k, v in tally.most_common(4)), flush=True)


def test_verified(model="model.pt"):
    """相手が出した同じカードを見分けられるか (目で確かめた正解で測る版)。確かめ用の試合 (TEST_MATCHES) の画面で、
    目で種類を確かめた相手のユニットの場所を見て、検出器が何と答えたかを数える。
    「同じ種類」= 自分のユニットとして覚えた種類 (own_)、色を入れ替えて作った種類 (asenemy_)、相手の正面姿で覚えた種類 (front_) のどれか。"""
    import collections
    net, classes = load(model)
    labels = json.loads(Path("feedback/look_labels.json").read_text())
    tw, th = sc.TILE_W * sc.SCALE, sc.TILE_H * sc.SCALE
    tally = collections.defaultdict(collections.Counter)
    for m in sorted(TEST_MATCHES):
        ids = labels.get(m, {})
        frames = {round(float(Path(p).stem)): p for p in glob.glob(f"_frames/{m}/*.jpg")}
        cache = {}
        for line in open(f"logs/{m}.jsonl"):
            r = json.loads(line)
            if r["type"] != "state" or abs(r["t"] - round(r["t"])) > 0.25 or round(r["t"]) not in frames:
                continue
            for u in r.get("units", []):
                kind = ids.get(str(u.get("id")))
                if u.get("side") != "enemy" or kind in (None, "skip", "none", "unknown"):
                    continue
                key = round(r["t"])
                if key not in cache:
                    frame = np.asarray(Image.open(frames[key]).convert("RGB").resize((540, 1170)))
                    cache = {key: np.kron(predict(net, frame), np.ones((4, 4), np.uint8))[:, :540]}
                pred = cache[key]
                cx, cy = sc.to_px(u["pos"])
                up = 4.2 if kind in sc.FLYING else 2.6
                win = pred[max(int(cy - up * th) - Y0, 0):max(int(cy + 0.6 * th) - Y0, 0), max(int(cx - 1.2 * tw), 0):max(int(cx + 1.2 * tw), 0)]
                labs = np.bincount(win[win > 0].ravel(), minlength=len(classes) + 1) if (win > 0).any() else None
                if labs is None or labs.max() < 40:
                    tally[kind]["何も出さない"] += 1
                    continue
                got = classes[int(labs.argmax()) - 1].split("_", 1)[1]
                same = got == kind or got == ENEMY_AS.get(kind) or (kind == "archers" and got == "archer")
                tally[kind]["同じ種類" if same else "別の種類"] += 1
    for kind, t in sorted(tally.items(), key=lambda kv: -sum(kv[1].values())):
        n = sum(t.values())
        print(f"相手の {kind} ({n} 体): 同じ種類 {t['同じ種類']} ({100 * t['同じ種類'] / n:.0f}%)、別の種類 {t['別の種類']}、何も出さない {t['何も出さない']}", flush=True)


def show(paths, out="seg/show.png"):
    """実際の画面に、網の出した輪郭 (種類ごとの色) を重ねた絵を作る。"""
    from PIL import ImageDraw
    net, classes = load()
    colors = [(255, 80, 80), (80, 160, 255), (255, 200, 60), (120, 255, 120), (255, 120, 255), (60, 230, 230), (255, 150, 60), (200, 200, 255)]
    tiles = []
    for p in paths:
        frame = np.asarray(Image.open(p).convert("RGB").resize((540, 1170)))
        pred = np.kron(predict(net, frame), np.ones((4, 4), np.uint8))[:, :540]
        im = frame[Y0:Y0 + 816].copy()
        edge = np.zeros(pred.shape, bool)
        edge[1:-1, 1:-1] = (pred[1:-1, 1:-1] > 0) & ((pred[1:-1, 1:-1] != pred[:-2, 1:-1]) | (pred[1:-1, 1:-1] != pred[2:, 1:-1])
                                                    | (pred[1:-1, 1:-1] != pred[1:-1, :-2]) | (pred[1:-1, 1:-1] != pred[1:-1, 2:]))
        for k in range(1, len(classes) + 1):
            im[edge & (pred == k)] = colors[(k - 1) % len(colors)]
        pic = Image.fromarray(im)
        d = ImageDraw.Draw(pic)
        for k in range(1, len(classes) + 1):
            ys, xs = np.nonzero(pred == k)
            if len(ys) > 40:
                d.text((int(xs.mean()) - 20, int(ys.min()) - 10), classes[k - 1], fill=colors[(k - 1) % len(colors)])
        tiles.append(pic)
    sheet = Image.new("RGB", (540 * len(tiles), 816))
    for i, t in enumerate(tiles):
        sheet.paste(t, (540 * i, 0))
    sheet.save(out)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "train":
        train(swap="swap" in sys.argv, front="front" in sys.argv)
    elif cmd == "verified":
        test_verified(sys.argv[2] if len(sys.argv) > 2 else "model.pt")
    elif cmd == "enemy":
        test_enemy(sys.argv[2] if len(sys.argv) > 2 else "model.pt")
    elif cmd == "test":
        test()
        test_multi()
    elif cmd == "show":
        show(sys.argv[2:])
    else:
        print(__doc__)
