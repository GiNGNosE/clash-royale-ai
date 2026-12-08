"""ユニットの切り抜き (輪郭つき) を、保存してある対戦の画面から集める。輪郭を出す検出器の、学習用の材料。

    .venv/bin/python -m tools.seg_cutouts 20261207-204718 20261207-231203     # その試合から切り抜く
    .venv/bin/python -m tools.seg_cutouts sheet                                # 集めた切り抜きの見本を 1 枚の絵にする

やり方: 試合ごとに、画面の中央値を「何もいないときの背景」とする (ユニットは動くので消える。タワーは残る)。
各画面で背景と違う画素を「何かいる所」とし、記録にあるユニットの位置のまわりで、つながったかたまりを 1 つ取る。
まわり NEAR マス以内に別のユニットがいる瞬間や、かたまりが窓の端まで続く瞬間 (ほかの物とくっついている) は使わない。
切り抜きは seg/cutouts/<own|enemy>_<種類>/ に、透明つきの絵 (PNG) で置く。大きさは、画面を SCALE 倍に縮めたもの。
種類の名前は記録のもの (bot の認識) なので、bot が間違えていれば切り抜きの名前も間違っている。見本で確かめる。
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from crbot.controller import ARENA_LEFT, RIVER_Y, ROWS, TILE_H, TILE_W

OUT = Path("seg/cutouts")
SCALE = 0.5                # 画面を縮める倍率 (1080 → 540)
ARENA_Y = (170, 1800)      # 切り抜きに使う範囲 (実画面の y。上は相手の名前の下から、下は手札の欄の上まで)
DIFF = 30                  # 背景との違いがこれを超えた画素を「何かいる」とみなす (0〜255、3 色のうち最大の違い)
BG_FRAMES = 45             # 背景を作るのに使う画面の数
NEAR = 2.6                 # このマス数以内に別のユニットがいたら、その瞬間は使わない
WIN = (1.7, 2.8, 1.1)      # 位置のまわりの窓: 左右、上、下 (マス)
MIN_AREA, MAX_FILL = 90, 0.8      # かたまりの画素数の下限 / 窓に占める割合の上限
SHADOW_BRIGHT, SHADOW_HUE = (0.48, 0.66), 0.075      # 影: 背景に対する明るさの範囲と、色合いの差の上限 (ジャイアントの録画で測った値)
MIN_CONF = 0.8             # 相手のユニットは、bot の確からしさがこれ以上のものだけ


def small(path):
    im = Image.open(path).convert("RGB")
    return np.asarray(im.resize((round(im.width * SCALE), round(im.height * SCALE))), dtype=np.int16)


def background(files):
    step = max(len(files) // BG_FRAMES, 1)
    return np.median(np.stack([small(f) for f in files[::step]]), axis=0).astype(np.int16)


def foreground(frame, bg):
    """背景と違う画素のうち、影でないもの。
    影は「背景を決まった割合で暗くした色」: 明るさが背景の SHADOW_BRIGHT 倍 (測ると 0.54〜0.60 にそろう) で、色合いはほぼ同じ。
    ユニットの体は、明るさも色合いもばらつくので、この条件にはほとんど入らない (入った所は fill で埋め戻す)。"""
    f, b = frame.astype(np.float32), bg.astype(np.float32)
    diff = np.abs(f - b).max(axis=2) > DIFF
    sf, sb = f.sum(axis=2) + 3.0, b.sum(axis=2) + 3.0
    hue = np.abs((f + 1.0) / sf[..., None] - (b + 1.0) / sb[..., None]).max(axis=2)
    bright = sf / sb
    shadow = (bright > SHADOW_BRIGHT[0]) & (bright < SHADOW_BRIGHT[1]) & (hue < SHADOW_HUE)
    return diff & ~shadow


def fill(b):
    """かたまりの中の穴を埋める (外側から届かない所を、かたまりに入れる)。"""
    h, w = b.shape
    seen = np.zeros((h, w), bool)
    stack = [(y, x) for y in range(h) for x in (0, w - 1) if not b[y, x]] + [(y, x) for x in range(w) for y in (0, h - 1) if not b[y, x]]
    for p in stack:
        seen[p] = True
    while stack:
        y, x = stack.pop()
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            yy, xx = y + dy, x + dx
            if 0 <= yy < h and 0 <= xx < w and not b[yy, xx] and not seen[yy, xx]:
                seen[yy, xx] = True
                stack.append((yy, xx))
    return ~seen


def to_px(pos):
    """タイルの位置 (列, 行。小数) → 縮めた画面の画素。"""
    return (ARENA_LEFT + pos[0] * TILE_W) * SCALE, (RIVER_Y + (pos[1] - ROWS / 2) * TILE_H) * SCALE


def blob(mask, seed):
    """mask の中で、seed (y, x) にいちばん近い画素から、つながったかたまりを取る。"""
    ys, xs = np.nonzero(mask)
    if not len(ys):
        return None
    k = np.argmin((ys - seed[0]) ** 2 + (xs - seed[1]) ** 2)
    out = np.zeros_like(mask)
    stack = [(ys[k], xs[k])]
    out[ys[k], xs[k]] = True
    h, w = mask.shape
    while stack:
        y, x = stack.pop()
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not out[yy, xx]:
                    out[yy, xx] = True
                    stack.append((yy, xx))
    return out


def cut(match):
    files = sorted(glob.glob(f"_frames/{match}/*.jpg"))
    rows = [json.loads(line) for line in open(f"logs/{match}.jsonl")]
    states = [r for r in rows if r["type"] == "state"]
    if not files or not states:
        return 0
    bg = background(files)
    times = np.array([s["t"] for s in states])
    y0, y1 = round(ARENA_Y[0] * SCALE), round(ARENA_Y[1] * SCALE)
    tw, th = TILE_W * SCALE, TILE_H * SCALE
    n = 0
    for f in files:
        ft = float(Path(f).stem)
        k = int(np.argmin(np.abs(times - ft)))
        if abs(times[k] - ft) > 0.3:
            continue
        st = states[k]
        units = [("enemy", u["type"], u["pos"], u.get("level"), u.get("conf", 0)) for u in st.get("units", []) if u.get("side") == "enemy"]
        units += [("own", u[0], [u[1], u[2]], None, 1.0) for u in st.get("own_field") or []]
        if not units:
            continue
        frame = small(f)
        fg = foreground(frame, bg)
        fg[:y0] = False
        fg[y1:] = False
        for i, (side, kind, pos, level, conf) in enumerate(units):
            if kind == "unknown" or conf < MIN_CONF:
                continue
            if any(j != i and abs(o[2][0] - pos[0]) < NEAR and abs(o[2][1] - pos[1]) < NEAR for j, o in enumerate(units)):
                continue                         # 近くに別のユニットがいる
            cx, cy = to_px(pos)
            xa, xb = int(cx - WIN[0] * tw), int(cx + WIN[0] * tw)
            ya, yb = int(cy - WIN[1] * th), int(cy + WIN[2] * th)
            if xa < 0 or ya < y0 or xb > frame.shape[1] or yb > y1:
                continue
            win = fg[ya:yb, xa:xb]
            b = blob(win, (cy - ya - 0.6 * th, cx - xa))
            if b is None or b.sum() < MIN_AREA or b.mean() > MAX_FILL:
                continue
            if b[0].any() or b[-1].any() or b[:, 0].any() or b[:, -1].any():
                continue                         # 窓の端まで続いている: ほかの物とくっついている
            ys, xs = np.nonzero(b)
            box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            rgba = np.dstack([frame[ya:yb, xa:xb].astype(np.uint8), (b * 255).astype(np.uint8)])[box[1]:box[3], box[0]:box[2]]
            folder = OUT / f"{side}_{kind}"
            folder.mkdir(parents=True, exist_ok=True)
            # 名前に、足元の点 (位置) から見た切り抜きの左上のずれを入れる: 合成で置くときに、位置と絵を合わせるため
            ox, oy = round(xa + box[0] - cx), round(ya + box[1] - cy)
            Image.fromarray(rgba, "RGBA").save(folder / f"{match}_{ft:06.1f}_{i}_{ox}_{oy}_{level or 0}.png")
            n += 1
    Image.fromarray(bg[y0:y1].astype(np.uint8)).save(OUT.parent / f"bg_{match}.png")
    return n


ENEMY_OUT = Path("seg/cutouts_enemy")
ENEMY_NEAR = 1.6           # 相手の切り抜き: このマス数以内に別のユニットがいたら使わない (窓の端にかかるかたまりは、どのみち捨てる)
ENEMY_CONF = 0.85
FLYING = {"baby_dragon", "bat", "minions", "skeleton_dragon", "mega_minion"}     # 地面の位置よりずっと上に描かれるユニット


def cut_enemy(match):
    """保存してある試合の画面から、相手のユニットの切り抜きを集める (相手は正面を向いて歩いてくるので、自分のユニットの録画には無い向き)。
    場所は、bot がレベル表示から見つけた位置 (確か)。種類の名前は bot の認識なので、間違いが混ざる (prune で、かけ離れたものは外す)。"""
    files = sorted(glob.glob(f"_frames/{match}/*.jpg"))
    if not files or not Path(f"logs/{match}.jsonl").exists():
        return 0
    states = [r for r in (json.loads(line) for line in open(f"logs/{match}.jsonl")) if r["type"] == "state"]
    if not states:
        return 0
    bg = background(files)
    times = np.array([s["t"] for s in states])
    y0, y1 = round(ARENA_Y[0] * SCALE), round(ARENA_Y[1] * SCALE)
    tw, th = TILE_W * SCALE, TILE_H * SCALE
    n = 0
    for f in files:
        ft = float(Path(f).stem)
        k = int(np.argmin(np.abs(times - ft)))
        if abs(times[k] - ft) > 0.3:
            continue
        st = states[k]
        foes = [u for u in st.get("units", []) if u.get("side") == "enemy"]
        others = [u["pos"] for u in foes] + [[u[1], u[2]] for u in st.get("own_field") or []]
        if not foes:
            continue
        frame = fg = None
        for u in foes:
            kind, pos = u["type"], u["pos"]
            if kind == "unknown" or u.get("conf", 0) < ENEMY_CONF:
                continue
            if sum(abs(o[0] - pos[0]) < ENEMY_NEAR and abs(o[1] - pos[1]) < ENEMY_NEAR for o in others) > 1:
                continue                         # 近くに別のユニットがいる (自分自身は 1 つ数に入る)
            if frame is None:
                frame = small(f)
                fg = foreground(frame, bg)
                fg[:y0] = False
                fg[y1:] = False
            up, seed = (4.6, 2.3) if kind in FLYING else (WIN[1], 0.6)
            cx, cy = to_px(pos)
            xa, xb = int(cx - WIN[0] * tw), int(cx + WIN[0] * tw)
            ya, yb = int(cy - up * th), int(cy + WIN[2] * th)
            if xa < 0 or ya < y0 or xb > frame.shape[1] or yb > y1:
                continue
            b = blob(fg[ya:yb, xa:xb], (cy - ya - seed * th, cx - xa))
            if b is None or b.sum() < MIN_AREA or b.mean() > MAX_FILL:
                continue
            if b[0].any() or b[-1].any() or b[:, 0].any() or b[:, -1].any():
                continue
            b = fill(b)
            ys, xs = np.nonzero(b)
            box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
            rgba = np.dstack([frame[ya:yb, xa:xb].astype(np.uint8), (b * 255).astype(np.uint8)])[box[1]:box[3], box[0]:box[2]]
            folder = ENEMY_OUT / f"enemy_{kind}"
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(rgba).save(folder / f"{match}_{ft:06.1f}_{n}.png")
            n += 1
    if not (OUT.parent / f"bg_{match}.png").exists():
        Image.fromarray(bg[y0:y1].astype(np.uint8)).save(OUT.parent / f"bg_{match}.png")
    return n


LOOKS_OUT = Path("seg/cutouts_looks")


def cut_looks(every=2):
    """bot が試合中に残した相手ユニットの切り出し (looks/<試合>/<個体>_<秒>.png。左がユニット、右がその場所の背景) から、切り抜きを作る。
    種類は、目で確かめて付けた正解 (feedback/look_labels.json) だけを使う。相手のユニットは正面を向いているので、
    自分のユニットの録画 (後ろ姿) には無い向きの材料になる。切り出しはユニットを中心にした小さな窓なので、端にかかっていても使う。"""
    labels = json.loads(Path("feedback/look_labels.json").read_text())
    total = {}
    for match, ids in sorted(labels.items()):
        for uid, kind in ids.items():
            if kind in ("skip", "none", "unknown", "", None):
                continue
            for f in sorted(glob.glob(f"looks/{match}/{int(uid):04d}_*.png"))[::every]:
                a = np.asarray(Image.open(f).convert("RGB"))
                w = a.shape[1] // 2
                pair = Image.fromarray(a).resize((w, a.shape[0] // 2))        # 実画面の大きさ → 半分 (ほかの切り抜きと同じ縮め方)
                a = np.asarray(pair, dtype=np.int16)
                crop, bg = a[:, :w // 2], a[:, w // 2:w // 2 * 2]
                fg = foreground(crop, bg)
                b = blob(fg, (crop.shape[0] * 0.4, crop.shape[1] * 0.5))
                if b is None or b.sum() < MIN_AREA:
                    continue
                b = fill(b)
                ys, xs = np.nonzero(b)
                box = (xs.min(), ys.min(), xs.max() + 1, ys.max() + 1)
                rgba = np.dstack([crop.astype(np.uint8), (b * 255).astype(np.uint8)])[box[1]:box[3], box[0]:box[2]]
                out = LOOKS_OUT / f"enemy_{kind}"
                out.mkdir(parents=True, exist_ok=True)
                Image.fromarray(rgba).save(out / f"{match}_{int(uid):04d}_{Path(f).stem.split('_')[1]}.png")
                total[kind] = total.get(kind, 0) + 1
    print(total)
    prune(root=LOOKS_OUT)


REC = Path("seg/rec")
REC_OUT = Path("seg/cutouts_rec")
SINGLE_R = 2.4               # 1 体で出るカードを追う窓の半分の大きさ (マス)
TRACK_FROM = 0.9             # 出してからこの秒数で追い始める (速いユニットは、保存を始める頃にはもう動いている)
DEPLOY_SKIP = 2.6          # 出してからこの秒数までは使わない (出現の時計の表示が出ている)
GROUP_R = 3.2              # 追っている一団の中心から、このマス数以内のかたまりを、その一団のものとする
# 何体かで出るカード: (切り抜きの名前, 1 体の画素数の下限, 上限)。ゴブリンギャングは、速く散らばって出現のエフェクトばかり拾うので、まだ使わない
MULTI = {"bats": ("bat", 40, 900), "archers": ("archer", 150, 1500), "skeletons": ("skeleton", 40, 500)}
SKIP_CARDS = {"goblin_gang"}
SINGLE_MIN = 250           # 1 体で出るカードの、かたまりの画素数の下限 (それより小さいのは、召喚されたスケルトンなど)


def components(mask, min_area):
    """つながったかたまりを全部取る: [(画素数, かたまりの mask), ...]。"""
    left, out = mask.copy(), []
    while left.any():
        ys, xs = np.nonzero(left)
        b = blob(left, (ys[0], xs[0]))
        left &= ~b
        if b.sum() >= min_area:
            out.append((int(b.sum()), b))
    return out


def rec_background():
    """録画ぜんぶから、訓練のアリーナの背景を作る (どの場所も、たいていの画面では何もいない)。"""
    path = REC_OUT.parent / "bg_training.png"
    if path.exists():
        return np.asarray(Image.open(path).convert("RGB"), dtype=np.int16)
    files = sorted(glob.glob(str(REC / "*/*/*.jpg")))
    step = max(len(files) // 160, 1)
    bg = np.median(np.stack([np.asarray(Image.open(f).convert("RGB"), dtype=np.int16) for f in files[::step]]), axis=0).astype(np.int16)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(bg.astype(np.uint8)).save(path)
    return bg


# タワーのまわり (列 0, 行 0, 列 1, 行 1)。体力の表示・王冠・大砲の動きが背景と違って見えるので、切り抜きには使わない
TOWER_ZONES = [(5.5, 25.5, 12.5, 32.5), (1.0, 21.5, 6.0, 27.5), (12.0, 21.5, 17.0, 27.5),
               (5.5, -1.0, 12.5, 6.5), (1.0, 3.5, 6.0, 10.5), (12.0, 3.5, 17.0, 10.5)]


def zone_mask(shape):
    m = np.zeros(shape[:2], bool)
    for c0, r0, c1, r1 in TOWER_ZONES:
        (x0, y0), (x1, y1) = to_px((c0, r0)), to_px((c1, r1))
        m[max(int(y0), 0):max(int(y1), 0), max(int(x0), 0):max(int(x1), 0)] = True
    return m


def cut_rec(every=1, multi=False):
    """録画 (tools/seg_record.py) から切り抜く。出したカードと場所が分かっているので、出した場所から動き出すかたまりを追う。
    1 体で出るカードは、追っている位置にいちばん近いかたまり 1 つ。何体かで出るカードは、大きさの合うかたまりを 1 体ずつ。
    窓の端にかかるかたまり (ほかの物とつながっている) と、タワーのまわりは使わない。大きさが急に変わったコマも捨てる。"""
    bg = rec_background()
    y0, y1 = round(ARENA_Y[0] * SCALE), round(ARENA_Y[1] * SCALE)
    tw, th = TILE_W * SCALE, TILE_H * SCALE
    zones = zone_mask(bg.shape)
    total = {}
    for folder in sorted(REC.glob("*/*")):
        meta = json.loads((folder / "meta.json").read_text())
        card = meta["card"]
        if card in SKIP_CARDS or (card in MULTI and not multi):
            continue
        name, lo, hi = MULTI.get(card, (card, SINGLE_MIN, 99999))
        radius = GROUP_R if card in MULTI else SINGLE_R
        cx, cy = to_px((meta["tile"][0] + 0.5, meta["tile"][1] + 0.5))
        centre, sizes = (cy - th, cx), []
        for f in sorted(folder.glob("*.jpg"))[::every]:
            t = float(f.stem)
            if t < TRACK_FROM:
                continue
            frame = np.asarray(Image.open(f).convert("RGB"), dtype=np.int16)
            ya, yb = max(int(centre[0] - radius * th), y0), min(int(centre[0] + radius * th), y1)
            xa, xb = max(int(centre[1] - radius * tw), 0), min(int(centre[1] + radius * tw), frame.shape[1])
            if yb - ya < 20 or xb - xa < 20:
                break
            fg = foreground(frame[ya:yb, xa:xb], bg[ya:yb, xa:xb])
            comps = [(a, b) for a, b in components(fg, lo) if a <= hi]
            if card not in MULTI:                 # いちばん近いかたまり
                def dist(c):
                    yy, xx = np.nonzero(c[1])
                    return (ya + yy.mean() - centre[0]) ** 2 + (xa + xx.mean() - centre[1]) ** 2
                comps = sorted(comps, key=dist)[:1]
            if not comps:
                continue
            ys = np.concatenate([np.nonzero(b)[0] for _, b in comps])
            xs = np.concatenate([np.nonzero(b)[1] for _, b in comps])
            centre = (ya + ys.mean(), xa + xs.mean())          # 追う位置は、使えないコマでも更新する
            if t < DEPLOY_SKIP:
                continue                              # 出現の時計が出ている間は、追うだけで、切り抜きは保存しない
            out = REC_OUT / f"own_{name}"
            out.mkdir(parents=True, exist_ok=True)
            for k, (a, b) in enumerate(comps):
                if b[0].any() or b[-1].any() or b[:, 0].any() or b[:, -1].any():
                    continue                          # 窓の端にかかる: ほかの物とつながっている
                if (b & zones[ya:yb, xa:xb]).any():
                    continue                          # タワーのまわり
                if card not in MULTI:
                    sizes.append(a)
                    if len(sizes) >= 4 and not 0.6 < a / float(np.median(sizes)) < 1.6:
                        continue                      # 大きさが急に変わった: エフェクトや別の物が混ざっている
                b = fill(b)
                yy, xx = np.nonzero(b)
                box = (xx.min(), yy.min(), xx.max() + 1, yy.max() + 1)
                rgba = np.dstack([frame[ya:yb, xa:xb].astype(np.uint8), (b * 255).astype(np.uint8)])[box[1]:box[3], box[0]:box[2]]
                Image.fromarray(rgba).save(out / f"{folder.parent.name}_{folder.name}_{t:06.3f}_{k}.png")
                total[name] = total.get(name, 0) + 1
    print(total)
    prune()


def _hist(path):
    """切り抜きの色の分布 (透明でない画素の、赤緑青を 4 段ずつに分けた 64 個の割合)。"""
    a = np.asarray(Image.open(path))
    px = a[..., :3][a[..., 3] > 0] // 64
    h = np.bincount(px[:, 0] * 16 + px[:, 1] * 4 + px[:, 2], minlength=64).astype(np.float32)
    return h / max(h.sum(), 1.0), int((a[..., 3] > 0).sum())


def prune(sim_min=0.75, size=(0.6, 1.6), root=None):
    root = root or REC_OUT
    """種類ごとに、ほかと色の分布や大きさがかけ離れた切り抜きを外す (出現の時計、画面の文字、エフェクト、別の物)。
    種類の代表は、色の分布の中央値と、画素数の中央値。外したものは _rejected/ に移す (消さない)。"""
    for folder in sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_")):
        files = sorted(folder.glob("*.png"))
        if len(files) < 8:
            continue
        hs = [_hist(f) for f in files]
        ref = np.median(np.stack([h for h, _ in hs]), axis=0)
        area = float(np.median([a for _, a in hs]))
        bad = root / "_rejected" / folder.name
        n = 0
        for f, (h, a) in zip(files, hs):
            sim = float(h @ ref / (np.linalg.norm(h) * np.linalg.norm(ref) + 1e-9))
            if sim < sim_min or not size[0] < a / area < size[1]:
                bad.mkdir(parents=True, exist_ok=True)
                f.rename(bad / f.name)
                n += 1
        print(f"{folder.name}: {len(files)} 個のうち {n} 個を外した")


def sheet(per=14, size=64, root=None):
    root = root or OUT
    kinds = sorted(p for p in root.iterdir() if p.is_dir() and not p.name.startswith("_"))
    W = Image.new("RGB", (120 + per * size, len(kinds) * size), (40, 44, 52))
    from PIL import ImageDraw
    d = ImageDraw.Draw(W)
    for r, folder in enumerate(kinds):
        files = sorted(folder.glob("*.png"))
        d.text((4, r * size + 4), f"{folder.name}\n{len(files)}", fill=(255, 255, 255))
        for c, f in enumerate(files[::max(len(files) // per, 1)][:per]):
            im = Image.open(f)
            im.thumbnail((size - 4, size - 4))
            W.paste(im, (120 + c * size + 2, r * size + 2), im)
    W.save(root.parent / f"sheet_{root.name}.png")
    print({p.name: len(list(p.glob("*.png"))) for p in kinds})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sheet":
        sheet(root=Path(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif len(sys.argv) > 1 and sys.argv[1] == "looks":
        cut_looks()
        sheet(size=60, per=20, root=LOOKS_OUT)
    elif len(sys.argv) > 1 and sys.argv[1] == "enemy":
        for m in sorted(Path(p).name for p in glob.glob("_frames/*")):
            print(m, cut_enemy(m), "個", flush=True)
        prune(root=ENEMY_OUT)
        sheet(size=72, per=18, root=ENEMY_OUT)
    elif len(sys.argv) > 1 and sys.argv[1] == "rec":
        cut_rec(multi="multi" in sys.argv)
        sheet(size=72, per=18, root=REC_OUT)
    elif len(sys.argv) > 1:
        for m in sys.argv[1:]:
            print(m, cut(m), "個", flush=True)
    else:
        print(__doc__)
