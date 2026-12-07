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


def sheet(per=14, size=64):
    kinds = sorted(p for p in OUT.iterdir() if p.is_dir())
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
    W.save(OUT.parent / "sheet.png")
    print({p.name: len(list(p.glob("*.png"))) for p in kinds})


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "sheet":
        sheet()
    elif len(sys.argv) > 1:
        for m in sys.argv[1:]:
            print(m, cut(m), "個", flush=True)
    else:
        print(__doc__)
