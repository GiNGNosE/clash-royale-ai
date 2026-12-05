"""対戦中に記録した「見分けられないコマ」の写真 (unknown_units/) に名前を付けて、見本に足す。

    .venv/bin/python -m tools.unit_samples sheet              # 写真を似たもの同士にまとめて、一覧の画像を作る
    .venv/bin/python -m tools.unit_samples add 3 hog_rider    # 一覧のグループ 3 を hog_rider として見本に足す
    .venv/bin/python -m tools.unit_samples add 3,5 wizard     # 複数のグループをまとめて
    .venv/bin/python -m tools.unit_samples drop 4             # グループ 4 の写真を捨てる (爆発の絵など、コマではないもの)

sheet は unknown_units/sheet.png (グループごとに 1 行、左端がグループ番号) と groups.json を作る。
add は写真を samples/<種類名>/ に移し (形の識別器の学習用)、色の見本 crbot/templates/units.npz にも足す。
足したあと tools/train_units.py を回すと、識別器に反映される。
新しい種類の名前を使うときは、tools/build_carddata.py の ENEMIES にもその種類を足すこと (速さや体力の表)。
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from crbot.units import CROP_W, color_signature

FOLDER = Path("unknown_units")
SAMPLES = Path("crbot/templates/units.npz")
GROUP_DIST = 0.05
PER_ROW = 14


def _load():
    """[(写真のパス, 特徴), ...]"""
    out = []
    for path in sorted(FOLDER.glob("*/*.png")):
        both = np.asarray(Image.open(path).convert("RGB"))
        crop, bg = both[:, :CROP_W], both[:, CROP_W:]
        out.append((path, color_signature(crop, bg)))
    return out


def sheet():
    shots = _load()
    if not shots:
        print("写真がありません")
        return
    groups = []
    for path, feat in shots:
        dist = [float(((g["center"] - feat) ** 2).sum()) for g in groups]
        if dist and min(dist) < GROUP_DIST:
            g = groups[int(np.argmin(dist))]
            g["items"].append((path, feat))
            g["center"] = np.mean([f for _, f in g["items"]], axis=0)
        else:
            groups.append({"center": feat, "items": [(path, feat)]})
    groups.sort(key=lambda g: -len(g["items"]))
    h = np.asarray(Image.open(shots[0][0])).shape[0]
    image = Image.new("RGB", (60 + PER_ROW * CROP_W, len(groups) * h), "white")
    draw = ImageDraw.Draw(image)
    for n, g in enumerate(groups, 1):
        draw.text((4, (n - 1) * h + h // 2 - 12), f"{n}\nn={len(g['items'])}", fill="black")
        for j, (path, _) in enumerate(g["items"][:PER_ROW]):
            crop = Image.open(path).convert("RGB").crop((0, 0, CROP_W, h))
            image.paste(crop, (60 + j * CROP_W, (n - 1) * h))
    image.save(FOLDER / "sheet.png")
    (FOLDER / "groups.json").write_text(json.dumps(
        {str(n): [str(p) for p, _ in g["items"]] for n, g in enumerate(groups, 1)}, indent=1) + "\n")
    print(f"{len(shots)} 枚を {len(groups)} グループにまとめました: {FOLDER / 'sheet.png'}")
    for n, g in enumerate(groups, 1):
        print(f"  グループ {n}: {len(g['items'])} 枚 ({len({p.parent.name for p, _ in g['items']})} 試合)")


def _group_paths(spec):
    groups = json.loads((FOLDER / "groups.json").read_text())
    return [Path(p) for n in spec.split(",") for p in groups[n.strip()] if Path(p).exists()]


def add(spec, name):
    paths = _group_paths(spec)
    feats = []
    for path in paths:
        both = np.asarray(Image.open(path).convert("RGB"))
        feats.append(color_signature(both[:, :CROP_W], both[:, CROP_W:]))
    data = np.load(SAMPLES)
    features = np.concatenate([data["features"], np.array(feats, dtype=np.float32)])
    labels = np.concatenate([data["labels"], np.array([name] * len(feats))])
    np.savez(SAMPLES, features=features, labels=labels)
    # 写真そのものは samples/<種類名>/ に移す (形の識別器の学習に使う: tools/train_units.py)
    store = Path("samples") / name
    store.mkdir(parents=True, exist_ok=True)
    for path in paths:
        path.rename(store / f"S_{path.parent.name}_{path.name}")
    print(f"{len(feats)} 枚を {name} として見本に足しました (見本は全部で {len(labels)} 枚、{name} は {int((labels == name).sum())} 枚)")


def drop(spec):
    paths = _group_paths(spec)
    for path in paths:
        path.unlink()
    print(f"{len(paths)} 枚を捨てました")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["sheet"]:
        sheet()
    elif args[:1] == ["add"] and len(args) == 3:
        add(args[1], args[2])
    elif args[:1] == ["drop"] and len(args) == 2:
        drop(args[1])
    else:
        print(__doc__)
