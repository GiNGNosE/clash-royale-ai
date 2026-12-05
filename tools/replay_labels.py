"""リプレイの録画から、相手が「いつ・どのカードを出したか」を読み取る (識別器の正解づくり用)。

リプレイ画面の上には相手の手札 4 枚が絵つきで出ている。カードを出すと、そのスロットの絵が次のカードに入れ替わる。
そこで、各スロットの絵を公開のカード絵 (data/card_art/) と比べて名前を決め、絵が入れ替わった時刻を
「そのカードを出した時刻」として記録する。対戦中の画面では相手の手札は見えないので、これはリプレイでしかできない。

    .venv/bin/python -m tools.replay_labels <録画フォルダ>      # 相手のデッキと、出したカードの一覧を表示
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

SLOTS = [(150, 270), (294, 414), (434, 554), (576, 700)]    # 相手の手札 4 枚の横の範囲 (リプレイ画面の座標)
Y0, Y1 = 186, 330
W, H = 24, 30               # 比べるときの大きさ
DECK_SCORE = 0.65           # 色つきで映っているとき、この一致度以上なら相手のデッキのカードとみなす
DECK_FRAMES = 3             # 同じカードがこの枚数以上の画面でそう読めたらデッキに入れる
SLOT_SCORE = 0.6            # この試合の見本 8 枚と比べるときの、一致度の下限 (灰色表示でも読める)
SAME_ART = 0.9              # 見本どうしがこれ以上似ていたら、同じカードの別名とみなす
STABLE = 3                  # スロットの読みが、この枚数続けて同じなら確定


def _norm(a):
    a = a.astype(np.float32)
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


def library(folder="data/card_art"):
    """カード名 → 絵の見本 (切り出し方を少しずつ変えた数通り)。"""
    lib = {}
    for path in sorted(glob.glob(f"{folder}/*.png")):
        im = Image.open(path).convert("RGBA")
        im = Image.alpha_composite(Image.new("RGBA", im.size, (128, 128, 128, 255)), im).convert("L")
        w, h = im.size
        views = []
        for scale in (0.7, 0.8, 0.9):
            for dy in (-0.06, 0.0, 0.06):
                cw, ch, cx, cy = w * scale, h * scale * 0.95, w / 2, h / 2 + dy * h
                box = (int(cx - cw / 2), int(cy - ch / 2), int(cx + cw / 2), int(cy + ch / 2))
                views.append(_norm(np.asarray(im.crop(box).resize((W, H)))))
        lib[os.path.basename(path)[:-4]] = np.stack(views).reshape(len(views), -1)
    return lib


def _slots(path):
    g = np.asarray(Image.open(path).convert("L"))
    return [_norm(np.asarray(Image.fromarray(g[Y0:Y1, x0:x1]).resize((W, H)))).ravel() for x0, x1 in SLOTS]


def _best(vec, lib, names):
    scores = [(float((lib[n] @ vec).max()), n) for n in names]
    return max(scores)


def read(folder):
    """録画フォルダを読んで (相手のデッキ, [(時刻, 出したカード), ...]) を返す。時刻は録画の中の秒。"""
    lib = library()
    frames = sorted(glob.glob(f"{folder}/*.jpg"))
    vecs = [(float(os.path.basename(f)[:-4]), _slots(f)) for f in frames]
    # 1) 色つきではっきり読めた画面から、相手のデッキを決める。そのときのスロットの絵そのものを、この試合用の見本にする
    #    (公開の絵とは切り出しが少しずれるが、同じ試合の画面どうしならぴったり重なるので、灰色表示でも読める)
    shots = {}
    for _, slots in vecs[::2]:
        for v in slots:
            score, name = _best(v, lib, lib)
            if score >= DECK_SCORE:
                shots.setdefault(name, []).append(v)
    templates = {}
    for name, vs in sorted(shots.items(), key=lambda kv: -len(kv[1])):
        if len(vs) < DECK_FRAMES:
            continue
        t = _norm(np.mean(vs, axis=0))
        if all(float(t @ u) < SAME_ART for u in templates.values()):      # 同じ絵の別名 (プリンスの別版など) は 1 つにする
            templates[name] = t
        if len(templates) == 8:
            break
    deck = list(templates)
    # 2) 各スロットを、その 8 枚の見本と比べて読む。絵が入れ替わった時刻が、前のカードを出した時刻
    plays, state = [], [{"card": None, "cand": None, "n": 0, "gone": 0.0} for _ in SLOTS]
    for t, slots in vecs:
        for st, v in zip(state, slots):
            score, name = max(((float(u @ v), n) for n, u in templates.items()), default=(0.0, None))
            name = name if score >= SLOT_SCORE else None
            if name == st["cand"]:
                st["n"] += 1
            else:
                st["cand"], st["n"] = name, 1
            if st["n"] == STABLE and name is not None and name != st["card"]:
                if st["card"] is not None:
                    plays.append((round(st["gone"], 2), st["card"]))     # 前のカードが最後に見えていた時刻 = 出した時刻
                st["card"] = name
            if st["card"] is not None and name == st["card"]:
                st["gone"] = t
    return deck, sorted(plays)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    else:
        deck, plays = read(sys.argv[1])
        print("相手のデッキ:", ", ".join(deck))
        for t, name in plays:
            print(f"  {t:7.2f} 秒  {name}")
