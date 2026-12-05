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
W, H = 48, 60               # 比べるときの大きさ (小さすぎると、似た構図のカードを取り違える)
DECK_SCORE = 0.65           # 色つきで映っているとき、この一致度以上なら相手のデッキのカードとみなす
DECK_FRAMES = 3             # 同じカードがこの枚数以上の画面でそう読めたらデッキに入れる
SLOT_SCORE = 0.55           # スロットの輪郭が見本とこれ以上似ていたら、そのカード
SAME_CARD = 0.75            # 手札の絵の輪郭どうしがこれ以上似ていたら同じ表示
MIN_SHOTS = 10              # これより少ない枚数しか映らなかった絵は、入れ替わり途中の絵として捨てる
MAX_GROUPS = 16             # まとめた絵の数の上限 (8 枚それぞれに色つきと灰色がある)
NAME_SCORE = 0.5            # 公開の絵との一致度がこれ未満なら、名前は付けない (仮の名前にする)
MIN_CARD_SHOTS = 40         # まとめたあと、これより映った枚数の少ないものはカードとみなさない
SAME_ART = 0.55             # 輪郭がこれ以上似ていたら、同じカードの表示違い (別のカードどうしは 0.4 以下だった)
STABLE = 3                  # スロットの読みが、この枚数続けて同じなら確定


def _norm(a):
    a = a.astype(np.float32)
    a -= a.mean()
    return a / (np.linalg.norm(a) + 1e-6)


_LIB = {}


def _edges(v):
    """手札の絵 (明るさ) を輪郭の強さに直す。色つき・灰色・半分だけ色つきのどの表示でも、同じカードなら輪郭は同じ。
    下のコスト表示と縁は除く。"""
    a = np.asarray(v, dtype=np.float32).reshape(H, W)
    gy, gx = np.zeros_like(a), np.zeros_like(a)
    gy[1:-1] = a[2:] - a[:-2]
    gx[:, 1:-1] = a[:, 2:] - a[:, :-2]
    return _norm(np.sqrt(gx * gx + gy * gy)[4:-12, 4:-4]).ravel()


def library(aspect=None, folder="data/card_art"):
    """カード名 → 絵の見本 (切り出しの大きさと位置を少しずつ変えた何通りか)。
    aspect は比べる相手の横÷縦 (省くと手札スロットの形)。同じ形に切り出してから比べる。"""
    aspect = round(aspect or (SLOTS[0][1] - SLOTS[0][0]) / (Y1 - Y0), 2)
    if aspect in _LIB:
        return _LIB[aspect]
    lib = {}
    for path in sorted(glob.glob(f"{folder}/*.png")):
        im = Image.open(path).convert("RGBA").resize((150, 180))
        im = Image.alpha_composite(Image.new("RGBA", im.size, (128, 128, 128, 255)), im).convert("L")
        views = []
        for scale in (0.5, 0.6, 0.7, 0.8, 0.9):
            cw = 150 * scale
            ch = cw / aspect
            for dy in (-0.12, -0.06, 0.0, 0.06, 0.12):
                cy = 90 + dy * 180
                if ch > 180 or cy - ch / 2 < 0 or cy + ch / 2 > 180:
                    continue
                box = (int(75 - cw / 2), int(cy - ch / 2), int(75 + cw / 2), int(cy + ch / 2))
                views.append(_norm(np.asarray(im.crop(box).resize((W, H)))).ravel())
        lib[os.path.basename(path)[:-4]] = np.stack(views)
    _LIB[aspect] = lib
    return lib


HISTORY_X = [(558, 655), (672, 770), (786, 885), (900, 998)]     # バトル履歴の 1 件目で、相手のデッキ 8 枚が並ぶ列 (実画面座標)
HISTORY_Y = [(872, 962), (1006, 1096)]                            # 同じく 2 段ぶんの縦の範囲 (絵の部分だけ。下のレベル表示は除く)
HISTORY_PITCH = 576                                               # 2 件目以降は、1 件ごとにこれだけ下


def deck_from_history(full_frame, entry=0):
    """バトル履歴の画面 (実画面) から、上から entry 番目の対戦の相手のデッキ 8 枚を読む: [(カード名, 一致度), ...]。"""
    lib = library((HISTORY_X[0][1] - HISTORY_X[0][0]) / (HISTORY_Y[0][1] - HISTORY_Y[0][0]))
    g = np.asarray(Image.fromarray(full_frame).convert("L"))
    out = []
    for y0, y1 in HISTORY_Y:
        for x0, x1 in HISTORY_X:
            part = g[y0 + entry * HISTORY_PITCH:y1 + entry * HISTORY_PITCH, x0:x1]
            v = _norm(np.asarray(Image.fromarray(part).resize((W, H)))).ravel()
            score, name = _best(v, lib, lib)
            out.append((name, round(score, 2)))
    return out


def _slots(path):
    g = np.asarray(Image.open(path).convert("L"))
    return [_norm(np.asarray(Image.fromarray(g[Y0:Y1, x0:x1]).resize((W, H)))).ravel() for x0, x1 in SLOTS]


def _best(vec, lib, names):
    with np.errstate(all="ignore"):          # 一部の環境で、行列の掛け算が意味のない警告を出す
        return max((float((lib[n] @ vec).max()), n) for n in names)
    scores = [(float((lib[n] @ vec).max()), n) for n in names]
    return max(scores)


def read(folder):
    """録画フォルダを読んで (相手のデッキ, [(時刻, 出したカード), ...]) を返す。時刻は録画の中の秒。"""
    frames = sorted(glob.glob(f"{folder}/*.jpg"))
    return plays_from([(float(os.path.basename(f)[:-4]), _slots(f)) for f in frames])


def plays_from(vecs, deck=None):
    """vecs = [(時刻, 手札 4 スロットの絵の特徴), ...] から (相手のデッキ, [(時刻, 出したカード), ...]) を返す。
    deck (バトル履歴で読んだ相手のデッキの名前) を渡すと、名前はその中から選ぶ。

    手札の絵そのものを、似たものどうしでまとめて「この試合に出てくるカード」を決める (公開の絵との照合は名前付けにだけ使う)。
    こうすると、色つき・灰色のどちらの表示でも同じ試合の画面どうしで比べられ、別のカードと取り違えにくい。
    名前の分からないカードは card_1 のような仮の名前のまま残す (いつ何かを出したかは分かるので、ほかのカードの名前付けの邪魔をしない)。"""
    lib = library()
    groups = []                                   # [{"sum": 輪郭の合計, "img": 絵の合計, "n": 枚数}]
    for _, slots in vecs[::2]:
        for v in slots:
            e = _edges(v)
            best = max(groups, key=lambda g: float(_norm(g["sum"]) @ e), default=None)
            if best is not None and float(_norm(best["sum"]) @ e) >= SAME_CARD:
                best["sum"] = best["sum"] + e
                best["img"] = best["img"] + v
                best["n"] += 1
            else:
                groups.append({"sum": e.copy(), "img": v.astype(np.float32).copy(), "n": 1})
    groups = [g for g in sorted(groups, key=lambda g: -g["n"]) if g["n"] >= MIN_SHOTS][:MAX_GROUPS]
    # 同じカードの表示違い (エリクサーが足りず灰色、たまる途中で半分だけ色つき) は輪郭が同じなので、1 枚のカードにまとめる
    cards = []                                    # [{"t": [輪郭の見本, ...], "img": 絵, "n": 枚数}]。大きいまとまりから順に
    for g in groups:
        t = _norm(g["sum"])
        home = next((c for c in cards if max(float(u @ t) for u in c["t"]) >= SAME_ART), None)
        if home is None:
            cards.append({"t": [t], "img": _norm(g["img"]), "n": g["n"]})
        else:
            home["t"].append(t)
            home["n"] += g["n"]
    cards = [c for c in cards if c["n"] >= MIN_CARD_SHOTS][:8]
    # 名前付け: 公開の絵との一致度が高い組み合わせから順に、1 つの名前は 1 枚のカードにだけ付ける
    pool = [n for n in deck if n in lib] if deck else list(lib)
    with np.errstate(all="ignore"):
        pairs = sorted(((float((lib[n] @ c["img"]).max()), k, n) for k, c in enumerate(cards) for n in pool), reverse=True)
    given = {}
    for score, k, n in pairs:
        if score >= NAME_SCORE and k not in given and n not in given.values():
            given[k] = n
    templates, names = [], []
    for k, c in enumerate(cards):
        for t in c["t"]:
            templates.append(t)
            names.append(given.get(k, f"card_{k + 1}"))
    found = list(dict.fromkeys(names))
    # 各スロットを見本と比べて読む。絵が別のカードに入れ替わった時刻が、前のカードを出した時刻
    plays, state = [], [{"card": None, "cand": None, "n": 0, "gone": 0.0} for _ in SLOTS]
    for t, slots in vecs:
        for st, v in zip(state, slots):
            e = _edges(v)
            score, k = max(((float(u @ e), k) for k, u in enumerate(templates)), default=(0.0, None))
            name = names[k] if k is not None and score >= SLOT_SCORE else None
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
    return found, sorted(plays)


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print(__doc__)
    else:
        deck, plays = read(sys.argv[1])
        print("相手のデッキ:", ", ".join(deck))
        for t, name in plays:
            print(f"  {t:7.2f} 秒  {name}")
