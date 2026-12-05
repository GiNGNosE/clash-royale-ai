"""手札 4 スロットのカードを見分ける。

templates/ にあるカード画像 (対戦中の手札から切り出したもの) と照合する。
エリクサーが足りないカードは白黒表示になるので、形は白黒同士で比べ、
出せるかどうかは色の濃さで判定する。
"""
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .capture import SCALE
from .controller import CARD_XS

# カードの性能表 (tools/build_carddata.py が作る)。デッキに入っていないカードも含む「使えるカード全部」の表で、
# templates/ に絵があるカードは、デッキを入れ替えてもそのまま見分けて使える
CARDS = json.loads((Path(__file__).parent / "carddata.json").read_text())
_deck_file = Path(__file__).parent / "deck.json"
DECK = set(json.loads(_deck_file.read_text())) if _deck_file.exists() else set()    # 今のデッキ (空なら制限なし)
COSTS = {name: c["cost"] for name, c in CARDS.items()}
SPELLS = {name for name, c in CARDS.items() if c["type"] == "spell"}

# カードの絵の範囲 (実画面座標)。下端のコスト表示は含めない
ART_Y0, ART_Y1 = 2024, 2184
ART_HALF_W = 84

MATCH_MIN = 0.6        # これ未満の一致度は「不明」(空スロットや配られる途中のアニメーション)
SHIFTS = [(dx, dy) for dx in (-4, -2, 0, 2, 4) for dy in (-2, 0, 2)]   # フレーム座標でのずらし幅
READY_SATURATION = 15  # 絵の平均彩度がこれ以上なら出せる状態 (灰色表示は 3 以下、色の薄いスケルトンでも 30 以上)


def _columns(rgb):
    """明るさだけの小さな画像にして、列ごとに明るさと濃淡をそろえる。
    白黒表示や明るさの違いに加えて、エリクサーが足りないカードに左から掛かる白い帯 (貯まり具合の表示) も吸収する。"""
    gray = Image.fromarray(rgb).convert("L").resize((21, 20), Image.BILINEAR)
    g = np.asarray(gray, dtype=np.float32)
    g = g - g.mean(axis=0, keepdims=True)
    return g / (g.std(axis=0, keepdims=True) + 8)


def _signature(rgb):
    v = _columns(rgb).ravel()
    return v / (np.linalg.norm(v) + 1e-6)


def _frame_signature(rgb):
    """絵の左右の端だけの並び。ミラーは、中に直前のカードの絵が映って中身が変わるので、
    変わらない額縁 (左右の柱と上の金の角) だけで見分ける。"""
    g = _columns(rgb)
    v = np.concatenate([g[:, :3].ravel(), g[:, -3:].ravel()])
    return v / (np.linalg.norm(v) + 1e-6)


MIRROR_MIN = 0.8       # 額縁の一致度がこれ以上ならミラー


def _load_templates():
    folder = Path(__file__).parent / "templates"
    # 照合するのは今のデッキの 8 枚だけ (deck.json)。デッキに無いカードの絵と比べると、似た絵に化けることがある
    # (ミラーに映った絵がゴブリンの小屋に見える、など)。deck.json が無ければ、絵のあるカード全部と比べる
    # 1 枚のカードに絵が複数あってよい: 「カード名@何か.png」は同じカードの別の絵 (進化したカードの絵など)
    return {p.stem: _signature(np.asarray(Image.open(p).convert("RGB")))
            for p in sorted(folder.glob("*.png"))
            if p.stem.split("@")[0] in CARDS and (not DECK or p.stem.split("@")[0] in DECK)}


_TEMPLATES = _load_templates()
_MIRROR_FRAME = None
if (Path(__file__).parent / "templates" / "mirror.png").exists() and "mirror" in CARDS:
    _MIRROR_FRAME = _frame_signature(np.asarray(Image.open(Path(__file__).parent / "templates" / "mirror.png").convert("RGB")))
_TEMPLATES.pop("mirror", None)      # ミラーは中身の絵では照合しない (額縁で見分ける)


def slot_art(frame, slot, dx=0, dy=0):
    cx = round(CARD_XS[slot] * SCALE) + dx
    hw = round(ART_HALF_W * SCALE)
    return frame[round(ART_Y0 * SCALE) + dy:round(ART_Y1 * SCALE) + dy, cx - hw:cx + hw]


def read_slot(frame, slot):
    """(カード名, 出せるか) を返す。見分けられなければ (None, False)。"""
    # スロットごとに絵の位置が数ピクセルずれる。細い線の絵 (矢の雨など) はそれだけで
    # 一致度が落ちるので、少しずつずらした中で一番合うものを採る
    score, name, art = -1.0, None, None
    mirror = -1.0
    for dx, dy in SHIFTS:
        a = slot_art(frame, slot, dx, dy)
        if _MIRROR_FRAME is not None:
            m = float(_frame_signature(a) @ _MIRROR_FRAME)
            if m > mirror:
                mirror, mirror_art = m, a
        sig = _signature(a)
        for n, t in _TEMPLATES.items():
            sc = float(sig @ t)
            if sc > score:
                score, name, art = sc, n, a
    if mirror >= MIRROR_MIN:
        name, art = "mirror", mirror_art
    elif score < MATCH_MIN:
        return None, False
    name = name.split("@")[0]          # 別の絵で見分けても、カード名は同じ
    a = art.astype(int)
    saturation = (a.max(axis=2) - a.min(axis=2)).mean()
    return name, bool(saturation >= READY_SATURATION)


def slot_score(frame, slot):
    """スロットの絵が、知っているカードのどれかにどれだけ似ているか (0-1)。知らないカードを見つけるのに使う。"""
    return max(float(_signature(slot_art(frame, slot, dx, dy)) @ t)
               for dx, dy in SHIFTS for t in _TEMPLATES.values())


def read_hand(frame):
    """4 スロットぶんの [(カード名, 出せるか), ...]。"""
    return [read_slot(frame, s) for s in range(4)]
