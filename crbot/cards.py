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


def _match(frame, slot):
    """スロットの絵を全部の見本と照合する。{"name", "key", "shift", "score"} を返す。見分けられなければ None。
    key は合った見本 (ミラーなら "mirror")、shift は一番合ったずらし幅。"""
    # スロットごとに絵の位置が数ピクセルずれる。細い線の絵 (矢の雨など) はそれだけで
    # 一致度が落ちるので、少しずつずらした中で一番合うものを採る
    score, key, shift = -1.0, None, None
    mirror, mirror_shift = -1.0, None
    for dx, dy in SHIFTS:
        a = slot_art(frame, slot, dx, dy)
        if _MIRROR_FRAME is not None:
            m = float(_frame_signature(a) @ _MIRROR_FRAME)
            if m > mirror:
                mirror, mirror_shift = m, (dx, dy)
        sig = _signature(a)
        for n, t in _TEMPLATES.items():
            sc = float(sig @ t)
            if sc > score:
                score, key, shift = sc, n, (dx, dy)
    if mirror >= MIRROR_MIN:
        return {"name": "mirror", "key": "mirror", "shift": mirror_shift, "score": mirror}
    if score < MATCH_MIN:
        return None
    return {"name": key.split("@")[0], "key": key, "shift": shift, "score": score}     # 別の絵で見分けても、カード名は同じ


def _ready(frame, slot, shift):
    """スロットのカードに色が付いているか (= エリクサーが足りて出せるか)。"""
    a = slot_art(frame, slot, *shift).astype(int)
    return bool((a.max(axis=2) - a.min(axis=2)).mean() >= READY_SATURATION)


def read_slot(frame, slot):
    """(カード名, 出せるか) を返す。見分けられなければ (None, False)。"""
    m = _match(frame, slot)
    if m is None:
        return None, False
    return m["name"], _ready(frame, slot, m["shift"])


class HandReader:
    """手札 4 枚を読む。毎回 4 枚とも全部の見本と照合し直すのではなく、前に読んだ結果を使い回す。

    手札の絵が変わるのは、自分がカードを出したときだけ (出したスロットに次のカードが入ってくる)。そこで
    - カードを出したスロット (played で知らせる) は、SETTLE_SEC の間と、新しいカードが読めるまで、毎回読み直す
    - それ以外のスロットは、1 周に 1 枚ずつ順番に「前に読んだカードのままか」だけを確かめる (前に合った見本 1 枚と、
      前に合ったずらし幅で比べる)。合わなくなっていたら、その場で読み直す。出したのに気付けなかった場合でも、
      4 周 (0.2 秒ほど) のうちに直る
    - 出せるかどうか (色が付いているか) は、エリクサーで変わるので 4 枚とも毎回見る (これは軽い)
    - 先に選んであるスロット (held) は、カードが持ち上がって絵がずれるので見ない。名前は覚えているものを返す
    全部読み直していたときは 1 周 12 ms、これは 1 ms 未満。
    """

    VERIFY_DROP = 0.15      # 前に読んだときより一致度がこれだけ落ちたら、別のカードになったとみなして読み直す
    SETTLE_SEC = 1.0        # カードを出したあと、次のカードが入りきるまでの時間 (この間は毎回読み直す)
    STABLE_SEC = 0.5        # 同じカードがこの秒数読め続けたら「落ち着いた」とみなす。配られる途中は、滑ってくるカードが
                            # 隣のスロットの位置を通るので、一瞬だけ別のカードに読める (その読みで先に選ぶと、名前が固定されてしまう)

    def __init__(self):
        self._slots = [None] * 4          # スロットごとの、前に読んだ結果 (_match の値)
        self._settle = [0.0] * 4          # この時刻までは毎回読み直す
        self._since = [None] * 4          # スロットごとの、いまの名前を読み始めた時刻 (読めていなければ None)
        self._turn = 0

    def played(self, slot, now):
        """slot のカードを出した (出そうとした): このスロットは読み直す。"""
        self._slots[slot] = None
        self._settle[slot] = now + self.SETTLE_SEC

    def stable(self, slot, now):
        """slot の読みが落ち着いたか: 同じカードが STABLE_SEC 読め続けていて、ほかのスロットと同じ名前でもない
        (ミラー以外で、同じカードが手札に 2 枚あることは無い。あれば、どちらかは配られる途中の読み違い)。"""
        m = self._slots[slot]
        if m is None or self._since[slot] is None or now - self._since[slot] < self.STABLE_SEC:
            return False
        return not any(o is not None and i != slot and o["name"] == m["name"] for i, o in enumerate(self._slots))

    def _same(self, frame, slot, m):
        a = slot_art(frame, slot, *m["shift"])
        if m["key"] == "mirror":
            return float(_frame_signature(a) @ _MIRROR_FRAME) >= MIRROR_MIN
        return float(_signature(a) @ _TEMPLATES[m["key"]]) >= max(MATCH_MIN, m["score"] - self.VERIFY_DROP)

    def read(self, frame, now, held=None):
        """4 スロットぶんの [(カード名, 出せるか), ...]。"""
        self._turn = (self._turn + 1) % 4
        out = []
        for slot in range(4):
            m = self._slots[slot]
            if slot == held:
                out.append((m["name"] if m else None, False))     # 出せるかどうかは、呼ぶ側がエリクサーとコストから決める
                continue
            if m is None or now < self._settle[slot] or (slot == self._turn and not self._same(frame, slot, m)):
                old = m["name"] if m else None
                m = self._slots[slot] = _match(frame, slot)
                if (m["name"] if m else None) != old or self._since[slot] is None:
                    self._since[slot] = now if m else None
            out.append((m["name"], _ready(frame, slot, m["shift"])) if m else (None, False))
        return out


def slot_score(frame, slot):
    """スロットの絵が、知っているカードのどれかにどれだけ似ているか (0-1)。知らないカードを見つけるのに使う。"""
    return max(float(_signature(slot_art(frame, slot, dx, dy)) @ t)
               for dx, dy in SHIFTS for t in _TEMPLATES.values())


def read_hand(frame):
    """4 スロットぶんの [(カード名, 出せるか), ...]。"""
    return [read_slot(frame, s) for s in range(4)]
