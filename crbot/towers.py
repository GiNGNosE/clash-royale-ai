"""タワーの HP を、タワーの横に出る数字から読む。実画面の解像度のフレーム (cap.full_frame()) を渡す。

数字は明るい色の文字なので、明るい画素のかたまりを 1 文字ずつ切り出し、
templates/digits/ の数字画像と照合する。
"""
import time
from pathlib import Path

import numpy as np
from PIL import Image

# 数字が出る範囲 (実画面座標 x0, y0, x1, y1)。アリーナや画面の揺れで数字の位置が少し動くので広めに取る
REGIONS = {
    # 敵タワーの HP 表示は、タワーの見た目 (スキン) やアリーナによって高さが 60px ほど変わるので、縦に広く取る
    "enemy_left": (160, 280, 330, 430),
    "enemy_right": (796, 280, 966, 430),
    "enemy_king": (430, 110, 690, 180),
    "own_left": (160, 1420, 330, 1480),
    "own_right": (796, 1420, 966, 1480),
    "own_king": (430, 1715, 690, 1775),
}

PINK_MIN = 0                 # 敵タワーの数字とみなす画素の、赤 - 青 の下限 (数字は赤み、氷の地面は青み)
LIGHT_MIN = 140              # RGB の最小値がこれより大きい画素を「文字の色」とみなす
GLYPH_H = (20, 40)           # 1 文字の高さの範囲 (px)
GLYPH_W = (5, 32)            # 1 文字の幅の範囲 (px)
SIG_SIZE = 14                # 照合用に縮めるサイズ
MATCH_MIN = 0.75             # これ未満の一致度の文字があれば、その数字は読めなかった扱いにする
STRAY_MIN_PIXELS = 60        # 数字の横にある「数字でない明るいかたまり」とみなす最小の画素数
STRAY_MAX_GAP = 14           # 数字の列からこの距離以内にあれば、数字とつながっているとみなす (px)


def _components(mask):
    """True の画素のかたまりを (x0, y0, x1, y1, 画素数) の一覧で返す (8 近傍)。

    1 画素ずつたどると遅い (氷のアリーナは明るい画素が多く、1 回 70 ms かかっていた) ので、行ごとの「続き」(横に連続した
    True の区間) を単位にする: 上下の行で 1 画素でも隣り合う続きどうしを、同じかたまりにまとめていく。
    返す順番は、かたまりの一番上の行の、一番左の画素が早い順 (1 画素ずつたどったときと同じ)。
    """
    h, w = mask.shape
    parent = []                      # 続きの番号 → まとめ先 (union-find)
    box = []                         # 続きの番号 → [x0, y0, x1 (含まない), y1 (含まない), 画素数, 最初の画素の (y, x)]

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    prev = []                        # 1 つ上の行の続き: (開始, 終了 (含まない), 番号)
    padded = np.zeros(w + 2, np.int8)
    for y in range(h):
        row = mask[y]
        if not row.any():
            prev = []
            continue
        padded[1:-1] = row
        edges = np.flatnonzero(np.diff(padded))
        cur = []
        k = 0
        for a, b in zip(edges[0::2].tolist(), edges[1::2].tolist()):       # 区間 [a, b)
            idx = len(parent)
            parent.append(idx)
            box.append([a, y, b, y + 1, b - a, (y, a)])
            # 上の行の続きのうち、斜めも含めて隣り合うもの: 上の [pa, pb) と重なる条件は pa <= b かつ pb >= a
            while k < len(prev) and prev[k][1] < a:
                k += 1
            m = k
            while m < len(prev) and prev[m][0] <= b:
                ra, rb = find(prev[m][2]), find(idx)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                m += 1
            cur.append((a, b, idx))
        prev = cur
    merged = {}
    for idx in range(len(parent)):
        root = find(idx)
        b = box[idx]
        m = merged.get(root)
        if m is None:
            merged[root] = list(b)
        else:
            m[0], m[1], m[2], m[3] = min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3])
            m[4] += b[4]
            m[5] = min(m[5], b[5])
    out = sorted(merged.values(), key=lambda m: m[5])
    return [(m[0], m[1], m[2], m[3], m[4]) for m in out]


def _components_slow(mask):
    """_components と同じ結果を、1 画素ずつたどって出す (遅い)。速い版が同じ結果を返すことの確かめ用。"""
    h, w = mask.shape
    seen = np.zeros_like(mask)
    out = []
    for sy, sx in zip(*np.nonzero(mask)):
        if seen[sy, sx]:
            continue
        stack = [(sy, sx)]
        seen[sy, sx] = True
        x0 = x1 = sx
        y0 = y1 = sy
        n = 0
        while stack:
            y, x = stack.pop()
            n += 1
            x0, x1, y0, y1 = min(x0, x), max(x1, x), min(y0, y), max(y1, y)
            for ny in (y - 1, y, y + 1):
                for nx in (x - 1, x, x + 1):
                    if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                        seen[ny, nx] = True
                        stack.append((ny, nx))
        out.append((x0, y0, x1 + 1, y1 + 1, n))
    return out


UNREADABLE = -1     # 数字は出ているが読めない (数字同士がくっついている)


def find_glyphs(region, pink=False):
    """範囲の画像から、横一列に並んだ数字らしいかたまりを左から順に返す。各要素は 2 値画像。

    数字同士がくっついていて切り出せないときは None を返す。
    """
    mask = region.min(axis=2) > LIGHT_MIN
    if pink:
        # 敵タワーの数字は、白に少し赤みがかった色。氷のアリーナのように地面が青白いと、明るさだけでは
        # 地面と数字がつながってしまうので、青みがかった明るい画素 (地面) は除く
        mask &= region[..., 0].astype(np.int16) - region[..., 2] > PINK_MIN
    every = _components(mask)
    comps = [c for c in every
             if GLYPH_H[0] <= c[3] - c[1] <= GLYPH_H[1] and GLYPH_W[0] <= c[2] - c[0] <= GLYPH_W[1]]
    if not comps:
        return []
    # 同じ高さに並んでいるものを 1 行とみなし、文字数が一番多い行を採る
    best = []
    for ref in comps:
        row = [c for c in comps if abs(c[1] - ref[1]) <= 5 and abs(c[3] - ref[3]) <= 5]
        if len(row) > len(best):
            best = row
    best.sort(key=lambda c: c[0])
    # 数字の列のすぐ横に、数字として切り出せなかった明るいかたまりがあれば読めない扱いにする。
    # 数字同士がくっついたときや、攻撃を受けて白く光った HP バーが数字とつながったときに起きる。
    # 残りだけ読むと桁の欠けた数字になってしまう
    x0, x1 = best[0][0], best[-1][2]
    y0, y1 = min(c[1] for c in best), max(c[3] for c in best)
    for c in every:
        if c in best or c[4] < STRAY_MIN_PIXELS:
            continue
        overlap = min(c[3], y1) - max(c[1], y0)
        gap = max(c[0] - x1, x0 - c[2])
        if overlap >= (y1 - y0) / 2 and gap <= STRAY_MAX_GAP:
            return None
    return [mask[cy0:cy1, cx0:cx1] for cx0, cy0, cx1, cy1, _ in best]


def glyph_signature(glyph):
    """文字の 2 値画像を、縦横比を保ったまま SIG_SIZE 四方に収めて正規化する。"""
    h, w = glyph.shape
    nw = max(1, min(SIG_SIZE, round(w * SIG_SIZE / h)))
    img = Image.fromarray((glyph * 255).astype(np.uint8)).resize((nw, SIG_SIZE), Image.BILINEAR)
    canvas = np.zeros((SIG_SIZE, SIG_SIZE), np.float32)
    x = (SIG_SIZE - nw) // 2
    canvas[:, x:x + nw] = np.asarray(img, np.float32)
    v = canvas.ravel()
    v -= v.mean()
    return v / (np.linalg.norm(v) + 1e-6)


def _load_templates():
    folder = Path(__file__).parent / "templates" / "digits"
    out = []
    for p in sorted(folder.glob("*.png")):
        glyph = np.asarray(Image.open(p).convert("L")) > 127
        out.append((p.stem.split("_")[0], glyph_signature(glyph)))
    return out


_TEMPLATES = _load_templates()


def read_number(region, pink=False):
    """範囲の画像から数字を読む。数字が出ていなければ None、出ているが読めなければ UNREADABLE。
    pink=True は敵タワーの数字 (赤みがかった白) を読むとき。"""
    glyphs = find_glyphs(region, pink)
    if glyphs is None:
        return UNREADABLE
    if not glyphs or len(glyphs) > 4:
        return None
    digits = ""
    for g in glyphs:
        sig = glyph_signature(g)
        score, digit = max((float(sig @ t), d) for d, t in _TEMPLATES)
        if score < MATCH_MIN:
            return None
        digits += digit
    return int(digits)


def read_towers(full_frame, names=None):
    """タワーの HP を {名前: 数値 or None} で返す。names を渡すと、そのタワーだけ読む (省くと 6 本とも)。

    None の意味: プリンセスタワーなら破壊済み (数字が消える)、キングタワーなら無傷 (数字が出ない)。
    数字は出ているが読めなかったときは UNREADABLE (-1)。
    """
    out = {}
    for name in (REGIONS if names is None else names):
        x0, y0, x1, y1 = REGIONS[name]
        out[name] = read_number(full_frame[y0:y1, x0:x1], pink=name.startswith("enemy"))
    return out


class TowerTracker:
    """読み取り値のぶれを均して、タワーごとの HP を持ち続ける。

    - 同じ値が 2 回続けて読めたら採用する (1 回だけの読み違いを捨てる)
    - HP は増えないので、今より大きい値は基本的に採用しない。ただし同じ値が何度も続けて
      読めたら、こちらが低く読み違えていたとみなして直す
    - プリンセスタワーの数字が MISSING_SEC 秒のあいだ消え続けたら破壊 (0) とみなす
      (エフェクトや吹き出しが数字に重なって一瞬読めないだけ、ということがあるので、時間で判断する)。
      破壊とみなした後でも、3 桁以上の HP が何度も続けて読めたら、見誤りだったとして元に戻す
    - キングタワーは無傷の間は数字が出ないので、一度も読めていなければ None のまま
    """

    MISSING_SEC = 3.0      # 数字がこの秒数消え続けたら破壊とみなす
    RESTORE_MIN = 100      # 破壊とみなしたタワーを元に戻すのは、これ以上の値が続けて読めたときだけ
                           # (跡地に立ったユニットのレベル表示は 1〜2 桁なので、それは拾わない)
    RESTORE_AFTER = 6      # 何回続けて読めたら元に戻すか
    RESTORE_SEC = 1.2      # 同じく、その値がこの秒数読め続けていること (毎周読むタワーは、回数だけならすぐ達してしまう)
    CORRECT_AFTER = 4      # 今より大きい値がこの回数続けて読めたら採用する
    CORRECT_SEC = 0.6      # 同じく、その値がこの秒数読め続けていること
    COLD_EVERY = 0.5       # 近くに相手のいないタワーを読む間隔 (秒)
    BURST = 1500           # 一度に減りうる体力の上限 (大きな呪文 1 発ぶん)
    RATE = 1200            # それに加えて、1 秒あたりに減りうる体力の上限
    CONFIRM_SEC = 1.0      # これを超える減り方は、同じ値がこの秒数読め続けたら信じる
    SMALL = 10             # これ未満の値は読み違いを疑う
    SMALL_FROM = 400       # 直前の HP がこれ以下なら、小さな値も本物として受け入れる

    def __init__(self):
        self.hp = {name: None for name in REGIONS}
        self._pending = dict(self.hp)
        self._repeat = {name: 0 for name in REGIONS}
        self._missing = {name: None for name in REGIONS}     # 数字が消え始めた時刻 (見えていれば None)
        self._next = {}                                       # 近くに相手がいないタワーを、次に読む時刻
        self._again = {}                                      # 同じく、次の周でもう一度読む印
        self._since = {}                                      # いま続けて読めている値を、読み始めた時刻
        self._at = {}                                         # 体力を最後に更新した時刻

    def update(self, full_frame, now=None, hot=None):
        """hot: いま体力が変わりうるタワーの名前 (近くに相手のユニットがいる、呪文が飛んでいる)。それらは毎回読む。
        それ以外のタワーは COLD_EVERY 秒おきに、続けて 2 回だけ読む (同じ値が 2 回続いたら採用、の確かめのため)。
        hot を省くと全部読む。"""
        now = time.time() if now is None else now
        if hot is None:
            names = list(REGIONS)
        else:
            names = []
            for name in REGIONS:
                if name in hot:
                    names.append(name)
                elif now >= self._next.get(name, 0.0):
                    names.append(name)
                    if self._again.pop(name, False):
                        self._next[name] = now + self.COLD_EVERY     # 2 回目を読んだ: しばらく休む
                    else:
                        self._again[name] = True                      # 1 回目: 次の周でもう一度読む
        for name, value in read_towers(full_frame, names).items():
            if self.hp[name] == 0:          # 破壊済みとみなしている。跡地のユニットのレベル表示は無視するが、
                # まともな HP が続けて読めるなら見誤りだったので元に戻す
                if value is not None and value >= self.RESTORE_MIN:
                    self._repeat[name] = self._repeat[name] + 1 if value == self._pending[name] else 1
                    self._pending[name] = value
                    if self._repeat[name] == 1:
                        self._since[name] = now
                    if self._repeat[name] >= self.RESTORE_AFTER and now - self._since[name] >= self.RESTORE_SEC:
                        self.hp[name], self._missing[name] = value, None
                else:
                    self._repeat[name], self._pending[name] = 0, None
                continue
            if value == UNREADABLE:         # 数字はある。今回は読めなかっただけなので何も変えない
                self._pending[name] = None
                self._missing[name] = None
                continue
            if value is None:
                if self._missing[name] is None:
                    self._missing[name] = now
                self._pending[name] = None
                if (now - self._missing[name] >= self.MISSING_SEC and self.hp[name]
                        and not name.endswith("king")):
                    self.hp[name] = 0
                continue
            # 1〜2 桁の小さな値は、タワーの近くに立ったユニットのレベル表示を読んだ可能性が高い。
            # 直前の HP がそれに近い小ささでなければ捨てる (最初の読み取りが小さい場合も捨てる)
            if value < self.SMALL and (self.hp[name] is None or self.hp[name] > self.SMALL_FROM):
                continue
            self._missing[name] = None
            self._repeat[name] = self._repeat[name] + 1 if value == self._pending[name] else 1
            self._pending[name] = value
            lower = self.hp[name] is None or value <= self.hp[name]
            if self._repeat[name] == 1:
                self._since[name] = now                    # この値を読み始めた時刻
            # タワーの体力は、一瞬で何千も減ったりしない。あり得ないほど大きく減った値は、同じ値が CONFIRM_SEC 続くまで信じない
            # (タワーの上を飛ぶユニットやエフェクトが数字に重なって、2534 を 24 と読むことがある)
            sudden = (self.hp[name] is not None and lower
                      and self.hp[name] - value > self.BURST + self.RATE * max(now - self._at.get(name, now), 0.0))
            if sudden and now - self._since.get(name, now) < self.CONFIRM_SEC:
                continue
            if self._repeat[name] >= 2 and (lower or (self._repeat[name] >= self.CORRECT_AFTER
                                                      and now - self._since[name] >= self.CORRECT_SEC)):
                self.hp[name] = value
                self._at[name] = now
        return dict(self.hp)
