"""アリーナ上のユニットを、頭上に出るレベル表示 (色付きの四角に白い数字) から見つける。

実画面の解像度のフレーム (cap.full_frame()) を渡す。
- 敵ユニット: 赤い四角が常に出る
- 自分のユニット: 青い四角が出るのはダメージを受けてから (無傷の間は出ない)
"""
import json
import threading
from pathlib import Path

import numpy as np

from .controller import ARENA_LEFT, COLS, RIVER_Y, ROWS, TILE_H, TILE_W
from . import levels

# 探す範囲 (実画面座標)。上は相手の名前表示、下は手札なので除く
ARENA_Y0, ARENA_Y1 = 180, 1800

# レベル表示の四角の大きさ (px)。外枠と、その中の数字が入る部分
BOX_W, BOX_H = 28, 30
INNER_W, INNER_H = 14, 18
INNER_DX, INNER_DY = (BOX_W - INNER_W) // 2, (BOX_H - INNER_H) // 2

RING_MIN = 0.68        # 外枠 (数字部分を除く) のうち四角の色が占める割合の下限 (半分の解像度で探すぶん、少し緩めてある)
DIGIT_MIN = 0.18       # 数字部分のうち白が占める割合の下限
DIGIT_MAX = 0.75
WIDE_FILL = 0.70       # 2 桁の四角: 四角ぜんたいのうち「枠の色か数字の白」が占める割合の下限 (実測: 味方のレベル 10 で 0.75)
WIDE_COLOR = 0.30      # 同じく、枠の色の割合の下限 (実測 0.40)
WIDE_WHITE = (0.28, 0.60)   # 同じく、数字の白の割合の範囲 (実測 0.35)
SETTLED_DIST = 0.8     # 確定した敵がいるはずの場所から、この距離 (マス) の中に見えた敵は、その個体とみなして判定を省く
NEAR = 16              # これより近い候補は同じ四角とみなす (px)

FEET_DY = 75           # 四角の下端から、ユニットの足元までのおおよその距離 (px)

# 種類の判定: 四角の真下を切り出し、色の分布を見本 (templates/units.npz) と比べる
CROP_W, CROP_H = 96, 104
KNN = 5                # 近い見本をこの数だけ見て多数決
UNKNOWN_DIST = 0.04    # 一番近い見本でもこれより遠ければ "unknown"


def _masks(img):
    r, g, b = (img[..., i].astype(np.int16) for i in range(3))
    # 盾を持つユニット (親衛隊、ガードなど) のレベル表示は盾の形で、中の赤が少し明るい。そこまで赤に含める
    red = (g < 85) & (r > 60) & (r - b > 20) & (r - g > 50)
    blue = (b > 95) & (r < 125) & (b - r > 55) & (g > 60)
    # レベルの数字は白。ただしレベルが高いユニット (11 など) の数字は金色で出るので、それも数字として数える
    white = np.minimum(np.minimum(r, g), b) > 200
    gold = white | ((r > 215) & (g > 140) & (b < 120))
    return red, blue, white, gold


def _integral(mask):
    """マスクの積分画像 (左上からの True の累計)。同じマスクから大きさの違う範囲の合計を何度も取れる。"""
    ii = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), np.int32)
    np.cumsum(mask, axis=0, dtype=np.int32, out=ii[1:, 1:])
    np.cumsum(ii[1:, 1:], axis=1, out=ii[1:, 1:])
    return ii


def _box_sums(ii, w, h):
    """各位置を左上とする w x h の範囲に含まれる True の数 (ii は _integral の結果)。"""
    return ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]


def _half(mask):
    """マスクを縦横半分に縮める (2x2 の中の True の数、0〜4)。四角を探す計算が 4 分の 1 の量で済む。"""
    h, w = mask.shape[0] // 2 * 2, mask.shape[1] // 2 * 2
    m = mask[:h, :w].view(np.uint8)
    return m[0::2, 0::2] + m[1::2, 0::2] + m[0::2, 1::2] + m[1::2, 1::2]


def _find_boxes(color, white):
    """四角の左上座標 (x, y) とスコアの一覧。color, white は _half で縮めたマスクの積分画像 (_integral 済み)。
    探すのは半分の解像度の上で、返す座標は元の解像度 (2 px 刻み)。

    四角になりうるのは、四角の大きさの範囲に枠の色がそれなりに入っている場所だけ (1 桁の形でも 2 桁の形でも、
    最低これだけは要る、という量がある)。まずその量で場所を絞り、数字の白などの細かい条件は、絞った場所でだけ計算する。
    全部の場所で計算していたときと答えは同じで、計算は数分の 1 になる (画面の大半は、枠の色がまったく無い)。"""
    bw, bh, iw, ih = BOX_W // 2, BOX_H // 2, INNER_W // 2, INNER_H // 2
    dx, dy = INNER_DX // 2, INNER_DY // 2
    ring_area, area = 4.0 * (bw * bh - iw * ih), 4.0 * bw * bh
    outer_all = _box_sums(color, bw, bh)
    ys, xs = np.nonzero(outer_all >= min(RING_MIN * ring_area, WIDE_COLOR * area))
    if not len(ys):
        return []

    def box(ii, y, x, bw_, bh_):
        return ii[y + bh_, x + bw_] - ii[y, x + bw_] - ii[y + bh_, x] + ii[y, x]

    outer = outer_all[ys, xs]
    inner_color = box(color, ys + dy, xs + dx, iw, ih)
    inner_white = box(white, ys + dy, xs + dx, iw, ih)
    ring = (outer - inner_color) / ring_area
    digit = inner_white / (4.0 * iw * ih)
    ok = (ring >= RING_MIN) & (digit >= DIGIT_MIN) & (digit <= DIGIT_MAX)
    # 2 桁のレベル (10 以上): 数字 2 つが四角いっぱいに広がるので、「色の枠の中に数字 1 つ」の形にならない。
    # 四角ぜんたいが「枠の色か数字の白」でほぼ埋まり、その両方がそれなりにあることで見つける
    outer_white = box(white, ys, xs, bw, bh) / area
    outer_color = outer / area
    wide = (outer_color + outer_white >= WIDE_FILL) & (outer_color >= WIDE_COLOR) & (outer_white >= WIDE_WHITE[0]) & (outer_white <= WIDE_WHITE[1])
    ring = np.where(ok, ring, np.where(wide, (outer_color + outer_white) * 0.5 - 2.0, 0.0))  # 1 桁の形を優先。2 桁の候補は点数を負にして印を付ける
    keep = np.nonzero(ok | wide)[0]
    order = keep[np.argsort(-ring[keep], kind="stable")]
    # 点数の高い順に採る。もう採った四角から NEAR 未満 (縦も横も) の候補は、同じ四角なので捨てる。
    # 採った四角のまわりに「ここはもう使った」という印を付けておけば、候補ごとに印を見るだけで済む
    near = NEAR // 2 - 1                                  # 半分の解像度で、「NEAR 未満」に当たるずれ
    used = np.zeros(outer_all.shape, bool)
    found = []
    for y, x, score in zip(ys[order].tolist(), xs[order].tolist(), ring[order].tolist()):
        if used[y, x]:
            continue
        used[max(y - near, 0):y + near + 1, max(x - near, 0):x + near + 1] = True
        found.append((x * 2, y * 2, score))
    return found


def _find_boxes_slow(color, white):
    """四角の左上座標 (x, y) とスコアの一覧。color, white は _half で縮めたマスクの積分画像 (_integral 済み)。
    探すのは半分の解像度の上で、返す座標は元の解像度 (2 px 刻み)。"""
    bw, bh, iw, ih = BOX_W // 2, BOX_H // 2, INNER_W // 2, INNER_H // 2
    outer = _box_sums(color, bw, bh)
    inner_color = _box_sums(color, iw, ih)[INNER_DY // 2:, INNER_DX // 2:]
    inner_white = _box_sums(white, iw, ih)[INNER_DY // 2:, INNER_DX // 2:]
    h, w = outer.shape
    inner_color, inner_white = inner_color[:h, :w], inner_white[:h, :w]
    ring = (outer - inner_color) / (4.0 * (bw * bh - iw * ih))
    digit = inner_white / (4.0 * iw * ih)
    ok = (ring >= RING_MIN) & (digit >= DIGIT_MIN) & (digit <= DIGIT_MAX)
    # 2 桁のレベル (10 以上): 数字 2 つが四角いっぱいに広がるので、「色の枠の中に数字 1 つ」の形にならない。
    # 四角ぜんたいが「枠の色か数字の白」でほぼ埋まり、その両方がそれなりにあることで見つける
    area = 4.0 * bw * bh
    outer_white = _box_sums(white, bw, bh)[:h, :w] / area
    outer_color = outer / area
    wide = (outer_color + outer_white >= WIDE_FILL) & (outer_color >= WIDE_COLOR) & (outer_white >= WIDE_WHITE[0]) & (outer_white <= WIDE_WHITE[1])
    ring = np.where(ok, ring, np.where(wide, (outer_color + outer_white) * 0.5 - 2.0, 0.0))  # 1 桁の形を優先。2 桁の候補は点数を負にして印を付ける
    ys, xs = np.nonzero(ok | wide)
    order = np.argsort(-ring[ys, xs], kind="stable")
    found = []
    for i in order:
        x, y = int(xs[i]) * 2, int(ys[i]) * 2
        if all(abs(x - fx) >= NEAR or abs(y - fy) >= NEAR for fx, fy, _ in found):
            found.append((x, y, float(ring[ys[i], xs[i]])))
    return found


def pixel_to_tile(x, y):
    """実画面座標をタイル (col, row) に直す。アリーナの外なら端に丸める。"""
    col = int((x - ARENA_LEFT) // TILE_W)
    row = int((y - RIVER_Y) // TILE_H + ROWS / 2)
    return min(max(col, 0), COLS - 1), min(max(row, 0), ROWS - 1)


def pixel_to_pos(x, y):
    """実画面座標を、小数つきのタイル座標 (col, row) に直す。タイル (c, r) の中心は (c + 0.5, r + 0.5)。"""
    return (x - ARENA_LEFT) / TILE_W, (y - RIVER_Y) / TILE_H + ROWS / 2


def unit_crop(full_frame, x, y):
    """ユニット本体が写る範囲を切り出す。x は本体の中心 (find_units の "bx")、y はレベル表示の中心。
    画面からはみ出すなら None。"""
    x0, y0 = x - CROP_W // 2, y + 12
    if x0 < 0 or y0 < 0 or x0 + CROP_W > full_frame.shape[1] or y0 + CROP_H > full_frame.shape[0]:
        return None
    return full_frame[y0:y0 + CROP_H, x0:x0 + CROP_W]


CUE_WEIGHT = 0.6       # 色の分布に対して、下の「目印の色」の割合をどれだけ重く見るか
SIZE_WEIGHT = 0.3      # 同じく、体の大きさ (背景と違う画素の割合) をどれだけ重く見るか
FG_DIFF = 40           # 背景との色の差がこれを超えた画素を「ユニットの一部」とみなす
BG_Y1 = 1960           # 背景を覚えておく範囲の下端 (実画面座標)。ユニットの切り出しが届く所まで


class Background:
    """アリーナの「何もいないときの絵」。カメラが動かないので、数秒おきの画面の中央値を取れば、
    動いているユニットが消えて地面とタワーだけが残る。これを引くと、アリーナの地面の色 (芝、砂など) に
    関係なく、ユニットの画素だけを取り出せる。

    レベル表示が見えているユニットの周りは、覚えてある背景を上書きしない
    (建物やタワーを殴り続けるユニットのように、動かないものが背景に溶け込まないように)。
    半分の解像度で持つ。
    """

    EVERY = 2.0         # 画面を取っておく間隔 (秒)
    KEEP = 7            # 中央値を取る枚数
    MARGIN = 20         # ユニットの切り出し範囲に足す余白 (px)

    def __init__(self):
        self.image = None           # (高さ, 幅, 3) uint8、半分の解像度
        self._snaps = []
        self._next = 0.0
        self._busy = False

    def update(self, now, full_frame, units=()):
        """now の画面を背景の材料に足す (EVERY 秒に 1 回だけ)。units は今見えているユニット。"""
        if now < self._next or self._busy:
            return
        self._next = now + self.EVERY
        snap = full_frame[ARENA_Y0:BG_Y1:2, ::2].copy()
        if self.image is None:
            self.image = snap
        else:
            for u in units:         # ユニットの周りは、今の背景のままにする
                bx = u.get("bx", u["x"])
                x0, x1 = (bx - CROP_W // 2 - self.MARGIN) // 2, (bx + CROP_W // 2 + self.MARGIN) // 2
                y0, y1 = (u["y"] - BOX_H - ARENA_Y0) // 2, (u["y"] + 12 + CROP_H + self.MARGIN - ARENA_Y0) // 2
                x0, y0 = max(x0, 0), max(y0, 0)
                snap[y0:y1, x0:x1] = self.image[y0:y1, x0:x1]
        self._snaps = (self._snaps + [snap])[-self.KEEP:]
        if len(self._snaps) >= 3:
            self._busy = True       # 中央値の計算は重いので、判断の周回を止めないよう別スレッドで行う
            threading.Thread(target=self._median, args=(list(self._snaps),), daemon=True).start()

    def _median(self, snaps):
        try:
            self.image = np.median(np.stack(snaps), axis=0).astype(np.uint8)
        finally:
            self._busy = False

    def crop(self, x, y):
        """レベル表示の中心 (x, y) のユニットの切り出し (unit_crop) と同じ範囲の背景。無ければ None。"""
        if self.image is None:
            return None
        x0, y0 = (x - CROP_W // 2) // 2, (y + 12 - ARENA_Y0) // 2
        part = self.image[y0:y0 + CROP_H // 2, x0:x0 + CROP_W // 2] if x0 >= 0 and y0 >= 0 else self.image[:0]
        if part.shape[:2] != (CROP_H // 2, CROP_W // 2):
            return None
        return np.repeat(np.repeat(part, 2, axis=0), 2, axis=1)


def color_signature(crop, bg):
    """ユニットの見た目を表す数値の並び。crop はユニットの切り出し、bg は同じ範囲の背景。

    まず背景と色が違う画素だけを残す (地面に落ちた影は、背景を暗くしただけの色なので除く)。
    前半 64 個: 残った画素の色の分布 (RGB を各 4 段階に分けた区分の割合)。
    次の 4 個: 中央付近にある「目印の色」の割合 (アーチャーの髪のピンク、鎧の暗い鉄色、
               ガーゴイルなどの青、ナイトのひげや小屋のわらの黄色)。色の分布だけだと混ざる種類を分ける。
    最後の 3 個: 体の大きさ (残った画素の割合。全体、中央の帯、上半分と下半分の差)。
    """
    c = crop.astype(np.int16)
    b = bg.astype(np.int16)
    fg = np.abs(c - b).max(axis=2) > FG_DIFF
    csum, bsum = c.sum(axis=2), b.sum(axis=2)
    ratio = (csum + 1) / (bsum + 1)
    chroma = np.abs(c / (csum[..., None] + 1) - b / (bsum[..., None] + 1)).max(axis=2)
    fg &= ~((ratio > 0.45) & (ratio < 1.0) & (chroma < 0.04))       # 影
    q = c[fg] // 64
    hist = np.bincount(q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2], minlength=64).astype(np.float32)
    hist /= hist.sum() + 1e-6
    cc, f2 = c[10:80, 18:78], fg[10:80, 18:78]
    r, g, bl = cc[..., 0], cc[..., 1], cc[..., 2]
    cues = np.array([
        (f2 & (r > 170) & (bl > 110) & (g < 130) & (r - g > 60)).mean(),
        (f2 & (r < 95) & (g < 105) & (bl < 125) & (np.abs(r - bl) < 45)).mean(),
        (f2 & (bl > 150) & (r < 140) & (g < 190) & (bl - r > 40)).mean(),
        (f2 & (r > 190) & (g > 150) & (bl < 110)).mean(),
    ], dtype=np.float32)
    size = np.array([fg.mean(), fg[:, 28:68].mean(), fg[:52].mean() - fg[52:].mean()], dtype=np.float32)
    return np.concatenate([hist, CUE_WEIGHT * cues, SIZE_WEIGHT * size])


def _load_prototypes():
    path = Path(__file__).parent / "templates" / "units.npz"
    if not path.exists():
        return np.zeros((0, 71), np.float32), np.array([], dtype=str)
    data = np.load(path)
    return data["features"], data["labels"]


_PROTO_F, _PROTO_L = _load_prototypes()


LOOK_FLOOR = 0.02      # 識別器がその種類に 0 を付けても、これだけは残す (1 枚の見間違いで、その種類が消えないように)
CNN_MIN = 0.35         # 形の識別器の一番高い確からしさがこれ未満なら「分からない」(unknown) とする
NONE_MIN = 0.6         # 「コマではない」の確からしさがこれ以上なら、検出そのものを捨てる


def _load_net():
    """形で見分ける識別器 (templates/units_cnn.pt、tools/train_units.py が作る)。無ければ None で、色の見本で判定する。"""
    path = Path(__file__).parent / "templates" / "units_cnn.pt"
    if not path.exists():
        return None, []
    try:
        import torch
        from .unitnet import UnitNet
        saved = torch.load(path, map_location="cpu")
        nets = []
        for state in saved.get("states") or [saved["state"]]:     # 種を変えて学習した複数個 (判定は平均)
            net = UnitNet(len(saved["classes"]))
            net.load_state_dict(state)
            nets.append(net.eval())
        torch.set_num_threads(2)
        return nets, saved["classes"]
    except Exception:
        return None, []


_NET, _NET_CLASSES = _load_net()
CLASSES = list(_NET_CLASSES)        # 識別器が答える種類の並び ("none" = コマではない、を含む)


def classify_many(pairs):
    """[(切り出し, 背景), ...] をまとめて判定して、それぞれの {種類: 確からしさ} を返す。
    「コマではない」と判定したものは {"none": 1.0}。切り出しや背景が無いものは {"unknown": 1.0}。"""
    out = [{"unknown": 1.0} for _ in pairs]
    ok = [i for i, (c, b) in enumerate(pairs) if c is not None and b is not None]
    if not ok:
        return out
    if _NET is None:
        for i in ok:
            out[i] = _classify_by_color(*pairs[i])
        return out
    import torch
    from .unitnet import to_tensor
    with torch.no_grad():
        x = torch.stack([to_tensor(*pairs[i]) for i in ok])
        probs = torch.stack([torch.softmax(net(x), 1) for net in _NET]).mean(0).numpy()
    for i, p in zip(ok, probs):
        scores = {name: float(v) for name, v in zip(_NET_CLASSES, p) if v >= 0.03}
        none = scores.pop("none", 0.0)
        if none >= NONE_MIN:
            out[i] = {"none": 1.0}
        elif not scores or max(scores.values()) < CNN_MIN:
            out[i] = {"unknown": 1.0}
        else:
            total = sum(scores.values())
            out[i] = {k: v / total for k, v in scores.items()}
    return out


def classify_probs(pairs):
    """[(切り出し, 背景), ...] をまとめて判定して、識別器の生の出力 (種類 CLASSES の順の確からしさ、合計 1) を返す。
    切り出しや背景が無いもの、識別器が無いときは None。足切りも「分からない」への丸めもしない: 弱い答えは弱い証拠として、
    そのまま belief.py が重みを付けて使う。"""
    out = [None] * len(pairs)
    ok = [i for i, (c, b) in enumerate(pairs) if c is not None and b is not None]
    if not ok or _NET is None:
        return out
    import torch
    from .unitnet import to_tensor
    with torch.no_grad():
        x = torch.stack([to_tensor(*pairs[i]) for i in ok])
        probs = torch.stack([torch.softmax(net(x), 1) for net in _NET]).mean(0).numpy()
    for i, pr in zip(ok, probs):
        out[i] = pr
    return out


def classify_scores(crop, bg):
    """見た目だけから、種類ごとの確からしさ {種類: 0-1} を返す (合計 1)。分からなければ {"unknown": 1.0}。"""
    return classify_many([(crop, bg)])[0]


def _classify_by_color(crop, bg):
    """色の分布を見本 (units.npz) と比べる、以前の判定。形の識別器が無いときだけ使う。"""
    if crop is None or bg is None or len(_PROTO_F) == 0:
        return {"unknown": 1.0}
    dist = ((_PROTO_F - color_signature(crop, bg)) ** 2).sum(axis=1)
    nearest = np.argsort(dist)[:KNN]
    if dist[nearest[0]] > UNKNOWN_DIST:
        return {"unknown": 1.0}
    scores = {}
    for i in nearest:
        name = str(_PROTO_L[i])
        scores[name] = scores.get(name, 0.0) + 1.0 / (dist[i] + 0.005)     # 近い見本ほど重く数える
    total = sum(scores.values())
    return {k: v / total for k, v in scores.items()}


def classify(crop, bg):
    """ユニットの種類の名前を返す (この 1 枚の見た目だけで決める)。見本に近いものがなければ "unknown"。"""
    scores = classify_scores(crop, bg)
    return max(scores, key=scores.get)


# 敵キングタワーのレベル表示が出る場所 (タイル)。ここに「敵ユニット」が見えたら、それはタワーの表示
KING_BADGE_ROWS = 1
KING_BADGE_COLS = (7, 11)


CROWN_MIN = 0.3        # 敵プリンセスタワーの体力表示が出ているとみなす、王冠の場所の「金色」の割合の下限。
                       # 実測 (6 試合の保存画面): 表示が出ている間は 0.44〜0.46、タワーが壊れたあとは 0.0
DISPLAY_DX = (-26, 150)   # 体力表示 (王冠・数字・ゲージ) が占める四角。タワーの体力を読む範囲の左端・下端からの px
DISPLAY_DY = (-40, 0)     # 実測: 見間違い 92 件は dx 18〜60・dy -21〜-11 (王冠の右端、数字とゲージの重なり。体力の数字で左右にずれる)


BADGE_RED_MIN = 0.2    # 敵のレベル表示とみなす、四角の枠の辺で「レベル表示の深い赤」が占める割合の下限 (4 辺のうち 2 番目に少ない辺で見る)。
                       # 実測 (8 試合の保存画面): 本物は 0.35〜0.6 に集まり、0.2〜0.25 が谷。アリーナの飾り (星の旗、アーチ)、
                       # 攻撃を受けて光ったプリンセス、文字、炎、配置中の時計、四角からずれた位置の検出は 0.2 未満


def _badge_red(full_frame, x, y):
    """(x, y) を中心とする四角の枠の 4 辺 (上・下・左・右) のうち、敵のレベル表示の色 (深い赤。画面のどこでも同じ 1 色で
    描かれる) が 2 番目に少ない辺での割合 (1 辺は、味方の表示などに隠れていてよい)。本物のレベル表示は、数字のまわりを深い赤の枠がぐるりと囲んでいる。
    四角を探すときの「赤」は広く取ってあり、枠も全体の量でしか見ていないので、明るい赤 (光ったプリンセス、文字、炎) や、
    片側だけ赤い物 (アリーナの飾り)、四角からずれた位置も候補になる。それらをここで落とす。
    各辺は、角を除いた自分の区間だけで測る。角まで数えると、上下に並んだ 2 つのレベル表示の間 (上の表示の下の縁と、
    下の表示の上の縁が、左右の辺の角にも掛かる) が「4 辺とも赤い」ことになり、間に挟まった黄色い髪を数字とみなして、
    1 つの表示を 2 体に数える (実測 1 試合: 縦に重なった検出の 4 割。角を除くと、本物の 99% は 0.2 以上、偽物は 0.2 未満)。"""
    c = full_frame[y - 15:y + 15, x - 14:x + 14].astype(np.int16)
    if c.shape[:2] != (30, 28):
        return 0.0
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    deep = (g < 35) & (r > 100) & (r < 200) & (r - b > 20)
    return float(sorted((deep[:6, 7:-7].mean(), deep[-6:, 7:-7].mean(),
                         deep[6:-6, :7].mean(), deep[6:-6, -7:].mean()))[1])   # 1 辺は、手前の表示に隠れていてよい


def _tower_display(full_frame, x, y):
    """(x, y) の四角が、敵プリンセスタワーの体力表示の一部か。体力表示は決まった場所に「金色の王冠 → 数字 → ゲージ」の順で並び、
    王冠の右端や、数字とゲージの重なりが、赤い四角に数字が入ったレベル表示そっくりに見える (重なる場所は体力の数字で変わる)。
    王冠が決まった場所に見えている間、表示の四角の中にある「レベル表示」はユニットのものではない。
    タワーが壊れて王冠が消えたあとは、何も外さない (そこに立ったユニットを消さない)。"""
    from .towers import REGIONS
    for name in ("enemy_left", "enemy_right"):
        x0, _, _, y1 = REGIONS[name]
        if DISPLAY_DX[0] <= x - x0 <= DISPLAY_DX[1] and DISPLAY_DY[0] <= y - y1 <= DISPLAY_DY[1]:
            c = full_frame[y1 - 32:y1 + 8, x0 - 26:x0 + 18].astype(np.int16)
            gold = (c[..., 0] > 200) & (c[..., 1] > 160) & (c[..., 2] < 130)
            return float(gold.mean()) >= CROWN_MIN
    return False


def place(u, bar):
    """ユニット u ("x", "y" = レベル表示の中心) の、本体の中心 "bx"・足元のマス "tile"・"pos" を書き込む。
    bar は体力ゲージの長さ (px、出ていなければ 0)。ゲージが出ている間、レベル表示は本体の中心より左に寄っているので、
    レベル表示の真下を本体とみなすと、位置が最大 0.8 マス左にずれ、切り出しには本体が半分しか写らない。
    "bpos" はレベル表示の真下の位置 (ゲージの見落としがあっても続けて追えるよう、追跡が使う)。"""
    feet_y = u["y"] + BOX_H // 2 + FEET_DY
    u["bar"] = bar
    u["bx"] = levels.body_x(u["x"], bar)
    pos, bpos = pixel_to_pos(u["bx"], feet_y), pixel_to_pos(u["x"], feet_y)
    u["tile"] = list(pixel_to_tile(u["bx"], feet_y))
    u["pos"] = [round(pos[0], 2), round(pos[1], 2)]
    u["bpos"] = [round(bpos[0], 2), round(bpos[1], 2)]
    return u


SAME_PLACE = (12, 26)  # 2 つの検出の中心が、横にこれ以下・縦にこれ以下しか離れていなければ、同じ場所の取り合い (px)。
                       # 実測 (1 試合): 見間違いの二重検出は 横 ±10・縦 12〜26、本物どうしの最も近い重なりは 横 10・縦 28


def _one_per_place(units):
    """レベル表示は不透明な 1 枚の札なので、中心がほとんど重なる 2 枚が両方とも「枠で数字を囲んだ形」に見えることは無い。
    そう見えたら片方は見間違い (縦に並んだ 2 枚の表示の間に挟まった髪や体を、上下の表示の縁と合わせて 1 枚と数えたもの)。
    枠がよりはっきり囲んでいるほうだけ残す。"""
    drop = set()
    enemies = [u for u in units if "_frame" in u]
    for i, a in enumerate(enemies):
        for b in enemies[i + 1:]:
            if abs(a["x"] - b["x"]) <= SAME_PLACE[0] and abs(a["y"] - b["y"]) <= SAME_PLACE[1]:
                drop.add(id(a if a["_frame"] < b["_frame"] else b))
    for u in enemies:
        del u["_frame"]
    return [u for u in units if id(u) not in drop]


def find_units(full_frame, background=None, classify=True, settled=()):
    """ユニットの一覧を返す。background (Background) を渡すと敵の種類も判定する。各要素は
    {"side": "enemy" か "own", "type": 種類の名前 (敵のみ判定、自分は "unknown"),
     "x", "y": レベル表示の中心 (実画面座標), "bx": 本体の中心の x, "bar": 体力ゲージの長さ (px),
     "tile": [col, row] (足元の推定), "pos": [col, row] (足元の推定、小数つき)}。
    敵には "_scores" (この 1 枚の見た目だけでの、種類ごとの確からしさ) も付く。
    ここでの "type" は 1 枚の見た目だけの判定。EnemyTracker.update を通すと、追跡した結果で上書きされる。
    """
    red, blue, white, gold = (_integral(_half(m)) for m in _masks(full_frame[ARENA_Y0:ARENA_Y1]))
    units = []
    # 金色の数字は敵の四角だけで数える (自分の側まで広げると、敵キングタワーの飾りなどを自分のユニットと見間違える)
    for side, color, digits in (("enemy", red, gold), ("own", blue, white)):
        for x, y, score in _find_boxes(color, digits):
            cx, cy = x + BOX_W // 2, y + BOX_H // 2 + ARENA_Y0
            if score < 0 and levels.read(full_frame, cx, cy, side) is None and levels.read_gauge(full_frame, cx, cy, side) is None:
                continue        # 2 桁の候補は条件がゆるいので、実際に数字が読めたか、右に体力ゲージが続いているものだけ使う
                                # (呪文のもやや被弾の光で数字だけ読めない画面がある。実測 1 試合: 自分のレベル 10 の表示で 84 枚)
            u = {"side": side, "type": "unknown", "x": cx, "y": cy}
            place(u, levels.bar_length(full_frame, cx, cy, side))
            if side == "enemy" and u["tile"][1] <= KING_BADGE_ROWS and KING_BADGE_COLS[0] <= u["tile"][0] <= KING_BADGE_COLS[1]:
                continue        # 敵キングタワーのレベル表示 (赤い四角) をユニットと見間違えたもの
            if side == "enemy":
                u["_frame"] = _badge_red(full_frame, cx, cy)
                if u["_frame"] < BADGE_RED_MIN:
                    continue    # 深い赤の枠が数字を囲んでいない (光ったプリンセス、飾り、文字、炎、ずれた位置など)
            if side == "enemy" and _tower_display(full_frame, cx, cy):
                continue        # 敵プリンセスタワーの体力表示 (王冠・数字・ゲージ) の、ゲージの左端を四角と見間違えたもの
            if side == "own":
                level = levels.read(full_frame, cx, cy, "own")
                if level is None and levels.read_hp(full_frame, cx, cy, "own") is None:
                    continue    # 青い四角に見えても、レベルの数字も体力ゲージも読めないもの (氷のアリーナの飾りなど) は自分のユニットではない
                if level is not None:
                    u["level"] = level      # 自分のカードのレベルは分かっているので、どのカードの表示かを決める手がかりになる
            units.append(u)
    units = _one_per_place(units)
    if not classify:             # 位置だけ欲しいとき (リプレイから学習素材を集めるとき) は、種類の判定を省く
        return units
    # 敵はまとめて判定する (1 体ずつより速い)。「コマではない」と出たもの (エフェクトだけ、など) は捨てる
    # settled は、今回は見た目を判定しなくてよい敵のいる場所 [(col, row), ...]: 種類がもう確定している敵 (自信の無い
    # 個体にだけ計算を使う) と、ついさっき判定したばかりの敵 (EnemyTracker.rested)。そこにいる敵は "skip" の印を
    # 付けて返し、種類は追跡の側が持っているものを使う
    # 1 つの場所が判定を省かせるのは、いちばん近い 1 体だけ (確定した敵のすぐ隣に別の敵が来ても、そちらは判定する)
    seen = [u for u in units if u["side"] == "enemy"]
    near = sorted((max(abs(u["pos"][0] - c), abs(u["pos"][1] - r)), i, j)
                  for i, u in enumerate(seen) for j, (c, r) in enumerate(settled)
                  if abs(u["pos"][0] - c) <= SETTLED_DIST and abs(u["pos"][1] - r) <= SETTLED_DIST)
    used_u, used_s = set(), set()
    for _d, i, j in near:
        if i not in used_u and j not in used_s:
            used_u.add(i)
            used_s.add(j)
            seen[i]["skip"] = True
    enemies = [u for u in seen if not u.get("skip")]
    scores = classify_many([(unit_crop(full_frame, u["bx"], u["y"]),
                             background.crop(u["bx"], u["y"]) if background else None) for u in enemies])
    for u, sc in zip(enemies, scores):
        u["_scores"] = sc
        u["type"] = max(sc, key=sc.get)
    return [u for u in units if u.get("type") != "none"]


def _enemy_data():
    path = Path(__file__).parent / "enemydata.json"
    return json.loads(path.read_text()) if path.exists() else {}


ENEMY = _enemy_data()       # 種類ごとの速さ・飛行かどうか・1 枚で出る体数 (tools/build_carddata.py が作る)

# 橋が架かっている列 (小数つきのタイル座標)。川の上でここ以外にいるユニットは飛んでいる
BRIDGE_COLS = ((2.3, 4.7), (13.3, 15.7))
RIVER_ROWS = (15.4, 16.6)


class EnemyTracker:
    """敵ユニットを個体ごとに追いかけて、種類を「見た目 + 動き方」でまとめて決める。

    1 枚の見た目だけだと、向きや攻撃の動き、後ろに写り込んだ別のユニットで判定が揺れる。そこで
    - 同じ個体の判定を、見えている間ずっと足し合わせる (多数決)。別のユニットが真下に重なっているときの
      判定は、写り込みで間違えやすいので軽く数える
    - 測った速さが、その種類の速さ (enemydata.json) と合っているほど重く見る
    - 川の上 (橋以外) にいたことがあれば飛行ユニット。動かずに居続けるなら建物
    - 1 枚で 1 体しか出ない種類 (ジャイアントなど) が近くに何体もいることになったら、一番確かな 1 体だけ残す
    各ユニットに "id" (個体の番号)、"type" (まとめた判定)、"raw_type" (この 1 枚だけの判定)、
    "vel": [dcol, drow] (タイル / 秒。出たばかりで測れないときは付かない) を付ける。
    """

    RECHECK_GAP = 0.5       # 種類が確定している個体も、この間隔では見直す (確定が間違っていたら気付けるように)
    LOOK_GAP = 0.06         # 同じ個体の見た目を判定し直すまでの間隔 (秒)
    WINDOW = 0.5            # 速度は、この秒数だけ前の位置と比べて測る
    MAX_SPEED = 3.5         # これより速く動いたことになる対応は、別の個体とみなす (タイル / 秒)
    MATCH_SLACK = 0.6       # 対応を探すときの位置の誤差の許容 (タイル)
    LOST_SEC = 1.0          # 見えなくなってからこの秒数までは、近くに現れた表示をそのまま同じ個体とみなす (位置の続きだけで決める)
    HIDDEN_KEEP = 6.0       # 見えなくなった個体を、「隠れているだけ」として覚えておく秒数。ユニットは倒されるまで居なくならないので、
                            # 本当は「倒された」と分かるまで覚えておくべきもの。倒れたことの確認がまだ無いので、いまは時間で切っている
                            # (実測 1 試合: 隠れていた時間は最長 3.4 秒)
    FRESH_SEC = 0.25        # 新しく現れた表示は、この秒数見え続けてから個体として扱う ("fresh" の印が付いている間は、まだ個体ではない)。
                            # 1〜5 枚だけ映る見間違い (タワーが撃つ瞬間の光など) を個体にしない。出たばかりのユニットは 1 秒動けないので、遅れは害にならない
    FRESH_SHARE = 0.6       # その間、届いた画面のうちこの割合以上で見えていること
    WALK = 1.0              # 隠れている間に動ける速さの下限 (タイル / 秒)。測った速さがこれより遅くても (立ち止まっていても)、ここまでは動けるとみなす
    REACH_SLACK = 1.0       # 隠れていた個体が現れた場所の、位置の誤差の許容 (タイル)
    FILL_SAME = 3           # 体力ゲージの残っている分の長さの、読み取りのぶれ (px。実測 ±0.02 × 長さ)
    BAR_SAME = 8            # 体力ゲージの長さ (種類で決まっていて変わらない) の、読み取りのぶれ (px)。これを超えて違えば別の個体
    BURST_SEC = 0.5         # 表示が消えてからこの秒数のうちに、体の位置でしぶきが上がれば「倒されたらしい」(実測: 倒れた 34 体のうち 29 体が 0.1 秒以内、残りも 0.4 秒以内)
    BURST_MIN = 0.08        # しぶきが上がったとみなす、しぶきの色の割合の増え方 (実測: 倒れた個体は 0.08〜0.89。しぶきの無い消え方は 0.04 以下)
    BURST_FRAMES = 3        # しぶきの色が、この枚数続けて見えたら「しぶきが上がった」
    CALM_FRAMES = 10        # 「しぶきの無いときの値」は、見えていた最後のこの枚数のうち、いちばん低い値
    DEATH_WAIT = 1.0        # しぶきが上がってから、この秒数のうちに戻ってこなければ、倒されたと決める (実測: しぶきに隠れて戻るまで最長 0.67 秒 + 見え続ける確認 0.25 秒)
    SEEK_SLACK = 0.5        # 見えない個体のゲージを探す範囲の、位置の誤差の許容 (タイル)
    SEEK_TAKEN = (20, 12)   # 見つかっている表示から、横・縦にこの px 以内のゲージは、その表示のもの
    OVERLAP_WEIGHT = 0.3    # 真下に別のユニットが重なっているときの判定の重み
    OVERLAP_DX, OVERLAP_DY = 75, 170    # 「真下に重なっている」とみなす範囲 (px)
    MOVING = 0.3            # これより速いときだけ、速さの見本に数える (立ち止まって攻撃中は数えない)
    SPEED_SIGMA = 0.5       # 速さの合い方の甘さ (タイル / 秒)
    SPEED_MIN_SAMPLES = 4
    FLY_FACTOR = 0.1        # 飛んでいた個体に対する、地上の種類の確からしさの倍率
    BUILDING_SEC = 4.0      # これだけ動かずに居続けたら建物らしいとみなす
    BUILDING_MOVE = 0.5     # 「動いていない」の範囲 (タイル)
    UNKNOWN_SHARE = 0.6     # 判定のうち「見本に無い」がこの割合を超えたら unknown
    CROWD_DIST = 3.0        # 1 体しか出ない種類は、この距離以内に 1 体まで (タイル)

    def __init__(self):
        self._tracks = {}
        self._next_id = 1

    def update(self, now, enemies, others=()):
        """enemies (find_units の敵) を追跡して、種類と速度を書き込んで返す。
        others は自分のユニットなど、敵の判定に写り込みうる他のユニット。"""
        self._associate(now, enemies)
        self._confirm(now, enemies)
        boxes = [(u.get("bx", u["x"]), u["y"]) for u in list(enemies) + list(others)]
        for u in enemies:
            t = self._tracks[u["id"]]
            if u.pop("skip", False):                      # 種類が確定していて、今回は見た目を判定していない個体
                u["raw_type"] = u["type"]
                u["age"] = round(now - t["born"], 2)
                self._observe_motion(now, t, u)
                continue
            scores = u.pop("_scores", None) or {u["type"]: 1.0}
            t["looked"] = now
            u["raw_type"] = max(scores, key=scores.get)
            u["age"] = round(now - self._tracks[u["id"]]["born"], 2)     # この個体を見つけてからの秒数
            overlapped = self._overlapped(u, boxes)
            weight = self.OVERLAP_WEIGHT if overlapped else 1.0
            for name, score in scores.items():
                t["votes"][name] = t["votes"].get(name, 0.0) + weight * score
            self._observe_motion(now, t, u)
        ranked = {u["id"]: self._ranked(self._tracks[u["id"]], now) for u in enemies}
        for u in enemies:
            u["type"] = ranked[u["id"]][0][0]
        self._limit_singletons(enemies, ranked)
        self._forget(now)
        return enemies

    def _overlapped(self, u, boxes):
        """真下に別のユニットが重なっているか (切り出しに、そのユニットが写り込む)。"""
        bx = u.get("bx", u["x"])
        return any(abs(x - bx) < self.OVERLAP_DX and 20 < y - u["y"] < self.OVERLAP_DY for x, y in boxes)

    def associate(self, now, enemies, others=()):
        """追跡だけを行う (見た目の判定はしない): 個体の番号 "id"、見つけてからの秒数 "age"、速度 "vel"、
        真下に別のユニットが重なっているか "overlapped" を書き込んで返す。種類は belief.py が決める。"""
        self._associate(now, enemies)
        self._confirm(now, enemies)
        boxes = [(u.get("bx", u["x"]), u["y"]) for u in list(enemies) + list(others)]
        for u in enemies:
            t = self._tracks[u["id"]]
            u["age"] = round(now - t["born"], 2)
            u["overlapped"] = self._overlapped(u, boxes)
            self._observe_motion(now, t, u)
        self._forget(now)
        return enemies

    def _forget(self, now):
        """個体でなかった表示 (見え続けなかったもの) はすぐ捨てる。個体は、隠れているものとして HIDDEN_KEEP 秒まで覚えておく。"""
        for tid in [tid for tid, t in self._tracks.items()
                    if now - t["seen"] > (self.FRESH_SEC if t.get("fresh") else self.HIDDEN_KEEP)]:
            del self._tracks[tid]

    def _confirm(self, now, enemies):
        """新しく現れた表示が、個体かどうかを決める。見え続けた表示だけが個体になる。そのとき、
        - 隠れている個体 (LOST_SEC より長く見えていない) の続きとして説明できるなら、その個体として続ける (番号・種類の手がかりを引き継ぐ)。
          説明できる = 歩いて届く場所に現れた、かつ体力ゲージが矛盾しない (ゲージの長さは個体ごとに変わらない。
          ゲージは一度出たら消えないので、ゲージの出ていた個体が、ゲージ無しで現れることは無い)
        - そうでなければ、新しく出たユニット
        決まるまでの間は "fresh" の印を付けて返す。"""
        for t in self._tracks.values():
            if t.get("fresh"):
                t["updates"] += 1
        for u in enemies:
            t = self._tracks[u["id"]]
            if not t.get("fresh"):
                continue
            t["shown"] += 1
            t["bars"].append(u.get("bar", 0))
            if u.get("gauge") and u["gauge"][1]:
                t["fills"].append(u["gauge"][0])
            if now - t["born"] < self.FRESH_SEC or t["shown"] < self.FRESH_SHARE * t["updates"]:
                u["fresh"] = True
                continue
            with_bar = sorted(b for b in t["bars"] if b)
            bar = with_bar[len(with_bar) // 2] if 2 * len(with_bar) >= len(t["bars"]) else 0
            fills = sorted(t["fills"])
            old = self._hidden(now, u, bar, fills[len(fills) // 2] if fills else None)
            for key in ("fresh", "updates", "shown", "bars", "fills"):
                del t[key]
            if old is not None:
                keep = self._tracks[old]
                for key in ("pos", "bpos", "history", "vel", "bar", "seen", "fill", "px") + (() if "len" in keep else ("len", "lens")):
                    if key in t:
                        keep[key] = t[key]
                keep["rejoined"] = keep.get("rejoined", 0) + 1
                del self._tracks[u["id"]]
                u["id"] = old

    def _hidden(self, now, u, bar, fill):
        """表示 u (体力ゲージの長さ bar。出ていなければ 0。fill は残っている分の長さ、読めていなければ None) が続きになりうる、
        隠れている個体の番号。無ければ None。体力は増えないので、隠れる前より残りが多い表示は、その個体の続きではない
        (倒された個体のいた場所に、次のユニットが出てきたときに、同じ個体とみなさないため)。"""
        best = None
        for tid, t in self._tracks.items():
            dt = now - t["seen"]
            if t.get("fresh") or (dt <= self.LOST_SEC and "burst" not in t):
                continue
            had = t.get("len", 0)                   # 最後の 1 枚の読み取り ("bar") ではなく、覚えてある長さで比べる (最後の 1 枚は読み落としのことがある)
            if had and (not bar or abs(had - bar) > self.BAR_SAME):
                continue
            if fill is not None and "fill" in t and fill > t["fill"] + self.FILL_SAME:
                continue
            speed = min(max((t["vel"][0] ** 2 + t["vel"][1] ** 2) ** 0.5, self.WALK), self.MAX_SPEED)
            d = ((u["pos"][0] - t["pos"][0]) ** 2 + (u["pos"][1] - t["pos"][1]) ** 2) ** 0.5
            if "bpos" in u and "bpos" in t:
                d = min(d, ((u["bpos"][0] - t["bpos"][0]) ** 2 + (u["bpos"][1] - t["bpos"][1]) ** 2) ** 0.5)
            if d <= speed * dt + self.REACH_SLACK and (best is None or d < best[0]):
                best = (d, tid)
        return best[1] if best else None

    def deaths(self, now, splash):
        """倒された個体を決めて、追跡から外す。[{"id", "at": しぶきが上がった時刻, "pos"}, ...] を返す。
        人は、ユニットが消えた場所でエリクサーのしぶきが上がるのを見て「倒された」と分かる。ここでも同じ:
        表示もゲージも見えなくなった直後 (BURST_SEC 以内) に、体の位置でしぶきの色が増えたら、その個体は「倒されたらしい」。
        ただし、隣で倒れた個体のしぶきや、カードを出したときの表示が、生きている個体に重なって表示を隠すこともある
        (実測 1 試合: しぶきが重なったあと戻ってきた個体が 15 回のうち 9 回)。そこで、
        - 「倒されたらしい」個体は、近くの表示を位置だけでは引き継がない (倒された個体の番号を、隣の個体や次のユニットが
          引き継ぐのを防ぐ)。その個体のゲージが見つかるか (seek)、ゲージの矛盾しない表示が見え続ければ (_confirm)、生きていたと分かる
        - DEATH_WAIT 秒たっても戻らなければ、倒されたと決める
        splash(x, y, bar) は levels.splash (その場所のしぶきの色の割合)。update と seek のあとに、毎回呼ぶ。"""
        dead = []
        for tid, t in list(self._tracks.items()):
            if t.get("fresh") or "px" not in t:
                continue
            if t["seen"] >= now:                    # 見えている: しぶきの無いときの値を覚えておく
                t["calm"] = (t.get("calm", []) + [splash(*t["px"], t.get("len", 0))])[-self.CALM_FRAMES:]
                t.pop("burst", None)
                t.pop("splashes", None)
            elif "burst" in t:
                if now - t["burst"] > self.DEATH_WAIT:
                    dead.append({"id": tid, "at": t["burst"], "pos": list(t["pos"])})
                    del self._tracks[tid]
            elif now - t["seen"] <= self.BURST_SEC and "calm" in t:
                # しぶきは 0.3 秒以上続く。1 枚だけの光 (カードを出した瞬間の演出など) は数えない
                if splash(*t["px"], t.get("len", 0)) - min(t["calm"]) >= self.BURST_MIN:
                    t["splashes"] = t.get("splashes", 0) + 1
                    if t["splashes"] >= self.BURST_FRAMES:
                        t["burst"] = now
                else:
                    t["splashes"] = 0
        return dead

    def held(self):
        """いま覚えている個体の番号 (見えているもの + 隠れているだけのもの)。倒されたと決まった個体、忘れた個体は入らない。"""
        return [tid for tid, t in self._tracks.items() if not t.get("fresh")]

    def dying(self):
        """しぶきが上がって「倒されたらしい」個体の番号 (まだ決まってはいない)。"""
        return [tid for tid, t in self._tracks.items() if "burst" in t]

    def seek(self, now, side, shown, find):
        """この画面で表示が見つからなかった個体を、体力ゲージで探す。人は、レベル表示が呪文のもやや他の表示で見えなくても、
        「さっきまでそこにいた、あの長さのゲージ」が見えていれば見失わない。
        find(x0, y0, x1, y1) は、その範囲にあるゲージ (levels.gauges の値) を返す。shown は、この画面で見つかった表示ぜんぶ。
        その個体のゲージとみなす条件: 動いて届く範囲にある、長さが同じ、残りが増えていない、見つかっている表示のゲージではない。
        見つけた個体は、位置と見えた時刻を更新して、表示と同じ形 ("id", "x", "y", "pos", "gauge", "sought": True) で返す。"""
        out, taken = [], [(u["x"], u["y"]) for u in shown]
        for tid, t in self._tracks.items():
            if t.get("fresh") or t["seen"] >= now or "len" not in t or "fill" not in t or "px" not in t:
                continue
            dt = now - t["seen"]
            if dt > self.LOST_SEC:
                continue        # 見えなくなって時間がたった個体は、ここでは探さない。探す範囲が広がるほど、短いゲージ (小さいコマの 35 px 前後) は
                                # 別の物に当たる (実測 1 試合: 1 秒より後に見つけた 8 枚は、どれも 100 px 以上離れた別の物)。そういう個体が
                                # また現れたかどうかは、表示が見え続けてから決める (_confirm)
            reach = min(max((t["vel"][0] ** 2 + t["vel"][1] ** 2) ** 0.5, self.WALK), self.MAX_SPEED) * dt + self.SEEK_SLACK
            x, y = t["px"]
            best = None
            for gx, gy, fill, total in find(x - reach * TILE_W, y - reach * TILE_H, x + reach * TILE_W, y + reach * TILE_H):
                if abs(total - t["len"]) > self.BAR_SAME or fill > t["fill"] + self.FILL_SAME:
                    continue
                if any(abs(gx - a) <= self.SEEK_TAKEN[0] and abs(gy - b) <= self.SEEK_TAKEN[1] for a, b in taken):
                    continue
                d = (gx - x) ** 2 + (gy - y) ** 2
                if best is None or d < best[0]:
                    best = (d, gx, gy, fill, total)
            if best is None:
                continue
            taken.append(best[1:3])
            u = place({"side": side, "type": "unknown", "x": best[1], "y": best[2], "id": tid,
                       "gauge": (best[3], best[4]), "sought": True}, t["len"])
            self._observe_motion(now, t, u)
            out.append(u)
        return out

    def observe_look(self, now, u, probs, tau):
        """個体 u の見た目を 1 回判定した結果 (classify_probs の出力) を、証拠として足す。
        証拠は「その種類なら、この見た目になる確からしさ」の対数の合計。強く言い切った 1 枚は大きく、迷った 1 枚は
        ほとんど動かさない (足切りや多数決はしない)。
        続けて見た画面はほとんど同じ絵なので、前に見てからの時間が短いほど軽く数える (tau 秒あけば 1 枚ぶん)。
        真下に別のユニットが重なっているときの判定は、別の束 ("look_ov") に分けておく (重みは belief.py が別に持つ)。"""
        t = self._tracks[u["id"]]
        w = 1.0 if not t["looks"] else min(1.0, (now - t.get("looked", now)) / max(tau, 1e-6))
        t["looked"] = now
        t["looks"] += 1
        key = "look_ov" if u.get("overlapped") else "look"
        add = w * np.log(np.maximum(probs, LOOK_FLOOR))
        t["ev"][key] = add if key not in t["ev"] else t["ev"][key] + add
        t["evw"][key] = t["evw"].get(key, 0.0) + w
        t["last"] = probs

    def rested(self, now, frozen=()):
        """今回は見た目を判定しなくてよい個体の、今いるはずの場所 [(col, row), ...]。
        - frozen: 種類が確定している個体の番号。これらは RECHECK_GAP おきにだけ見直す
        - 前に判定してから LOOK_GAP 秒たっていない個体。同じ個体の続いた画面はほとんど同じ絵なので、判定し直しても
          情報は増えない。見た目の手がかりの重み (belief.py) は、1 周 0.07 秒だった頃の「1 枚あたり」で決めてあるので、
          その間隔を保つ。周回が速くなっても、判定の回数 (= 計算) も、種類の決まり方も変わらない"""
        return [(t["pos"][0] + t["vel"][0] * (now - t["seen"]), t["pos"][1] + t["vel"][1] * (now - t["seen"]))
                for i, t in self._tracks.items()
                if now - t.get("looked", -9.0) < (self.RECHECK_GAP if i in frozen else self.LOOK_GAP)]

    def _associate(self, now, enemies):
        """今の敵を、覚えている個体に近い順に 1 対 1 で対応づける。対応が無ければ新しい個体。"""
        pairs = []
        for i, u in enumerate(enemies):
            for tid, t in self._tracks.items():
                if now - t["seen"] > self.LOST_SEC or "burst" in t:
                    continue                    # 隠れている個体、しぶきが上がった個体。続きかどうかは、現れた表示が見え続けてから決める (_confirm)
                dt = max(now - t["seen"], 0.02)
                mx, my = t["vel"][0] * dt, t["vel"][1] * dt                               # この間に動いたはずの量
                d = ((u["pos"][0] - t["pos"][0] - mx) ** 2 + (u["pos"][1] - t["pos"][1] - my) ** 2) ** 0.5
                # 体力ゲージが出た瞬間・見落とした瞬間は、本体の位置かレベル表示の位置のどちらかが飛ぶ。
                # もう一方は続いているので、近いほうで対応づける
                if "bpos" in u and "bpos" in t:
                    db = ((u["bpos"][0] - t["bpos"][0] - mx) ** 2 + (u["bpos"][1] - t["bpos"][1] - my) ** 2) ** 0.5
                    u.setdefault("_db", {})[tid] = db
                    d = min(d, db)
                if d <= self.MAX_SPEED * dt + self.MATCH_SLACK:
                    pairs.append((d, i, tid))
        used_u, used_t = set(), set()
        for d, i, tid in sorted(pairs):
            if i in used_u or tid in used_t:
                continue
            used_u.add(i)
            used_t.add(tid)
            enemies[i]["id"] = tid
            self._keep_bar(enemies[i], self._tracks[tid], enemies[i].pop("_db", {}).get(tid))
        for i, u in enumerate(enemies):
            u.pop("_db", None)
            if i not in used_u:
                u["id"] = self._next_id
                self._tracks[u["id"]] = {"born": now, "seen": now, "pos": list(u["pos"]), "vel": [0.0, 0.0],
                                         "start": list(u["pos"]), "moved": 0.0, "history": [],
                                         "votes": {}, "speeds": [], "river": 0, "bar": u.get("bar", 0),
                                         "ev": {}, "evw": {}, "looks": 0,
                                         "fresh": True, "updates": 0, "shown": 0, "bars": [], "fills": []}
                self._next_id += 1

    def _keep_bar(self, u, t, badge_jump):
        """体力ゲージを 1 枚だけ見落とした画面 (殴られて白く光った、他の表示が重なった) で、位置が飛ばないようにする。
        ゲージは一度出たら消えない (回復で満タンに戻るとき以外)。前の画面でゲージが出ていて、レベル表示が同じ場所に
        あるのにゲージが読めなかったなら、ゲージは出たままとみなして、覚えてある長さで本体の位置を出す。"""
        if "bar" not in u:
            return
        if u["bar"]:                                # ゲージの長さは個体ごとに変わらない。読めた長さを残して、その真ん中を「この個体の長さ」とする
            t["lens"] = (t.get("lens", []) + [u["bar"]])[-15:]
            t["len"] = sorted(t["lens"])[len(t["lens"]) // 2]
        if not u["bar"] and t.get("bar") and badge_jump is not None and badge_jump <= self.MATCH_SLACK / 2:
            place(u, t["bar"])
        t["bar"] = u["bar"]

    def _observe_motion(self, now, t, u):
        pos = u["pos"]
        past = None
        for when, p in t["history"]:
            if now - when >= self.WINDOW:
                past = (when, p)                # WINDOW 以上前のうち一番新しい位置
        if past:
            dt = now - past[0]
            vel = ((pos[0] - past[1][0]) / dt, (pos[1] - past[1][1]) / dt)
            speed = (vel[0] ** 2 + vel[1] ** 2) ** 0.5
            if speed <= self.MAX_SPEED:
                t["vel"] = [vel[0], vel[1]]
                u["vel"] = [round(vel[0], 2), round(vel[1], 2)]
                if speed > self.MOVING:
                    t["speeds"] = (t["speeds"] + [speed])[-40:]
        t["moved"] = max(t["moved"], ((pos[0] - t["start"][0]) ** 2 + (pos[1] - t["start"][1]) ** 2) ** 0.5)
        on_bridge = any(a <= pos[0] <= b for a, b in BRIDGE_COLS)
        if RIVER_ROWS[0] < pos[1] < RIVER_ROWS[1] and not on_bridge:
            t["river"] += 1
        t["history"] = [(when, p) for when, p in t["history"] if now - when <= 2 * self.WINDOW + 0.5]
        t["history"].append((now, list(pos)))
        t["pos"], t["seen"] = list(pos), now
        if "bpos" in u:
            t["bpos"] = list(u["bpos"])
        t["px"] = (u["x"], u["y"])                  # レベル表示の中心 (実画面座標)。見えない間、ゲージを探す場所の中心にする
        if u.get("gauge") and u["gauge"][1]:    # 右端まで読めたゲージだけ (ゲージの無い表示でも、右隣の数 px が「残り」に見えることがある)
            t["fill"] = u["gauge"][0]           # 体力ゲージの残っている分の長さ (px)。隠れたあと、続きかどうかを決めるのに使う

    def _ranked(self, t, now):
        """個体の種類の候補を、確からしい順に [(種類, 点数), ...] で返す。"""
        votes = t["votes"]
        total = sum(votes.values())
        known = {k: v for k, v in votes.items() if k != "unknown"}
        if not known or votes.get("unknown", 0.0) > self.UNKNOWN_SHARE * total:
            return [("unknown", 1.0)]
        speeds = sorted(t["speeds"])
        speed = speeds[len(speeds) // 2] if len(speeds) >= self.SPEED_MIN_SAMPLES else None
        still = now - t["born"] >= self.BUILDING_SEC and t["moved"] < self.BUILDING_MOVE and t["start"][1] < 15
        scored = []
        for name, score in known.items():
            data = ENEMY.get(name, {})
            building = data.get("speed", 1.0) == 0
            if speed is not None and not building:
                off = (speed - data.get("speed", 1.0)) / self.SPEED_SIGMA
                score *= max(float(np.exp(-0.5 * off * off)), 0.15)
            if t["river"] >= 2 and not data.get("flying", False):
                score *= self.FLY_FACTOR
            if building:
                score *= 3.0 if still else (0.05 if t["moved"] > 0.6 else 1.0)    # 建物は動かない
            scored.append((name, score))
        scored.sort(key=lambda kv: -kv[1])
        return scored + [("unknown", 0.0)]

    def _limit_singletons(self, enemies, ranked):
        """1 枚で 1 体しか出ない種類が近くに何体もいたら、一番確かな 1 体だけ残して、他は次の候補にする。"""
        for _ in range(3):
            changed = False
            for name in {u["type"] for u in enemies}:
                data = ENEMY.get(name, {})
                if name == "unknown" or data.get("count", 1) != 1 or data.get("speed", 1.0) == 0:
                    continue
                same = sorted((u for u in enemies if u["type"] == name), key=lambda u: -ranked[u["id"]][0][1])
                kept = []
                for u in same:
                    if any(((u["pos"][0] - k["pos"][0]) ** 2 + (u["pos"][1] - k["pos"][1]) ** 2) ** 0.5
                           < self.CROWD_DIST for k in kept):
                        ranked[u["id"]] = ranked[u["id"]][1:] or [("unknown", 0.0)]
                        u["type"] = ranked[u["id"]][0][0]
                        changed = True
                    else:
                        kept.append(u)
            if not changed:
                break
