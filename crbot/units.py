"""アリーナ上のユニットを、頭上に出るレベル表示 (色付きの四角に白い数字) から見つける。

実画面の解像度のフレーム (cap.full_frame()) を渡す。
- 敵ユニット: 赤い四角が常に出る
- 自分のユニット: 青い四角が出るのはダメージを受けてから (無傷の間は出ない)
"""
from pathlib import Path

import numpy as np

from .controller import ARENA_LEFT, COLS, RIVER_Y, ROWS, TILE_H, TILE_W

# 探す範囲 (実画面座標)。上は相手の名前表示、下は手札なので除く
ARENA_Y0, ARENA_Y1 = 180, 1800

# レベル表示の四角の大きさ (px)。外枠と、その中の数字が入る部分
BOX_W, BOX_H = 28, 30
INNER_W, INNER_H = 14, 18
INNER_DX, INNER_DY = (BOX_W - INNER_W) // 2, (BOX_H - INNER_H) // 2

RING_MIN = 0.72        # 外枠 (数字部分を除く) のうち四角の色が占める割合の下限
DIGIT_MIN = 0.18       # 数字部分のうち白が占める割合の下限
DIGIT_MAX = 0.75
NEAR = 16              # これより近い候補は同じ四角とみなす (px)

FEET_DY = 75           # 四角の下端から、ユニットの足元までのおおよその距離 (px)

# 種類の判定: 四角の真下を切り出し、色の分布を見本 (templates/units.npz) と比べる
CROP_W, CROP_H = 96, 104
KNN = 5                # 近い見本をこの数だけ見て多数決
UNKNOWN_DIST = 0.035   # 一番近い見本でもこれより遠ければ "unknown"


def _masks(img):
    r, g, b = (img[..., i].astype(np.int16) for i in range(3))
    red = (g < 60) & (r > 60) & (r - b > 20)
    blue = (b > 95) & (r < 125) & (b - r > 55) & (g > 60)
    white = np.minimum(np.minimum(r, g), b) > 200
    return red, blue, white


def _box_sums(mask, w, h):
    """各位置を左上とする w x h の範囲に含まれる True の数。"""
    ii = np.zeros((mask.shape[0] + 1, mask.shape[1] + 1), np.int32)
    ii[1:, 1:] = mask.cumsum(axis=0).cumsum(axis=1)
    return ii[h:, w:] - ii[:-h, w:] - ii[h:, :-w] + ii[:-h, :-w]


def _find_boxes(color, white):
    """四角の左上座標 (x, y) とスコアの一覧。"""
    outer = _box_sums(color, BOX_W, BOX_H)
    inner_color = _box_sums(color, INNER_W, INNER_H)[INNER_DY:, INNER_DX:]
    inner_white = _box_sums(white, INNER_W, INNER_H)[INNER_DY:, INNER_DX:]
    h, w = outer.shape
    inner_color, inner_white = inner_color[:h, :w], inner_white[:h, :w]
    ring = (outer - inner_color) / (BOX_W * BOX_H - INNER_W * INNER_H)
    digit = inner_white / (INNER_W * INNER_H)
    ok = (ring >= RING_MIN) & (digit >= DIGIT_MIN) & (digit <= DIGIT_MAX)
    ys, xs = np.nonzero(ok)
    order = np.argsort(-ring[ys, xs])
    found = []
    for i in order:
        x, y = int(xs[i]), int(ys[i])
        if all(abs(x - fx) >= NEAR or abs(y - fy) >= NEAR for fx, fy, _ in found):
            found.append((x, y, float(ring[y, x])))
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
    """レベル表示の中心 (x, y) の真下、ユニット本体が写る範囲を切り出す。画面からはみ出すなら None。"""
    x0, y0 = x - CROP_W // 2, y + 12
    if x0 < 0 or y0 < 0 or x0 + CROP_W > full_frame.shape[1] or y0 + CROP_H > full_frame.shape[0]:
        return None
    return full_frame[y0:y0 + CROP_H, x0:x0 + CROP_W]


CUE_WEIGHT = 0.6       # 色の分布に対して、下の「目印の色」の割合をどれだけ重く見るか


def color_signature(crop):
    """ユニットの見た目を表す数値の並び。

    前半 64 個: 芝の緑を除いた画素の色の分布 (RGB を各 4 段階に分けた区分の割合)。
    後半 4 個: 中央付近にある「目印の色」の割合 (アーチャーの髪のピンク、鎧の暗い鉄色、
               ガーゴイルなどの青、ナイトのひげや小屋のわらの黄色)。色の分布だけだと混ざる種類を分ける。
    """
    a = crop.reshape(-1, 3).astype(np.int16)
    r, g, b = a[:, 0], a[:, 1], a[:, 2]
    grass = (g > r + 15) & (g > b + 40) & (g > 120)
    q = a[~grass] // 64
    hist = np.bincount(q[:, 0] * 16 + q[:, 1] * 4 + q[:, 2], minlength=64).astype(np.float32)
    hist /= hist.sum() + 1e-6
    c = crop[10:80, 18:78].reshape(-1, 3).astype(np.int16)
    r, g, b = c[:, 0], c[:, 1], c[:, 2]
    cues = np.array([
        ((r > 170) & (b > 110) & (g < 130) & (r - g > 60)).mean(),
        ((r < 95) & (g < 105) & (b < 125) & (np.abs(r - b) < 45)).mean(),
        ((b > 150) & (r < 140) & (g < 190) & (b - r > 40)).mean(),
        ((r > 190) & (g > 150) & (b < 110)).mean(),
    ], dtype=np.float32)
    return np.concatenate([hist, CUE_WEIGHT * cues])


def _load_prototypes():
    path = Path(__file__).parent / "templates" / "units.npz"
    if not path.exists():
        return np.zeros((0, 68), np.float32), np.array([], dtype=str)
    data = np.load(path)
    return data["features"], data["labels"]


_PROTO_F, _PROTO_L = _load_prototypes()


def classify(crop):
    """ユニットの種類の名前を返す。見本に近いものがなければ "unknown"。"""
    if crop is None or len(_PROTO_F) == 0:
        return "unknown"
    dist = ((_PROTO_F - color_signature(crop)) ** 2).sum(axis=1)
    nearest = np.argsort(dist)[:KNN]
    if dist[nearest[0]] > UNKNOWN_DIST:
        return "unknown"
    names, counts = np.unique(_PROTO_L[nearest], return_counts=True)
    return str(names[counts.argmax()])


def find_units(full_frame):
    """ユニットの一覧を返す。各要素は
    {"side": "enemy" か "own", "type": 種類の名前 (敵のみ判定、自分は "unknown"),
     "x", "y": レベル表示の中心 (実画面座標), "tile": [col, row] (足元の推定),
     "pos": [col, row] (足元の推定、小数つき)}。
    """
    red, blue, white = _masks(full_frame[ARENA_Y0:ARENA_Y1])
    units = []
    for side, color in (("enemy", red), ("own", blue)):
        for x, y, _ in _find_boxes(color, white):
            cx, cy = x + BOX_W // 2, y + BOX_H // 2 + ARENA_Y0
            kind = classify(unit_crop(full_frame, cx, cy)) if side == "enemy" else "unknown"
            feet_y = cy + BOX_H // 2 + FEET_DY
            pos = pixel_to_pos(cx, feet_y)
            units.append({"side": side, "type": kind, "x": cx, "y": cy,
                          "tile": list(pixel_to_tile(cx, feet_y)),
                          "pos": [round(pos[0], 2), round(pos[1], 2)]})
    return units


class EnemyTracker:
    """敵ユニットの速度を測る。少し前のフレームで一番近くにいた同じ種類の敵を「同じ個体」とみなし、
    その間に動いた距離から速度 (タイル / 秒) を出して、各ユニットに "vel": [dcol, drow] を付ける。
    対応する個体が見つからない (出たばかり) ときは "vel" を付けない。
    """

    WINDOW = 0.5        # この秒数だけ前の位置と比べる
    MAX_SPEED = 3.5     # これより速い対応は別の個体とみなす (タイル / 秒)

    def __init__(self):
        self._history = []      # [(時刻, [(種類, col, row), ...]), ...]

    def update(self, now, enemies):
        past = None
        for t, snapshot in self._history:
            if now - t >= self.WINDOW:
                past = (t, snapshot)        # WINDOW 以上前のうち一番新しいもの
        if past:
            t, snapshot = past
            dt = now - t
            for u in enemies:
                same = [(c, r) for kind, c, r in snapshot if kind == u["type"]]
                if not same:
                    continue
                c, r = min(same, key=lambda p: (p[0] - u["pos"][0]) ** 2 + (p[1] - u["pos"][1]) ** 2)
                vel = ((u["pos"][0] - c) / dt, (u["pos"][1] - r) / dt)
                if (vel[0] ** 2 + vel[1] ** 2) ** 0.5 <= self.MAX_SPEED:
                    u["vel"] = [round(vel[0], 2), round(vel[1], 2)]
        self._history.append((now, [(u["type"], u["pos"][0], u["pos"][1]) for u in enemies]))
        self._history = [(t, s) for t, s in self._history if now - t <= 2 * self.WINDOW + 0.5]
        return enemies
