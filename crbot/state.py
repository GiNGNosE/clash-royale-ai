"""フレームから対戦の状態を読み取る。座標はすべて実画面 (1080x2340) 基準で書き、SCALE で縮める。"""
import numpy as np

from .capture import SCALE

# エリクサーバー: 紫の部分は 1 目盛り単位で伸び縮みする (次の 1 個が溜まる途中経過は薄い紺色で出る)
ELIXIR_X0 = 296      # 目盛り 0 の左端
ELIXIR_X1 = 1040     # 目盛り 10 の右端
PANEL_POINT = (1060, 2292)   # バーの右外側。対戦中はここが手札パネルの青になる
DROP_POINT = (254, 2300)     # バーの左にある、エリクサーのしずくのアイコン。対戦中は常に紫
ELIXIR_Y0, ELIXIR_Y1 = 2288, 2298   # バーの下半分の濃い紫 (上半分は光沢で白っぽく、その下には「最大:10」の文字)


def _is_elixir_purple(px):
    r, g, b = (px[..., i].astype(int) for i in range(3))
    return (r > 140) & (b > 150) & (r - g > 50)


def read_elixir(frame):
    """使えるエリクサーを 0〜10 の整数で返す。対戦画面でなければ None。"""
    # バーの外側が手札パネルの青でなければ対戦画面ではない (紫一色の宝箱画面などをバーと間違えない)
    px, py = round(PANEL_POINT[0] * SCALE), round(PANEL_POINT[1] * SCALE)
    pr, pg, pb = frame[py - 2:py + 3, px - 2:px + 3].reshape(-1, 3).mean(axis=0)
    if not (pb > 100 and pr < 70 and 40 < pg < 120):
        return None
    # しずくのアイコンが紫でなければ対戦画面ではない (青一色の宝箱画面などを空のバーと間違えない)
    dx, dy = round(DROP_POINT[0] * SCALE), round(DROP_POINT[1] * SCALE)
    dr, dg, db = frame[dy - 3:dy + 4, dx - 3:dx + 4].reshape(-1, 3).mean(axis=0)
    if not (dr > 140 and db > 140 and dg < 120):
        return None
    x0, x1 = round(ELIXIR_X0 * SCALE), round(ELIXIR_X1 * SCALE)
    y0, y1 = round(ELIXIR_Y0 * SCALE), round(ELIXIR_Y1 * SCALE)
    band = frame[y0:y1, x0:x1]
    filled = _is_elixir_purple(band).mean(axis=0) > 0.5     # 列ごとに紫かどうか
    # 空の部分は暗い紺色。紫でも紺でもない列が多ければ対戦画面ではない
    r, g, b = (band[..., i].astype(int).mean(axis=0) for i in range(3))
    empty = (b > 60) & (b < 160) & (r < 70) & (g < 70)
    if (filled | empty).mean() < 0.8:
        return None
    cols = np.flatnonzero(filled)
    if len(cols) == 0:
        return 0
    return int(round((cols[-1] + 1) / len(filled) * 10))
