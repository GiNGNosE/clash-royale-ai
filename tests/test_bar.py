"""体力ゲージが出ているときの、本体の位置と切り出し (crbot/levels.py, crbot/units.py) を確かめる。

    PYTHONPATH=. .venv/bin/python tests/test_bar.py
"""
import numpy as np

from crbot import levels as L, units as U


def frame_with_bar(x, y, length, lost=0.4, side="enemy"):
    """レベル表示の中心 (x, y) の右に、長さ length の体力ゲージを描いた画面。"""
    f = np.full((600, 600, 3), (120, 170, 90), np.uint8)             # 芝の色
    full, empty = ((225, 60, 110), (95, 30, 70)) if side == "enemy" else ((90, 200, 240), (40, 60, 110))
    keep = int(length * (1 - lost))
    f[y - 6:y + 7, x + L.BAR_X0:x + L.BAR_X0 + keep] = full
    f[y - 6:y + 7, x + L.BAR_X0 + keep:x + L.BAR_X0 + length] = empty
    return f


def test_bar_length_and_hp():
    for length in (62, 92, 112):
        f = frame_with_bar(200, 300, length)
        assert abs(L.bar_length(f, 200, 300) - length) <= 1, (length, L.bar_length(f, 200, 300))
        hp = L.read_hp(f, 200, 300)
        assert abs(hp - 0.6) < 0.03, (length, hp)       # 長いゲージでも、全長で割合を出す (前は 65 px までしか見ていなかった)
    assert L.bar_length(np.full((600, 600, 3), (120, 170, 90), np.uint8), 200, 300) == 0
    print("ok bar: ゲージの長さと残り体力を、全長で読む")


def test_red_wall_is_not_a_bar():
    f = np.full((600, 600, 3), (120, 170, 90), np.uint8)
    f[250:350, 200:600] = (225, 60, 110)                 # 背景の赤い壁 (太くて長い)
    assert L.bar_length(f, 200, 300) == 0
    print("ok wall: 太くて長い赤い背景は、ゲージとみなさない")


def test_body_centre():
    u = U.place({"x": 200, "y": 300}, 92)
    v = U.place({"x": 200, "y": 300}, 0)
    assert u["bx"] == 200 + (92 + L.BAR_X0 - L.BADGE_HALF) // 2 and v["bx"] == 200
    assert abs((u["pos"][0] - v["pos"][0]) - (u["bx"] - 200) / U.TILE_W) < 0.02      # 約 0.8 マスぶん、本体は右
    assert u["bpos"] == v["pos"]
    print("ok centre: ゲージが出ている間は、本体の中心はレベル表示より右 (ゲージの長さの半分)")


def test_track_survives_bar():
    tr = U.EnemyTracker()
    now = 10.0
    a = [U.place({"side": "enemy", "type": "unknown", "x": 300, "y": 400}, 0)]
    tr.associate(now, a)
    # 傷ついてゲージが出た: レベル表示は左へ寄るが、本体は同じ場所。同じ個体として追い続ける
    shift = (92 + L.BAR_X0 - L.BADGE_HALF) // 2
    b = [U.place({"side": "enemy", "type": "unknown", "x": 300 - shift, "y": 400}, 92)]
    tr.associate(now + 0.03, b)
    assert b[0]["id"] == a[0]["id"] and abs(b[0]["pos"][0] - a[0]["pos"][0]) < 0.05, (a, b)
    # 1 枚だけゲージを見落とした (殴られて光った): 位置は飛ばさない
    c = [U.place({"side": "enemy", "type": "unknown", "x": 300 - shift, "y": 400}, 0)]
    tr.associate(now + 0.06, c)
    assert c[0]["id"] == a[0]["id"] and abs(c[0]["pos"][0] - a[0]["pos"][0]) < 0.05, (a, c)
    print("ok track: ゲージが出た瞬間も、1 枚見落とした瞬間も、同じ個体・同じ位置のまま")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all ok")
