"""盤面の記憶 (crbot/world.py) が、クラロワの世界の基本の決まりを守っているかの試験。

    PYTHONPATH=. .venv/bin/python tests/test_world.py

- 自分が出したカードは、出した場所・時刻から盤面にい続ける。別のカードに変わらない
- 表示のレベルが違うカードには結びつかない (自分のカードのレベルは分かっている)
- ユニットは瞬間移動も急加速もしない
- 理由なく消えない
"""
from crbot import tactics as T
from crbot.world import World

TOWERS = {k: None for k in ("own_left", "own_right", "own_king", "enemy_left", "enemy_right", "enemy_king")}


def run(world, t0, t1, seen=lambda t: (), enemies=()):
    track = {}
    t = t0
    while t < t1:
        world.step(t, list(enemies), list(seen(t)), TOWERS)
        for o in world.own_units():
            track.setdefault(o["uid"], []).append((t, o["card"], o["col"], o["row"]))
        t += 0.07
    return track


def max_speed(points):
    return max(((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5 / (b - a) for (a, _, x0, y0), (b, _, x1, y1) in zip(points, points[1:]))


def test_identity_and_level():
    """ナイト (レベル 9) とウィザード (レベル 8) が近くにいて、レベル 9 の表示がウィザードの近くに出ても、ナイトに結びつく。"""
    w = World(T.CARDS)
    w.step(0.0, [], [], TOWERS)
    w.play("knight", 5, 24)
    w.play("wizard", 6, 25)
    run(w, 0.07, 2.5)
    wizard = next(o for o in w.own_units() if o["card"] == "wizard")
    knight = next(o for o in w.own_units() if o["card"] == "knight")
    # 表示は 2 体の間の、ウィザード寄りに出る (近さだけならウィザードに付いてしまう場所)
    badge = {"id": 1, "pos": [knight["col"] * 0.35 + wizard["col"] * 0.65, knight["row"] * 0.35 + wizard["row"] * 0.65],
             "level": T.CARDS["knight"]["level"]}
    track = run(w, 2.5, 3.2, seen=lambda t: [dict(badge)])
    names = {uid: {p[1] for p in pts} for uid, pts in track.items()}
    assert all(len(v) == 1 for v in names.values()), names          # 途中で別のカードに変わった個体はいない
    bound = w.bound[1]
    assert w.card_of[bound] == "knight", w.card_of[bound]           # レベル 9 の表示は、ナイトのもの
    assert {o["card"] for o in w.own_units()} == {"knight", "wizard"}   # どちらも消えていない
    print("ok identity: レベルの合うカードにだけ結びつき、別のカードに変わらない")


def test_no_teleport():
    """表示が遠くに出ても、そこへ飛ばない。近くに出たときも、歩く速さの範囲で寄る。"""
    w = World(T.CARDS)
    w.step(0.0, [], [], TOWERS)
    w.play("knight", 5, 24)
    run(w, 0.07, 2.0)
    far = {"id": 7, "pos": [14.0, 12.0], "level": T.CARDS["knight"]["level"]}        # 10 マス以上離れた表示
    track = run(w, 2.0, 4.0, seen=lambda t: [dict(far)])
    assert 7 not in w.bound                                          # 歩いて行けない場所の表示には結びつかない
    near = {"id": 8, "pos": [w.own_units()[0]["col"] + 1.5, w.own_units()[0]["row"] + 1.5], "level": T.CARDS["knight"]["level"]}
    more = run(w, 4.0, 6.0, seen=lambda t: [dict(near)])
    speed = T.CARDS["knight"]["speed"]
    for pts in list(track.values()) + list(more.values()):
        assert max_speed(pts) <= speed * 2.0, max_speed(pts)          # 位置を寄せている間も、歩く速さの 2 倍を超えない
    print("ok teleport: 瞬間移動も急加速もしない")


def test_no_sudden_death():
    """体力が残っていたユニットは、表示が少し見えなくなっても消えない。"""
    w = World(T.CARDS)
    w.step(0.0, [], [], TOWERS)
    w.play("knight", 5, 24)
    run(w, 0.07, 2.0)
    o = w.own_units()[0]
    badge = {"id": 3, "pos": [o["col"], o["row"]], "level": T.CARDS["knight"]["level"], "hp": 0.8}
    run(w, 2.0, 3.0, seen=lambda t: [dict(badge)])
    run(w, 3.0, 6.0)                                                 # 表示が 3 秒見えない
    assert [u["card"] for u in w.own_units()] == ["knight"]
    print("ok death: 体力の残っているユニットは、理由なく消えない")


def test_no_ghost():
    """記憶の中では敵タワーに殴られ続けているのに、画面に傷ついた表示が一度も出ないユニットは、盤面に残り続けない。"""
    w = World(T.CARDS)
    w.step(0.0, [], [], TOWERS)
    w.play("giant", 3, 17)
    run(w, 0.07, 30.0)                                               # 30 秒、表示は一度も出ない
    assert not [o for o in w.own_units() if o["card"] == "giant"], w.own_units()
    print("ok ghost: 殴られているはずなのに表示が出ないユニットは、盤面の記憶から消える")


if __name__ == "__main__":
    test_identity_and_level()
    test_no_teleport()
    test_no_sudden_death()
    test_no_ghost()
    print("all ok")
