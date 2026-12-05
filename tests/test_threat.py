"""攻めの脅威の見積もり (crbot/threat.py) が、クラロワの常識に合っているかを確かめる。

    PYTHONPATH=. .venv/bin/python tests/test_threat.py

数字そのものではなく、大小の関係を確かめる (数字は試合を重ねて調整していくので)。
"""
from crbot import tactics as T
from crbot import threat as H

PER = 80.0
P = dict(H.START)
TOWER = {"row": 6.5, "hp": 2534.0, "dps": H.TOWER["princess"]["dps"], "range": H.TOWER["princess"]["range"]}
BRIDGE = 17.5


def gain(items, elixir=5.0, building=False, hp=2534.0):
    """items = [(カード名, 行), ...] を出したときの得 (価値 - コスト)。"""
    units = [H.unit(name, T.CARDS, row) for name, row in items for _ in range(T.CARDS[name]["count"])]
    H._SEEN.clear()
    r = H.assess(units, dict(TOWER, hp=hp), elixir, PER, building=building, p=P)
    return r["value"] - sum(T.CARDS[name]["cost"] for name, _ in items)


def test_lone_knight():
    for elixir in (3.0, 5.0, 9.0):
        assert gain([("knight", BRIDGE)], elixir) <= 0, elixir
    print("ok knight: 橋前のナイト単体は得にならない (安く止められる)")


def test_hog_clears():
    assert gain([("hog_rider", BRIDGE)]) > 0
    assert gain([("hog_rider", BRIDGE)]) > gain([("knight", BRIDGE)])
    assert gain([("hog_rider", BRIDGE)], 1.0) >= gain([("hog_rider", BRIDGE)], 9.0)
    print("ok hog: 足が速くタワーだけを狙うホグは、ナイトより高く、相手のエリクサーが少ないほど高い")


def test_building_pulls():
    assert gain([("hog_rider", BRIDGE)], building=True) <= gain([("hog_rider", BRIDGE)])
    print("ok building: 相手が建物を持っていれば、建物狙いのユニットの得は下がる")


def test_support_alone():
    assert gain([("witch", BRIDGE)]) < 0
    assert gain([("witch", BRIDGE), ("bats", BRIDGE + 2)]) < 0
    assert gain([("wizard", BRIDGE)]) < 0
    print("ok support: 後ろから撃つユニットを単体で (や、コウモリの前に) 出しても得にならない")


def test_combo():
    both = gain([("giant", BRIDGE), ("witch", BRIDGE + 3)])
    assert both > gain([("giant", BRIDGE)]) + gain([("witch", BRIDGE + 3)])
    print("ok combo: 盾役 + 補助は、別々に出した合計より得が大きい")


def test_overkill():
    three = gain([("giant", BRIDGE), ("witch", BRIDGE + 3), ("wizard", BRIDGE + 4)])
    four = gain([("giant", BRIDGE), ("witch", BRIDGE + 3), ("wizard", BRIDGE + 4), ("baby_dragon", BRIDGE + 3.5)])
    assert four < three
    low = gain([("giant", BRIDGE), ("witch", BRIDGE + 3)], hp=300.0)
    assert low < gain([("giant", BRIDGE), ("witch", BRIDGE + 3)], hp=2534.0) + H.CROWN_VALUE
    print("ok overkill: タワーを落とせる火力がもうあるなら、足しても得は増えない (コストぶん減る)")


def test_slow_from_far():
    assert gain([("giant", 30.5)]) <= gain([("giant", BRIDGE)]) + 1e-9
    print("ok far: 遠くから歩かせるほど、相手に準備の時間を与える (得は増えない)")


def test_elixir_matters():
    assert gain([("giant", BRIDGE), ("witch", BRIDGE + 3)], 1.0) > gain([("giant", BRIDGE), ("witch", BRIDGE + 3)], 9.0)
    print("ok elixir: 相手のエリクサーが少ないときほど、攻めの得は大きい")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all ok")
