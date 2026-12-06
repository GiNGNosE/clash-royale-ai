"""敵の種類の判定 (crbot/belief.py) が、重み付きの証拠の足し合わせと「確信したら止める」で動いているかを確かめる。

    PYTHONPATH=. .venv/bin/python tests/test_belief.py
"""
import numpy as np

from crbot import belief_new as B, levels as L, squads_new as S
from crbot.units import EnemyTracker

N = len(B.TYPES)


def look(**share):
    """識別器の答え: 指定した種類にその確からしさ、残りを他の種類に均等に。"""
    p = np.full(N, (1.0 - sum(share.values())) / (N - len(share)))
    for k, v in share.items():
        p[B.INDEX[k]] = v
    return p


class Scene:
    """追跡・組・レベル・判定を、対戦中と同じ順に回す。"""

    def __init__(self):
        self.tr, self.sq, self.lv, self.bl = EnemyTracker(), S.Squads(), L.LevelVotes(), B.Beliefs()
        self.now = 100.0

    def step(self, units, dt=1.0):
        """units = [(列, 行, 識別器の答え または None), ...]。見たい個体だけ、見た目を渡す。"""
        self.now += dt
        enemies = [{"side": "enemy", "type": "unknown", "x": int(c * 57), "y": int(r * 46), "pos": [c, r]} for c, r, _ in units]
        self.tr.associate(self.now, enemies)
        for u, (_, _, probs) in zip(enemies, units):
            if probs is not None and self.bl.wants_look(self.now, u, self.tr, self.sq):
                self.tr.observe_look(self.now, u, probs, 0.3)
        self.sq.update(self.now, enemies, self.tr)
        self.bl.update(self.now, enemies, self.tr, self.sq, self.lv)
        return enemies


def test_strong_look_beats_weak_opposition():
    s = Scene()
    s.step([(5, 10, look(prince=0.97))])
    for _ in range(3):
        e = s.step([(5, 10.5, look(royal_recruit=0.3, prince=0.2))])
    assert e[0]["type"] == "prince", e
    print("ok strong: 強く言い切った 1 枚は、弱い反対が何枚か続いても押し切る (多数決ではない)")


def test_vague_looks_do_not_confirm():
    s = Scene()
    for _ in range(30):
        e = s.step([(5, 10 + 0.01 * _, look(musketeer=0.2, royal_recruit=0.18, prince=0.16))], dt=0.5)
    g = next(iter(s.bl.groups.values()))
    assert not g["frozen"] and g["p"] < B.params()["confirm"], (g, e)
    print("ok vague: 迷った答えが同じ向きに何十枚続いても、確信には化けない (確定しない)")


def test_stop_after_confirm():
    s = Scene()
    e = s.step([(5, 10, look(giant=0.98))])
    e = s.step([(5, 10.5, look(giant=0.98))])
    g = next(iter(s.bl.groups.values()))
    assert g["frozen"] and e[0]["type"] == "giant", (g, e)
    assert not s.bl.wants_look(s.now + 5, e[0], s.tr, s.sq)
    looks = s.tr._tracks[e[0]["id"]]["looks"]
    for _ in range(5):
        e = s.step([(5, 11, look(knight=0.99))])
    assert e[0]["type"] == "giant" and s.tr._tracks[e[0]["id"]]["looks"] == looks, e
    print("ok stop: 確定したら、その個体はもう見ない (計算しない、答えも変えない)")


def test_cycle_prefers_returned_cards():
    s = Scene()
    s.bl.plays = [(10.0, "giant"), (20.0, "witch"), (30.0, "goblin"), (40.0, "knight"), (50.0, "musketeer"),
                  (60.0, "wizard"), (70.0, "minions"), (80.0, "archers")]
    s.bl.deck = [k for _, k in s.bl.plays]
    cyc = B.cycle_vector(s.bl.plays, 100.0)
    # 直前の 4 枚 (musketeer, wizard, minions, archers) は山。その前の 4 枚は手札に戻っている
    assert cyc[B.INDEX["giant"]] > cyc[B.INDEX["archers"]] + 2.0, cyc
    assert cyc[B.INDEX["giant"]] > cyc[B.INDEX["prince"]] + 2.0, cyc
    # 見た目が giant と hog_rider で割れているとき、手札にいる giant を選ぶ
    e = s.step([(5, 10, look(giant=0.4, hog_rider=0.4))])
    e = s.step([(5, 10.5, look(giant=0.4, hog_rider=0.4))])
    assert e[0]["type"] == "giant", e
    # それでも、見た目がはっきり別のカードを言い切れば、そちらを取る (手札の数え方は外れることがある)
    s2 = Scene()
    s2.bl.plays, s2.bl.deck = list(s.bl.plays[:8]), list(s.bl.deck)
    for _ in range(3):
        e = s2.step([(5, 10, look(prince=0.97))])
    assert e[0]["type"] == "prince", e
    print("ok cycle: 手札に戻っているはずのカードを優先して疑う。見た目が言い切れば、それを取る")


def test_level_strength_follows_reads():
    known = {"musketeer": 8, "wizard": 11}
    one = B.level_vector({11: 1}, known)
    many = B.level_vector({11: 4}, known)
    split = B.level_vector({11: 2, 8: 2}, known)
    gap = lambda v: v[B.INDEX["wizard"]] - v[B.INDEX["musketeer"]]
    assert gap(many) > gap(one) > 0 and abs(gap(split)) < 1e-6, (gap(one), gap(many), gap(split))
    print("ok level: レベルは、同じ数字が何度も読めているほど強い証拠。読みが割れていれば効かない")


def test_fake_detection_does_not_poison():
    s = Scene()
    for _ in range(3):
        e = s.step([(8, 11, look(bomb_tower=0.9)), (9, 11.5, look(none=0.9)), (7.5, 10.5, look(none=0.8))], dt=0.3)
    kinds = [u["type"] for u in e]
    assert kinds[0] == "bomb_tower" and kinds[1] == kinds[2] == "none", kinds
    print("ok none: 同時に見えたエフェクトや飾りの見間違いは個体ごとに外し、本物のユニットを巻き込まない")


def test_split_mixed_squad():
    s = Scene()
    for _ in range(3):
        e = s.step([(5, 6, look(giant=0.95)), (5.5, 4.5, look(witch=0.95))], dt=0.3)
    assert [u["type"] for u in e] == ["giant", "witch"], e
    print("ok split: 同時に近くへ出た別のカードは、個体の見た目がはっきり違えば別の組に分ける")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all ok")
