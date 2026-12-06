"""敵の種類の確信 (crbot/belief.py) が、証拠の量と一貫性から作られているかを確かめる。

    PYTHONPATH=. .venv/bin/python tests/test_belief.py
"""
from crbot import belief as B


class Stub:
    pass


def judge(votes, level=None, deck=(), known=None, age=3.0):
    """1 体の敵に、見た目の判定の合計 votes が貯まっているときの (答え, 確からしさ, 確定したか)。"""
    sq, tr, lv = Stub(), Stub(), Stub()
    sq._squad, sq._members, sq._votes = {1: 7}, {7: {"ids": [1], "t": 100.0 - age}}, {1: votes}
    sq._possible = lambda kind, size: True
    tr._tracks = {1: {"born": 100.0 - age, "speeds": [], "moved": 2.0, "river": 0}}
    lv.known = lambda kind: (known or {}).get(kind)
    b = B.Beliefs()
    b.deck = list(deck)
    u = {"id": 1, "level": level}
    b.update(100.0, [u], tr, sq, lv)
    return u["type"], u["conf"], b.groups[7]["frozen"]


def test_unknown_lowers():
    kind, conf, frozen = judge({"unknown": 8.0, "musketeer": 1.2})
    assert kind == "unknown" and not frozen, (kind, conf, frozen)
    print("ok unknown: 「分からない」ばかりの中の 1〜2 枚では、種類を決めない")


def test_split():
    kind, conf, frozen = judge({"musketeer": 2.0, "royal_recruit": 2.0, "prince": 2.5, "unknown": 2.0})
    assert not frozen and conf < 0.5, (kind, conf, frozen)
    print("ok split: 答えが画面ごとに割れている間は、確定しない")


def test_consistent():
    kind, conf, frozen = judge({"prince": 7.0, "royal_recruit": 1.0, "unknown": 1.0})
    assert kind == "prince" and frozen, (kind, conf, frozen)
    print("ok consistent: 同じ答えが十分な枚数そろえば、確定する")


def test_no_chain():
    # 相手のデッキにマスケがいて、レベルも一致していても、見た目が「分からない」ばかりならマスケにはしない
    kind, conf, frozen = judge({"unknown": 6.0, "musketeer": 0.6}, level=8, deck=["musketeer"], known={"musketeer": 8})
    assert kind == "unknown" and not frozen, (kind, conf, frozen)
    print("ok chain: 前に確定した種類とレベルが同じ、というだけでは、次の個体をその種類にしない")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    print("all ok")
