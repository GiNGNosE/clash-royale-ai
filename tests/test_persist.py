"""個体の存続: 隠れても同じ個体として続く / 一瞬だけ映ったものは個体にしない / 倒された個体の場所に出た次のユニットは別の個体。
    PYTHONPATH=. python tests/test_persist.py"""
from crbot.units import EnemyTracker


def unit(pos, bar=0, gauge=None):
    return {"side": "enemy", "type": "unknown", "x": 0, "y": 0, "pos": list(pos), "bpos": list(pos), "bar": bar, "gauge": gauge}


def show(tr, t0, t1, make):
    """t0〜t1 の間、1/30 秒ごとに make() の表示を見せる。最後の画面の結果を返す。"""
    t, out = t0, None
    while t <= t1 + 1e-9:
        out = tr.update(t, make())
        t += 1 / 30
    return out


def test_flicker():
    tr = EnemyTracker()
    show(tr, 0.0, 1.0, lambda: [unit((5, 10))])
    out = show(tr, 1.03, 1.13, lambda: [unit((5, 10)), unit((9, 20))])      # 4 枚だけ映った別の表示
    assert [bool(u.get("fresh")) for u in out] == [False, True], out
    show(tr, 1.17, 2.0, lambda: [unit((5, 10))])
    assert len(tr._tracks) == 1, tr._tracks.keys()
    print("ok flicker: 数枚だけ映った表示は、個体にならずに消える")


def test_hidden():
    tr = EnemyTracker()
    a = show(tr, 0.0, 1.0, lambda: [unit((5, 10), 62, (40, 62))])[0]["id"]
    show(tr, 1.03, 4.0, lambda: [])                                          # 3 秒隠れる
    out = show(tr, 4.03, 4.5, lambda: [unit((5.5, 10.5), 62, (30, 62))])     # 近くに、同じ長さのゲージ・減った体力で現れる
    assert out[0]["id"] == a and not out[0].get("fresh"), (a, out)
    print("ok hidden: 隠れていた個体は、現れたら同じ番号で続く")


def test_next_unit():
    tr = EnemyTracker()
    a = show(tr, 0.0, 1.0, lambda: [unit((5, 10), 62, (4, 62))])[0]["id"]    # 体力がほとんど無い
    show(tr, 1.03, 3.0, lambda: [])
    out = show(tr, 3.03, 3.5, lambda: [unit((5, 10), 62, (50, 62))])         # 同じ場所に、体力の多い表示 (体力は増えない)
    assert out[0]["id"] != a, (a, out)
    out = show(tr, 3.53, 4.0, lambda: [unit((5, 10), 62, (50, 62)), unit((5, 11))])   # ゲージの無い表示 (出たばかり) も、ゲージのあった個体の続きではない
    assert a not in [u["id"] for u in out], (a, out)
    print("ok next: 倒された個体のいた場所に出た次のユニットは、別の個体")


if __name__ == "__main__":
    test_flicker()
    test_hidden()
    test_next_unit()
    print("all ok")
