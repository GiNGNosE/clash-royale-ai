"""個体の存続: 隠れても同じ個体として続く / 一瞬だけ映ったものは個体にしない / 倒された個体の場所に出た次のユニットは別の個体。
    PYTHONPATH=. python tests/test_persist.py"""
from crbot.units import EnemyTracker, place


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


def test_seek():
    def shown():
        return [place({"side": "enemy", "type": "unknown", "x": 500, "y": 900, "gauge": (40, 62)}, 62)]     # 位置は画面の座標から出す
    tr = EnemyTracker()
    a = show(tr, 0.0, 1.0, shown)[0]["id"]
    tr.update(1.03, [])                                                      # レベル表示が見えない画面
    assert tr.seek(1.03, "enemy", [], lambda *box: [(505, 902, 50, 62)]) == []        # 残りが増えたゲージは、この個体のものではない
    assert tr.seek(1.03, "enemy", [], lambda *box: [(505, 902, 20, 35)]) == []        # 長さの違うゲージも
    assert tr.seek(1.03, "enemy", [{"x": 500, "y": 905}], lambda *box: [(505, 902, 38, 62)]) == []   # 見つかっている表示のゲージも
    out = tr.seek(1.03, "enemy", [], lambda *box: [(505, 902, 38, 62)])
    assert [u["id"] for u in out] == [a] and out[0]["gauge"] == (38, 62), out
    out = show(tr, 1.07, 1.5, shown)
    assert out[0]["id"] == a, out
    show(tr, 1.53, 3.0, lambda: [])                                          # 長く見えなくなったあとは、ゲージだけでは続けない
    assert tr.seek(3.0, "enemy", [], lambda *box: [(505, 902, 38, 62)]) == []
    print("ok seek: レベル表示が見えない画面でも、その個体のゲージが見えていれば見失わない")


def run(tr, t0, t1, make, splash):
    """show と同じだが、毎回「倒れたことの確認」も呼ぶ。splash(t) は、その時刻のしぶきの色の割合。倒されたと決まった個体を集めて返す。"""
    t, out, dead = t0, None, []
    while t <= t1 + 1e-9:
        out = tr.update(t, make())
        dead += tr.deaths(t, lambda x, y, bar: splash(t))
        t += 1 / 30
    return out, dead


def badge(x=500, y=900, bar=62, gauge=(40, 62)):
    return place({"side": "enemy", "type": "unknown", "x": x, "y": y, "gauge": gauge}, bar)


def test_death():
    tr = EnemyTracker()
    a = run(tr, 0.0, 1.0, lambda: [badge()], lambda t: 0.0)[0][0]["id"]
    _, dead = run(tr, 1.03, 1.5, lambda: [], lambda t: 0.4)                  # 表示が消えて、その場でしぶきが上がる
    assert dead == [] and tr.dying() == [a], (dead, tr.dying())               # まだ決めない (しぶきに隠れただけかもしれない)
    out, dead = run(tr, 1.53, 2.5, lambda: [badge(gauge=(55, 62))], lambda t: 0.1)   # 同じ場所に、体力の多い別のユニット
    assert [d["id"] for d in dead] == [a] and out[0]["id"] != a, (dead, out)
    print("ok death: しぶきが上がって戻らなかった個体は倒された。その場所に出た別のユニットは番号を引き継がない")


def test_not_dead():
    tr = EnemyTracker()
    a = run(tr, 0.0, 1.0, lambda: [badge()], lambda t: 0.0)[0][0]["id"]
    run(tr, 1.03, 1.4, lambda: [], lambda t: 0.4)                            # 隣のしぶきに隠れた
    out, dead = run(tr, 1.43, 3.0, lambda: [badge(gauge=(38, 62))], lambda t: 0.2)   # 同じゲージ・減った体力で、また見え続ける
    assert dead == [] and out[0]["id"] == a, (dead, out)
    tr = EnemyTracker()
    a = run(tr, 0.0, 1.0, lambda: [badge()], lambda t: 0.0)[0][0]["id"]
    _, dead = run(tr, 1.03, 3.0, lambda: [], lambda t: 0.4 if 1.09 < t < 1.11 else 0.0)   # 1 枚だけの光
    assert dead == [] and tr.dying() == [] and a in tr._tracks, (dead, tr.dying())
    print("ok not dead: しぶきに隠れただけの個体は同じ番号で戻る。1 枚だけの光では倒されたとしない")


if __name__ == "__main__":
    test_death()
    test_not_dead()
    test_seek()
    test_flicker()
    test_hidden()
    test_next_unit()
    print("all ok")
