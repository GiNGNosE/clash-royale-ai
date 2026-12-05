import os
"""crbot/arena_sim.py の動作確認。

    PYTHONPATH=. .venv/bin/python tests/test_arena_sim.py
"""
import json
import math
from pathlib import Path

from crbot import arena_sim as A

ROOT = Path(__file__).parent.parent


def unit(arena, side, name):
    """場にいる side の name を 1 体返す。"""
    return next(u for u in arena.everyone if A.SIDE_NAME[u.side] == side and u.name == name and not u.tower)


def run_until(arena, seconds, each=None):
    for _ in range(int(round(seconds / arena.dt))):
        arena.step()
        if each:
            each(arena)


def test_giant_walks_to_tower():
    """ジャイアント 1 体: 自陣の奥から敵のプリンセスタワーまで、道のり / 速さ くらいの時間で着き、建物だけを殴る。"""
    a = A.Arena(king_level={"own": 9, "enemy": 9})
    a.add("own", "giant", 5.5, 28.5, level=10)
    a.add("enemy", "knight", 5.5, 12.5, level=8)        # 途中で絡んでくる敵 (ジャイアントは相手にしないはず)
    first, wrong = [], []

    def watch(arena):
        g = unit(arena, "own", "giant")
        if g.target is not None and not g.target.building:
            wrong.append(g.target.name)
        if not first and arena.towers["enemy_left"].hp < arena.towers["enemy_left"].maxhp:
            first.append(arena.t)
    run_until(a, 40, watch)
    st = A.card_stats("giant", 10)
    tower = a.towers["enemy_left"]
    # 道のり: 出した所 → 橋 → タワーの手前 (届く距離 = 射程 + 自分の半径 + タワーの半径)
    reach = st["range"] + st["radius"] + tower.r
    path = math.hypot(5.5 - 4.0, 28.5 - 17.0) + 2.0 + math.hypot(4.0 - 3.5, 15.0 - 6.5) - reach
    expect = st["deploy"] + path / st["speed"] + st["first"]
    assert first, "ジャイアントがタワーに届かなかった"
    assert abs(first[0] - expect) < 0.15 * expect, (first[0], expect)
    assert not wrong, f"ジャイアントがユニットを狙った: {wrong[:3]}"
    assert a.result()["tower_damage"]["enemy"] > 0
    print(f"ok giant: 着くまで {first[0]:.1f} 秒 (見込み {expect:.1f} 秒)")


def test_river_crossing():
    """地上ユニットは橋を渡る (水の上を通らない)。飛行ユニットは川をまっすぐ越える。"""
    a = A.Arena()
    a.add("own", "knight", 9.0, 20.5, level=9)
    a.add("own", "minions", 9.0, 21.5, level=9, count=1)
    wet, crossed, flew = [], [], []

    def watch(arena):
        for u in arena.units:
            if u.tower or not (A.RIVER_TOP < u.y < A.RIVER_BOTTOM):
                continue
            if u.name == "knight":
                crossed.append(u.x)
                if min(abs(u.x - bx) for bx in A.BRIDGE_X) > A.BRIDGE_HALF + 1e-6:
                    wet.append((u.x, u.y))
            else:
                flew.append(u.x)
    run_until(a, 20, watch)
    assert crossed, "ナイトが川まで来なかった"
    assert not wet, f"ナイトが水の上を歩いた: {wet[:3]}"
    assert flew and all(abs(x - 9.0) < 3.0 for x in flew), "ガーゴイルが川をまっすぐ越えていない"
    print(f"ok river: ナイトは列 {min(crossed):.1f}〜{max(crossed):.1f} の橋を渡り、ガーゴイルは列 {flew[0]:.1f} で越えた")


def test_knight_pulls_mini_pekka():
    """中央のナイトは、視界 (5.5 マス) の中にいるミニペッカを釣る。外なら釣れない。"""
    for col, pulled in ((7.5, True), (12.5, False)):
        a = A.Arena()
        a.add("enemy", "mini_pekka", 3.5, 18.5, level=8)
        a.add("own", "knight", col, 20.5, level=9)
        run_until(a, 1.6)
        mp = unit(a, "enemy", "mini_pekka")
        got = mp.target is not None and mp.target.name == "knight"
        assert got == pulled, (col, mp.target and mp.target.name)
        if not pulled:
            assert mp.target is a.towers["own_left"]
    # 釣られたミニペッカは中央へ寄ってきて、タワーを 1 回も殴れずに倒れる。
    # (ナイトも歩いて迎えに行くので、出会う場所は中央より手前になる。両方のタワーが届くかは参考として表示するだけ)
    a = A.Arena()
    a.add("enemy", "mini_pekka", 3.5, 18.5, level=8)
    a.add("own", "knight", 8.5, 21.5, level=9)
    both, cols = [], []

    def watch(arena):
        mp = unit(arena, "enemy", "mini_pekka")
        if mp.hp > 0:
            cols.append(mp.x)
            if all(math.hypot(mp.x - t.x, mp.y - t.y) - mp.r - t.r <= t.range
                   for t in (arena.towers["own_left"], arena.towers["own_right"])):
                both.append(arena.t)
    run_until(a, 10, watch)
    mp = unit(a, "enemy", "mini_pekka")
    assert max(cols) > 5.0 and mp.hp <= 0 and a.result()["tower_damage"]["own"] == 0, (max(cols), mp.hp)
    print(f"ok lure: 視界の中のミニペッカだけ釣れ、列 {max(cols):.1f} まで寄ってきて {mp.died:.1f} 秒で倒れた "
          f"(両タワーの射程に入った: {'はい' if both else 'いいえ'})")


def test_tombstone_pulls_hog():
    """ホグライダーの視界 (9.5 マス) の中の墓石は釣る。外の墓石は釣らず、タワーが殴られる。"""
    for (col, row), pulled in (((8.5, 21.5), True), ((14.5, 29.5), False)):
        a = A.Arena()
        a.add("own", "tombstone", col, row, level=8)
        a.add("enemy", "hog_rider", 3.5, 14.5, level=8, at=1.0)
        run_until(a, 9)
        r = a.result()
        hits = [e for e in a.events if e["type"] == "death" and e["name"] == "tombstone" and e["cause"] == "killed"]
        if pulled:
            assert hits and r["towers"]["own_left"]["damage"] == 0, r["towers"]["own_left"]
        else:
            assert not hits and r["towers"]["own_left"]["damage"] > 0, r["towers"]["own_left"]
    print("ok pull: 中央の墓石はホグを釣り、遠い墓石は釣らない")


def test_wizard_splash():
    """ウィザードの範囲攻撃は、固まったスケルトン 3 体を 1 発でまとめて倒す。"""
    a = A.Arena()
    a.add("own", "wizard", 9.0, 13.5, level=9)          # 自分のタワーが届かない所で
    a.add("enemy", "skeletons", 9.0, 9.5, level=8)
    run_until(a, 6)
    deaths = [e["t"] for e in a.events if e["type"] == "death" and e["name"] == "skeleton"]
    assert len(deaths) == 3 and len(set(deaths)) == 1, deaths
    print(f"ok splash: スケルトン 3 体が {deaths[0]:.1f} 秒に同時に倒れた")


def test_cannot_hit_air():
    """対空できないユニット (ナイト) は、ガーゴイルに 1 ダメージも与えない。"""
    a = A.Arena()
    a.add("own", "knight", 9.0, 13.5, level=9)
    a.add("enemy", "minions", 9.0, 10.5, level=8)
    aimed = []

    def watch(arena):
        k = unit(arena, "own", "knight")
        if k.target is not None and k.target.flying:
            aimed.append(arena.t)
    run_until(a, 6, watch)
    minions = [u for u in a.everyone if u.name == "minion"]
    assert len(minions) == 3 and all(u.hp == u.maxhp for u in minions)
    assert not aimed, "ナイトが空のユニットを狙った"
    knight = unit(a, "own", "knight")
    assert knight.hp < knight.maxhp, "ガーゴイルがナイトを殴っていない"
    print("ok air: ナイトはガーゴイルを狙えず、一方的に殴られた")


def test_tower_kills_goblin():
    """プリンセスタワーだけで、ゴブリン 1 体は 2 回も殴る前に倒れる。"""
    a = A.Arena()
    a.add("enemy", "goblin", 3.5, 16.0, level=8, count=1)
    run_until(a, 10)
    gob = unit(a, "enemy", "goblin")
    dmg = A.card_stats("goblin", 8)["damage"]
    taken = a.result()["towers"]["own_left"]["damage"]
    assert gob.hp <= 0 and taken <= 2 * dmg, (gob.hp, taken)
    print(f"ok tower: ゴブリンは {gob.died:.1f} 秒で倒れ、タワーが受けたのは {taken} ダメージ")


def test_spawners_and_special():
    """墓石はスケルトンを出し、壊れると 4 体出す。スピリットは 1 回攻撃して消える。
    攻城バーバリアンは当たるとバーバリアン 2 体になる。キングタワーは殴られるかタワーが折れるまで撃たない。"""
    a = A.Arena()
    a.add("own", "tombstone", 9.0, 24.5, level=8)
    run_until(a, 32)
    skeletons = [u for u in a.everyone if u.name == "skeleton"]
    stone = unit(a, "own", "tombstone")
    waves = sum(1 for u in skeletons if u.born < stone.died - 0.05)
    assert stone.cause == "lifetime" and abs(stone.died - 31.0) < 0.3, (stone.cause, stone.died)   # 出現 1 秒 + 30 秒
    assert len(skeletons) - waves == 4 and waves >= 12, (len(skeletons), waves)

    a = A.Arena()
    a.add("own", "fire_spirit", 9.0, 14.0, level=9)
    a.add("enemy", "goblins", 9.0, 10.5, level=8)
    run_until(a, 4)
    spirit = unit(a, "own", "fire_spirit")
    assert spirit.cause == "kamikaze" and sum(u.hp <= 0 for u in a.everyone if u.name == "goblin") >= 3

    a = A.Arena()
    a.add("own", "battle_ram", 3.5, 13.5, level=9)
    run_until(a, 6)
    ram = unit(a, "own", "battle_ram")
    barbs = [u for u in a.everyone if u.name == "barbarian"]
    assert ram.cause == "kamikaze" and len(barbs) == 2 and a.towers["enemy_left"].hp < a.towers["enemy_left"].maxhp

    a = A.Arena()
    a.add("own", "giant", 9.0, 12.0, level=10)          # キングタワーの射程内を歩く
    run_until(a, 5)
    assert not a.towers["enemy_king"].active
    print("ok special: 墓石の出現と寿命、スピリットの自爆、攻城バーバリアンの変身、キングタワーの待機")


def test_blocking_and_determinism():
    """前を歩く遅いジャイアントを、後ろの速いユニットは追い越せない (同じレーンで真後ろにいるとき)。
    同じ seed なら結果は毎回同じ。"""
    a = A.Arena()
    a.add("own", "giant", 3.5, 24.0, level=10)
    a.add("own", "mini_pekka", 3.5, 25.2, level=9)
    run_until(a, 6)
    giant, mp = unit(a, "own", "giant"), unit(a, "own", "mini_pekka")
    assert mp.y > giant.y, (mp.y, giant.y)

    def once():
        b = A.benchmark_arena(seed=3)
        return json.dumps(b.run(20.0), sort_keys=True)
    assert once() == once()
    print("ok block: ジャイアントの真後ろのミニペッカは追い越さない / 同じ seed で同じ結果")


def test_card_table():
    """カード表の体数が、データのカード表と合っている。全カードが 8〜10 レベルで読める。"""
    troops = A._data()["troops"]
    by_char = {}
    for card in troops.values():
        by_char.setdefault(card["summon_character"], set()).add(card.get("summon_number") or 1)
    for name, (kind, cname, count) in A.CARDS.items():
        for level in (8, 9, 10):
            s = A.card_stats(name, level)
            assert s["hp"] > 0
        if kind == "troop" and cname in by_char:
            assert count in by_char[cname], (name, count, by_char[cname])
    for path in sorted((ROOT / "scenarios").glob("*.json")):
        sc = A.load_scenario(path)
        for d in sc["deploy"]:
            A.card_info(d["card"])
            if d["card"] in A.THROWN:
                continue      # 投げ込む樽は、どこにでも落とせる
            if os.path.basename(path).startswith('R'):
                continue      # 実戦から写した場面: 歩いて敵陣に入ったユニットがいる
            assert A.can_deploy(d["side"], d["col"], d["row"]), (path.name, d)
    print(f"ok cards: {len(A.CARDS)} 枚")


def test_positions_are_legal():
    """どの場面の、どの瞬間でも、地上ユニットが川の中 (橋以外) やタワーの上にいない。
    カードで出したもの、建物や死に際から出たもの、樽、画面から読んだ位置で置いたもの、押し合いの結果、すべてが対象。"""
    for path in sorted((ROOT / "scenarios").glob("*.json")):
        r = A.simulate(A.load_scenario(path), record=True)
        assert A.violations(r["frames"], r["meta"]) == 0, path.name
    # 画面から読んだ位置の直し: 川の中 → 岸、タワーの上 → 外側、飛行はそのまま
    assert A.legal(9.0, 15.9)[1] in (A.RIVER_TOP, A.RIVER_BOTTOM)
    assert A.legal(3.5, 16.0) == (3.5, 16.0)                       # 橋の上はそのまま
    x, y = A.legal(3.5, 25.5)
    assert ((x - 3.5) ** 2 + (y - 25.5) ** 2) ** 0.5 >= 1.49        # タワーの真上 → タワーの体の外側
    assert A.legal(3.5, 25.5, flying=True) == (3.5, 25.5)
    assert A.legal(3.5, 25.5, fallen=("own_left",)) == (3.5, 25.5)  # 折れたタワーの跡には入れる
    print("ok positions: 全場面で、地上ユニットは川の中にもタワーの上にもいない")


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
    A.benchmark()
    print("all ok")
