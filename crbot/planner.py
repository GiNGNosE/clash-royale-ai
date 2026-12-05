"""いまの盤面を位置付きの模擬戦 (arena_sim) に写して、「このカードをここに出したらどうなるか」を計算する。

どのタワーを狙うか、どのレーンから出すか、端から出すか橋から出すか、といった攻めの選択は、
ルールで決めずにここで比べる: 候補を 1 つずつ置いて残り時間ぶん進め、何も出さない場合との差を
エリクサー換算で出す。たとえば
- 落とせるタワーがあれば、そのぶん (王冠 1 つ = CROWN_VALUE) が乗るので、自然にそこへ向かう
- 残り時間が短いと、後ろから出した遅いカードはタワーに届かず、価値が出ない
- 相手の守りや建物がいるレーンは、ダメージが通らないので選ばれない
相手がこれから出すカードは分からないので、いま場に見えているものだけを相手にしている (その点は甘い見積もり)。
"""
from . import arena_sim as A
from . import learning
from . import threat

CROWN_VALUE = 8.0            # タワー 1 本を落とすことの価値 (エリクサー換算)。ダメージの換算とは別に足す
HORIZON_SEC = 35.0           # 先まで進める秒数の上限 (後ろから出した盾役が敵タワーを殴り始めるまで入る長さ)
WIN_VALUE = 40.0             # キングタワーを落とす (= 試合に勝つ) ことの価値
HORIZON_MIN = 6.0            # 残り時間がほとんど無くても、最低これだけは進める
REGULATION_SEC = 180.0
UNKNOWN_SWARM = "goblins"    # 固まって現れた見分けられない敵の代役 (1 体ぶん)
SWARM_DIST, SWARM_MIN = 3.0, 3   # この距離の中に、自分を含めてこの数以上の見分けられない敵がいれば群れとみなす
UNKNOWN_AS = "knight"        # 見分けられない敵の代わりに置く、中くらいの強さの地上ユニット (無視するよりずっと近い)
ENEMY_LEVEL = 8              # 相手のカードのレベルの仮定 (画面の数字がまだ読めていない個体に使う)
KING_LEVEL = {"own": 9, "enemy": 9}


def _card(name):
    """bot の種類名を、模擬戦のカード名に直す。模擬戦が知らない種類は None。"""
    name = A.ALIASES.get(name, name)
    return name if name in A.CARDS else None


def stand_in(u, enemies):
    """敵 u を模擬戦に置くときのカード名。見分けられない敵 ("unknown") も「いない」ことにはせず、代役を置く:
    近くに見分けられない敵が何体も固まっていれば、1 枚で何体も出る小型ユニットの群れ (ゴブリン相当)、
    単独なら中くらいの強さの地上ユニット (ナイト相当)。1 枚のカードの強さはだいたい同じなので、体数が多いほど 1 体は弱い。"""
    if u["type"] != "unknown":
        return _card(u["type"])
    px, py = u.get("pos") or u["tile"]
    crowd = sum(1 for v in enemies if v["type"] == "unknown"
                and (((v.get("pos") or v["tile"])[0] - px) ** 2 + ((v.get("pos") or v["tile"])[1] - py) ** 2) ** 0.5 <= SWARM_DIST)
    return UNKNOWN_SWARM if crowd >= SWARM_MIN else UNKNOWN_AS


# 位置は「レベル表示の下、決まった距離 (約 1.9 マス) に足がある」として読んでいる。実際は、ユニットの背の高さと、
# 飛んでいる高さで変わる。読んだ行に足す補正 (マス) を、種類ごとに決める:
# - 飛行ユニット: 地面から浮いているぶん、表示はずっと上に出る。浮いている高さはゲームのデータ (flying_height) にあり、
#   画面では高さ 1000 あたり約 37 px (実測: ベビードラゴンは高さ 3500 で、影が表示の 220 px 下)
# - 背の高い建物: インフェルノタワーは、土台が表示の 185 px 下 (実測)
# - 体の小さい地上ユニット: 足は表示のすぐ下。タワーを殴って止まっているゴブリン 181 件の読み取りが、
#   タワーの中心より 2.06 行も下に集まっていたことから、約 0.9 行ぶん下に読みすぎている
TILE_PX = 46.6               # 1 マスの縦の長さ (px)
FLY_PX_PER_HEIGHT = 0.037    # 飛んでいる高さ 1 あたり、表示が上へずれる量 (px)
TALL = {"inferno_tower": 95.0}        # 背の高い建物: 決まった距離より余計に下にある量 (px)
SMALL_FEET = {"goblin": 0.9, "spear_goblin": 0.9, "skeleton": 0.9}


def ground_shift(name):
    """種類 name のユニットについて、レベル表示から読んだ行に足す補正 (マス)。正なら、実際の位置はもっと手前 (行が大きい側)。"""
    card = _card(name)
    if name in SMALL_FEET:
        return -SMALL_FEET[name]
    if name in TALL:
        return TALL[name] / TILE_PX
    if card is not None:
        height = A.flying_height(A.CARDS[card][1])
        if height:
            return height * FLY_PX_PER_HEIGHT / TILE_PX
    return 0.0


def legalise(enemies, towers):
    """画面から読んだ敵の位置を、盤面の決まりに合う場所へ直す (飛べないユニットは川の中やタワーの上にいない)。
    位置はレベル表示からの見積もりなので、タワーを殴っているユニットはタワーの上に重なって読めることがある。
    ここで直しておけば、模擬戦にも記録にもビューアにも、あり得ない位置は入らない。"""
    fallen = [k for k, hp in towers.items() if hp == 0]
    for u in enemies:
        if u.get("type") in (None, "unknown") or "pos" not in u:
            continue
        card = _card(u["type"])
        if card is None:
            continue
        st = A.unit_stats(A.CARDS[card][1], ENEMY_LEVEL)
        px, py = u["pos"]
        shift = ground_shift(u["type"])
        if shift and u.get("feet_fixed") != u["type"]:
            py += shift - ground_shift(u["feet_fixed"]) if u.get("feet_fixed") else shift    # 種類の判定が変わったら、補正も付け直す
            u["feet_fixed"] = u["type"]
        x, y = (px, py) if st["building"] else A.legal(px, py, st["flying"] or st["jumps"], fallen, st["radius"])
        u["pos"] = [round(x, 2), round(y, 2)]
        u["tile"] = [min(max(int(x), 0), A.COLS - 1), min(max(int(y), 0), A.ROWS - 1)]


def horizon(ctx):
    """何秒先まで模擬戦を進めるか: 試合の残り時間まで (上限 HORIZON_SEC)。延長に入っていたら上限まで。"""
    left = REGULATION_SEC - ctx.match_time
    if left <= 0:
        return HORIZON_SEC
    return min(HORIZON_SEC, max(HORIZON_MIN, left))


def board(ctx, cards):
    """いまの盤面を写した Arena を作る。cards は bot の性能表 (自分のカードのレベルを読む)。"""
    arena = A.Arena(seed=0, king_level=KING_LEVEL)
    fallen = False
    for key, tower in arena.towers.items():
        hp = ctx.towers.get(key)
        if hp == 0:
            tower.hp = 0.0
            fallen = True
        elif hp:
            tower.hp = float(min(hp, tower.maxhp))
    if fallen:
        arena._dirty = True
        arena._bury()                # 折れたタワーを片付け、キングタワーを起こす
        arena.over = False
    for u in ctx.enemies:
        name = stand_in(u, ctx.enemies)
        if name is None:
            continue
        col, row = u.get("pos") or (u["tile"][0] + 0.5, u["tile"][1] + 0.5)
        # 樽ゴブのように「これから現れる」敵は、現れる時刻に置く
        arena.add_unit("enemy", name, col, row, level=u.get("level", ENEMY_LEVEL), at=max(u.get("eta", ctx.now) - ctx.now, 0.0),
                       ready="eta" not in u and u.get("age", 9.0) >= 1.0,     # もう場にいる敵は、出現の待ち時間なしで動かす
                       hp=u.get("hp"))                                          # 体力ゲージから読んだ残り体力 (読めていなければ満タン)
    # 自分のユニットと建物: 画面で確かめた記録 (倒された・壊されたものは入らない)
    for (name, col, row), hp in zip(ctx.own.on_field(ctx.now), ctx.own.on_field_hp(ctx.now)):
        card = _card(name)
        if card is None:
            continue
        if getattr(ctx.own, "world", None) is not None:      # 盤面の記憶からは 1 体ずつ来る
            arena.add_unit("own", card, col, max(row, 0.5), level=cards.get(name, {}).get("level", 9), ready=True, hp=hp)
        else:
            arena.add("own", card, col, max(row, 0.5), level=cards[name].get("level", 9), ready=True, hp=hp)
    return arena


def _score(result):
    """模擬戦の結果を 1 つの数字に: 敵タワーへのダメージと落とした本数 - 自分のタワーの同じもの (エリクサー換算)。"""
    per = learning.damage_per_elixir()
    towers = result["towers"]
    crowns = sum(1 for k, t in towers.items() if k.startswith("enemy") and t["hp"] <= 0)
    lost = sum(1 for k, t in towers.items() if k.startswith("own") and t["hp"] <= 0)
    score = (result["tower_damage"]["enemy"] - result["tower_damage"]["own"]) / per + CROWN_VALUE * (crowns - lost)
    if towers["enemy_king"]["hp"] <= 0:
        score += WIN_VALUE           # キングタワーを落とせば、その場で勝ち
    if towers["own_king"]["hp"] <= 0:
        score -= WIN_VALUE
    return score


# ── 考え方の設定 ──────────────────────────────────────────────────────────────
# FULL は省略なし: 候補を 1 つ調べるたびに「何も出さない場合」も計算し直し、同じ候補も何度でも計算し、時間いっぱいまで進める。
# 下の 3 つは、答えを変えずに計算だけ減らす省略 (tools/think_bench.py で、答えが 1 つも変わらないことを確かめてある):
#   base_once  何も出さない場合の結果は、同じ盤面なら 1 回だけ計算して使い回す
#   memo       同じ盤面で同じ手 (カードと場所) を二度きかれたら、前の答えを返す (いくつもの戦術が同じ手を調べる)
#   quiet_stop タワー以外のユニットがいなくなったら、そこで止める (それ以降は何も起きない)
#   fight      模擬戦で進めるのは、いま盤面にいるユニット同士の戦いが片付くところ (FIGHT_SEC) まで。そこで生き残った
#              ユニットは、そのまま 35 秒歩かせてタワーを殴らせる (= 相手も自分も何も出さない前提) のではなく、
#              脅威の見積もり (threat.py: 相手が平均的な守りを出してくる前提) で価値を測る。これは答えを変える
FULL = {"base_once": False, "memo": False, "quiet_stop": False, "fight": False}
DEFAULT = {"base_once": True, "memo": True, "quiet_stop": True, "fight": True}
SEARCH = dict(DEFAULT)
STATS = {"runs": 0, "sim_sec": 0.0}      # 模擬戦を回した回数と、進めた秒数 (計測用)
_BASE, _MEMO = {}, {}


def reset():
    """前の盤面から持ち越しているもの (覚えてある結果) を捨てる。"""
    _BASE.clear()
    _MEMO.clear()


def _run(arena, until):
    if SEARCH["fight"]:
        # いま盤面にいるユニット同士の戦いが片付くところまで進める
        for i in range(int(round((until - arena.t) / arena.dt))):
            arena.step()
            if arena.over or (i % 5 == 4 and _settled(arena)):
                break
        result = arena.result()
    else:
        result = arena.run(until, stop_when_quiet=SEARCH["quiet_stop"])
    STATS["runs"] += 1
    STATS["sim_sec"] += result["time"]
    return result


def _settled(arena):
    """戦いが片付いたか: どちらかの陣営に (タワーと建物以外の) ユニットがいなくなった。
    または FIGHT_SEC たっても、敵味方のユニットが CONTACT マス以内に 1 組もいない (別々のレーンを進んでいて、ぶつからない)。"""
    if arena._queue:
        return False
    own = [u for u in arena.sides[0] if not u.tower and not u.building and u.hp > 0.0]
    foe = [u for u in arena.sides[1] if not u.tower and not u.building and u.hp > 0.0]
    if not own or not foe:
        return True
    if arena.t < FIGHT_SEC:
        return False
    return not any((a.x - b.x) ** 2 + (a.y - b.y) ** 2 <= CONTACT ** 2 for a in own for b in foe)


def board_key(ctx):
    """模擬戦の結果を左右するもの全部 (敵、自分のユニット、タワー、残り時間)。これが同じなら、同じ手の結果も同じ。
    手札は入らない。"""
    key = ctx.__dict__.get("_board_key")
    if key is None:
        key = ctx.__dict__["_board_key"] = (
            ctx.match_time, ctx.elixir, ctx.enemy_elixir,
            tuple((u.get("id"), u["type"], tuple(u.get("pos") or u["tile"]), u.get("level"), u.get("hp"), u.get("eta"),
                   u.get("age", 9.0) >= 1.0) for u in ctx.enemies),
            tuple(ctx.own.on_field(ctx.now)), tuple(ctx.own.on_field_hp(ctx.now)),
            tuple(sorted(ctx.towers.items(), key=lambda kv: kv[0])))
    return key


FIGHT_SEC = 12.0             # これだけ進めても敵味方がぶつかっていなければ、そこで止める (守りの模擬戦 duel と同じ長さ)
CONTACT = 7.0                # 敵味方のユニットがこの距離 (マス) 以内にいれば、まだ戦いの途中
_BACK = {}


def _card_of(cards, unit_name):
    """模擬戦のユニット名 (bat など) を、bot のカード名 (bats など) に直す。分からなければ None。"""
    if not _BACK:
        for name, c in cards.items():
            card = _card(name)
            if card is not None and c.get("type") == "troop":
                _BACK.setdefault(A.unit_stats(A.CARDS[card][1], c.get("level", 9))["name"], name)
    return _BACK.get(unit_name)


def until(ctx):
    return horizon(ctx)


def outcome(ctx, cards, result, spent=0):
    """模擬戦の結果の点数。fight の設定なら、戦いが片付いたあとに生き残ったユニットの価値を足し引きする:
    自分のユニットは、敵のタワーへ向かう攻めとして (相手が守りを出す前提で) どれだけの価値があるか。
    敵のユニットは、こちらのタワーへ向かう攻めとして (こちらが残りのエリクサーで守る前提で) どれだけの価値があるか。"""
    score = _score(result)
    if not SEARCH["fight"]:
        return score
    per = learning.damage_per_elixir()
    p = threat.params()
    passed = result["time"] / threat.REGEN_SEC
    foe = None if ctx.enemy_elixir is None else min(10.0, ctx.enemy_elixir + passed)
    mine = min(10.0, max(ctx.elixir - spent, 0) + passed)
    for lane, lo, hi in (("left", 0.0, 9.0), ("right", 9.0, 18.1)):
        ours = [threat.unit(_card_of(cards, u["name"]), cards, u["row"], u["frac"]) for u in result["units"]
                if u["side"] == "own" and lo <= u["col"] < hi and _card_of(cards, u["name"])]
        if ours:
            guards = [{"hp": max(float(u["hp"]), 1.0), "building": not threat.ENEMY.get(u["name"], {}).get("speed"),
                       "dps": (threat.ENEMY.get(u["name"], {}).get("damage") or 0) / max(threat.ENEMY.get(u["name"], {}).get("hit_speed") or 1.0, 0.1)}
                      for u in result["units"] if u["side"] == "enemy" and lo <= u["col"] < hi and u["row"] <= A.ROWS / 2]
            score += threat.assess(ours, _target(result, "enemy", lane), foe, per, guards, p=p)["value"]
        theirs = [threat.enemy_unit(u["name"], A.ROWS - u["row"], u["frac"]) for u in result["units"]
                  if u["side"] == "enemy" and lo <= u["col"] < hi and threat.ENEMY.get(u["name"], {}).get("speed")]
        if theirs:
            score -= threat.assess(theirs, _target(result, "own", lane), mine, per, p=p)["value"]
    return score


def _target(result, side, lane):
    """模擬戦のあと、side の lane のタワー (折れていればキングタワー) を、攻める側から見た形で返す。"""
    tower = result["towers"][f"{side}_{lane}"]
    kind, key = "princess", f"{side}_{lane}"
    if tower["hp"] <= 0:
        kind, key, tower = "king", f"{side}_king", result["towers"][f"{side}_king"]
    row = A.TOWER_POS[key][1]
    return {"row": row if side == "enemy" else A.ROWS - row, "hp": max(float(tower["hp"]), 1.0),
            "dps": threat.TOWER[kind]["dps"], "range": threat.TOWER[kind]["range"]}


def base_score(ctx, cards):
    """何も出さない場合の点数。"""
    key = board_key(ctx)
    if not SEARCH["base_once"] or _BASE.get("key") != key:
        _BASE.update(key=key, score=outcome(ctx, cards, _run(board(ctx, cards), until(ctx))))
    return _BASE["score"]


def evaluate(ctx, cards, plays):
    """plays = [(カード名, (col, row)), ...] を今出した場合の得 (エリクサー換算、コスト込み) と、模擬戦の結果を返す。
    得 = 出した場合の点数 - 何も出さない場合の点数 - カードのコスト。"""
    if SEARCH["memo"]:
        key = board_key(ctx)
        if _MEMO.get("key") != key:
            _MEMO.clear()
            _MEMO["key"] = key
        move = tuple((name, tuple(tile)) for name, tile in plays)
        if move not in _MEMO:
            _MEMO[move] = _evaluate(ctx, cards, plays)
        return _MEMO[move]
    return _evaluate(ctx, cards, plays)


def _evaluate(ctx, cards, plays):
    base = base_score(ctx, cards)
    arena = board(ctx, cards)
    cost = 0
    for i, (name, (col, row)) in enumerate(plays):
        card = _card(name)
        if card is None:
            return None, None
        lane = "left" if col < 9 else "right"
        low = 11 if ctx.towers.get(f"enemy_{lane}") == 0 else 17     # 倒したレーンは敵陣の中 (行 11 まで) に置ける
        arena.add("own", card, col + 0.5, max(row, low) + 0.5, level=cards[name].get("level", 9), at=0.3 * i)
        cost += cards[name]["cost"]
    result = _run(arena, until(ctx))
    return outcome(ctx, cards, result, cost) - base - cost, result


def best(ctx, cards, options):
    """options = [(スロット, カード名, (col, row)), ...] のうち、得が一番大きいものを (得, その option, 結果) で返す。
    どれも計算できなければ None。"""
    rated = []
    for opt in options:
        gain, result = evaluate(ctx, cards, [(opt[1], opt[2])])
        if gain is not None:
            rated.append((gain, opt, result))
    return max(rated, key=lambda r: r[0]) if rated else None
