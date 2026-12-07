"""攻めの脅威を、ユニットの性能から見積もる。

「このカードを出したら、タワーにどれだけ入るか」を、相手が何もしない前提 (模擬戦を 35 秒回して数える) で見積もると、
どんな攻めも得に見える (過去の単体の攻め 155 回: 見込み 5382、実際 886)。橋前にナイトを 1 体出しても、まず通らない。
ここでは、相手のカードは読まずに、攻めの一団が「どれだけの体力と火力で、どれだけの速さで迫るか」と
「それがどれだけ止めやすいか」から見積もる。使うのはユニットの性能の数字だけで、カードごとの決まりは持たない。

考え方:
- 相手は、タワーに加えて「平均的な守り」を出してくる。守りの強さは使うエリクサーに比例し、1 エリクサーあたりの
  体力と火力は、ゲームの全カードの中央値 (GUARDS)。型は 3 つ: 群れ (火力が高く 1 体が脆い)、単体 (硬い)、
  建物 (建物だけを狙うユニットを引き寄せる。相手が建物を見せているときだけ)
- 攻めのユニットは、今いる場所からタワーへ歩く。足が遅いほど、着くまでに長く撃たれ、相手のエリクサーも貯まる
- ユニットを狙うユニット (ナイトなど) は、守りが出てくるとそれを殴りに行って足が止まる。建物だけを狙うユニット
  (ホグライダー、ジャイアント) は守りを無視してタワーへ進む。だからホグは 1 発は入り、ナイトは入らない
- タワーと守りが撃つのは先頭の 1 体。前に硬いユニットがいれば、後ろのユニットはその間ずっと殴れる。
  守りの火力は一定なので、一団の合計体力が増えたぶん全員が長く殴れる (コンビが強くなるのは、ここから自然に出る)
- 範囲攻撃のユニットは群れの守りをまとめて削るので、相手は硬い単体の守りを選ぶことになり、火力が落ちる
- ダメージはタワーの残り体力で頭打ち。落とせるだけの火力がもうあるなら、足しても得は増えず、コストぶん損になる
- 相手は、使うエリクサー E と守りの型を、こちらの得 (入ったダメージの価値 + 相手が使った E) が最小になるように選ぶ。
  すぐ出せるのは相手の推定エリクサー (着くまでに貯まる分を足す) まで。それより多く使うなら、攻めが続いている間に
  貯まった分をあとから足す形になる。安く止められる攻めほど、得は小さい

調整できる数字 (learned.json の "threat"。人の評価で動かす):
- defence: 守りの効率 (1.0 = 全カードの中央値どおり)。相手は効くカードを選べるので、実際は 1 より大きいはず
- stall:   ユニットを狙うユニットが、守りにどれだけ足を止められるか (1.0 = 守りが生きている間は進めない)
"""
import json
import statistics
from pathlib import Path

from . import arena_sim as A
from . import learning

ENEMY = json.loads((Path(__file__).parent / "enemydata.json").read_text())

STEP = 0.2                 # 計算の刻み (秒)
MAX_SEC = 40.0             # ここまで進めて終わらなければ打ち切る
REACT_SEC = 1.0            # 相手がこちらの攻めを見てから、守りを出すまで
DEPLOY_SEC = 1.0           # 出したカードが動き出すまで (ゲームの決まり)
REGEN_SEC = 2.8            # エリクサー 1 個が貯まる秒数
SPLASH_HITS = 3            # 範囲攻撃 1 回が、群れの何体に当たるか
TOWER_HALF = 1.0           # タワーの中心から縁まで (マス)
BUILDING_AHEAD = 4.0       # 守りの建物が置かれる場所: タワーの何マス手前か
MAX_SPEND = 16             # 相手が 1 回の攻めに使うエリクサーの上限 (攻めが続く間に貯まる分も含めて)
UNKNOWN_ELIXIR = 5.0       # 相手のエリクサーが分からないときの仮定
CROWN_VALUE = 8.0          # タワー 1 本を落とすことの価値 (エリクサー換算。planner と同じ)
LEAK_SEC = 5.6             # この秒数のうちにあふれるエリクサーは、使っても損にならない
START = {"defence": 1.0, "stall": 1.0}
LIMITS = {"defence": (0.4, 4.0), "stall": (0.0, 1.0)}


def _guards():
    """守りの型ごとの、1 エリクサーあたりの体力と火力、1 体の体力。ゲームの全カードの中央値から決める。"""
    swarm, single = [], []
    for name, d in ENEMY.items():
        if name == "unknown" or not d.get("speed") or not d.get("threat") or d.get("kamikaze") or d.get("buildings_only"):
            continue
        row = (d["hp"] / d["threat"], d.get("damage", 0) / max(d.get("hit_speed", 1.0), 0.1) / d["threat"], d["hp"])
        (swarm if (d.get("max_count") or d.get("count") or 1) >= 3 else single).append(row)
    med = lambda rows, i: statistics.median(r[i] for r in rows)
    out = {"swarm": {"hp": med(swarm, 0), "dps": med(swarm, 1), "unit": med(swarm, 2)},
           "single": {"hp": med(single, 0), "dps": med(single, 1), "unit": med(single, 2)}}
    # 建物: 体力と火力は単体と同じ扱い。違いは、建物だけを狙うユニットを引き寄せること
    out["building"] = dict(out["single"])
    return out


GUARDS = _guards()


def _tower_stats():
    arena = A.Arena(seed=0)
    out = {}
    for key, t in arena.towers.items():
        if key.startswith("enemy"):
            out["king" if key.endswith("king") else "princess"] = {
                "dps": t.st["damage"] / t.st["hit_speed"], "range": t.st["range"], "hp": t.maxhp}
    return out


TOWER = _tower_stats()


def params(data=None):
    data = learning.load() if data is None else data
    return dict(START, **data.get("threat", {}))


def unit(name, cards, row, hp=None):
    """自分のカード name のユニット 1 体ぶんの性能 (cards は bot の性能表)。row は今いる行、hp は残り体力の割合。"""
    c = cards[name]
    first = 0.5
    card = A.ALIASES.get(name, name)
    if card in A.CARDS:
        first = A.unit_stats(A.CARDS[card][1], c.get("level", 9))["first"]
    return {"name": name, "hp": c["hp"] * (1.0 if hp is None else max(hp, 0.02)), "damage": c["damage"], "every": c["hit_speed"],
            "first": first, "speed": c["speed"], "range": c["range"], "bonly": bool(c["buildings_only"]),
            "splash": bool(c.get("splash")), "row": row}


def enemy_unit(kind, row, hp=None):
    """敵の種類 kind のユニット 1 体ぶんの性能を、こちらのタワーへ攻めてくる向きで返す (row は自陣の奥を 0 に測り直す)。"""
    d = ENEMY.get(kind) or ENEMY["unknown"]
    return {"name": kind, "hp": d["hp"] * (1.0 if hp is None else max(hp, 0.02)), "damage": d.get("damage", 100),
            "every": d.get("hit_speed", 1.2), "first": 0.5, "speed": d.get("speed", 1.0), "range": d.get("range", 1.2),
            "bonly": bool(d.get("buildings_only")), "splash": bool(d.get("splash")), "row": row}


def assault(units, tower, guard, spend, active_at, standing=(), p=None, have=None):
    """攻めの一団 units が、タワー tower と守りを相手にどこまで入るかを、性能の数字だけで進めて求める。

    units: unit() の一覧 (row はタワーのある陣地の奥を小さい側にした行)
    tower: {"row": タワーの中心の行, "hp": 残り体力, "dps", "range"}
    guard: 守りの型 ("swarm" / "single" / "building")、spend: 守りに使うエリクサー、active_at: 守りが動き出す時刻
    have: 守りが動き出す時点で相手が持っているエリクサー。spend がそれより多ければ、足りないぶんはエリクサーが貯まるたびに
          (REGEN_SEC ごとに 1 個ぶん) 守りに足される。攻めが長引くほど、相手は守りを足せる
    standing: もう場にいる守り [{"hp", "dps", "building"}, ...] (最初から動いている)
    返すのは {"damage": タワーへ入ったダメージ, "time", "alive": 生き残った攻めの体数, "guard_left": 守りの残り体力の割合}。
    """
    p = p or START
    g = GUARDS[guard]
    pools = []
    later = []                                                  # あとから足される守り: [時刻, エリクサー]
    if spend > 0:
        first = spend if have is None else min(spend, max(have, 0.0))
        rest, k = spend - first, 1
        while rest > 1e-9:
            later.append([active_at + k * REGEN_SEC, min(1.0, rest)])
            rest, k = rest - 1.0, k + 1
        if first <= 0.0:                                        # 最初は何も出せない: 貯まった最初の 1 個から
            active_at, first = later[0][0], later.pop(0)[1]
        hp = g["hp"] * first * p["defence"]
        pools.append({"hp": hp, "max": hp, "dps": g["dps"] * first * p["defence"], "unit": g["unit"], "swarm": guard == "swarm",
                      "building": guard == "building", "at": active_at})
    for s in standing:
        pools.append({"hp": s["hp"], "max": s["hp"], "dps": s["dps"], "unit": s["hp"], "swarm": False,
                      "building": bool(s.get("building")), "at": 0.0})
    us = [dict(u, next=None, aim=None) for u in units]
    reach = tower["row"] + TOWER_HALF + tower["range"]          # この行より奥に入ったユニットを、タワーが撃つ
    tower_hp = tower["hp"]
    t, done = 0.0, 0.0
    while t < MAX_SEC and tower_hp > 0.0:
        alive = [u for u in us if u["hp"] > 0.0]
        if not alive:
            break
        while later and t >= later[0][0]:                       # 貯まったエリクサーで守りを足す
            add = later.pop(0)[1]
            q = pools[0]
            q["hp"] = max(q["hp"], 0.0) + g["hp"] * add * p["defence"]
            q["max"] += g["hp"] * add * p["defence"]
            q["dps"] += g["dps"] * add * p["defence"]
        live = [q for q in pools if q["hp"] > 0.0 and t >= q["at"]]
        troop = build = None
        for q in live:
            if q["building"]:
                build = build or q
            else:
                troop = troop or q
        for u in alive:
            inside = u["row"] <= reach
            # 狙う相手: 建物だけを狙うユニットは、守りの建物があればそれ、無ければタワー。ユニットを狙うユニットは、
            # タワーの射程に入ったら、出てきた守り (ユニット、建物) を先に殴る
            if not inside:
                aim = None
            elif u["bonly"]:
                aim = build
            else:
                aim = troop or build
            if aim is not None and aim["building"]:
                stop = tower["row"] + BUILDING_AHEAD + u["range"]
            elif aim is not None:
                stop = None                                     # 守りのユニットは向こうから来る: その場で戦う
            else:
                stop = tower["row"] + TOWER_HALF + u["range"]
            if aim is not u["aim"]:
                u["aim"], u["next"] = aim, None
            held = stop is None and p["stall"] >= 1.0
            if stop is not None and u["row"] > stop:
                u["row"] = max(stop, u["row"] - u["speed"] * STEP)
                u["next"] = None
                continue
            if stop is None and not held:                       # 足止めが弱い設定: 戦いながら、少しずつ前へ進む
                u["row"] = max(tower["row"] + TOWER_HALF + u["range"], u["row"] - u["speed"] * STEP * (1.0 - p["stall"]))
            if u["next"] is None:
                u["next"] = t + u["first"]
            if t >= u["next"]:
                u["next"] += u["every"]
                if aim is None:
                    tower_hp -= u["damage"]
                    done += u["damage"]
                elif aim["swarm"]:
                    # 群れには、1 回の攻撃で 1 体ぶんまでしか入らない。範囲攻撃なら、まとめて SPLASH_HITS 体ぶん
                    aim["hp"] -= min(u["damage"], aim["unit"]) * (SPLASH_HITS if u["splash"] else 1)
                else:
                    aim["hp"] -= u["damage"]
        # タワーと守りが撃つのは、いちばん奥まで来ているユニット (先頭)
        front = [u for u in alive if u["row"] <= reach]
        if front:
            lead = min(front, key=lambda u: u["row"])
            hit = tower["dps"]
            for q in live:
                hit += q["dps"] * (0.5 + 0.5 * max(q["hp"], 0.0) / q["max"])     # 守りは削られると火力も落ちる (1 体なら落ちず、群れなら比例。その中間)
            lead["hp"] -= hit * STEP
        t += STEP
    left = sum(max(q["hp"], 0.0) for q in pools) / max(sum(q["max"] for q in pools), 1e-9) if pools else 0.0
    return {"damage": min(done, tower["hp"]), "time": round(t, 1), "alive": sum(u["hp"] > 0.0 for u in us), "guard_left": left}


_SEEN = {}


def assess(units, tower, elixir, per, standing=(), building=False, p=None):
    """攻めの一団 units の価値 (エリクサー換算) を返す。

    elixir: 相手が今持っているエリクサーの推定 (None なら UNKNOWN_ELIXIR)。per: エリクサー 1 個に相当するタワーダメージ。
    standing: もう場にいる相手の守り。building: 相手が建物を持っているか (持っていれば、建物で引き寄せる守りも選べる)。
    相手は、守りの型と使うエリクサーを、こちらの価値 (入ったダメージの価値 + タワーを落とせば CROWN_VALUE + 相手が使った
    エリクサー) が一番小さくなるように選ぶ。返すのは
    {"value": 価値, "damage": そのとき入るダメージ, "spend": 相手が使うエリクサー, "guard": 守りの型,
     "free": 相手が何も出さなかった場合のダメージ, "elixir": 相手が使えるエリクサー}。
    """
    p = p or params()
    if not units:
        return {"value": 0.0, "damage": 0.0, "spend": 0, "guard": None, "free": 0.0, "elixir": 0.0}
    # 同じような一団を何度もきかれる (いくつもの案が同じレーンを調べる、次の周でもほとんど同じ盤面) ので、答えを覚えておく。
    # 位置は 0.5 マス、体力は 50、エリクサーは 0.5 刻みで同じとみなす (見積もりそのものの粗さより、ずっと細かい)
    key = (tuple(sorted((u["name"], round(u["row"] * 2), round(u["hp"] / 50)) for u in units)),
           tower["row"], round(tower["hp"] / 50), None if elixir is None else round(elixir * 2), round(per),
           tuple(sorted((round(g["hp"] / 50), round(g["dps"] / 10), bool(g.get("building"))) for g in standing)),
           bool(building), p["defence"], p["stall"])
    if key in _SEEN:
        return dict(_SEEN[key])
    if len(_SEEN) > 4000:
        _SEEN.clear()
    reach = tower["row"] + TOWER_HALF + tower["range"]
    # 先頭がタワーの射程に入るまでの時間。その間にも相手のエリクサーは貯まり、守りを出す準備もできる
    arrive = min(max(u["row"] - reach, 0.0) / max(u["speed"], 0.1) for u in units)
    have = min(10.0, (UNKNOWN_ELIXIR if elixir is None else elixir) + arrive / REGEN_SEC)
    active_at = max(arrive, REACT_SEC + DEPLOY_SEC)

    def worth(r):
        return r["damage"] / per + (CROWN_VALUE if r["damage"] >= tower["hp"] else 0.0)

    free = assault(units, tower, "single", 0, 0.0, standing, p)
    best = {"value": worth(free), "damage": free["damage"], "spend": 0, "guard": None}
    for guard in ("swarm", "single") + (("building",) if building else ()):
        for spend in range(1, MAX_SPEND + 1):
            if spend >= best["value"]:
                break                       # これ以上使うと、止めきっても相手の損の方が大きい: 調べるまでもない
            r = assault(units, tower, guard, spend, active_at, standing, p, have)
            value = worth(r) + spend
            if value < best["value"]:
                best = {"value": value, "damage": r["damage"], "spend": spend, "guard": guard}
            if r["damage"] <= 0.0:
                break                       # もう 1 つも入らない: これ以上使っても、相手の損が増えるだけ
    best.update(free=free["damage"], elixir=round(have, 1))
    _SEEN[key] = dict(best)
    return best


def leak(elixir, enemy=None):
    """今カードを出さずに待つと、LEAK_SEC のうちに「相手より多く」あふれるエリクサー。そのぶんは、使っても損にならない。

    損得は相手との差で決まる: 自分があふれている間、相手も同じだけあふれているなら、待っても差は付かない
    (相手も出さなければ損ではなく、相手が出せばそのカードを見てから合わせられる)。enemy は相手のエリクサーの推定で、
    分からなければ「相手はあふれない」とみなす。"""
    own = max(0.0, (elixir or 0) + LEAK_SEC / REGEN_SEC - 10.0)
    theirs = 0.0 if enemy is None else max(0.0, enemy + LEAK_SEC / REGEN_SEC - 10.0)
    return max(0.0, own - theirs)


def update(play, good, data=None):
    """人の評価 1 件ぶん、調整できる数字を動かす。play は {"gain", "gain_defence_up", "gain_stall_down"}:
    その手の得と、守りの効率を上げたとき・足止めを弱めたときの得。good は、その手が良い手だったか。
    見積もりと評価が食い違ったときだけ動かす (得だと見積もったのに悪い手 → 守りを強く見る、など)。"""
    data = learning.load() if data is None else data
    p = params(data)
    step = 0.06
    if good and play["gain"] <= 0:          # 低く見積もりすぎ: 守りを弱く見る。足止めが効きすぎなら弱める
        p["defence"] *= 1 - step
        if play.get("gain_stall_down", play["gain"]) > play["gain"]:
            p["stall"] -= step
    elif not good and play["gain"] > 0:     # 高く見積もりすぎ: 守りを強く見る
        p["defence"] *= 1 + step
        p["stall"] += step
    for k, (lo, hi) in LIMITS.items():
        p[k] = round(min(max(p[k], lo), hi), 3)
    data["threat"] = p
    return data
