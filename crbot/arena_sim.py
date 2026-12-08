"""位置つきの模擬戦 (アリーナ・シミュレーター)。

tactics.duel() は「全員が 1 か所で殴り合う」計算だが、こちらはユニットの位置・移動・視界 (敵に気付く距離)・
誰が誰を狙うか・タワーの射程を、実際のアリーナ (18 x 32 マス) の上で進める。

    from crbot.arena_sim import Arena
    a = Arena(seed=0, king_level={"own": 9, "enemy": 9})
    a.add("enemy", "giant", 3.5, 10.5, level=8)             # (列, 行) は小数の位置。マス (c, r) の中心は (c+0.5, r+0.5)
    a.add("own", "tombstone", 8.5, 21.5, level=8, at=2.0)   # 2 秒後に出す
    result = a.run(30.0)                                     # record=True で再生用のコマも返す

数字は data/cards_stats.json (RoyaleAPI cr-api-data、2023 年 10 月版) から直接読む。データに無くて
仮に決めた値は、すぐ下の「仮定した定数」にまとめてある (docs/arena_sim.md にも一覧がある)。

このモジュールは読み込んだだけでは何もしない (データは最初に使うときに読む)。bot 本体からはまだ使っていない。

モデル化していないもの: 呪文、突進・ダッシュなどの特殊能力、スタン・スロー・レイジ、進化・ヒーロー、
ノックバック、建物をよける正確な経路探索、ポケット (タワーが折れた後の前線) への配置、エリクサー、
弾が飛ぶ時間 (攻撃は撃った瞬間に当たる)、ボムタワーや風船が死に際に落とす爆弾、
ゴブリンジャイアントが背負った槍ゴブリンの攻撃 (倒れたときに 2 体出るところだけ再現)。
"""
import json
import math
import random
import time
from pathlib import Path

DATA_FILE = Path(__file__).parent.parent / "data" / "cards_stats.json"
FIRST_LEVEL = {"Common": 1, "Rare": 3, "Epic": 6, "Legendary": 9, "Champion": 11}

# ── アリーナの形 (bot と同じ座標。行 0 が敵陣の奥、行 31 が自陣の奥) ─────────────────
COLS, ROWS = 18, 32
RIVER_TOP, RIVER_BOTTOM = 15.0, 17.0      # 川は行 15〜16 (y が 15.0〜17.0 の帯)
BRIDGE_X = (3.5, 14.5)                    # 左右の橋の中心の列
TOWER_POS = {                             # タワーの中心
    "own_left": (3.5, 25.5), "own_right": (14.5, 25.5), "own_king": (9.0, 29.0),
    "enemy_left": (3.5, 6.5), "enemy_right": (14.5, 6.5), "enemy_king": (9.0, 3.0),
}
TOWER_ORDER = ("own_left", "own_right", "own_king", "enemy_left", "enemy_right", "enemy_king")

# ── 仮定した定数 (データに無いので決めた値。実戦と違えばここを直す) ─────────────────
DT = 0.1                  # 1 コマの長さ (秒)
SIGHT_CAP = 99.0          # 視界の上限 (タイル)。いまは掛けていない: データの値 (ホグライダー 9.5、ジャイアント 7.5、
                          # ほか 5.5 前後) をそのまま使う。一度 7.5 に揃えたが、端から出したホグが中央の大砲に
                          # 釣られなくなり、実際と合わなかった。視界は中心同士の距離で測る
TOWER_BIAS = 2.0          # 建物狙いのユニットが狙いを選ぶとき、タワーまでの距離に足す量 (タイル)。
                          # 端から出したホグが中央の大砲に釣られる、という実際の動きに合わせた値
# 敵が近くにいる間だけ兵を出す建物: データ上の名前 → (反応する距離, 出す間隔の秒数)。
# 公開データ (2023 年) のゴブリンの小屋は「11 秒ごとに 3 体」の古い仕様なので、いまの仕様に置き換えている。
# 距離と間隔はデータに無く、仮の値 (実際の動きを見て直す)
THROWN = {"goblin_barrel": ("goblins", 3, 400 / 60.0)}    # 樽ゴブ: 中身、体数、樽の速さ (タイル/秒、ゲームのデータ)
# 1 枚で 2 種類のユニットが出るカード: (中身のカード, 体数) の組。出すと、それぞれが同じ点に出る
# (ゲームでは前後に分かれて並ぶが、並びはまだ測っていないので、どちらも置いた点のまわりに置く)
MIXED = {"goblin_gang": (("goblins", 3), ("spear_goblins", 3))}
SPAWN_WHEN_NEAR = {"GoblinHut": (6.5, 1.9)}
KEEP_MARGIN = 1.0         # 狙いを乗り換えるのは、別の相手がこの距離 (タイル) 以上近いときだけ
BRIDGE_HALF = 1.0         # 橋の幅の半分 (橋は 2 マス幅)。中心がこの内側にいれば橋の上
BRIDGE_AIM_HALF = 0.6     # 橋を渡るときに狙う幅の半分 (端すぎる所は歩かない)
RETARGET_SEC = 0.3        # まだ殴り始めていないユニットが、狙いを選び直す間隔
LOCK_SLACK = 0.3          # 殴っている相手がこの距離まで射程から出ても、狙いを変えない
SPAWN_FIRST_SEC = 1.0     # 建物 (墓石・小屋) が出てから最初の 1 体を出すまで (データに無い。ネクロはデータの 1.0 秒)
SPAWN_DEPLOY_SEC = 0.5    # 墓石やネクロが出したユニットが動き出すまで (死に際に出るユニットはデータの値があればそれ)
TROOP_SPAWN_RADIUS = 1.0  # ネクロがスケルトンを出す位置 (自分からの距離)。データは 2.0 だが見た目に合わせた
GROUP_RADIUS = 0.6        # 複数体のカードの並びの半径 (データに summon_radius が無いカード)
COLLIDE_SCALE = 0.7       # ユニット同士は、半径の合計のこの割合まで重なれる (群れは少し重なって見える)
BLOCK_LATERAL = 0.6       # 自分より重い味方が真正面 (横ずれが、重なれる距離のこの割合まで) にいたら、回り込まずに後ろから押す (攻撃中の味方は押せないので待つ)
RAM_SPEED_FACTOR = 1.5    # 攻城バーバリアンの速さ: 歩き (データ) と突進 (2 倍) の中間
JITTER = 0.03             # 出す位置に付ける小さなばらつき (真正面でぶつかって動けなくなるのを防ぐ)
CHAIN_RADIUS = 2.5        # エレクトロスピリットの連鎖を「この半径の範囲攻撃」とみなす (データは 4.0 マス以内を 9 体まで)
SPEED_SCALE = 1.17        # 歩く速さの補正: 実戦の画面で測った速さは、データの値 (÷60) の約 1.17 倍だった (8 種類で 1.16〜1.19 倍)
EDGE = 0.3                # アリーナの端からこれより外へは出ない
# 距離の測り方: 射程も視界も「中心どうしの距離 - 両方の半径」で比べる (体の端から端まで)。
# 最初の攻撃: 相手が射程に入ってから (攻撃間隔 - load_time) 秒後。歩いている間に load_time ぶんは構え終わっている。
# 範囲攻撃: 当たった相手の中心から「半径 + 相手の体の半径」以内にいる敵全員に同じダメージ。
#           近接の範囲攻撃で、半径が自分の届く距離以上のもの (バルキリー) は自分の周りに当たる。

# ── カード名 (bot が使う名前) → (種別, データ上の名前, 1 枚で出る体数) ─────────────────
CARDS = {
    "knight": ("troop", "Knight", 1), "archers": ("troop", "Archer", 2), "goblins": ("troop", "Goblin", 4),
    "spear_goblins": ("troop", "SpearGoblin", 3), "giant": ("troop", "Giant", 1), "pekka": ("troop", "Pekka", 1),
    "minions": ("troop", "Minion", 3), "minion_horde": ("troop", "Minion", 6), "witch": ("troop", "Witch", 1),
    "barbarians": ("troop", "Barbarian", 5), "skeletons": ("troop", "Skeleton", 3),
    "skeleton_army": ("troop", "Skeleton", 15), "valkyrie": ("troop", "Valkyrie", 1),
    "bomber": ("troop", "Bomber", 1), "musketeer": ("troop", "Musketeer", 1),
    "baby_dragon": ("troop", "BabyDragon", 1), "wizard": ("troop", "Wizard", 1),
    "mini_pekka": ("troop", "MiniPekka", 1), "hog_rider": ("troop", "HogRider", 1),
    "battle_ram": ("troop", "BattleRam", 1), "mega_minion": ("troop", "MegaMinion", 1),
    "bats": ("troop", "Bat", 5), "skeleton_dragons": ("troop", "SkeletonDragon", 2),
    "goblin_giant": ("troop", "GoblinGiant", 1), "electro_spirit": ("troop", "ElectroSpirit", 1),
    "fire_spirit": ("troop", "FireSpirits", 1), "ice_spirit": ("troop", "IceSpirits", 1),
    "ice_golem": ("troop", "IceGolemite", 1), "golem": ("troop", "Golem", 1),
    "royal_giant": ("troop", "RoyalGiant", 1), "balloon": ("troop", "Balloon", 1),
    "goblin_brute": ("troop", "GoblinBrawler", 1),
    "elite_barbarians": ("troop", "AngryBarbarian", 2),
    "royal_recruits": ("troop", "Recruit", 6), "guards": ("troop", "SkeletonWarrior", 3),
    "tombstone": ("building", "Tombstone", 1), "cannon": ("building", "Cannon", 1),
    "bomb_tower": ("building", "BombTower", 1), "inferno_tower": ("building", "InfernoTower", 1),
    "goblin_cage": ("building", "GoblinCage", 1), "goblin_hut": ("building", "GoblinHut", 1),
    "tesla": ("building", "Tesla", 1), "barbarian_hut": ("building", "BarbarianHut", 1),
}
# bot が敵ユニットに付けている単数形の名前 (画面で 1 体ずつ見分けた名前) → カード名
ALIASES = {"goblin": "goblins", "skeleton": "skeletons", "barbarian": "barbarians", "bat": "bats",
           "minion": "minions", "archer": "archers", "spear_goblin": "spear_goblins",
           "skeleton_dragon": "skeleton_dragons", "elite_barbarian": "elite_barbarians", "royal_recruit": "royal_recruits", "guard": "guards"}
_NAME_OF = {}                 # データ上の名前 → bot の名前 (単数形があればそれ)
for _alias, _card in ALIASES.items():
    _NAME_OF[CARDS[_card][1]] = _alias
for _card, (_kind, _cname, _n) in CARDS.items():
    _NAME_OF.setdefault(_cname, _card)
_NAME_OF.update({"PrincessTower": "princess_tower", "KingTower": "king_tower"})

_DATA = None
_STATS = {}


def _register_all():
    """上の一覧に無いユニットも、ゲームのデータから自動で使えるようにする (1 枚で 1 種類のユニットが出るカードすべて)。
    名前はデータ上のユニット名を小文字にしたもの (Prince → prince)。特別な動き (突進など) は再現されないが、
    体力・攻撃力・速さ・射程はデータどおりになる。"""
    have = {cname for _, cname, _ in CARDS.values()}
    for card in _data()["troops"].values():
        char = card.get("summon_character")
        if not char or char in have or card.get("summon_character_second") or char not in _data()["chars"]:
            continue
        if not _data()["chars"][char].get("hitpoints_per_level"):
            continue
        key = "".join("_" + ch.lower() if ch.isupper() and i else ch.lower() for i, ch in enumerate(char))
        if key not in CARDS:
            CARDS[key] = ("troop", char, int(card.get("summon_number") or 1))
            _NAME_OF.setdefault(char, key)
            have.add(char)


def _data():
    """性能データを読む (最初に使うときに 1 回だけ)。"""
    global _DATA
    if _DATA is None:
        raw = json.loads(DATA_FILE.read_text())
        _DATA = {
            "chars": {u["name"]: u for u in raw["characters"] if u.get("name")},
            "buildings": {u["name"]: u for u in raw["building"] if u.get("name")},
            "projs": {u["name"]: u for u in raw["projectile"] if u.get("name")},
            "troops": {u["name"]: u for u in raw["troop"] if u.get("name")},
        }
    return _DATA


def flying_height(cname):
    """データ上の名前 cname のユニットが、地面から浮いている高さ (飛ばないユニットは 0)。"""
    return float(_data()["chars"].get(cname, {}).get("flying_height") or 0)


def card_info(name):
    """bot のカード名 (単数形でもよい) → (種別, データ上の名前, 1 枚で出る体数)。"""
    if name in THROWN:                       # 投げ込まれる樽は、中身のユニットとして扱う
        kind, cname, _ = CARDS[THROWN[name][0]]
        return kind, cname, THROWN[name][1]
    return CARDS[ALIASES.get(name, name)]


def unit_stats(cname, level):
    """データ上の名前 cname のユニット (建物・タワーも) の、表示レベル level での性能。"""
    key = (cname, level)
    s = _STATS.get(key)
    if s is not None:
        return s
    d = _data()
    is_building = cname not in d["chars"]
    c = d["buildings"][cname] if is_building else d["chars"][cname]
    hps = c["hitpoints_per_level"]
    i = min(max(level - FIRST_LEVEL[c["rarity"]], 0), len(hps) - 1)
    scale = hps[i] / hps[0]                       # レベルごとの表が無い数字 (死に際のダメージなど) に掛ける倍率
    proj = d["projs"].get(c.get("projectile") or "")
    if proj and not proj.get("damage_per_level") and proj.get("spawn_projectile"):
        proj = d["projs"].get(proj["spawn_projectile"])      # 花火のように、着弾してから爆発する弾
    damage, splash, melee_area = 0.0, 0.0, False
    if proj and proj.get("damage_per_level"):
        per = proj["damage_per_level"]
        damage = float(per[min(i, len(per) - 1)])
        splash = (proj.get("radius") or 0) / 1000
        if proj.get("chained_hit_radius") and not splash:
            splash = CHAIN_RADIUS
    elif c.get("damage_per_level"):
        damage = float(c["damage_per_level"][i])
        splash = (c.get("area_damage_radius") or 0) / 1000
        melee_area = splash > 0
    speed = (c.get("speed") or 0) / 60 * SPEED_SCALE
    kamikaze = bool(c.get("kamikaze"))
    if kamikaze and c.get("damage_special") and c.get("damage"):
        damage *= c["damage_special"] / c["damage"]          # 攻城バーバリアン: いつも突進で当たるとみなす
        speed *= RAM_SPEED_FACTOR
    hit_speed = (c.get("hit_speed") or 1000) / 1000
    load = (c.get("load_time") or 0) / 1000
    rng = (c.get("range") or 0) / 1000
    radius = (c.get("collision_radius") or 500) / 1000
    ramp = None
    if c.get("variable_damage2") and damage:                # インフェルノ: 同じ相手を焼き続けると 3 段階で強くなる
        ramp = ((c.get("variable_damage_time1") or 0) / 1000,
                ((c.get("variable_damage_time1") or 0) + (c.get("variable_damage_time2") or 0)) / 1000,
                damage, c["variable_damage2"] * scale, (c.get("variable_damage3") or c["variable_damage2"]) * scale)
    spawn = None                                             # 定期的に出すユニット: (名前, 体数, 待ち, 間隔, 最初まで)
    death_spawn = None                                       # 死に際に出すユニット: (名前, 体数, 動き出すまで, 半径)
    if c.get("spawn_character") in d["chars"] and c.get("spawn_pause_time") and not c.get("spawn_attach"):
        spawn = (c["spawn_character"], int(c.get("spawn_number") or 1), c["spawn_pause_time"] / 1000,
                 (c.get("spawn_interval") or 0) / 1000,
                 (c["spawn_start_time"] / 1000) if c.get("spawn_start_time") else SPAWN_FIRST_SEC)
    if c.get("death_spawn_character") in d["chars"]:
        death_spawn = (c["death_spawn_character"], int(c.get("death_spawn_count") or 1),
                       (c["death_spawn_deploy_time"] / 1000) if c.get("death_spawn_deploy_time") else SPAWN_DEPLOY_SEC,
                       (c.get("death_spawn_radius") or 600) / 1000)
    elif c.get("spawn_attach") and c.get("spawn_character"):
        # ゴブリンジャイアント: 背中の槍ゴブリンは、倒れたときに地面に降りるところだけ再現する
        death_spawn = ("SpearGoblin", int(c.get("spawn_number") or 1), 0.7, 0.9)
    s = {
        "cname": cname, "name": _NAME_OF.get(cname, cname), "level": level,
        "hp": float(hps[i]), "damage": damage, "splash": splash,
        "shield": float(c.get("shield_hitpoints") or 0) * scale,     # 盾の体力 (親衛隊、ガードなど)
        "splash_self": melee_area and splash >= rng + radius,
        "hit_speed": hit_speed, "first": (hit_speed - load) if load < hit_speed else load,
        "range": rng, "sight": min((c.get("sight_range") or c.get("range") or 0) / 1000, SIGHT_CAP),
        "speed": speed, "radius": radius, "mass": float(c.get("mass") or 0) or 1.0,
        "flying": (c.get("flying_height") or 0) > 0,
        "air": bool(c.get("attacks_air")), "ground": bool(c.get("attacks_ground")),
        "bonly": bool(c.get("target_only_buildings")), "kamikaze": kamikaze,
        "jumps": bool(c.get("jump_enabled")), "building": is_building,
        "deploy": (c.get("deploy_time") or 0) / 1000,
        "lifetime": (c.get("life_time") or 0) / 1000,
        "ramp": ramp, "spawn": spawn, "death_spawn": death_spawn,
        "death_damage": (c.get("death_damage") or 0) * scale, "death_radius": (c.get("death_damage_radius") or 0) / 1000,
    }
    if is_building and s["range"] and s["damage"]:
        s["sight"] = s["range"]                              # 動かないものは、射程に入った敵しか相手にできない
    _STATS[key] = s
    return s


_RADIUS = {}


def _line_width(cname, n):
    """横一列に並んで出るカードの、列の幅 (タイル)。データの summon_width。そうでないカードは 0。"""
    for card in _data()["troops"].values():
        if card.get("summon_character") == cname and (card.get("summon_number") or 1) == n and card.get("summon_width"):
            return card["summon_width"] / 1000
    return 0.0


def _group_radius(cname, n):
    """複数体のカードを出すときの並びの半径 (データの summon_radius。無ければ GROUP_RADIUS)。"""
    key = (cname, n)
    if key not in _RADIUS:
        _RADIUS[key] = GROUP_RADIUS
        for card in _data()["troops"].values():
            if (card.get("summon_character") == cname and (card.get("summon_number") or 1) == n
                    and card.get("summon_radius")):
                _RADIUS[key] = card["summon_radius"] / 1000
                break
    return _RADIUS[key]


def card_stats(name, level):
    """bot のカード名での性能 (unit_stats の結果に、1 枚の体数 count を足したもの)。"""
    kind, cname, count = card_info(name)
    s = dict(unit_stats(cname, level))
    s["count"] = count
    return s


def can_deploy(side, col, row):
    """side ("own" / "enemy") が (col, row) にユニットを置けるか (自陣だけ。ポケットは未対応)。"""
    if not (0 <= col <= COLS and 0 <= row <= ROWS):
        return False
    return row >= RIVER_BOTTOM if side == "own" else row <= RIVER_TOP


_register_all()


class Unit:
    """場にいる 1 体 (建物・タワーも同じ形)。side は 0 = 自分, 1 = 敵。"""
    __slots__ = ("uid", "side", "name", "level", "st", "x", "y", "hp", "maxhp", "shield", "speed", "range", "sight",
                 "hs", "first", "dmg", "splash", "splash_self", "flying", "air", "gnd", "bonly", "kamikaze",
                 "walker", "jumper", "building", "tower", "active", "r", "mass", "decay", "deploy", "cool", "target",
                 "seen", "locked", "scan", "sp_t", "sp_k", "ramp", "ramp_t", "px", "py", "born", "died", "cause", "gone")

    def __init__(self, uid, side, st, x, y, deploy, now):
        self.uid = uid
        self.side = side
        self.st = st
        self.name = st["name"]
        self.level = st["level"]
        self.x = x
        self.y = y
        self.hp = self.maxhp = st["hp"]
        self.shield = st.get("shield", 0.0)
        self.speed = st["speed"]
        self.range = st["range"]
        self.sight = st["sight"]
        self.hs = st["hit_speed"]
        self.first = st["first"]
        self.dmg = st["damage"]
        self.splash = st["splash"]
        self.splash_self = st["splash_self"]
        self.flying = st["flying"]
        self.air = st["air"]
        self.gnd = st["ground"]
        self.bonly = st["bonly"]
        self.kamikaze = st["kamikaze"]
        self.walker = not st["flying"] and not st["jumps"] and st["speed"] > 0   # 橋を渡らないと川を越えられない
        self.jumper = bool(st["jumps"])
        self.building = st["building"]
        self.tower = 0                    # 1 = プリンセスタワー, 2 = キングタワー
        self.active = True                # キングタワーは起きるまで False
        self.r = st["radius"]
        self.mass = st["mass"]
        self.decay = st["hp"] / st["lifetime"] if st["lifetime"] else 0.0   # 建物が 1 秒に失う HP
        self.deploy = deploy
        self.cool = st["first"]
        self.target = None
        self.seen = False                 # 狙いが視界の中にいるか (False なら、ただタワーへ向かって歩いているだけ)
        self.locked = False               # 殴り始めた (相手が死ぬか射程から出るまで狙いを変えない)
        self.scan = 0.0
        self.sp_t = now + deploy + st["spawn"][4] if st["spawn"] else 0.0
        self.sp_k = st["spawn"][1] if st["spawn"] else 0
        self.ramp = st["ramp"]
        self.ramp_t = 0.0
        self.px = x                       # 動く前の位置 (ぶつかったときに、進んでいた向きを知るため)
        self.py = y
        self.born = now
        self.died = None
        self.cause = ""
        self.gone = False


def _side(side):
    return 0 if side in ("own", 0) else 1


SIDE_NAME = ("own", "enemy")


# 対戦画面で実際に読めたタワーの体力 (キングレベル → 体力)。無いレベルは、レベル 9 の比でデータの値を直す
TOWER_HP_SEEN = {"princess": {8: 2352, 9: 2534}, "king": {9: 4008}}


class Arena:
    """模擬戦 1 回ぶんの場。同じ seed・同じ配置なら、いつも同じ結果になる。"""

    def __init__(self, seed=0, king_level=9, dt=DT):
        self.rng = random.Random(seed)
        self.dt = dt
        self.t = 0.0
        self.steps = 0
        self.over = False
        self.units = []                   # 生きている全員 (タワー含む)
        self.sides = ([], [])             # 陣営ごと
        self.layer = ([], [])             # [地上にいるもの (建物・タワー含む), 飛んでいるもの]
        self.everyone = []                # これまでに出た全員 (結果と再生用)
        self.events = []                  # 出来事: {"t", "type", "side", "name", ...}
        self._queue = []                  # これから出す予定 (時刻の遅い順に並べて、後ろから取り出す)
        self._hits = []                   # このコマで入るダメージ (対象, 量)。全員が動いた後にまとめて入れる
        self._shots = []                  # 再生用: 誰が誰を攻撃したか
        self._moved = []
        self._dirty = False
        self._rec = False
        self._uid = 0
        if not isinstance(king_level, dict):
            king_level = {"own": king_level, "enemy": king_level}
        self.king_level = king_level
        self.towers = {}
        self._towers = ([], [])
        for key in TOWER_ORDER:
            side_name, which = key.split("_")
            side = _side(side_name)
            cname = "KingTower" if which == "king" else "PrincessTower"
            u = self._make(side, unit_stats(cname, king_level[side_name]), TOWER_POS[key][0], TOWER_POS[key][1], 0.0)
            # 公開データ (2023 年) のタワー体力は今のゲームと合わない。対戦画面で読めた値に合わせる
            kind = "king" if which == "king" else "princess"
            seen = TOWER_HP_SEEN[kind]
            lv = king_level[side_name]
            hp = seen.get(lv) or round(u.hp * seen[9] / unit_stats(cname, 9)["hp"])
            u.hp = u.maxhp = float(hp)
            u.tower = 2 if which == "king" else 1
            u.active = which != "king"
            u.name = key
            self.towers[key] = u
            self._towers[side].append(u)

    # ── ユニットを出す ─────────────────────────────────────────────
    def _make(self, side, st, x, y, deploy):
        if not st["flying"] and not st["building"]:
            # 地上ユニットは、どこから現れる場合でも (カード、建物や死に際からの出現、樽、画面から読んだ位置)
            # 川の中やタワーの上には置かない。盤面の決まりに合う場所へ直してから出す
            fallen = [n for n, t in self.towers.items() if t.hp <= 0.0]
            x, y = legal(x, y, False, fallen, st["radius"]) if not st["jumps"] else legal(x, y, True)
        u = Unit(self._uid, side, st, x, y, deploy, self.t)
        self._uid += 1
        self.units.append(u)
        self.sides[side].append(u)
        self.layer[1 if u.flying else 0].append(u)
        self.everyone.append(u)
        return u

    def add(self, side, name, col, row, level=9, at=0.0, count=None, hp=None, ready=False):
        """side ("own" / "enemy") のカード name を位置 (col, row) に出す。at は出す時刻 (秒)。
        count を省くとそのカード 1 枚ぶんの体数 (ゴブリンなら 4 体)。画面で見えた 1 体だけ置くなら count=1。
        hp は残り体力の割合 (0〜1。省くと満タン)。ready=True は「もう場にいて動いている」ユニット: 出現の待ち時間なしで置く。"""
        if name in MIXED and count is None:
            for part, n in MIXED[name]:
                self.add(side, part, col, row, level, at, count=n, hp=hp, ready=ready)
            return
        if name in THROWN:
            # 投げ込まれる樽: キングタワーから飛んで、着地した所に中身が出る (飛んでいる間は何も起きない)
            inside, n, speed = THROWN[name]
            kx, ky = (COLS / 2, 3.0) if _side(side) == _side("enemy") else (COLS / 2, ROWS - 3.0)
            at += ((col - kx) ** 2 + (row - ky) ** 2) ** 0.5 / speed
            name, count = inside, count if count and count > 1 else n
        kind, cname, n = card_info(name)
        item = (at, len(self._queue), _side(side), name, cname, level, float(col), float(row), count or n, hp, ready)
        self._queue.append(item)
        self._queue.sort(reverse=True)

    def add_unit(self, side, name, col, row, level=9, at=0.0, hp=None, ready=False):
        """1 体だけ出す (bot が画面で見つけた敵を 1 体ずつ置くとき用)。"""
        self.add(side, name, col, row, level, at, count=1, hp=hp, ready=ready)

    def _deploy(self, at, order, side, name, cname, level, col, row, n, hp=None, ready=False):
        st = unit_stats(cname, level)
        radius = _group_radius(cname, n)
        width = _line_width(cname, n)
        for k in range(n):
            if width and n > 1:                     # 横一列に並んで出るカード (親衛隊): 置いた点を中心に等間隔
                ox, oy = (k / (n - 1) - 0.5) * width, 0.0
                ox = min(max(col + ox, EDGE), COLS - EDGE) - col
            else:
                ox, oy = self._ring(k, n, radius)
            u = self._make(side, st, col + ox, row + oy, 0.0 if ready else st["deploy"])
            if hp is not None:
                u.hp = max(1.0, u.maxhp * min(max(hp, 0.0), 1.0))
        self.events.append({"t": round(self.t, 2), "type": "deploy", "side": SIDE_NAME[side], "name": name,
                            "count": n, "level": level, "col": col, "row": row})

    def _ring(self, k, n, radius):
        """n 体を並べるときの k 体目のずれ (1 体なら真ん中)。小さなばらつきを付ける。"""
        j = JITTER
        jx, jy = self.rng.uniform(-j, j), self.rng.uniform(-j, j)
        if n == 1:
            return jx, jy
        if n > 6:                         # 大群は二重の輪に
            radius *= 1.0 if k % 2 else 2.0
        a = 2 * math.pi * k / n + math.pi / 2
        return radius * math.cos(a) + jx, radius * math.sin(a) + jy

    def _spawn(self, parent, cname, n, deploy, radius, forward):
        """parent の周りに cname を n 体出す。forward なら敵陣側の前へ並べる (建物から出るユニット)。"""
        st = unit_stats(cname, parent.level)
        front = -1.0 if parent.side == 0 else 1.0
        for k in range(n):
            if forward:
                jx, jy = self._ring(0, 1, 0)
                ox, oy = (k - (n - 1) / 2) * 0.7 + jx, front * radius + jy
            else:
                ox, oy = self._ring(k, max(n, 2), radius)
            x = min(max(parent.x + ox, EDGE), COLS - EDGE)
            y = min(max(parent.y + oy, EDGE), ROWS - EDGE)
            u = self._make(parent.side, st, x, y, deploy)
            if u.walker:
                self._keep_dry(u)

    # ── 1 コマ進める ─────────────────────────────────────────────
    def step(self, dt=None):
        dt = self.dt if dt is None else dt
        t = self.t
        q = self._queue
        while q and q[-1][0] <= t + 1e-9:
            self._deploy(*q.pop())
        sides = self.sides
        hits = self._hits
        moved = self._moved
        sqrt = math.sqrt
        rec = self._rec
        for u in self.units:
            if u.hp <= 0.0:
                continue
            if u.deploy > 0.0:
                u.deploy -= dt
                continue
            if u.decay:                                 # 建物の寿命 (出現し終わってから減り始める)
                u.hp -= u.decay * dt
                if u.hp <= 0.0:
                    u.hp = 0.0
                    u.cause = "lifetime"
                    self._dirty = True
                    continue
            if u.sp_k and t >= u.sp_t and u.st["cname"] in SPAWN_WHEN_NEAR:
                # 敵が射程に入っている間だけ、一定の間隔で 1 体ずつ出す建物 (いまのゴブリンの小屋)
                reach, pace = SPAWN_WHEN_NEAR[u.st["cname"]]
                near = False
                for e in sides[1 - u.side]:
                    if e.hp > 0.0 and not e.tower:
                        ex = e.x - u.x
                        ey = e.y - u.y
                        if ex * ex + ey * ey <= reach * reach:
                            near = True
                            break
                if near:
                    sp = u.st["spawn"]
                    self._spawn(u, sp[0], 1, SPAWN_DEPLOY_SEC, u.r + 0.5, True)
                    u.sp_t = t + pace
                else:
                    u.sp_t = t + dt                     # 敵がいない間は出さない
            elif u.sp_k and t >= u.sp_t:
                sp = u.st["spawn"]
                self._spawn(u, sp[0], 1 if sp[3] else sp[1], SPAWN_DEPLOY_SEC,
                            u.r + 0.5 if u.building else TROOP_SPAWN_RADIUS, u.building)
                u.sp_k -= 1
                if sp[3] and u.sp_k > 0:
                    u.sp_t += sp[3]                     # 同じ波の次の 1 体
                else:
                    u.sp_k = sp[1]
                    u.sp_t += sp[2]                     # 次の波
            if u.dmg == 0.0 or not u.active:
                continue
            tg = u.target
            if tg is not None and tg.hp <= 0.0:
                tg = u.target = None
                u.locked = False
                u.scan = 0.0
            if not u.locked and t >= u.scan:
                # 狙いを選ぶ: 攻撃できる敵のうち、視界の中で一番近いもの
                u.scan = t + RETARGET_SEC
                best = None
                bd = 1e9
                ux = u.x
                uy = u.y
                ur = u.r
                air = u.air
                gnd = u.gnd
                bonly = u.bonly
                for e in sides[1 - u.side]:
                    if e.hp <= 0.0:
                        continue
                    if e.flying:
                        if not air:
                            continue
                    elif not gnd:
                        continue
                    if bonly and not e.building:
                        continue
                    dx = e.x - ux
                    dy = e.y - uy
                    dd = sqrt(dx * dx + dy * dy)        # 視界は中心同士の距離で測る
                    if dd >= u.sight:
                        continue
                    if bonly and e.tower:
                        dd += TOWER_BIAS                # 建物狙いは、同じくらいの距離ならタワーより置かれた建物へ向かう
                    if dd < bd:
                        bd = dd
                        best = e
                if best is not None:
                    # いま視界の中に狙っている相手がいるなら、別の相手が KEEP_MARGIN 以上近いときだけ乗り換える
                    # (先に視界に入った相手へ向かい始めたら、わずかな距離の差では向きを変えない)
                    if tg is not None and tg is not best and u.seen and tg.hp > 0.0:
                        cx = tg.x - ux
                        cy = tg.y - uy
                        cur = sqrt(cx * cx + cy * cy)
                        if bonly and tg.tower:
                            cur += TOWER_BIAS
                        if cur - (TOWER_BIAS if bonly and tg.tower else 0.0) <= u.sight and bd > cur - KEEP_MARGIN:
                            best = tg
                    u.seen = True
                elif u.speed:
                    # 視界に誰もいなければ、一番近い敵のタワーへ歩く
                    u.seen = False
                    bd = 1e9
                    for e in self._towers[1 - u.side]:
                        if e.hp > 0.0:
                            dx = e.x - ux
                            dy = e.y - uy
                            dd = dx * dx + dy * dy
                            if dd < bd:
                                bd = dd
                                best = e
                if best is not tg:
                    u.ramp_t = 0.0
                tg = u.target = best
            if tg is None:
                if u.cool > u.first:
                    u.cool -= dt
                continue
            dx = tg.x - u.x
            dy = tg.y - u.y
            dist = sqrt(dx * dx + dy * dy)
            gap = dist - u.r - tg.r - u.range
            if gap <= 0.0 or (u.locked and gap <= LOCK_SLACK):
                # 射程内: 攻撃する
                u.locked = True
                u.seen = True
                u.cool -= dt
                if u.ramp is not None:
                    u.ramp_t += dt
                if u.cool <= 1e-9:
                    u.cool += u.hs
                    dmg = u.dmg
                    if u.ramp is not None:
                        rp = u.ramp
                        dmg = rp[2] if u.ramp_t < rp[0] else rp[3] if u.ramp_t < rp[1] else rp[4]
                    if u.splash:
                        if u.splash_self:
                            cx = u.x
                            cy = u.y
                        else:
                            cx = tg.x
                            cy = tg.y
                        sr = u.splash
                        for e in sides[1 - u.side]:
                            if e.hp <= 0.0 or (e.flying and not u.air) or (not e.flying and not u.gnd):
                                continue
                            ex = e.x - cx
                            ey = e.y - cy
                            lim = sr + e.r
                            if ex * ex + ey * ey <= lim * lim or e is tg:
                                hits.append((e, dmg))
                    else:
                        hits.append((tg, dmg))
                    if rec:
                        self._shots.append((u.uid, tg.uid))
                    if u.kamikaze:
                        u.hp = 0.0
                        u.cause = "kamikaze"
                        self._dirty = True
                continue
            # 射程の外: 近づく (歩いている間に、次の攻撃の構えを済ませる)
            u.locked = False
            if u.cool > u.first:
                u.cool -= dt
                if u.cool < u.first:
                    u.cool = u.first
            sp = u.speed * dt
            if sp <= 0.0:
                continue
            x = u.x
            y = u.y
            wx = tg.x
            wy = tg.y
            direct = True
            if u.walker:
                if y > RIVER_BOTTOM + 0.01:
                    if wy < RIVER_BOTTOM:               # 相手は川の向こう: 橋の入口へ
                        wx, wy = self._bridge(x, y, wx, wy, RIVER_BOTTOM, RIVER_TOP)
                        direct = False
                elif y < RIVER_TOP - 0.01:
                    if wy > RIVER_TOP:
                        wx, wy = self._bridge(x, y, wx, wy, RIVER_TOP, RIVER_BOTTOM)
                        direct = False
                else:                                   # 橋の上: 出口へまっすぐ
                    bx = BRIDGE_X[0] if x < COLS / 2 else BRIDGE_X[1]
                    if (x < bx - BRIDGE_HALF or x > bx + BRIDGE_HALF) and (wy < RIVER_TOP or wy > RIVER_BOTTOM):
                        wy = y                          # 岸の上で橋から外れている: 岸に沿って橋へ
                        direct = False
                    elif wy < RIVER_TOP or wy > RIVER_BOTTOM:
                        ey = RIVER_TOP - 0.02 if wy < RIVER_TOP else RIVER_BOTTOM + 0.02
                        wx = x                          # 橋の上はまっすぐ渡る (横へは寄らない)
                        wy = ey
                        direct = False
                    wx = min(max(wx, bx - BRIDGE_AIM_HALF), bx + BRIDGE_AIM_HALF)
            elif u.jumper and not u.flying:
                # 川を飛び越えるユニット (ホグ): 川を越えるまではレーンをまっすぐ進み、越えてから相手へ向かう
                if y > RIVER_BOTTOM + 0.01 and wy < RIVER_BOTTOM:
                    wx, wy, direct = x, RIVER_TOP - 0.02, False
                elif y < RIVER_TOP - 0.01 and wy > RIVER_TOP:
                    wx, wy, direct = x, RIVER_BOTTOM + 0.02, False
                elif RIVER_TOP - 0.01 <= y <= RIVER_BOTTOM + 0.01 and (wy < RIVER_TOP or wy > RIVER_BOTTOM):
                    wx, wy, direct = x, (RIVER_TOP - 0.02 if wy < RIVER_TOP else RIVER_BOTTOM + 0.02), False
            if direct:
                if gap < sp:
                    sp = gap + 0.01                     # 射程に入る所で止まる
                u.x = x + dx / dist * sp
                u.y = y + dy / dist * sp
            else:
                dx = wx - x
                dy = wy - y
                dist = sqrt(dx * dx + dy * dy)
                if dist <= sp:
                    u.x = wx
                    u.y = wy
                else:
                    u.x = x + dx / dist * sp
                    u.y = y + dy / dist * sp
            u.px = x
            u.py = y
            moved.append(u)
        if moved:
            self._collide(moved)
            moved.clear()
        if hits:
            for e, dmg in hits:
                if e.hp > 0.0:
                    if e.shield > 0.0:
                        e.shield -= dmg                 # 盾が先に受ける。盾を割った一撃の余りは本体に通らない
                        continue
                    e.hp -= dmg
                    if e.tower == 2:
                        e.active = True                 # キングタワーは殴られたら起きる
                    if e.hp <= 0.0:
                        e.hp = 0.0
                        e.cause = "killed"
                        self._dirty = True
            hits.clear()
        self.t = t + dt
        self.steps += 1
        if self._dirty:
            self._bury()

    def _bridge(self, x, y, tx, ty, near, far):
        """川のこちら側 (y) から向こうの (tx, ty) へ行くための、橋の入口の点。
        入口と出口を通る道のりが短い方の橋を選び、相手へまっすぐ向かう線が入口を通るならそこを狙う。"""
        best = None
        bd = 1e9
        for bx in BRIDGE_X:
            d = math.hypot(x - bx, y - near) + math.hypot(tx - bx, ty - far)
            if d < bd:
                bd = d
                best = bx
        # 入口は「いま自分がいる列」に一番近い所。川の向こうの相手の位置では入口を寄せない:
        # 実際のゲームでは、橋はまっすぐ渡り、向きを変えるのは渡り切ってから
        return min(max(x, best - BRIDGE_AIM_HALF), best + BRIDGE_AIM_HALF), near

    def _keep_dry(self, u):
        """地上ユニットが橋以外で川に入らないよう、位置を直す。"""
        y = u.y
        if RIVER_TOP < y < RIVER_BOTTOM:
            x = u.x
            bx = BRIDGE_X[0] if x < COLS / 2 else BRIDGE_X[1]
            if x < bx - BRIDGE_HALF or x > bx + BRIDGE_HALF:
                depth = y - RIVER_TOP if y < 16.0 else RIVER_BOTTOM - y
                if depth > 0.35 and abs(x - bx) < BRIDGE_HALF + 0.6:
                    u.x = min(max(x, bx - BRIDGE_HALF), bx + BRIDGE_HALF)   # 橋の上から押し出された: 橋へ戻す
                else:
                    u.y = RIVER_TOP if y < 16.0 else RIVER_BOTTOM           # 岸から入りかけた: 岸へ戻す

    def _collide(self, moved):
        """動いたユニットを、重なっている相手から押し離す。重い相手ほど動かない (前の遅い盾役は後ろを止める)。
        建物とタワーは動かないので、ぶつかった方が全部よける。空と地上は別々。"""
        sqrt = math.sqrt
        layer = self.layer
        for a in moved:
            if a.hp <= 0.0:
                continue
            ax = a.x
            ay = a.y
            ar = a.r
            am = a.mass
            mx = ax - a.px
            my = ay - a.py
            ml = sqrt(mx * mx + my * my)
            side = a.side
            for b in layer[1 if a.flying else 0]:
                if b is a:
                    continue
                solid = b.building
                rr = ar + b.r if solid else (ar + b.r) * COLLIDE_SCALE
                dx = ax - b.x
                if dx >= rr or dx <= -rr:
                    continue
                dy = ay - b.y
                if dy >= rr or dy <= -rr:
                    continue
                d2 = dx * dx + dy * dy
                if d2 >= rr * rr or b.hp <= 0.0:
                    continue
                if d2 < 1e-8:
                    dx, dy, d = (1.0 if a.uid > b.uid else -1.0), 0.0, 1.0
                    push = rr * 0.5
                else:
                    d = sqrt(d2)
                    if not solid and b.side == side and b.mass >= am and ml > 1e-6:
                        fwd = -(dx * mx + dy * my) / ml          # 相手が進む向きのどれだけ前にいるか
                        lat = (dx * my - dy * mx) / ml           # 横ずれ
                        if fwd > 0.0 and -BLOCK_LATERAL * rr < lat < BLOCK_LATERAL * rr:
                            back = min(ml, (rr - d) * d / fwd)   # 前の味方に食い込んだぶん
                            if b.speed > 0.0 and not b.locked:
                                # 前の味方も歩いている: 後ろから押す。重さの比で、前を押し出すぶんと自分が下がるぶんに分ける
                                # (速いユニットが何体も後ろに付くと、前の遅いユニットも速く進む)
                                give = back * am / (am + b.mass)
                                b.x += mx / ml * give
                                b.y += my / ml * give
                                back -= give
                            ax -= mx / ml * back
                            ay -= my / ml * back
                            continue
                    push = (rr - d) * (1.0 if solid else b.mass / (am + b.mass))
                ax += dx / d * push
                ay += dy / d * push
            if ax < EDGE:
                ax = EDGE
            elif ax > COLS - EDGE:
                ax = COLS - EDGE
            if ay < EDGE:
                ay = EDGE
            elif ay > ROWS - EDGE:
                ay = ROWS - EDGE
            a.x = ax
            a.y = ay
            if a.walker:
                self._keep_dry(a)

    def _bury(self):
        """死んだユニットを片付ける (死に際に出るユニット・死に際のダメージ・タワーが折れたときの処理)。"""
        self._dirty = False
        t = round(self.t, 2)
        for u in list(self.units):
            if u.hp > 0.0 or u.gone:
                continue
            u.gone = True
            u.died = self.t
            st = u.st
            if st["death_damage"]:
                lim0 = st["death_radius"]
                for e in self.sides[1 - u.side]:
                    if e.hp > 0.0 and (e.x - u.x) ** 2 + (e.y - u.y) ** 2 <= (lim0 + e.r) ** 2:
                        self._hits.append((e, st["death_damage"]))
            if st["death_spawn"]:
                ds = st["death_spawn"]
                self._spawn(u, ds[0], ds[1], ds[2], ds[3], False)
            if u.tower:
                self.events.append({"t": t, "type": "tower_down", "side": SIDE_NAME[u.side], "name": u.name})
                if u.tower == 2:
                    self.over = True
                else:
                    self.towers[SIDE_NAME[u.side] + "_king"].active = True   # タワーが折れたらキングが起きる
            else:
                self.events.append({"t": t, "type": "death", "side": SIDE_NAME[u.side], "name": u.name,
                                    "cause": u.cause, "uid": u.uid})
        self.units = [u for u in self.units if u.hp > 0.0]
        self.sides = ([u for u in self.sides[0] if u.hp > 0.0], [u for u in self.sides[1] if u.hp > 0.0])
        self.layer = ([u for u in self.layer[0] if u.hp > 0.0], [u for u in self.layer[1] if u.hp > 0.0])

    # ── 最後まで進めて結果を返す ─────────────────────────────────────
    def quiet(self):
        """もう何も起きない (これから出す予定が無く、どちらの陣営にもタワー以外がいない) か。"""
        return not self._queue and len(self.units) <= 6 and all(u.tower for u in self.units)

    def run(self, until=15.0, record=False, record_every=2, stop_when_quiet=True):
        """until 秒まで進めて結果を返す。record=True なら再生用のコマ (record_every コマごと) も付ける。

        返す結果:
          "time": 進めた秒数
          "towers": {"own_left": {"hp", "max", "damage", "destroyed_at"}, ...}  (6 本)
          "tower_damage": {"own": 自分のタワーが受けた合計, "enemy": 敵のタワーが受けた合計}
          "units": 生き残ったユニット [{"side", "name", "hp", "frac", "col", "row"}]
          "alive": {"own": 体数, "enemy": 体数}
          record=True のとき "frames", "meta", "events" も入る (tools/sim_view.py が使う)
        """
        frames = []
        self._rec = record
        n = int(round((until - self.t) / self.dt))
        for i in range(n):
            if record and i % record_every == 0:
                frames.append(self._frame())
            self.step()
            if self.over or (stop_when_quiet and self.quiet()):
                break
        if record:
            frames.append(self._frame())
        self._rec = False
        return self.result(frames if record else None)

    def _frame(self):
        us = []
        for u in self.units:
            tg = u.target
            us.append([u.uid, round(u.x, 2), round(u.y, 2), int(math.ceil(u.hp)),
                       tg.uid if tg is not None and u.seen else -1,
                       0 if u.deploy > 0 else 2 if u.locked else 1])
        shots = self._shots
        self._shots = []
        return {"t": round(self.t, 2), "u": us, "s": shots}

    def result(self, frames=None):
        towers = {}
        dealt = {"own": 0, "enemy": 0}
        for key, u in self.towers.items():
            hp = max(0.0, u.hp)
            towers[key] = {"hp": int(math.ceil(hp)), "max": int(u.maxhp), "damage": int(round(u.maxhp - hp)),
                           "destroyed_at": None if u.died is None else round(u.died, 2)}
            dealt[SIDE_NAME[u.side]] += towers[key]["damage"]
        units = [{"side": SIDE_NAME[u.side], "name": u.name, "hp": int(math.ceil(u.hp)),
                  "frac": round(u.hp / u.maxhp, 3), "col": round(u.x, 2), "row": round(u.y, 2)}
                 for u in self.units if not u.tower]
        out = {"time": round(self.t, 2), "towers": towers, "tower_damage": dealt, "units": units,
               "alive": {"own": sum(u["side"] == "own" for u in units),
                         "enemy": sum(u["side"] == "enemy" for u in units)}}
        if frames is not None:
            out["frames"] = frames
            out["events"] = self.events
            out["meta"] = {str(u.uid): {
                "side": SIDE_NAME[u.side], "name": u.name, "max": int(u.maxhp), "r": u.r, "range": u.range,
                "sight": u.sight, "flying": u.flying, "building": u.building, "tower": u.tower, "jumps": u.jumper,
                "level": u.level, "bonly": u.bonly, "attacks": u.dmg > 0, "speed": round(u.speed, 2),
                "damage": int(round(u.dmg)), "hit_speed": u.hs, "air": u.air,
            } for u in self.everyone}
        return out


# ── シナリオ (scenarios/*.json) ─────────────────────────────────────
def build(scenario, seed=0):
    """シナリオ (辞書) から Arena を作る。形式は scenarios/ のファイルと docs/arena_sim.md を参照。"""
    arena = Arena(seed=scenario.get("seed", seed), king_level=scenario.get("king_level", 9))
    # "towers": {"own_left": 残り体力, ...} があれば、その体力から始める (0 は、もう倒れているタワー)
    fallen = False
    for key, hp in (scenario.get("towers") or {}).items():
        tower = arena.towers.get(key)
        if tower is None or hp is None:
            continue
        tower.hp = float(min(hp, tower.maxhp))
        fallen = fallen or hp <= 0
    if fallen:
        arena._dirty = True
        arena._bury()
        arena.over = False
    for d in scenario["deploy"]:
        arena.add(d["side"], d["card"], d["col"], d["row"], level=d.get("level", 9), at=d.get("t", 0.0),
                  count=d.get("count"), hp=d.get("hp"), ready=bool(d.get("ready")))
    return arena


def simulate(scenario, record=False, seed=0):
    """シナリオを最後まで進めて結果を返す。"""
    return build(scenario, seed).run(scenario.get("duration", 30.0), record=record)


def load_scenario(path):
    return json.loads(Path(path).read_text())


# タワーの中心と、体の半径 (ゲームのデータの collision_radius。模擬戦の中のタワーと同じ値: プリンセス 1.0、キング 1.4)
TOWER_SPOTS = {"own_left": (3.5, 25.5, 1.0), "own_right": (14.5, 25.5, 1.0), "own_king": (9.0, 29.0, 1.4),
               "enemy_left": (3.5, 6.5, 1.0), "enemy_right": (14.5, 6.5, 1.0), "enemy_king": (9.0, 3.0, 1.4)}


def legal(x, y, flying=False, fallen=(), radius=0.5):
    """位置 (x, y) を、盤面の決まりに合う場所へ直して返す。画面から読んだ位置や見積もりの位置は、必ずこれを通す。
    - 盤面の外には出ない
    - 飛べないユニットは、橋以外では川に入れない (近い側の岸へ)
    - 飛べないユニットは、立っているタワーの上には乗れない (いちばん近い外側へ)。fallen は折れたタワーの名前
    模擬戦の中のユニットは同じ決まりで動いているので、これを通した位置は模擬戦にそのまま渡せる。"""
    x = min(max(x, EDGE), COLS - EDGE)
    y = min(max(y, EDGE), ROWS - EDGE)
    if flying:
        return x, y
    if RIVER_TOP < y < RIVER_BOTTOM and not any(abs(x - bx) <= BRIDGE_HALF for bx in BRIDGE_X):
        y = RIVER_TOP if y < (RIVER_TOP + RIVER_BOTTOM) / 2 else RIVER_BOTTOM
    for name, (tx, ty, body) in TOWER_SPOTS.items():
        if name in fallen:
            continue
        reach = body + radius                      # タワーの体と自分の体が重ならない距離 (模擬戦の押し合いと同じ測り方)
        dx, dy = x - tx, y - ty
        d = (dx * dx + dy * dy) ** 0.5
        if d < reach:
            if d < 1e-6:
                dx, dy, d = 0.0, (-1.0 if ty > ROWS / 2 else 1.0), 1.0      # 真上にいたら、川の側へ出す
            x, y = tx + dx / d * reach, ty + dy / d * reach
    return x, y


def violations(frames, meta):
    """再生用のコマの中で、盤面の決まりに反している (川の中・タワーの上にいる) 地上ユニットを数える。試験用。"""
    bad = 0
    for f in frames:
        alive = {meta[str(u[0])]["name"] for u in f["u"] if meta[str(u[0])].get("tower")}
        fallen = [n for n in TOWER_SPOTS if n not in alive]
        for u in f["u"]:
            m = meta[str(u[0])]
            if m.get("tower") or m.get("building") or m.get("flying"):
                continue
            lx, ly = legal(u[1], u[2], bool(m.get("jumps")), fallen, radius=0.0)      # 川を飛び越えるユニットは、川の上にいてよい
            if abs(lx - u[1]) > 0.3 or abs(ly - u[2]) > 0.3:      # 押し合いの途中で体が少し食い込む程度は数えない
                bad += 1
    return bad


def speed_violations(frames, meta, factor=2.5, slack=0.3):
    """再生用のコマの中で、自分のユニットが「歩く速さではあり得ない動き」(瞬間移動、急加速) をした回数。試験用。
    コマとコマの間に進んだ距離が、歩く速さ × factor × 経過時間 + slack を超えたら数える。"""
    bad, last = 0, {}
    for f in frames:
        for u in f["u"]:
            m = meta[str(u[0])]
            if m.get("tower") or m.get("building") or m["side"] != "own":
                continue
            if u[0] in last:
                t0, x0, y0 = last[u[0]]
                dt = f["t"] - t0
                if 0 < dt < 2.0 and ((u[1] - x0) ** 2 + (u[2] - y0) ** 2) ** 0.5 > max(m.get("speed") or 1.0, 1.0) * factor * dt + slack:
                    bad += 1
            last[u[0]] = (f["t"], u[1], u[2])
    return bad


_PATHS = {}


def lone_path(name, level, col, row, age):
    """自分のカード name を (col, row) に出してから age 秒後に、敵に会わなければいる場所 (col, row)。
    橋を通る道すじと、敵タワーの前で止まるところまで、模擬戦と同じ動かし方で求める (結果は覚えておく)。"""
    key = (name, round(col, 1), round(row, 1), level)
    path = _PATHS.get(key)
    if path is None:
        arena = Arena(seed=0, king_level=9)
        arena.add("own", name, col, row, level=level, count=1)
        frames = arena.run(40.0, record=True, stop_when_quiet=False)["frames"]
        path = []
        for f in frames:
            me = [u for u in f["u"] if u[0] >= 6]            # 0〜5 はタワー
            path.append((f["t"], (me[0][1], me[0][2]) if me else None))
        _PATHS[key] = path
    last = (col, row)
    for t, pos in path:
        if pos is not None:
            last = pos
        if t >= age:
            break
    return last


# ── 速さの測定 ─────────────────────────────────────────────────
def benchmark_arena(seed=0):
    """12 体の戦い: 敵のジャイアント + ウィザード + ガーゴイル 3 体を、ナイト・マスケット銃士・スケルトン 3 体・
    墓石で受ける (墓石から出るスケルトンで途中から増える)。"""
    a = Arena(seed=seed, king_level=9)
    a.add("enemy", "giant", 3.5, 14.5, level=8)
    a.add("enemy", "wizard", 3.5, 11.5, level=8)
    a.add("enemy", "minions", 4.5, 12.5, level=8)
    a.add("own", "knight", 4.5, 20.5, level=9)
    a.add("own", "musketeer", 6.5, 23.5, level=9)
    a.add("own", "skeletons", 3.5, 21.5, level=9)
    a.add("own", "tombstone", 6.5, 20.5, level=9)
    a.add("own", "bomber", 5.5, 24.5, level=9)
    return a


def benchmark(seconds=15.0, repeat=200, log=print):
    """1 回の模擬戦にかかる時間を測る。返り値は {"ms_per_fight", "ms_per_sim_second", "units"}。"""
    _data()
    benchmark_arena().run(seconds, stop_when_quiet=False)          # 性能表を温める
    peak = 0
    start = time.perf_counter()
    for i in range(repeat):
        a = benchmark_arena(seed=i)
        a.run(seconds, stop_when_quiet=False)
        peak = max(peak, len(a.everyone) - 6)
    per = (time.perf_counter() - start) / repeat * 1000
    out = {"ms_per_fight": round(per, 3), "ms_per_sim_second": round(per / seconds, 4), "units": peak,
           "seconds": seconds, "dt": DT}
    log(f"{seconds:.0f} 秒の戦い (最初 12 体、出現ぶん込みで {peak} 体): 1 回 {per:.2f} ms、"
        f"模擬戦 1 秒あたり {per / seconds:.3f} ms")
    return out


if __name__ == "__main__":
    benchmark()
