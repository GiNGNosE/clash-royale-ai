"""デッキのカード性能表 (crbot/carddata.json) を公開データから作る。

    python3 tools/build_carddata.py

出どころは RoyaleAPI の cr-api-data。最終更新が 2023 年 10 月なので、その後のバランス調整は
入っていない。目安として使い、対戦ログの実測値と食い違えば DECK か出力を直すこと。
"""
import json
import urllib.request
from pathlib import Path

URL = "https://royaleapi.github.io/cr-api-data/json/cards_stats.json"

# 使えるカードの一覧: カード名 → (種別, データ上の名前, 表示レベル, 体数)。
# 今のデッキに入っていないカードも残しておく (デッキを入れ替えても、ここにあるカードならそのまま使える)。
# 新しいカードを使うときは、ここと COSTS に足し、手札の絵を crbot/templates/<カード名>.png に置く
DECK = {
    "skeletons": ("troop", "Skeleton", 8, 3),
    "tombstone": ("building", "Tombstone", 8, 1),
    "battle_ram": ("troop", "BattleRam", 7, 1),
    "valkyrie": ("troop", "Valkyrie", 5, 1),
    "goblin_cage": ("building", "GoblinCage", 6, 1),
    "knight": ("troop", "Knight", 10, 1),
    "minions": ("troop", "Minion", 3, 3),
    "arrows": ("spell", "ArrowsSpell", 3, 3),      # 矢の雨は 3 回に分けて降る
    "goblin_hut": ("building", "GoblinHut", 5, 1),
    "archers": ("troop", "Archer", 11, 2),
    "spear_goblins": ("troop", "SpearGoblin", 4, 3),
    "goblins": ("troop", "Goblin", 4, 4),
    "giant": ("troop", "Giant", 12, 1),
    "mini_pekka": ("troop", "MiniPekka", 4, 1),
    "musketeer": ("troop", "Musketeer", 5, 1),
    "fireball": ("spell", "FireballSpell", 3, 1),
    "wizard": ("troop", "Wizard", 8, 1),
    "hog_rider": ("troop", "HogRider", 10, 1),
    "witch": ("troop", "Witch", 11, 1),
    "baby_dragon": ("troop", "BabyDragon", 10, 1),
    "bats": ("troop", "Bat", 10, 5),
    "fire_spirit": ("troop", "FireSpirits", 7, 1),
    "bomb_tower": ("building", "BombTower", 7, 1),
    "skeleton_dragons": ("troop", "SkeletonDragon", 7, 2),
    "zap": ("spell", "Zap", 6, 1),
    "barbarians": ("troop", "Barbarian", 4, 5),
    "bomber": ("troop", "Bomber", 5, 1),
    "cannon": ("building", "Cannon", 6, 1),
    "inferno_tower": ("building", "InfernoTower", 8, 1),
    # ゴブリンギャング: ゴブリン 3 体 + 槍ゴブリン 3 体。この表は 1 種類のユニットしか書けないので、まずゴブリン 3 体として作り、
    # あとで槍ゴブリン 3 体ぶんを足す (下の「ゴブリンギャング」の所)。近似: 槍ゴブリンの射程と対空は「全体として対空できる」に丸めている
    "goblin_gang": ("troop", "Goblin", 10, 3),
}
# コストは今のゲーム画面の値 (公開データは古く、ゴブリンの小屋が 5 のまま)
COSTS = {"goblin_hut": 4, "archers": 3, "spear_goblins": 2, "goblins": 2,
         "fireball": 4, "mini_pekka": 4, "musketeer": 4, "giant": 5,
         "knight": 3, "minions": 3, "arrows": 3,
         "valkyrie": 4, "goblin_cage": 4, "skeletons": 1,
         "tombstone": 3, "battle_ram": 4, "wizard": 5, "inferno_tower": 5,
         "bats": 2, "fire_spirit": 1, "bomb_tower": 4, "skeleton_dragons": 4, "zap": 2,
         "barbarians": 5, "bomber": 2, "cannon": 3, "hog_rider": 4, "witch": 5, "baby_dragon": 4,
         "goblin_gang": 3, "barbarian_barrel": 2}
BARREL_LEVEL = 11      # バーバリアンバレルのレベル (デッキ画面の表示)
# 見分けられる敵ユニットの種類 → (データ上のキャラ名, そのカードのコスト, 1 枚で出る体数)。
# 相手のレベルは読んでいないので、ENEMY_LEVEL と仮定した値を使う
SPEED_SCALE = 1.17     # 実戦の画面で測った歩く速さは、データの値 (÷60) の約 1.17 倍 (arena_sim と同じ補正)
ENEMIES = {
    "goblin": ("Goblin", 2, 4),
    "giant": ("Giant", 5, 1),
    "minions": ("Minion", 3, 3),
    "knight": ("Knight", 3, 1),
    "archers": ("Archer", 3, 2),
    "mini_pekka": ("MiniPekka", 4, 1),
    "skeleton": ("Skeleton", 1, 3),
    "bomber": ("Bomber", 2, 1),
    "wizard": ("Wizard", 5, 1),
    "valkyrie": ("Valkyrie", 4, 1),
    "musketeer": ("Musketeer", 4, 1),
    "barbarian": ("Barbarian", 5, 5),
    "elite_barbarian": ("AngryBarbarian", 6, 2),
    "royal_recruit": ("Recruit", 7, 6),
    "guard": ("SkeletonWarrior", 3, 3),
    "hog_rider": ("HogRider", 4, 1),
    "battle_ram": ("BattleRam", 4, 1),
    "bat": ("Bat", 2, 5),
    "skeleton_dragon": ("SkeletonDragon", 4, 2),
    "pekka": ("Pekka", 7, 1),
    "baby_dragon": ("BabyDragon", 4, 1),
    "mega_minion": ("MegaMinion", 3, 1),
    "royal_giant": ("RoyalGiant", 6, 1),
    "goblin_giant": ("GoblinGiant", 6, 1),
    "electro_spirit": ("ElectroSpirit", 1, 1),
    "witch": ("Witch", 5, 1),      # ネクロマンサー。歩きながらスケルトンを出し続ける
}
ENEMY_LEVEL = 8        # 相手のカードのレベルの仮定 (画面のレベル表示は 6〜8 が多い。自分のキングレベル - 1 を目安に)
# 種類を見分けられない敵と、建物 (小屋) に仮定する値
ENEMY_DEFAULTS = {
    "unknown": {"damage": 100, "hit_speed": 1.2, "splash": 0.0, "range": 1.2, "hits_air": True, "threat": 2.0, "hp": 600, "speed": 1.0, "count": 1, "flying": False, "buildings_only": False},
    "goblin_cage": {"cost": 4, "threat": 0.0, "hp": 700, "speed": 0.0, "count": 1, "flying": False, "buildings_only": False},
    "goblin_brute": {"spawned": True, "damage": 150, "hit_speed": 1.1, "splash": 0.0, "range": 1.2, "hits_air": False, "threat": 2.0, "hp": 900, "speed": 1.0, "count": 1, "flying": False, "buildings_only": False},
    "tombstone": {"cost": 3, "threat": 0.0, "hp": 500, "speed": 0.0, "count": 1, "flying": False, "buildings_only": False},
    "cannon": {"cost": 3, "threat": 0.0, "hp": 500, "speed": 0.0, "count": 1, "flying": False, "buildings_only": False},
    "bomb_tower": {"cost": 4, "threat": 0.0, "hp": 1030, "speed": 0.0, "count": 1, "flying": False, "buildings_only": False},
    "inferno_tower": {"cost": 5, "threat": 0.0, "hp": 1400, "speed": 0.0, "count": 1, "flying": False, "buildings_only": False},
    "goblin_hut": {"cost": 4, "threat": 0.0, "hp": 800, "speed": 0.0, "count": 1, "flying": False, "buildings_only": False},
}
KING_LEVEL = 9         # 自分のキングレベル (タワーのレベル)。デッキ画面の王冠の数字
FIRST_LEVEL = {"Common": 1, "Rare": 3, "Epic": 6, "Legendary": 9}   # レアリティごとの最初の表示レベル


def main():
    data = json.load(urllib.request.urlopen(URL, timeout=60))
    chars = {u["name"]: u for u in data["characters"]}
    projs = {u["name"]: u for u in data["projectile"]}
    buildings = {u["name"]: u for u in data["building"]}
    for u in data["spell"]:                    # 飛んでこない呪文 (ザップなど) は別の表にある
        projs.setdefault(u["name"], u)
    out = {}
    for key, (kind, name, level, count) in DECK.items():
        if kind == "building":
            b = buildings[name]
            i = level - FIRST_LEVEL[b["rarity"]]
            out[key] = {"type": "building", "cost": COSTS[key], "level": level, "hp": b["hitpoints_per_level"][i],
                        "lifetime": b["life_time"] / 1000}
            if b.get("projectile"):
                # 弾を撃つ建物 (大砲、ボムタワーなど)
                pr = projs[b["projectile"]]
                out[key].update({"dps": round(pr["damage_per_level"][i] / (b["hit_speed"] / 1000), 1),
                                 "range": b["range"] / 1000, "hits_air": bool(b.get("attacks_air")),
                                 "splash": (pr.get("radius") or 0) / 1000})
            elif b.get("damage"):
                # 自分で攻撃する建物。インフェルノタワーのように同じ相手を撃ち続けるほど火力が上がるものは、
                # 中間の段階の火力を目安にする (体力の多い敵ほど効く)
                scale = b["hitpoints_per_level"][i] / b["hitpoints_per_level"][0]
                hit = b.get("variable_damage2") or b["damage"]
                out[key].update({"dps": round(hit * scale / (b["hit_speed"] / 1000), 1), "range": b["range"] / 1000,
                                 "hits_air": bool(b.get("attacks_air"))})
            continue
        if kind == "spell":
            p = projs[name]
            i = level - FIRST_LEVEL[p["rarity"]]
            damage = p["damage_per_level"][i] * count
            out[key] = {
                "type": "spell", "cost": COSTS[key], "level": level, "damage": damage,
                "tower_damage": round(damage * (100 + p["crown_tower_damage_percent"]) / 100),
                "radius": p["radius"] / 1000,
                # 呪文が飛ぶ速さ (タイル / 秒)。飛ばずにその場に落ちる呪文 (ザップなど) は 0
                "speed": (p.get("speed") or 0) / 60 if name in {u["name"] for u in data["projectile"]} else 0.0,
            }
            continue
        c = chars[name]
        i = level - FIRST_LEVEL[c["rarity"]]
        if c["projectile"]:
            damage = projs[c["projectile"]]["damage_per_level"][i]
            splash = projs[c["projectile"]].get("radius") or 0
        else:
            damage = c["damage_per_level"][i]
            splash = c.get("area_damage_radius") or 0
        out[key] = {
            "type": "troop", "cost": COSTS[key], "level": level, "count": count,
            "hp": c["hitpoints_per_level"][i], "damage": damage,
            "hit_speed": c["hit_speed"] / 1000,
            "dps": round(damage / (c["hit_speed"] / 1000) * count, 1),
            "range": c["range"] / 1000,                 # タイル
            "speed": round(c["speed"] / 60 * SPEED_SCALE, 3),                   # タイル / 秒
            "flying": c["flying_height"] > 0,
            "hits_air": bool(c["attacks_air"]),
            "buildings_only": bool(c["target_only_buildings"]),
            "splash": splash / 1000,                    # 範囲攻撃の半径 (タイル)。0 なら 1 体ずつ攻撃する
            "jumps_river": bool(c.get("jump_enabled")),  # 川を飛び越えられる (橋を通らなくてよい)
            "kamikaze": bool(c.get("kamikaze")),        # 1 回攻撃したら消える
        }
    # 攻城バーバリアン: 建物へ突進して 1 回だけ体当たりし (突進中はダメージ 2 倍)、壊れるとバーバリアン 2 体が出る。
    # データの数字のままだと「0.4 秒ごとに殴り続けるユニット」になってしまうので、実際の働きに合わせて直す:
    # 速さは歩きと突進の中間、体力と火力には中から出るバーバリアン 2 体ぶんを足す
    ram, barb = chars["BattleRam"], chars["Barbarian"]
    i_ram = DECK["battle_ram"][2] - FIRST_LEVEL[ram["rarity"]]
    i_barb = DECK["battle_ram"][2] - FIRST_LEVEL[barb["rarity"]]
    out["battle_ram"].update({
        "speed": 1.5, "hit_speed": barb["hit_speed"] / 1000, "damage": ram["damage_per_level"][i_ram] * 2,
        "hp": ram["hitpoints_per_level"][i_ram] + 2 * barb["hitpoints_per_level"][i_barb],
        "dps": round(2 * barb["damage_per_level"][i_barb] / (barb["hit_speed"] / 1000), 1),
    })
    # ファイアスピリットは敵に飛び込んで 1 回だけ爆発する。データのままだと「0.3 秒ごとに撃ち続けるユニット」に
    # なってしまうので、1 回きりの攻撃として扱う (攻撃間隔を長くして、火力を 1 発ぶんにならす)
    if "fire_spirit" in out:
        out["fire_spirit"].update({"hit_speed": 3.0, "dps": round(out["fire_spirit"]["damage"] / 3.0, 1)})
    # ゴブリンギャング: 槍ゴブリン 3 体ぶんを足す (体数 6、火力は両方の合計、対空できる)
    spear = chars["SpearGoblin"]
    i_sp = DECK["goblin_gang"][2] - FIRST_LEVEL[spear["rarity"]]
    sp_damage = projs[spear["projectile"]]["damage_per_level"][i_sp]
    out["goblin_gang"].update({
        "count": 6, "hits_air": True,
        "dps": round(out["goblin_gang"]["dps"] + 3 * sp_damage / (spear["hit_speed"] / 1000), 1),
    })
    # バーバリアンバレル: 自陣に置くと前へ転がり、当たった敵にダメージを与えて、止まった所にバーバリアンが 1 体出る。
    # ここでは「転がる樽のダメージ」だけを呪文として登録する (近似。出てくるバーバリアンは数えていない)。
    # 自陣にしか置けず、タワーには届かないので tower_damage は 0。"own_side" は、相手の陣地には置けない印
    roll = projs["BarbLogProjectileRolling"]
    out["barbarian_barrel"] = {
        "type": "spell", "cost": COSTS["barbarian_barrel"], "level": BARREL_LEVEL,
        "damage": roll["damage_per_level"][BARREL_LEVEL - FIRST_LEVEL[roll["rarity"]]], "tower_damage": 0,
        "radius": projs["BarbLogProjectile"]["radius"] / 1000, "speed": roll["speed"] / 60, "own_side": True,
        "reach": roll["projectile_range"] / 1000,
    }
    # ミラーは「直前に出したカードを、コスト +1 でもう一度出す」カード。中身は対戦中に決まるので、
    # ここでは名前だけ登録する (tactics.py が、直前のカードの写しとして扱う)
    out["mirror"] = {"type": "mirror", "cost": 99, "level": 9}
    path = Path(__file__).parent.parent / "crbot" / "carddata.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path}")

    enemies = dict(ENEMY_DEFAULTS)
    # 上の一覧に無いユニットも、ゲームのデータから自動で登録する (1 枚で 1 種類のユニットが出るカードすべて)。
    # 名前はデータ上のユニット名を小文字にしたもの (Prince → prince)。リプレイから集めた見本と同じ名前になる
    everyone = dict(ENEMIES)
    listed = {name for name, _, _ in ENEMIES.values()}
    for card in data["troop"]:
        char = card.get("summon_character")
        if not char or char in listed or char not in chars or card.get("summon_character_second") or card.get("mana_cost") is None:
            continue
        key = "".join("_" + ch.lower() if ch.isupper() and i else ch.lower() for i, ch in enumerate(char))
        if key not in everyone and key + "s" not in everyone:
            everyone[key] = (char, int(card["mana_cost"]), int(card.get("summon_number") or 1))
            listed.add(char)
    for key, (name, cost, count) in everyone.items():
        c = chars[name]
        if not c.get("hitpoints_per_level") or c.get("rarity") not in FIRST_LEVEL:
            continue
        pr = projs.get(c["projectile"]) if c["projectile"] else None
        li = max(0, ENEMY_LEVEL - FIRST_LEVEL[c["rarity"]])
        per = (pr or c).get("damage_per_level") or c.get("damage_per_level")
        damage = per[min(li, len(per) - 1)] if per else 0          # 攻撃しないユニット (回復役など) は 0
        splash = ((pr.get("radius") if pr else c.get("area_damage_radius")) or 0) / 1000
        enemies[key] = {
            "damage": damage,                          # 1 回の攻撃のダメージ
            "hit_speed": c["hit_speed"] / 1000,        # 攻撃の間隔 (秒)
            "kamikaze": bool(c.get("kamikaze")),       # 1 回攻撃したら消える (スピリット系、攻城バーバリアン)
            "splash": splash,                          # 範囲攻撃の半径 (0 なら 1 体ずつ)
            "range": c["range"] / 1000,
            "hits_air": bool(c["attacks_air"]),
            "threat": round(cost / count, 2),          # 1 体あたりエリクサー何個ぶんか
            "count": count,                            # 1 枚で出る体数
            # その種類が 1 枚で同時に出うる最大の体数 (スケルトンなら部隊の 15 体)。同時に現れた数からの絞り込みに使う
            "max_count": max([count] + [int(t.get("summon_number") or 1) for t in data["troop"]
                                        if t.get("summon_character") == name]),
            "hp": c["hitpoints_per_level"][min(li, len(c["hitpoints_per_level"]) - 1)],
            "speed": round(c["speed"] / 60 * SPEED_SCALE, 3),
            "flying": c["flying_height"] > 0,
            "buildings_only": bool(c["target_only_buildings"]),
        }
    enemies["battle_ram"]["speed"] = 1.5       # 歩きと突進の中間 (データは歩きの速さだけ)
    path = Path(__file__).parent.parent / "crbot" / "enemydata.json"
    path.write_text(json.dumps(enemies, indent=2) + "\n")
    print(f"wrote {path}")

    # 自分のプリンセスタワーの火力 (守りの模擬戦で、タワーが一緒に撃つぶん)
    tower = buildings["PrincessTower"]
    hit = projs[tower["projectile"]]["damage_per_level"][KING_LEVEL - 1]
    path = Path(__file__).parent.parent / "crbot" / "towerdata.json"
    kept = json.loads(path.read_text()).get("tower_troops") if path.exists() else None      # 手で登録したタワーユニットの性能 (ブラスターなど) は残す
    out = {"level": KING_LEVEL, "princess_damage": hit, "princess_hit_speed": tower["hit_speed"] / 1000,
           "princess_dps": round(hit / (tower["hit_speed"] / 1000), 1), "princess_range": tower["range"] / 1000}
    if kept:
        out["tower_troops"] = kept
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
