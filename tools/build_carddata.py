"""デッキのカード性能表 (crbot/carddata.json) を公開データから作る。

    python3 tools/build_carddata.py

出どころは RoyaleAPI の cr-api-data。最終更新が 2023 年 10 月なので、その後のバランス調整は
入っていない。目安として使い、対戦ログの実測値と食い違えば DECK か出力を直すこと。
"""
import json
import urllib.request
from pathlib import Path

URL = "https://royaleapi.github.io/cr-api-data/json/cards_stats.json"

# カード名 → (種別, データ上の名前, 表示レベル, 体数)。デッキやレベルが変わったらここを直す
DECK = {
    "knight": ("troop", "Knight", 2, 1),
    "archers": ("troop", "Archer", 3, 2),
    "minions": ("troop", "Minion", 1, 3),
    "giant": ("troop", "Giant", 3, 1),
    "mini_pekka": ("troop", "MiniPekka", 4, 1),
    "musketeer": ("troop", "Musketeer", 3, 1),
    "fireball": ("spell", "FireballSpell", 3, 1),
    "arrows": ("spell", "ArrowsSpell", 1, 3),      # 矢の雨は 3 回に分けて降る
}
COSTS = {"knight": 3, "archers": 3, "minions": 3, "arrows": 3,
         "fireball": 4, "mini_pekka": 4, "musketeer": 4, "giant": 5}
FIRST_LEVEL = {"Common": 1, "Rare": 3, "Epic": 6, "Legendary": 9}   # レアリティごとの最初の表示レベル


def main():
    data = json.load(urllib.request.urlopen(URL, timeout=60))
    chars = {u["name"]: u for u in data["characters"]}
    projs = {u["name"]: u for u in data["projectile"]}
    out = {}
    for key, (kind, name, level, count) in DECK.items():
        if kind == "spell":
            p = projs[name]
            i = level - FIRST_LEVEL[p["rarity"]]
            damage = p["damage_per_level"][i] * count
            out[key] = {
                "type": "spell", "cost": COSTS[key], "damage": damage,
                "tower_damage": round(damage * (100 + p["crown_tower_damage_percent"]) / 100),
                "radius": p["radius"] / 1000,
            }
            continue
        c = chars[name]
        i = level - FIRST_LEVEL[c["rarity"]]
        if c["projectile"]:
            damage = projs[c["projectile"]]["damage_per_level"][i]
        else:
            damage = c["damage_per_level"][i]
        out[key] = {
            "type": "troop", "cost": COSTS[key], "count": count,
            "hp": c["hitpoints_per_level"][i], "damage": damage,
            "hit_speed": c["hit_speed"] / 1000,
            "dps": round(damage / (c["hit_speed"] / 1000) * count, 1),
            "range": c["range"] / 1000,                 # タイル
            "speed": c["speed"] / 60,                   # タイル / 秒
            "flying": c["flying_height"] > 0,
            "hits_air": bool(c["attacks_air"]),
            "buildings_only": bool(c["target_only_buildings"]),
        }
    path = Path(__file__).parent.parent / "crbot" / "carddata.json"
    path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
