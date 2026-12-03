"""対戦の結果から、判断に使う数字を少しずつ直す。直した値は learned.json に残り、次の試合から使われる。

今あるのは呪文だけ。呪文を撃つたびに「撃つ前の見込み」と「着弾後に実際に起きたこと」を比べて、
カードごとに 2 つの数字を更新する:

- lead_scale:  先読みの倍率。狙った敵が着弾時に予測より先まで進んでいたら大きく、手前にいたら小さくする
- value_ratio: 見込みに対する実績の割合。見込みほど倒せていないなら小さくなり、撃つ条件が厳しくなる

    .venv/bin/python -m crbot.learning      # 今の学習値と、呪文ごとの成績を表示
"""
import json
from pathlib import Path

PATH = Path("learned.json")
RATE = 0.2                 # 1 回の結果で動かす割合 (小さいほどゆっくり学ぶ)
LEAD_LIMITS = (0.4, 2.5)
RATIO_LIMITS = (0.2, 1.5)
TOWER_HIT_VALUE = 0.5      # 敵タワーにも当たったときに足す価値 (エリクサー換算)
TOWER_HIT_MIN = 50         # これ以上タワーの HP が減っていたら「タワーにも当たった」とみなす

DEFAULT = {"lead_scale": 1.0, "value_ratio": 1.0, "casts": 0, "hits": 0, "killed": 0,
           "value_predicted": 0.0, "value_realized": 0.0}


def load():
    if PATH.exists():
        return json.loads(PATH.read_text())
    return {"spell": {}}


def spell(name, data=None):
    """カード name の学習値 (なければ初期値)。"""
    data = load() if data is None else data
    return {**DEFAULT, **data.get("spell", {}).get(name, {})}


def _clip(value, limits):
    return min(max(value, limits[0]), limits[1])


def update_spell(outcome):
    """呪文 1 回ぶんの結果 (bot が作る dict) で学習値を更新して、更新後の値を返す。

    outcome の中身:
      card, predicted_value, killed_threat, killed, tower_damage, targets_at_impact,
      cast_row, aim_row, impact_row (狙った敵の、撃った時 / 狙い / 着弾時の row。分からなければ None)
    """
    data = load()
    s = spell(outcome["card"], data)
    realized = outcome["killed_threat"] + (TOWER_HIT_VALUE if outcome["tower_damage"] >= TOWER_HIT_MIN else 0.0)
    s["casts"] += 1
    s["hits"] += 1 if outcome["killed"] or outcome["tower_damage"] >= TOWER_HIT_MIN else 0
    s["killed"] += outcome["killed"]
    s["value_realized"] = round(s["value_realized"] + realized, 2)
    predicted = outcome.get("predicted_value")
    if predicted:
        s["value_predicted"] = round(s["value_predicted"] + predicted, 2)
        ratio = _clip(realized / predicted, RATIO_LIMITS)
        s["value_ratio"] = round((1 - RATE) * s["value_ratio"] + RATE * ratio, 3)
    # 先読み: 撃った時から着弾までに、狙った敵が実際に進んだ距離と、こちらが見込んだ距離を比べる
    cast, aim, impact = outcome.get("cast_row"), outcome.get("aim_row"), outcome.get("impact_row")
    if None not in (cast, aim, impact) and aim - cast > 0.75 and impact - cast > 0:
        wanted = _clip(s["lead_scale"] * (impact - cast) / (aim - cast), LEAD_LIMITS)
        s["lead_scale"] = round((1 - RATE) * s["lead_scale"] + RATE * wanted, 3)
    data.setdefault("spell", {})[outcome["card"]] = s
    PATH.write_text(json.dumps(data, indent=2) + "\n")
    return s


def main():
    data = load()
    if not data.get("spell"):
        print("まだ呪文の記録がありません")
        return
    for name, s in data["spell"].items():
        s = {**DEFAULT, **s}
        casts = max(s["casts"], 1)
        print(f"{name}: {s['casts']} 回撃って {s['hits']} 回命中 ({s['hits'] / casts:.0%})、倒した敵 {s['killed']} 体")
        print(f"  見込みの価値 合計 {s['value_predicted']:.1f} / 実績 合計 {s['value_realized']:.1f}"
              f"  → 見込みに対する実績の割合 {s['value_ratio']:.2f}")
        print(f"  先読みの倍率 {s['lead_scale']:.2f}")


if __name__ == "__main__":
    main()
