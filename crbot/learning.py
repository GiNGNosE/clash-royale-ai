"""対戦の結果から、判断に使う数字を少しずつ直す。直した値は learned.json に残り、次の試合から使われる。

どの数字も「相手の種類ごと」に別々に持つ。速い敵と遅い敵、群れと単体では正解が違うので、
混ぜて 1 つの数字を動かしても意味がない。種類を見分けられない敵は "unknown" としてまとめて扱う
(中身がばらばらなので、ここの学習値は当てにしにくい。見分けられる種類を増やすほど良くなる)。

呪文 (呪文 x 狙った敵の種類ごと): 撃つ前の見込みと、着弾後に実際に起きたことを比べる。
- lead_scale:  先読みの倍率。狙った敵が着弾時に予測より先まで進んでいたら大きく、手前にいたら小さくする
- value_ratio: 見込みに対する実績の割合。見込みほど倒せていないなら小さくなり、撃つ条件が厳しくなる

防衛 (来た敵の主な種類ごと): レーンごとに「敵が自陣に入ってから消えるまで」を 1 回として、
使ったエリクサー・相手の攻めの大きさ・タワーが受けたダメージを測る。
- accept_clear_sec: 「この秒数で倒しきれるなら追加は出さない」の秒数。削られたら短く (厚く守る)、
                    攻めの大きさ以上に使ったのに無傷なら長く (薄く守る)
- min_threat:       これ未満の攻めはタワーに任せる、の下限。任せて削られたら下げ、小さな攻めに使い過ぎたら上げる

    .venv/bin/python -m crbot.learning      # 今の学習値と成績を表示
"""
import json
from pathlib import Path

PATH = Path("learned.json")
RATE = 0.2                 # 1 回の結果で動かす割合 (小さいほどゆっくり学ぶ)
LEAD_LIMITS = (0.4, 2.5)
RATIO_LIMITS = (0.2, 1.5)
TOWER_HIT_VALUE = 0.5      # 敵タワーにも当たったときに足す価値 (エリクサー換算)
TOWER_HIT_MIN = 50         # これ以上タワーの HP が減っていたら「タワーにも当たった」とみなす

# タワーのダメージとエリクサーの換算は、自分の対戦実績から決める:
# 「これまでの試合で、エリクサー 1 個あたり敵タワーに何ダメージ与えてきたか」。
# タワーを X 削られた損は、こちらが X 削り返すのに必要なエリクサーと同じ、と考える。
# 実績がまだないときだけ、この初期値を使う
DAMAGE_PER_ELIXIR_START = 55
EXCHANGE_RATE = 0.1        # 1 試合の実績で換算を動かす割合
EXCHANGE_MIN_SPENT = 10    # これより使ったエリクサーが少ない試合 (途中で止まったなど) は数えない
ACCEPT_LIMITS = (3.0, 16.0)
THREAT_LIMITS = (1.0, 4.0)

DEFAULT_SPELL = {"lead_scale": 1.0, "value_ratio": 1.0, "casts": 0, "hits": 0, "killed": 0,
                 "value_predicted": 0.0, "value_realized": 0.0}
DEFAULT_DEFENSE = {"accept_clear_sec": 8.0, "min_threat": 2.0, "episodes": 0, "defended": 0,
                   "spent": 0, "threat": 0.0, "tower_damage": 0, "cards": {}}


def load():
    if PATH.exists():
        return json.loads(PATH.read_text())
    return {}


def _save(data):
    PATH.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n")


def _clip(value, limits):
    return min(max(value, limits[0]), limits[1])


def spell(card, target, data=None):
    """呪文 card を、種類 target の敵に撃つときの学習値 (なければ初期値)。"""
    data = load() if data is None else data
    return {**DEFAULT_SPELL, **data.get("spell", {}).get(card, {}).get(target, {})}


def defense(target, data=None):
    """主な敵の種類が target の攻めに対する、守りの学習値 (なければ初期値)。"""
    data = load() if data is None else data
    return {**DEFAULT_DEFENSE, **data.get("defense", {}).get(target, {})}


def update_spell(outcome):
    """呪文 1 回ぶんの結果 (bot が作る dict) で学習値を更新して、更新後の値を返す。

    outcome の中身:
      card, target_type (狙った敵の主な種類), predicted_value, killed_threat, killed, tower_damage,
      cast_row, aim_row, impact_row (狙った敵の、撃った時 / 狙い / 着弾時の row。分からなければ None)
    """
    data = load()
    target = outcome.get("target_type") or "unknown"
    s = spell(outcome["card"], target, data)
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
    data.setdefault("spell", {}).setdefault(outcome["card"], {})[target] = s
    _save(data)
    return s


def damage_per_elixir(data=None):
    """エリクサー 1 個ぶんに相当するタワーダメージ (自分の対戦実績からの換算)。"""
    data = load() if data is None else data
    return data.get("exchange", {}).get("damage_per_elixir", DAMAGE_PER_ELIXIR_START)


def update_exchange(damage_dealt, elixir_spent, crowns=None):
    """1 試合ぶんの「与えたタワーダメージ / 使ったエリクサー」で換算を更新して、更新後の値を返す。
    王冠を取っているのに与えたダメージが 0 の試合は、敵タワーの HP を読めていなかった試合なので数えない。"""
    if crowns and crowns[0] > 0 and not damage_dealt:
        return damage_per_elixir()
    data = load()
    ex = {"damage_per_elixir": DAMAGE_PER_ELIXIR_START, "matches": 0, "damage": 0, "elixir": 0,
          **data.get("exchange", {})}
    if elixir_spent >= EXCHANGE_MIN_SPENT and damage_dealt is not None:
        ex["matches"] += 1
        ex["damage"] += damage_dealt
        ex["elixir"] += elixir_spent
        ex["damage_per_elixir"] = round((1 - EXCHANGE_RATE) * ex["damage_per_elixir"]
                                        + EXCHANGE_RATE * damage_dealt / elixir_spent, 1)
        data["exchange"] = ex
        _save(data)
    return ex["damage_per_elixir"]


def defense_trade(outcome, data=None):
    """防衛 1 回のエリクサー収支: 相手の攻めの大きさ - 使ったエリクサー - タワーが受けたダメージの換算。"""
    return outcome["threat"] - outcome["spent"] - outcome["tower_damage"] / damage_per_elixir(data)


def update_defense(outcome):
    """防衛 1 回ぶんの結果で守りの基準を更新して、更新後の値を返す。

    outcome の中身: lane, target_type (来た敵の主な種類), threat (相手の攻めの大きさ、エリクサー換算の最大値),
                    spent (守りに使ったエリクサー), cards (守りに出したカード名), tower_damage, duration
    """
    data = load()
    target = outcome.get("target_type") or "unknown"
    d = defense(target, data)
    d["cards"] = dict(d["cards"])
    loss = outcome["tower_damage"] / damage_per_elixir(data)    # 削られたぶんの損 (エリクサー換算)
    over = outcome["spent"] - outcome["threat"]                 # 相手の攻めより多く使ったぶん
    if loss > 1.0:
        step = RATE * min(1.0, (loss - 1.0) / 3)
        if outcome["spent"]:
            d["accept_clear_sec"] *= 1 - step                   # 守ったのに削られた → もっと厚く
        else:
            d["min_threat"] *= 1 - step                         # 任せたら削られた → もっと小さな攻めから守る
    elif over > 0.5 and loss < 0.5:
        step = RATE * min(1.0, over / 3)
        d["accept_clear_sec"] *= 1 + step                       # 使い過ぎて無傷 → もっと薄くてよい
        if outcome["threat"] < d["min_threat"] + 1:
            d["min_threat"] *= 1 + step / 2                     # そもそも小さな攻めだった → 任せる範囲を広げる
    d["accept_clear_sec"] = round(_clip(d["accept_clear_sec"], ACCEPT_LIMITS), 2)
    d["min_threat"] = round(_clip(d["min_threat"], THREAT_LIMITS), 2)
    d["episodes"] += 1
    d["defended"] += 1 if outcome["spent"] else 0
    d["spent"] += outcome["spent"]
    d["threat"] = round(d["threat"] + outcome["threat"], 2)
    d["tower_damage"] += outcome["tower_damage"]
    trade = defense_trade(outcome, data)
    for name in outcome["cards"]:
        c = d["cards"].get(name, {"uses": 0, "trade": 0.0})
        d["cards"][name] = {"uses": c["uses"] + 1, "trade": round(c["trade"] + trade / len(outcome["cards"]), 2)}
    data.setdefault("defense", {})[target] = d
    _save(data)
    return d


def main():
    data = load()
    if not data:
        print("まだ記録がありません")
        return
    if data.get("exchange"):
        ex = data["exchange"]
        print(f"換算: エリクサー 1 個 = タワーダメージ {ex['damage_per_elixir']:.0f} "
              f"({ex['matches']} 試合、与えたダメージ {ex['damage']} / 使ったエリクサー {ex['elixir']})")
    for target, saved in data.get("defense", {}).items():
        d = {**DEFAULT_DEFENSE, **saved}
        print(f"防衛 (主な敵: {target}): {d['episodes']} 回 (うち守りを出したのは {d['defended']} 回)")
        print(f"  相手の攻め 合計 {d['threat']:.1f} / 使ったエリクサー {d['spent']} / タワーが受けたダメージ {d['tower_damage']}")
        print(f"  倒しきる目安 {d['accept_clear_sec']:.1f} 秒、タワーに任せる下限 {d['min_threat']:.1f}")
        for name, c in sorted(d["cards"].items(), key=lambda kv: -kv[1]["trade"] / max(kv[1]["uses"], 1)):
            print(f"    {name}: {c['uses']} 回、1 回あたりの収支 {c['trade'] / max(c['uses'], 1):+.1f} エリクサー")
    for card, targets in data.get("spell", {}).items():
        for target, saved in targets.items():
            s = {**DEFAULT_SPELL, **saved}
            casts = max(s["casts"], 1)
            print(f"{card} → {target}: {s['casts']} 回撃って {s['hits']} 回命中 ({s['hits'] / casts:.0%})、倒した敵 {s['killed']} 体")
            print(f"  見込みの価値 合計 {s['value_predicted']:.1f} / 実績 合計 {s['value_realized']:.1f}"
                  f"  → 見込みに対する実績の割合 {s['value_ratio']:.2f}、先読みの倍率 {s['lead_scale']:.2f}")


if __name__ == "__main__":
    main()
