"""1 試合をまるごと、リプレイと見比べられる形にする。

    .venv/bin/python -m tools.match_view            # 直近 1 試合 → sim_view/matches.html
    .venv/bin/python -m tools.match_view 3          # 直近 3 試合
    .venv/bin/python -m tools.match_view logs/<試合>.jsonl ...   # 試合を名指し

1 試合につき、次の場面を作る:
- 「bot が見た盤面」: 試合の最初から最後まで、bot が画面から読み取ったもの (敵の種類・レベル・位置、タワーの体力、
  自分が出したカード) をそのまま再生する。模擬戦ではない。読み取りが正しいかをリプレイと見比べるためのもの
訓練キャンプの試合は入れない (リプレイで振り返れないため)。ランク戦だけ。
"""
import base64
import glob
import io
import json
import math
import sys
from pathlib import Path

from PIL import Image

from crbot import arena_sim as A
from crbot import tactics as T
from crbot import planner
from tools import scene_from_log as SL
from tools import sim_view as V

START_OFFSET = 4.0           # bot が対戦の始まりを検出するのは、ゲーム内の時計が 3:00 から約 4 秒進んだころ (保存画面の時計と突き合わせた値)。
                             # 場面の時刻はゲーム内の経過時間に合わせる (リプレイを最初から同時に再生したとき、同じ時刻に同じことが起きるように)
SEGMENT = 20.0               # 模擬戦を区切る長さ (秒)。長くすると、実戦とのずれが積み重なる
TOWERS = {"own_left": (3.5, 25.5, 1), "own_right": (14.5, 25.5, 1), "own_king": (9.0, 29.0, 2),
          "enemy_left": (3.5, 6.5, 1), "enemy_right": (14.5, 6.5, 1), "enemy_king": (9.0, 3.0, 2)}
PHANTOM_SHARE = 0.12         # 試合の記録のうち、この割合以上で同じ場所に見えた「自分のユニット」は、背景の見間違いを疑う
OLD_RANKED = {"20261206-011554", "20261206-011719", "20261206-012105"}     # 印を付ける前のランク戦の記録
OWN_LINK = 2.5               # 自分のユニット (表示が出ているもの) を、前の記録と同じ個体とみなす距離 (タイル)


TACTIC_NAMES = {
    "defend": "守り", "assist": "守りに加勢", "lure": "中央へ釣る", "pull_building": "建物で釣る", "build": "建物を置く",
    "cycle": "手札を回す", "cycle_hand": "手札を回す", "counter_pressure": "逆サイドへ圧力", "punish": "相手の隙を突く",
    "spell_value": "呪文で得を取る", "spell_finisher": "呪文でとどめ", "support_tank": "盾役の後ろに補助",
    "tank_in_front": "盾役を前に足す", "bridge_push": "橋前から攻める", "pressure_push": "単体で攻める",
    "tank_push": "盾役から攻める", "avoid_leak": "エリクサーをあふれさせない",
}


SPAWN_NEAR = 4.5             # 兵を出す敵 (小屋、墓石、ネクロマンサー) からこの距離 (マス) の中に現れた兵は、そこから出てきたものとみなす
SPAWN_MEMORY = 2.5           # 兵を出す敵が、この秒数以内にそこにいた (壊れた直後に出る兵も含める)
REACQUIRE_SEC = 4.0          # 見失ってからこの秒数以内に、
REACQUIRE_DIST = 2.0         # この距離 (マス。経った時間ぶんの移動を足す) の中に現れた敵は、同じ個体を見つけ直したものとみなす
GROUP_NEAR = 5.0             # 同じカードから出たとみなす、敵どうしの距離 (マス)


def _group_sightings(sightings):
    """初めて見えた敵を、カード 1 枚ぶんずつにまとめる (同じ種類・PLAY_GAP 秒以内・GROUP_NEAR マス以内)。"""
    groups = []
    for u in sorted(sightings, key=lambda u: u["t"]):
        for g in reversed(groups):
            if (g[0]["name"] == u["name"] and u["t"] - g[-1]["t"] <= PLAY_GAP
                    and ((g[0]["x"] - u["x"]) ** 2 + (g[0]["y"] - u["y"]) ** 2) ** 0.5 <= GROUP_NEAR):
                g.append(u)
                break
        else:
            groups.append([u])
    return groups


def _plain(reason):
    """判断の理由の文を、見る人向けに直す: カードやユニットの名前を日本語に、レーンを左右に。"""
    import re
    for name in sorted(V.NAMES, key=len, reverse=True):
        reason = re.sub(rf"(?<![a-z_]){re.escape(name)}(?![a-z_])", V.NAMES[name][1], reason)
    return reason.replace("left レーン", "左レーン").replace("right レーン", "右レーン").replace("unknown", "不明")


def _name_image(match):
    frames = sorted(glob.glob(f"_frames/{match}/*.jpg"))
    if len(frames) < 12:
        return None
    buf = io.BytesIO()
    Image.open(frames[10]).crop(SL.NAME_BOX).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def theme(match):
    """その試合のアリーナの色合い (芝の 2 色、敵陣の 2 色、川、橋) を、保存してある画面から測る。画面が無ければ None。
    アリーナごとに雰囲気が違う (氷、草原など) ので、ビューアの盤面も同じ色で描く。"""
    import numpy as np
    from crbot.controller import tile_xy
    frames = sorted(glob.glob(f"_frames/{match}/*.jpg"))
    if len(frames) < 8:
        return None
    # 試合の最初の画面を使う: まだユニットがおらず、カードを選んだときに敵陣へ重なる赤い色も出ていない
    stack = np.asarray(Image.open(frames[0]).convert("RGB")).astype(np.float32)      # 最初の 1 枚 (カードを選ぶ前)

    def tone(tiles):
        px = []
        for c, r in tiles:
            x, y = tile_xy(c, r)
            px.append(stack[y - 6:y + 7, x - 6:x + 7].reshape(-1, 3))
        v = np.median(np.concatenate(px), axis=0)
        return "#%02x%02x%02x" % tuple(int(k) for k in v)

    own = [(c, r) for r in range(18, 23) for c in (6, 7, 8, 9, 10, 11)]
    light, dark = tone([t for t in own if sum(t) % 2 == 0]), tone([t for t in own if sum(t) % 2 == 1])
    return {"light": light, "dark": dark, "elight": light, "edark": dark,      # 敵陣も同じ地面の色 (色分けはしない)
            "river": tone([(c, 15) for c in (7, 8, 9, 10)] + [(c, 16) for c in (7, 8, 9, 10)]),
            "bridge": tone([(3, 15), (3, 16), (14, 15), (14, 16)])}


def _meta(side, name, level):
    """再生に必要な、ユニットの性質。模擬戦が知っている種類ならその性能、知らなければ仮の値。"""
    base = {"side": side, "name": name, "max": 1, "r": 0.5, "range": 0.0, "sight": 0.0, "flying": False, "building": False,
            "tower": 0, "level": level, "bonly": False, "attacks": False, "speed": 0.0, "damage": 0, "hit_speed": 1.0, "air": False}
    card = A.ALIASES.get(name, name)
    if card in A.CARDS:
        st = A.unit_stats(A.CARDS[card][1], level or 8)
        base.update({"max": int(st["hp"]), "r": st["radius"], "range": st["range"], "sight": st["sight"],
                     "flying": st["flying"], "building": st["building"], "speed": st["speed"],
                     "damage": int(st["damage"]), "hit_speed": st["hit_speed"], "attacks": st["damage"] > 0, "air": st["air"]})
    return base


TOWER_HP = {"princess": {7: 2184, 8: 2352, 9: 2534}, "king": {9: 4008}}     # 画面で確かめた、レベルごとのタワーの最初の体力
LEVEL_STEP = 1.0774          # 上の実測から: 1 レベルごとの体力の伸び (princess 8→9)。表に無いレベルはこれで延ばす
PLAY_GAP = 0.8               # 同じ種類の敵がこの秒数以内に続けて現れたら、1 枚のカードから出たとみなす


def tower_level(kind, hp):
    """タワーの最初の体力から、レベルを決める (試合の最初に 1 回決めれば、あとは変わらない)。"""
    base_level, base = max(TOWER_HP[kind].items())
    table = {lv: base * LEVEL_STEP ** (lv - base_level) for lv in range(1, 17)}
    table.update(TOWER_HP[kind])
    return min(table, key=lambda lv: abs(table[lv] - hp))


def _cycle(deck, plays):
    """デッキ (分かっている分) と、出した順のカードから、(手札, 次に来るカード) を返す。
    出したカードは 4 枚の待ち列の最後に入り、ほかのカードが 4 枚出ると手札に戻る。待ち列の先頭が「次」。"""
    queue = []
    for card in plays:
        if card in queue:
            queue.remove(card)
        queue.append(card)
        queue = queue[-4:]
    hand = [c for c in deck if c not in queue]
    return hand, (queue[0] if len(queue) == 4 else None)


def hands(rows):
    """試合の記録から、時刻ごとの両者の手札: [{"t", "o": [[名前, 出せるか], ...], "on": 次, "e": [[名前, None], ...], "en": 次}, ...]。
    自分の手札は bot が読んだもの。自分の「次」と相手の手札は、出したカードの順番から組み立てる
    (相手は、ユニットが現れたことでしか分からないので、呪文を出されると順番がずれる。分からない枠は空)。"""
    out, own_deck, own_plays, enemy_deck, enemy_plays, last_seen, known = [], [], [], [], [], {}, set()
    spawner = False
    for r in rows:
        if r["type"] == "action" and r.get("ok"):
            own_plays.append(r["card"])
        if r["type"] != "state":
            continue
        for name, _ in r["hand"]:
            if name and name not in own_deck:
                own_deck.append(name)
        for u in r["units"]:
            if u["side"] != "enemy" or u.get("id") is None or u["id"] in known or u["type"] == "unknown":
                continue
            known.add(u["id"])
            kind = u["type"]
            if kind in SL.SPAWNED and spawner:
                continue                       # 墓石や小屋・ネクロマンサーから出てきた兵は、カードを出したことにならない
            spawner = spawner or kind in SL.SPAWNERS
            if r["t"] - last_seen.get(kind, -9) > PLAY_GAP:
                enemy_plays.append(kind)
                if kind not in enemy_deck:
                    enemy_deck.append(kind)
            last_seen[kind] = r["t"]
        _, own_next = _cycle(own_deck, own_plays)
        e_hand, e_next = _cycle(enemy_deck, enemy_plays)
        ee = r.get("enemy_elixir")
        entry = {"t": round(r["t"], 2), "oe": r.get("elixir"), "ee": None if ee is None else round(ee),      # エリクサー: 自分は読んだ値、相手は推定
                 "o": [[n, bool(ok)] for n, ok in r["hand"]], "on": own_next,
                 "e": ([[n, None] for n in e_hand] + [[None, None]] * 4)[:4] if len(enemy_deck) == 8 else
                      ([[n, None] for n in e_hand[:4]] + [[None, None]] * 4)[:4], "en": e_next}
        if not out or any(entry[k] != out[-1][k] for k in ("o", "on", "e", "en", "oe", "ee")):
            out.append(entry)
    return out


def observed(log):
    """bot が読み取った盤面の通し再生 (模擬戦ではない)。"""
    rows = [json.loads(l) for l in open(log)]
    for r in rows:                                   # 「コマではない」と判定された表示 (タワーの表示、飾り) は、盤面に載せない
        if r.get("type") == "state":
            r["units"] = [u for u in r["units"] if u.get("type") != "none"]
    states = [r for r in rows if r["type"] == "state"]
    meta, frames, votes, levels = {}, [], {}, {}
    for r in states:                                   # 個体ごとの種類とレベルは、試合を通した多数決
        for u in r["units"]:
            if u["side"] == "enemy" and u.get("id") is not None:
                v = votes.setdefault(u["id"], {})
                v[u["type"]] = v.get(u["type"], 0) + 1
                if u.get("level"):
                    lv = levels.setdefault(u["id"], {})
                    lv[u["level"]] = lv.get(u["level"], 0) + 1
    # 同じ種類のコマは同じレベル: 読めなかった個体には、その種類でいちばん多く読めたレベルを付ける
    per_type = {}
    for i, lv in levels.items():
        kind = max(votes[i], key=votes[i].get)
        best = max(lv, key=lv.get)
        per_type.setdefault(kind, {})
        per_type[kind][best] = per_type[kind].get(best, 0) + 1
    type_level = {k: max(v, key=v.get) for k, v in per_type.items()}
    # 以前の記録には、氷のアリーナの飾りなどを「自分のユニット」と見間違えたものが入っている (今の bot は、レベルの数字が
    # 読めない青い四角を捨てる)。記録の中で同じ場所に居続け、そこに自分の建物も置いていないものは、見間違いとして除く
    spots = {}
    for r in states:
        for u in r["units"]:
            if u["side"] == "own" and "x" in u:
                key = (u["x"] // 12, u["y"] // 12)
                spots[key] = spots.get(key, 0) + 1
    built = [(r["tile"][0] + 0.5, r["tile"][1] + 0.5) for r in rows if r["type"] == "action" and r.get("ok")
             and SL.CARDS.get(r["card"], {}).get("type") == "building"]
    first_play = min((r["t"] for r in rows if r["type"] == "action" and r.get("ok")), default=0.0)

    def phantom(u, t):
        if t < first_play:
            return True                                    # まだ 1 枚も出していないのに自分のユニットがいるはずはない
        if spots.get((u.get("x", 0) // 12, u.get("y", 0) // 12), 0) < PHANTOM_SHARE * len(states):
            return False
        x, y = u.get("pos") or (u["tile"][0] + 0.5, u["tile"][1] + 0.5)
        return all(((x - bx) ** 2 + (y - by) ** 2) ** 0.5 > 3.0 for bx, by in built)

    tower_uid, hp = {}, {}
    for k, (name, (x, y, kind)) in enumerate(TOWERS.items()):
        first = next((r["towers"].get(name) for r in states if r["towers"].get(name)), None)
        level = tower_level("princess" if kind == 1 else "king", first) if first else 0      # 最初の体力が読めなかったタワーは、レベルなし
        first = first or (2534 if kind == 1 else 4008)
        meta[str(k)] = dict(_meta(name.split("_")[0], name, level), max=int(first), r=1.0 if kind == 1 else 1.4, building=True, tower=kind)
        tower_uid[name], hp[name] = k, first
    # 自分が出したカードは、bot が覚えている (出した場所から歩いた見積もり。傷ついて表示が出たら見えた位置。
    # 一度見えたのに見えなくなったら倒された扱い)。同じ仕組み (tactics.OwnUnits) を記録に当て直して、盤面に出す
    # 自分が出したカードは「盤面の記憶」(crbot/world.py) で動かす: 模擬戦と同じ決まりで歩き、敵に反応し、
    # 表示が出たら実際の位置と体力に直す。個体が別のカードに入れ替わることはない
    from crbot.units import EnemyTracker
    from crbot.world import World
    world, own_tracker = World(T.CARDS), EnemyTracker()
    sightings, spawners = [], []                           # 初めて見えた敵と、兵を出す敵 (小屋など) がいた時刻と場所
    last_seen = {}                                         # 敵の個体ごとの、最後に見えた時刻と場所
    acts = [r for r in rows if r["type"] == "action" and r.get("ok")]
    for r in states:
        while acts and acts[0]["t"] <= r["t"]:
            a_ = acts.pop(0)
            if a_["card"] in T.CARDS and T.CARDS[a_["card"]].get("type") in ("troop", "building"):
                world.play(a_["card"], a_["tile"][0], a_["tile"][1])
        us = []
        for name, (x, y, kind) in TOWERS.items():
            if r["towers"].get(name) is not None:
                hp[name] = r["towers"][name]
            if hp[name] > 0:
                us.append([tower_uid[name], x, y, int(hp[name]), -1, 1])
        enemies = [u for u in r["units"] if u["side"] == "enemy"]
        for u in enemies:                                 # 個体の種類は試合を通した多数決で決め、位置を盤面の決まりに合わせる (bot と同じ処理)
            if u.get("id") in votes:
                u["type"] = max(votes[u["id"]], key=votes[u["id"]].get)
        planner.legalise(enemies, {n: hp[n] for n in TOWERS})
        mine = own_tracker.update(r["t"], [dict(u) for u in r["units"] if u["side"] == "own" and u.get("pos") and not phantom(u, r["t"])])
        world.step(r["t"], enemies, mine, r["towers"])
        est = world.enemy_hp()
        present = {u["id"] for u in enemies if u.get("id") is not None}
        for u in enemies:
            if u.get("id") is None:
                continue
            x, y = u.get("pos") or (u["tile"][0] + 0.5, u["tile"][1] + 0.5)
            uid = 100 + u["id"]
            if str(uid) not in meta:
                kind = max(votes[u["id"]], key=votes[u["id"]].get)
                level = max(levels[u["id"]], key=levels[u["id"]].get) if u["id"] in levels else type_level.get(kind, 0)
                meta[str(uid)] = _meta("enemy", kind, level)
                # 初めて見えた敵: 「相手が出した」出来事の材料。小屋・墓石・ネクロマンサーのそばに現れた兵は、そこから出てきたもの
                born = kind in SL.SPAWNED and any(r["t"] - st <= SPAWN_MEMORY and ((x - sx) ** 2 + (y - sy) ** 2) ** 0.5 <= SPAWN_NEAR
                                                  for st, sx, sy in spawners)
                # 見失った敵のいた場所の近くに現れたものは、同じ個体を見つけ直しただけ (新しく出されたのではない)
                again = next((j for j, (lt, lx, ly) in last_seen.items() if j not in present and r["t"] - lt <= REACQUIRE_SEC
                              and ((x - lx) ** 2 + (y - ly) ** 2) ** 0.5 <= REACQUIRE_DIST + 1.5 * (r["t"] - lt)), None)
                if again is not None:
                    del last_seen[again]
                elif not born and sum(votes[u["id"]].values()) >= 2:      # 1 回しか見えなかったもの (エフェクトなどの見間違い) は数えない
                    sightings.append({"t": r["t"], "name": kind, "level": level, "x": x, "y": y})
            last_seen[u["id"]] = (r["t"], x, y)
            if meta[str(uid)]["name"] in SL.SPAWNERS:
                spawners.append((r["t"], x, y))
            frac = u.get("hp") if u.get("hp") is not None else est.get(u["id"], 1.0)      # ゲージが読めたらその値、読めなければ見積もり
            us.append([uid, round(x, 2), round(y, 2), int(meta[str(uid)]["max"] * frac), -1, 1])
        for o in world.own_units():
            uid = 3000 + o["uid"]
            if str(uid) not in meta:
                meta[str(uid)] = _meta("own", o["card"] if o["card"] in V.NAMES else o["name"], o["level"])
            us.append([uid, o["col"], o["row"], int(meta[str(uid)]["max"] * o["hp"]), -1, 1])
        fallen = [n for n in TOWERS if hp[n] <= 0]
        for e in us:                                      # 模擬戦と同じ決まりで、あり得ない位置 (川の中、タワーの上) を直す
            m = meta[str(e[0])]
            if not m.get("tower") and not m.get("building") and e[0] < 3000:      # 味方 (3000 番台) は盤面の記憶の中でもう決まりどおり
                jumps = m["name"] in ("hog_rider",)
                e[1], e[2] = (round(v, 2) for v in A.legal(e[1], e[2], m.get("flying") or jumps, fallen, m.get("r", 0.5)))
        frames.append({"t": round(r["t"] + START_OFFSET, 2), "u": us, "s": []})
    # 出したカードごとに、そのとき bot が選んだ案の理由 (直前の判断の記録) を付ける
    events, why = [], None
    for r in rows:
        if r["type"] == "decision":
            why = r
        elif r["type"] == "action" and r.get("ok"):
            e = {"t": round(r["t"] + START_OFFSET, 2), "type": "deploy", "side": "own", "name": r["card"], "count": 1,
                 "level": SL.CARDS.get(r["card"], {}).get("level", 9), "col": r["tile"][0], "row": r["tile"][1]}
            e["k"] = f"{Path(log).stem}@{r['t']:.2f}:{r['card']}"       # 評価を付けるときの名札 (試合・時刻・カード)
            if why is not None and any(name == r["card"] for name, _ in why["plays"]):
                e["tactic"] = TACTIC_NAMES.get(why["tactic"], why["tactic"])
                e["why"] = _plain(why["reason"])
            events.append(e)
    # 相手が出したカード: 同じ種類の敵が、ほぼ同時に、近くにまとまって現れたら 1 枚ぶんとして数える。
    # bot に見えるのはレベルの表示が出てから (置かれて 1 秒ほど後) なので、時刻はそのぶん遅れる。呪文は見えないので出ない
    for g in _group_sightings(sightings):
        col, row = sum(u["x"] for u in g) / len(g), sum(u["y"] for u in g) / len(g)
        events.append({"t": round(g[0]["t"] + START_OFFSET, 2), "type": "deploy", "side": "enemy", "name": g[0]["name"],
                       "count": len(g), "level": max((u["level"] for u in g), default=0), "col": int(col), "row": int(row),
                       # 種類を訂正するときの名札 (試合・見えた時刻・場所)。tools/feedback.py が、判定の重みの学習に回す
                       "fix": f"fix:{Path(log).stem}@{g[0]['t']:.2f}({col:.1f},{row:.1f})"})
    events.sort(key=lambda e: e["t"])
    end = rows[-1] if rows[-1]["type"] == "end" else {}
    seen = sorted({V.NAMES.get(meta[k]["name"], (0, meta[k]["name"]))[1] + (f" (レベル {meta[k]['level']})" if meta[k]["level"] else "")
                   for k in meta if meta[k]["side"] == "enemy" and not meta[k]["tower"]})
    return {"id": Path(log).stem + "_seen", "title": f"試合 {Path(log).stem[9:]}: bot が見た盤面 (通し)",
            "note": "模擬戦ではなく、bot が画面から読み取ったものの再生。名前の横の数字は読み取ったレベル (読めなかった個体は数字なし)。"
                    " 出来事の「敵が出した」は、bot に新しく見えた敵 (種類は bot の判定。見えるのは置かれて約 1 秒後。呪文は出ない)。"
                    f" 王冠 {end.get('crowns')}。読み取った敵の種類: " + "、".join(seen),
            "duration": frames[-1]["t"], "king_level": 9, "frames": frames, "events": events, "meta": meta, "hands": [dict(h, t=round(h["t"] + START_OFFSET, 2)) for h in hands(rows)], "clock0": 180.0,
            "towers": {k: {"hp": int(v), "max": meta[str(tower_uid[k])]["max"], "damage": meta[str(tower_uid[k])]["max"] - int(v)} for k, v in hp.items()},
            "tower_damage": {"own": end.get("damage_taken", 0), "enemy": end.get("damage_dealt", 0)}, "units": []}


def match(log):
    name = Path(log).stem
    opponent = _name_image(name)
    look = theme(name)
    # 場面は試合の通し再生だけ (区切りごとの模擬戦は作らない)
    return [dict(observed(log), opponent=opponent, theme=look)]


def ranked(log):
    """その記録がランク戦かどうか。記録の先頭に印がある (古い記録は印が無いので、OLD_RANKED に名前があるものだけ)。"""
    first = json.loads(open(log).readline())
    if first.get("type") == "start":
        return bool(first.get("ranked"))
    return Path(log).stem in OLD_RANKED


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].isdigit():
        logs = sys.argv[1:]                                 # 記録のファイルを名指し
    else:
        count = int(sys.argv[1]) if len(sys.argv) > 1 else 1
        logs = [l for l in sorted(glob.glob("logs/*.jsonl")) if sum(1 for _ in open(l)) > 60 and ranked(l)][-count:]
    scenes = [s for log in logs for s in match(log)]
    out = Path("sim_view/matches.html")
    out.parent.mkdir(exist_ok=True)
    out.write_text(V.render(scenes))
    print(f"{out}: {len(logs)} 試合、{len(scenes)} 場面、{out.stat().st_size // 1024} KB")
