"""1 試合をまるごと、リプレイと見比べられる形にする。

    .venv/bin/python -m tools.match_view            # 直近 1 試合 → sim_view/matches.html
    .venv/bin/python -m tools.match_view 3          # 直近 3 試合
    .venv/bin/python -m tools.match_view logs/<試合>.jsonl ...   # 試合を名指し

1 試合につき、次の場面を作る:
- 「bot が見た盤面」: 試合の最初から最後まで、bot が画面から読み取ったもの (敵の種類・レベル・位置、タワーの体力、
  自分が出したカード) をそのまま再生する。模擬戦ではない。読み取りが正しいかをリプレイと見比べるためのもの
- 「模擬戦 残り m:ss から」: SEGMENT 秒ごとに、その時点で bot が見ていた盤面から始めた模擬戦。
  見分けられなかった敵は代役 (群れならゴブリン、単独ならナイト) で入る。模擬戦の進み方が実戦と合うかを見比べるためのもの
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
from tools import scene_from_log as SL
from tools import sim_view as V

START_OFFSET = 4.0           # bot が対戦の始まりを検出するのは、ゲーム内の時計が 3:00 から約 4 秒進んだころ (保存画面の時計と突き合わせた値)。
                             # 場面の時刻はゲーム内の経過時間に合わせる (リプレイを最初から同時に再生したとき、同じ時刻に同じことが起きるように)
SEGMENT = 20.0               # 模擬戦を区切る長さ (秒)。長くすると、実戦とのずれが積み重なる
TOWERS = {"own_left": (3.5, 25.5, 1), "own_right": (14.5, 25.5, 1), "own_king": (9.0, 29.0, 2),
          "enemy_left": (3.5, 6.5, 1), "enemy_right": (14.5, 6.5, 1), "enemy_king": (9.0, 3.0, 2)}
PHANTOM_SHARE = 0.12         # 試合の記録のうち、この割合以上で同じ場所に見えた「自分のユニット」は、背景の見間違いを疑う
OWN_LINK = 2.5               # 自分のユニット (表示が出ているもの) を、前の記録と同じ個体とみなす距離 (タイル)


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
    # 試合の最初の数枚を使う: まだユニットがおらず、カードを選んだときに敵陣へ重なる赤い色も出ていない
    stack = np.median(np.stack([np.asarray(Image.open(f).convert("RGB")) for f in frames[:3]]), axis=0)

    def tone(tiles):
        px = []
        for c, r in tiles:
            x, y = tile_xy(c, r)
            px.append(stack[y - 6:y + 7, x - 6:x + 7].reshape(-1, 3))
        v = np.median(np.concatenate(px), axis=0)
        return "#%02x%02x%02x" % tuple(int(k) for k in v)

    own = [(c, r) for r in range(18, 23) for c in (6, 7, 8, 9, 10, 11)]
    enemy = [(c, r) for r in range(9, 14) for c in (6, 7, 8, 9, 10, 11)]
    return {"light": tone([t for t in own if sum(t) % 2 == 0]), "dark": tone([t for t in own if sum(t) % 2 == 1]),
            "elight": tone([t for t in enemy if sum(t) % 2 == 0]), "edark": tone([t for t in enemy if sum(t) % 2 == 1]),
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
        entry = {"t": round(r["t"], 2), "o": [[n, bool(ok)] for n, ok in r["hand"]], "on": own_next,
                 "e": ([[n, None] for n in e_hand] + [[None, None]] * 4)[:4] if len(enemy_deck) == 8 else
                      ([[n, None] for n in e_hand[:4]] + [[None, None]] * 4)[:4], "en": e_next}
        if not out or any(entry[k] != out[-1][k] for k in ("o", "on", "e", "en")):
            out.append(entry)
    return out


def off_towers(x, y, standing):
    """地上ユニットの位置 (x, y) が、立っているタワーの上に重なっていたら、いちばん近い外側へ出す。
    位置はレベル表示からの見積もりなので、タワーを殴っているユニットはタワーの上に重なって読めてしまう。"""
    for name in standing:
        tx, ty, kind = TOWERS[name]
        half = (1.5 if kind == 1 else 2.0) + 0.5          # タワーの半分の幅 + ユニットの体の半径
        dx, dy = x - tx, y - ty
        if abs(dx) < half and abs(dy) < half:
            if half - abs(dx) < half - abs(dy):
                x = tx + (half if dx >= 0 else -half)
            else:
                y = ty + (half if dy >= 0 else -half)
    return x, y


def observed(log):
    """bot が読み取った盤面の通し再生 (模擬戦ではない)。"""
    rows = [json.loads(l) for l in open(log)]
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
    memory, acts, own_uid = T.OwnUnits(), [r for r in rows if r["type"] == "action" and r.get("ok")], {}
    own_tracks, next_own = [], 5000                      # [(uid, pos)]
    for r in states:
        while acts and acts[0]["t"] <= r["t"]:
            a_ = acts.pop(0)
            if a_["card"] in T.CARDS and T.CARDS[a_["card"]].get("type") in ("troop", "building"):
                memory.add(a_["card"], a_["tile"][0], a_["tile"][1], a_["t"])
        memory.observe(r["t"], [u for u in r["units"] if u["side"] == "own" and u.get("pos") and not phantom(u, r["t"])],
                       [u for u in r["units"] if u["side"] == "enemy"])
        us = []
        for name, (x, y, kind) in TOWERS.items():
            if r["towers"].get(name) is not None:
                hp[name] = r["towers"][name]
            if hp[name] > 0:
                us.append([tower_uid[name], x, y, int(hp[name]), -1, 1])
        linked = []
        for u in r["units"]:
            x, y = u.get("pos") or (u["tile"][0] + 0.5, u["tile"][1] + 0.5)
            if u["side"] == "enemy":
                if u.get("id") is None:
                    continue
                uid = 100 + u["id"]
                if str(uid) not in meta:
                    kind = max(votes[u["id"]], key=votes[u["id"]].get)
                    level = max(levels[u["id"]], key=levels[u["id"]].get) if u["id"] in levels else type_level.get(kind, 0)
                    meta[str(uid)] = _meta("enemy", kind, level)
            else:
                if phantom(u, r["t"]):
                    continue
                near = min(own_tracks, key=lambda t: (t[1][0] - x) ** 2 + (t[1][1] - y) ** 2, default=None)
                if near and ((near[1][0] - x) ** 2 + (near[1][1] - y) ** 2) ** 0.5 <= OWN_LINK and near[0] not in [l[0] for l in linked]:
                    uid = near[0]
                else:
                    uid, next_own = next_own, next_own + 1
                    meta[str(uid)] = _meta("own", "own_unit", 0)
                linked.append((uid, (x, y)))
            us.append([uid, round(x, 2), round(y, 2), int(meta[str(uid)]["max"] * (u.get("hp") if u.get("hp") is not None else 1.0)), -1, 1])
        own_tracks = linked
        us = [e for e in us if meta[str(e[0])]["name"] != "own_unit"]      # 名前の無い「味方」の印は出さず、覚えているカードで出す
        for e in getattr(memory, "_field", []):
            if memory._gone(e, r["t"]):
                continue
            x, y = memory._expected(e, r["t"])
            count = int(T.CARDS[e["name"]].get("count", 1))          # 1 枚で何体も出るカード (コウモリは 5 体) は、その体数ぶん並べる
            for k in range(count):
                uid = own_uid.setdefault((id(e), k), 3000 + len(own_uid))
                if str(uid) not in meta:
                    meta[str(uid)] = _meta("own", e["name"], T.CARDS[e["name"]].get("level", 9))
                dx, dy = (0.0, 0.0) if count == 1 else (0.55 * math.cos(2 * math.pi * k / count), 0.55 * math.sin(2 * math.pi * k / count))
                us.append([uid, round(x + dx, 2), round(y + dy, 2),
                           int(meta[str(uid)]["max"] * (e.get("hp") if e.get("hp") is not None else 1.0)),
                           -1, 0 if r["t"] - e["t"] < 1.0 else 1])
        standing = [n for n in TOWERS if hp[n] > 0]
        for e in us:                                      # 飛べないユニットは、タワーの上には乗れない
            m = meta[str(e[0])]
            if not m.get("tower") and not m.get("flying"):
                e[1], e[2] = (round(v, 2) for v in off_towers(e[1], e[2], standing))
        frames.append({"t": round(r["t"] + START_OFFSET, 2), "u": us, "s": []})
    events = [{"t": round(r["t"] + START_OFFSET, 2), "type": "deploy", "side": "own", "name": r["card"], "count": 1,
               "level": SL.CARDS.get(r["card"], {}).get("level", 9), "col": r["tile"][0], "row": r["tile"][1]}
              for r in rows if r["type"] == "action" and r.get("ok")]
    end = rows[-1] if rows[-1]["type"] == "end" else {}
    seen = sorted({V.NAMES.get(meta[k]["name"], (0, meta[k]["name"]))[1] + (f" (レベル {meta[k]['level']})" if meta[k]["level"] else "")
                   for k in meta if meta[k]["side"] == "enemy" and not meta[k]["tower"]})
    return {"id": Path(log).stem + "_seen", "title": f"試合 {Path(log).stem[9:]}: bot が見た盤面 (通し)",
            "note": "模擬戦ではなく、bot が画面から読み取ったものの再生。名前の横の数字は読み取ったレベル (読めなかった個体は数字なし)。"
                    f" 王冠 {end.get('crowns')}。読み取った敵の種類: " + "、".join(seen),
            "duration": frames[-1]["t"], "king_level": 9, "frames": frames, "events": events, "meta": meta, "hands": [dict(h, t=round(h["t"] + START_OFFSET, 2)) for h in hands(rows)], "clock0": 180.0,
            "towers": {k: {"hp": int(v), "max": meta[str(tower_uid[k])]["max"], "damage": meta[str(tower_uid[k])]["max"] - int(v)} for k, v in hp.items()},
            "tower_damage": {"own": end.get("damage_taken", 0), "enemy": end.get("damage_dealt", 0)}, "units": []}


def match(log):
    name = Path(log).stem
    opponent = _name_image(name)
    look = theme(name)
    scenes = [dict(observed(log), opponent=opponent, theme=look)]
    last = scenes[0]["duration"] - START_OFFSET
    all_hands = hands([json.loads(l) for l in open(log)])     # 記録の時刻のまま (区切りの切り出しに使う)
    tower_levels = {m["name"]: m["level"] for m in scenes[0]["meta"].values() if m.get("tower")}
    t = 5.0
    while t < last - 8:
        try:
            scene, real = SL.make(log, t, min(SEGMENT, last - t))
        except StopIteration:
            break
        scene.pop("_match", None)
        scene["_start"] = scene.pop("_t", t)
        left = max(0, int(180 - START_OFFSET - scene["_start"]))
        scene["title"] = f"試合 {name[9:]}: 模擬戦 残り {left // 60}:{left % 60:02d} から {int(scene['duration'])} 秒"
        scene["note"] = "その時点で bot が見ていた盤面から始めた模擬戦。見分けられなかった敵は代役。 " + SL.compare(scene, real) + "。"
        seg = V.record_scene(scene, f"{name}_{int(t):03d}", opponent)
        t0 = scene.get("_start", t)
        seg["hands"] = ([dict(h, t=0.0) for h in all_hands if h["t"] <= t0][-1:] +
                        [dict(h, t=round(h["t"] - t0, 2)) for h in all_hands if t0 < h["t"] <= t0 + SEGMENT])
        for uid, m in seg["meta"].items():                 # タワーのレベルは、通し再生で決めたものを使う
            if m.get("tower") and m["name"] in tower_levels:
                m["level"] = tower_levels[m["name"]]
        seg["theme"] = look
        seg["clock0"] = 180.0 - START_OFFSET - t0
        scenes.append(seg)
        t += SEGMENT
    return scenes


if __name__ == "__main__":
    if len(sys.argv) > 1 and not sys.argv[1].isdigit():
        logs = sys.argv[1:]                                 # 記録のファイルを名指し
    else:
        count = int(sys.argv[1]) if len(sys.argv) > 1 else 1
        logs = [l for l in sorted(glob.glob("logs/*.jsonl")) if sum(1 for _ in open(l)) > 150][-count:]
    scenes = [s for log in logs for s in match(log)]
    out = Path("sim_view/matches.html")
    out.parent.mkdir(exist_ok=True)
    out.write_text(V.render(scenes))
    print(f"{out}: {len(logs)} 試合、{len(scenes)} 場面、{out.stat().st_size // 1024} KB")
