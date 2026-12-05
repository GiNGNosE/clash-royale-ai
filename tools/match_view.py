"""1 試合をまるごと、リプレイと見比べられる形にする。

    .venv/bin/python -m tools.match_view            # 直近 1 試合 → sim_view/matches.html
    .venv/bin/python -m tools.match_view 3          # 直近 3 試合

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
import sys
from pathlib import Path

from PIL import Image

from crbot import arena_sim as A
from tools import scene_from_log as SL
from tools import sim_view as V

SEGMENT = 20.0               # 模擬戦を区切る長さ (秒)。長くすると、実戦とのずれが積み重なる
TOWERS = {"own_left": (3.5, 25.5, 1), "own_right": (14.5, 25.5, 1), "own_king": (9.0, 29.0, 2),
          "enemy_left": (3.5, 6.5, 1), "enemy_right": (14.5, 6.5, 1), "enemy_king": (9.0, 3.0, 2)}
OWN_LINK = 2.5               # 自分のユニット (表示が出ているもの) を、前の記録と同じ個体とみなす距離 (タイル)


def _name_image(match):
    frames = sorted(glob.glob(f"_frames/{match}/*.jpg"))
    if len(frames) < 12:
        return None
    buf = io.BytesIO()
    Image.open(frames[10]).crop(SL.NAME_BOX).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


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
    tower_uid, hp = {}, {}
    for k, (name, (x, y, kind)) in enumerate(TOWERS.items()):
        first = next((r["towers"].get(name) for r in states if r["towers"].get(name)), 2534 if kind == 1 else 4008)
        meta[str(k)] = dict(_meta(name.split("_")[0], name, 9), max=int(first), r=1.0 if kind == 1 else 1.4, building=True, tower=kind)
        tower_uid[name], hp[name] = k, first
    own_tracks, next_own = [], 5000                      # [(uid, pos)]
    for r in states:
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
                    level = max(levels[u["id"]], key=levels[u["id"]].get) if u["id"] in levels else 0
                    meta[str(uid)] = _meta("enemy", kind, level)
            else:
                near = min(own_tracks, key=lambda t: (t[1][0] - x) ** 2 + (t[1][1] - y) ** 2, default=None)
                if near and ((near[1][0] - x) ** 2 + (near[1][1] - y) ** 2) ** 0.5 <= OWN_LINK and near[0] not in [l[0] for l in linked]:
                    uid = near[0]
                else:
                    uid, next_own = next_own, next_own + 1
                    meta[str(uid)] = _meta("own", "own_unit", 0)
                linked.append((uid, (x, y)))
            us.append([uid, round(x, 2), round(y, 2), meta[str(uid)]["max"], -1, 1])
        own_tracks = linked
        frames.append({"t": round(r["t"], 2), "u": us, "s": []})
    events = [{"t": round(r["t"], 2), "type": "deploy", "side": "own", "name": r["card"], "count": 1,
               "level": SL.CARDS.get(r["card"], {}).get("level", 9), "col": r["tile"][0], "row": r["tile"][1]}
              for r in rows if r["type"] == "action" and r.get("ok")]
    end = rows[-1] if rows[-1]["type"] == "end" else {}
    seen = sorted({V.NAMES.get(meta[k]["name"], (0, meta[k]["name"]))[1] + (f" (レベル {meta[k]['level']})" if meta[k]["level"] else "")
                   for k in meta if meta[k]["side"] == "enemy" and not meta[k]["tower"]})
    return {"id": Path(log).stem + "_seen", "title": f"試合 {Path(log).stem[9:]}: bot が見た盤面 (通し)",
            "note": "模擬戦ではなく、bot が画面から読み取ったものの再生。名前の横の数字は読み取ったレベル (読めなかった個体は数字なし)。"
                    f" 王冠 {end.get('crowns')}。読み取った敵の種類: " + "、".join(seen),
            "duration": frames[-1]["t"], "king_level": 9, "frames": frames, "events": events, "meta": meta,
            "towers": {k: {"hp": int(v), "max": meta[str(tower_uid[k])]["max"], "damage": meta[str(tower_uid[k])]["max"] - int(v)} for k, v in hp.items()},
            "tower_damage": {"own": end.get("damage_taken", 0), "enemy": end.get("damage_dealt", 0)}, "units": []}


def match(log):
    name = Path(log).stem
    opponent = _name_image(name)
    scenes = [dict(observed(log), opponent=opponent)]
    last = scenes[0]["duration"]
    t = 5.0
    while t < last - 8:
        try:
            scene, real = SL.make(log, t, min(SEGMENT, last - t))
        except StopIteration:
            break
        scene.pop("_match", None)
        scene.pop("_t", None)
        left = max(0, int(180 - t))
        scene["title"] = f"試合 {name[9:]}: 模擬戦 残り {left // 60}:{left % 60:02d} から {int(scene['duration'])} 秒"
        scene["note"] = "その時点で bot が見ていた盤面から始めた模擬戦。見分けられなかった敵は代役。 " + SL.compare(scene, real) + "。"
        scenes.append(V.record_scene(scene, f"{name}_{int(t):03d}", opponent))
        t += SEGMENT
    return scenes


if __name__ == "__main__":
    count = int(sys.argv[1]) if len(sys.argv) > 1 else 1
    logs = [l for l in sorted(glob.glob("logs/*.jsonl")) if sum(1 for _ in open(l)) > 150][-count:]
    scenes = [s for log in logs for s in match(log)]
    out = Path("sim_view/matches.html")
    out.parent.mkdir(exist_ok=True)
    out.write_text(V.render(scenes))
    print(f"{out}: {len(logs)} 試合、{len(scenes)} 場面、{out.stat().st_size // 1024} KB")
