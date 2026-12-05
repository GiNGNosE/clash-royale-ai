"""実際の対戦ログの一場面を、模擬戦の場面 (scenarios/*.json) として再現する。

    .venv/bin/python -m tools.scene_from_log logs/<試合>.jsonl <開始秒> <長さ秒> <出力名> [題名]
    .venv/bin/python -m tools.scene_from_log --auto 6      # 最近の試合から、敵が多く攻めてきた場面を 6 つ選んで作る

開始時点で場にいた敵 (種類と位置)、その後に現れた敵、こちらが実際に出したカード (時刻と場所)、
タワーの残り体力をそのまま写す。作ったあと模擬戦を回し、その時間のタワーの被害を、
実際の試合の被害と並べて表示する (模擬戦がどれだけ実際と合っているかの目安)。
"""
import glob
import json
import sys
from pathlib import Path

from crbot import arena_sim as A
from crbot import planner

CARDS = json.loads(Path("crbot/carddata.json").read_text())
SPAWNERS = {"witch", "tombstone", "goblin_hut", "goblin_cage"}
SPAWNED = {"skeleton", "goblin", "goblin_brute"}
NAME_BOX = (95, 100, 520, 165)   # 対戦画面で相手の名前が出る場所 (実画面座標)
BUILDING_THERE = 2.5         # 建物が「まだ立っている」とみなす、置いた場所と見えた位置のずれの上限 (タイル)
STILL_THERE = 6.0            # 前に出した自分のユニットを、見積もりの位置からこの距離までに見えた自分のユニットと結びつける (タイル)
BEFORE_SEC = 14.0            # 開始より前に出した自分のカードを、どこまでさかのぼって場に置くか


def _sim_card(name):
    name = A.ALIASES.get(name, name)
    return name if name in A.CARDS else None


def _was_hurt(states, action, card, until):
    """出したカード action のユニットが、until までの間に傷ついた姿 (自分のレベル表示) で画面に見えたことがあるか。"""
    col = action["tile"][0] + 0.5
    for r in states:
        if not action["t"] + 1.0 <= r["t"] <= until:
            continue
        row = max(action["tile"][1] + 0.5 - card["speed"] * (r["t"] - action["t"] - 1.0), 8.0)
        if any(u["side"] == "own" and u.get("pos") and ((u["pos"][0] - col) ** 2 + (u["pos"][1] - row) ** 2) ** 0.5 <= STILL_THERE
               for u in r["units"]):
            return True
    return False


def make(log, t0, dur, title=None):
    rows = [json.loads(l) for l in open(log)]
    states = [r for r in rows if r["type"] == "state"]
    start = next(r for r in states if r["t"] >= t0)
    deploy, seen, missing = [], set(), set()
    for r in states:
        if r["t"] < start["t"]:
            seen.update(u.get("id") for u in r["units"] if u["side"] == "enemy")
    spawner = False
    placed = {}                  # 種類 → これまでに場面へ置いた数
    mine = [list(u["pos"]) for u in start["units"] if u["side"] == "own" and u.get("pos")]   # 開始時点で見えている自分のユニット
    for r in states:
        if not start["t"] <= r["t"] <= t0 + dur:
            continue
        for u in r["units"]:
            if u["side"] != "enemy":
                continue
            first = r is start
            if not first and u.get("id") in seen:
                continue
            seen.add(u.get("id"))
            # 追跡が途切れて番号が付け直された個体を、新しく出た敵として数えない:
            # その種類が「同時に見えた数」を超えて増えたときだけ、新しい敵として足す
            now_n = sum(1 for v in r["units"] if v["side"] == "enemy" and v["type"] == u["type"])
            if not first and placed.get(u["type"], 0) >= now_n:
                continue
            placed[u["type"]] = placed.get(u["type"], 0) + 1
            # 見分けられなかった敵は、bot の模擬戦と同じ代役を置く (群れならゴブリン、単独ならナイト)
            card = planner.stand_in(u, [v for v in r["units"] if v["side"] == "enemy"])
            if card is None:
                missing.add(u["type"])
                continue
            if not first and u["type"] in SPAWNED and spawner:
                continue                 # 墓石やネクロマンサーが出した兵は、模擬戦が自分で出す
            spawner = spawner or u["type"] in SPAWNERS
            col, row = u.get("pos") or (u["tile"][0] + 0.5, u["tile"][1] + 0.5)
            deploy.append({"t": round(max(0.0, r["t"] - start["t"]), 1), "side": "enemy", "card": card,
                           "level": u.get("level", 8), "col": round(col, 1), "row": round(row, 1), "count": 1, "ready": True,
                           **({"hp": u["hp"]} if u.get("hp") is not None else {})})
    for r in rows:
        if r["type"] != "action" or not r.get("ok") or r["card"] not in CARDS:
            continue
        card = _sim_card(r["card"])
        if card is None or not t0 - BEFORE_SEC <= r["t"] <= t0 + dur:
            continue
        c = CARDS[r["card"]]
        col, row = r["tile"][0] + 0.5, r["tile"][1] + 0.5
        at = r["t"] - start["t"]
        if at < 0:                       # もう出してあったカード: 歩いたぶん前へ進めて、開始時点の位置に置く
            if c["type"] == "building":
                # 建物は、寿命が残っていて、開始時点の画面でその場所に自分の建物が見えているときだけ置く (壊されていたら置かない)
                near = min(mine, key=lambda p: (p[0] - col) ** 2 + (p[1] - row) ** 2, default=None)
                if -at > c.get("lifetime", 30) or near is None or ((near[0] - col) ** 2 + (near[1] - row) ** 2) ** 0.5 > BUILDING_THERE:
                    continue
                mine.remove(near)
            if c["type"] == "troop":
                row = max(row - c["speed"] * max(0.0, -at - 1.0), 8.0)
                # 開始時点の画面に、そのあたりに自分のユニットが見えていなければ、もう倒されている。
                # 見えていれば、歩いた見積もりではなく実際に見えた位置に置く
                near = min(mine, key=lambda p: (p[0] - col) ** 2 + (p[1] - row) ** 2, default=None)
                if near is not None and ((near[0] - col) ** 2 + (near[1] - row) ** 2) ** 0.5 <= STILL_THERE:
                    mine.remove(near)
                    col, row = near
                elif _was_hurt(states, r, c, start["t"]):
                    continue             # 傷ついた姿が一度見えていて、今は見えない: 倒された
                # 一度も表示が出ていない (自分のユニットの表示は傷つくまで出ない): 無傷で歩いているとみなし、見積もりの位置に置く
            at = 0.0
        deploy.append({"t": round(at, 1), "side": "own", "card": card, "level": c.get("level", 9),
                       "col": round(col, 1), "row": round(row, 1), **({"ready": True} if r["t"] < start["t"] - 1.0 else {})})
    end = min(states, key=lambda r: abs(r["t"] - (t0 + dur)))
    towers = {k: v for k, v in start["towers"].items() if v is not None}
    left = max(0, int(180 - start["t"]))
    scene = {"title": title or f"実戦 {Path(log).stem[9:]} 残り {left // 60}:{left % 60:02d} ごろ",
             "note": "実際の試合の一場面を写したもの。敵の種類は識別器の判定のまま (誤りを含む)。見分けられなかった敵は代役 (群れならゴブリン、単独ならナイト)。"
                     + (f" 模擬戦に無い種類は入っていない: {', '.join(sorted(missing))}。" if missing else ""),
             "duration": dur, "king_level": {"own": 9, "enemy": 9}, "towers": towers,
             "deploy": sorted(deploy, key=lambda d: d["t"])}
    scene["_match"], scene["_t"] = Path(log).stem, start["t"]
    real = {k: (start["towers"].get(k) or 0) - (end["towers"].get(k) or 0)
            for k in ("own_left", "own_right") if start["towers"].get(k) and end["towers"].get(k) is not None}
    return scene, real


def save(scene, name):
    """場面を scenarios/<name>.json に書く。相手の名前が写っている部分の画像は opponents/<name>.png に置く
    (リプレイと見比べるとき、どの相手との試合か分かるように。ほかの人の名前なので、公開のリポジトリには入れない)。"""
    from PIL import Image
    match, t = scene.pop("_match"), scene.pop("_t")
    Path(f"scenarios/{name}.json").write_text(json.dumps(scene, ensure_ascii=False, indent=1) + "\n")
    frames = sorted(glob.glob(f"_frames/{match}/*.jpg"))
    if frames:
        Path("opponents").mkdir(exist_ok=True)
        path = min(frames, key=lambda f: abs(float(Path(f).stem) - t))
        Image.open(path).crop(NAME_BOX).save(f"opponents/{name}.png")


def compare(scene, real):
    r = A.simulate(scene)
    sim = {k: r["towers"][k]["damage"] for k in real}
    return (f"自タワーの被害 (左/右): 実際 {real.get('own_left', '?')}/{real.get('own_right', '?')}、"
            f"模擬戦 {sim.get('own_left', '?')}/{sim.get('own_right', '?')}")


def auto(count):
    """最近の試合から、こちらの陣地に敵が一番多くいた場面を選ぶ (1 試合から 1 つ)。"""
    picks = []
    for log in sorted(glob.glob("logs/*.jsonl"))[-(count * 2):]:
        states = [json.loads(l) for l in open(log) if '"type": "state"' in l]
        if len(states) < 100:
            continue
        best = max(states[20:-40], key=lambda r: sum(1 for u in r["units"] if u["side"] == "enemy" and u["tile"][1] >= 14))
        picks.append((sum(1 for u in best["units"] if u["side"] == "enemy" and u["tile"][1] >= 14), log, best["t"]))
    return sorted(picks, reverse=True)[:count]


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["--auto"]:
        for i, (n, log, t) in enumerate(auto(int(args[1]) if len(args) > 1 else 6), 1):
            scene, real = make(log, max(0.0, t - 6.0), 22.0)
            scene["note"] += " " + compare(scene, real) + "。"
            save(scene, f"R{i:02d}_real")
            print(f"R{i:02d} {scene['title']} (敵 {n} 体): {compare(scene, real)}")
    elif len(args) >= 4:
        scene, real = make(args[0], float(args[1]), float(args[2]), args[4] if len(args) > 4 else None)
        scene["note"] += " " + compare(scene, real) + "。"
        save(scene, args[3])
        print(scene["title"], compare(scene, real))
    else:
        print(__doc__)
