"""考え方 (何を出すかの判断) を変えたときの効果を、対戦をせずに測る。

    .venv/bin/python -m tools.think_bench build [試合数]     # 試合の記録から、判断のときの盤面を組み立てて bench/think.pkl に保存
    .venv/bin/python -m tools.think_bench run [設定=値 ...]   # 保存した盤面を全部考え直して、所要時間と答えの違いを出す

盤面の出どころは 2 つ:
- snaps/*.pkl: 対戦中に bot が判断に使った盤面そのもの (bot.py が保存する)。あればこれを使う
- logs/*.jsonl: 試合の記録 (0.5 秒ごとの状態と、出したカード) から、bot と同じ部品 (盤面の記憶など) で組み立て直したもの

run は、まず「省略なし」(全部の候補を最後まで模擬戦にかける) で考えた答えを基準にして、設定を変えたときに
- 所要時間 (平均、遅い方から 5% の値、最大) がどれだけ減るか
- 答え (出すカードと場所) がどれだけ変わるか。変わったとき、基準の計算で見て何エリクサーぶん損な答えになったか
を出す。入れるかどうかは、この 2 つを見て決める。
"""
import glob
import json
import pickle
import sys
import time
from pathlib import Path

from crbot import planner, tactics as T, world
from crbot.units import EnemyTracker

OUT = Path("bench/think.pkl")
WORLD_STEP = 0.1             # 記録は 0.5 秒おきなので、盤面の記憶はこの刻みで進める (対戦中は 1 周ごと)


def from_log(path):
    """試合の記録 1 つから、状態の記録ごとの盤面 (pickle した tactics.Context) を組み立てる。"""
    rows = [json.loads(line) for line in open(path)]
    own = T.OwnUnits()
    board = world.World(T.CARDS)
    own.world = board
    tracker = EnemyTracker()
    last_defend, tower_hit, before, clock = {}, {}, {}, None
    out = []
    for r in rows:
        t = r["t"]
        if r["type"] == "action" and r.get("ok") and r["card"] in T.CARDS:
            name, (col, row), tactic = r["card"], r["tile"], r.get("tactic")
            own.add(name, col, row, t)
            kind = T.CARDS[name]["type"]
            if kind in ("troop", "building"):
                board.play(T.real_name(name), col, row)
            if kind == "building":
                own.note_building(T.real_name(name), t)
            if tactic in ("cycle", "counter_pressure", "lure"):
                own.last_counter = t
            if tactic in ("defend", "assist", "lure") and T.is_troop(name):
                own.note_defense(T.lane_of(col), T.real_name(name), t)
            if tactic in ("defend", "assist"):
                last_defend[T.lane_of(col)] = t
        if r["type"] != "state" or r.get("elixir") is None:
            continue
        enemies = [dict(u) for u in r["units"] if u["side"] == "enemy" and u.get("id") is not None]
        mine = [dict(u) for u in r["units"] if u["side"] == "own"]
        tracker.update(t, mine)
        towers = r["towers"]
        for k, hp in towers.items():
            if hp is not None and before.get(k) is not None and hp < before[k]:
                tower_hit[k] = t
        before = dict(towers)
        own.observe(t, mine, enemies, [k for k, hp in towers.items() if hp == 0])
        try:
            while clock is not None and clock + WORLD_STEP < t:      # 記録の間も、盤面の記憶は実時間で進める
                clock += WORLD_STEP
                board.step(clock, enemies, [], towers)
            board.step(t, enemies, mine, towers)
            clock = t
        except Exception:
            own.world = None
        ctx = T.Context(now=t, elixir=r["elixir"], hand=[list(h) for h in r["hand"]], towers=dict(towers),
                        enemies=enemies, own=own, own_seen=mine, last_defend=dict(last_defend), tower_hit=dict(tower_hit),
                        enemy_elixir=r.get("enemy_elixir"), match_time=t)
        out.append({"match": Path(path).stem, "t": t, "kind": "tick", "ctx": pickle.dumps(ctx)})
    return out


def from_snaps(path):
    out = []
    with open(path, "rb") as f:
        while True:
            try:
                rec = pickle.load(f)
            except EOFError:
                break
            except Exception:
                break
            out.append({"match": Path(path).stem, "t": rec["t"], "kind": rec["kind"], "ctx": pickle.dumps(rec["ctx"])})
    return out


def build(n=10):
    items = []
    snaps = sorted(glob.glob("snaps/*.pkl"))[-n:]
    for p in snaps:
        items += from_snaps(p)
    have = {Path(p).stem for p in snaps}
    for p in sorted(glob.glob("logs/*.jsonl"))[-n:]:
        if Path(p).stem not in have:
            items += from_log(p)
    OUT.parent.mkdir(exist_ok=True)
    pickle.dump(items, open(OUT, "wb"))
    print(f"{len({i['match'] for i in items})} 試合、盤面 {len(items)} 個 → {OUT}")


def _key(choice):
    return None if choice is None else (choice.tactic, tuple((name, tuple(tile)) for _, name, tile in choice.plays))


def think(item, wish=False):
    """盤面 1 つを考え直す。wish=True は「エリクサーが足りたら何を出すか」(先に選ぶカードを決めるときの考え方)。
    (答え, 所要時間, 模擬戦の回数, 模擬戦で進めた秒数) を返す。"""
    import dataclasses
    ctx = pickle.loads(item["ctx"])
    ctx.__dict__.setdefault("enemy_deck", [])        # 古い盤面には無い項目
    if wish:
        ctx = dataclasses.replace(ctx, elixir=10, hand=[[n, n is not None] for n, _ in ctx.hand])
    planner.STATS.update(runs=0, sim_sec=0.0)
    t = time.perf_counter()
    choice, _ = T.decide(ctx, dry=True)
    return choice, time.perf_counter() - t, planner.STATS["runs"], planner.STATS["sim_sec"]


def _summary(times):
    times = sorted(times)
    n = len(times)
    return f"平均 {sum(times) / n * 1000:.1f} ms、95% {times[int(n * 0.95)] * 1000:.0f} ms、最大 {times[-1] * 1000:.0f} ms"


def run(settings):
    items = pickle.load(open(OUT, "rb"))
    print(f"盤面 {len(items)} 個")
    saved = Path("bench/think_base.pkl")
    bases = pickle.load(open(saved, "rb")) if saved.exists() else {}
    if bases.get("n") != len(items):
        bases = {"n": len(items)}
    for wish in (False, True):
        if wish not in bases:                                        # 基準 (省略なし) は 1 回測ったら取っておく
            planner.SEARCH.update(planner.FULL)
            planner.reset()
            bases[wish] = [(_key(c), dt, runs, sec) for c, dt, runs, sec in (think(it, wish) for it in items)]
            pickle.dump(bases, open(saved, "wb"))
        base = bases[wish]
        planner.SEARCH.update(planner.DEFAULT)
        planner.SEARCH.update(settings)
        planner.reset()
        new = [(_key(c), dt, runs, sec) for c, dt, runs, sec in (think(it, wish) for it in items)]
        planner.SEARCH.update(planner.DEFAULT)
        busy = [i for i, b in enumerate(base) if b[2] > 0]            # 模擬戦を使った盤面
        print(f"── {'エリクサーが足りたら何を出すか (先選び)' if wish else '今出せるもので何を出すか'} ──")
        print(f"  模擬戦を使った盤面 {len(busy)} 個 (全体の {len(busy) / len(items):.0%})")
        print(f"  基準 (省略なし): {_summary([b[1] for b in base])}、模擬戦 {sum(b[2] for b in base)} 回")
        print(f"  設定 {dict(planner.DEFAULT, **settings)}: {_summary([b[1] for b in new])}、模擬戦 {sum(b[2] for b in new)} 回")
        if busy:
            print(f"  模擬戦を使った盤面だけ: 基準 {_summary([base[i][1] for i in busy])} → {_summary([new[i][1] for i in busy])}")
        acted = [i for i, b in enumerate(base) if b[0] is not None]
        diff = [i for i in range(len(items)) if base[i][0] != new[i][0]]
        print(f"  答えが出た盤面 {len(acted)} 個のうち、答えが変わった {len(diff)} 個")
        for i in diff[:6]:
            print(f"    {items[i]['match']} {items[i]['t']:.1f}s: {base[i][0]} → {new[i][0]}")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "build":
        build(int(sys.argv[2]) if len(sys.argv) > 2 else 10)
    else:
        run({k: json.loads(v) for k, v in (a.split("=", 1) for a in sys.argv[2:])})
