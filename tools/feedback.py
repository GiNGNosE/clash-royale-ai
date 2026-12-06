"""ビューアで付けた評価 (良い手 / 悪い手、理由が正しいか) を、判断の数字に反映する。

    .venv/bin/python -m tools.feedback "20261206-042145@58.12:knight bad" "20261206-042145@24.03:bats good+" ...
    .venv/bin/python -m tools.feedback < 評価を貼ったファイル

評価 1 行は「試合@時刻:カード 評価」。評価は good+ (良い手で、理由も正しい)、good (良い手だが理由が違う)、bad (悪い手)。

反映のしかた:
- 評価と、そのときの盤面を feedback/labels.pkl にためる (あとから何度でも合わせ直せるように)
- 攻めの手について、脅威の見積もり (crbot/threat.py) の調整できる数字 (守りの効率、足止めの強さ) を、
  ためた評価ぜんぶといちばん食い違わない値に合わせ直す (「得」と見積もった手が良い手、「損」と見積もった手が悪い手、になるように)
- 戦術ごとの信頼 (判断の点数に掛ける倍率) を動かす: 良い手で理由も正しければ上げ、理由が違えば少しだけ上げ、悪い手なら下げる
"""
import json
import pickle
import sys
from pathlib import Path

from crbot import learning, tactics as T, threat
from tools import think_bench as B

STORE = Path("feedback/labels.pkl")
TRUST_STEP = {"good+": 1.06, "good": 1.02, "bad": 0.92}
TRUST_LIMITS = (0.5, 1.5)
DEFENCE_GRID = [0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.2, 2.7]
STALL_GRID = [0.4, 0.6, 0.8, 1.0]


def _context(stem, t):
    """その手を決めたときの盤面。対戦中に保存したもの (snaps/) があればそれ、無ければ記録から組み立て直したもの。"""
    snap = Path("snaps") / f"{stem}.pkl"
    items = B.from_snaps(snap) if snap.exists() else []
    plays = [i for i in items if i["kind"] == "play" and abs(i["t"] - t) <= 1.0]
    if plays:
        return pickle.loads(min(plays, key=lambda i: abs(i["t"] - t))["ctx"])
    items = B.from_log(Path("logs") / f"{stem}.jsonl")
    before = [i for i in items if i["t"] <= t]
    return pickle.loads(before[-1]["ctx"]) if before else None


def _decision(stem, t, card):
    rows = [json.loads(line) for line in open(Path("logs") / f"{stem}.jsonl")]
    last = None
    for r in rows:
        if r["type"] == "decision":
            last = r
        elif r["type"] == "action" and abs(r["t"] - t) < 0.05 and r["card"] == card:
            return last, r
    return None, None


def add(lines):
    labels = pickle.load(open(STORE, "rb")) if STORE.exists() else {}
    fixes = []
    for line in lines:
        key, mark = line.split()
        if key.startswith("fix:"):                 # 敵の種類の訂正: 判定の重みの学習 (tools/fit_belief.py) に回す
            fixes.append(f"{key[4:]}:{mark}")
            continue
        if mark not in TRUST_STEP:
            print(f"分からない評価: {line}")
            continue
        stem, rest = key.split("@")
        t, card = rest.split(":")
        decision, action = _decision(stem, float(t), card)
        if decision is None:
            print(f"記録に見つからない: {key}")
            continue
        ctx = _context(stem, float(t))
        if ctx is not None:
            ctx.__dict__.setdefault("enemy_deck", [])
        plays = [(action["slot"], name, tuple(tile)) for name, tile in decision["plays"]]
        labels[key] = {"mark": mark, "tactic": decision["tactic"], "plays": plays, "ctx": pickle.dumps(ctx) if ctx is not None else None}
    STORE.parent.mkdir(exist_ok=True)
    pickle.dump(labels, open(STORE, "wb"))
    if fixes:
        from tools import fit_belief
        fit_belief.truth(fixes)
        fit_belief.fit(report=False)
    return labels


def refit(labels):
    """ためた評価ぜんぶで、脅威の見積もりの数字と、戦術ごとの信頼を決め直す。"""
    data = learning.load()
    attacks = [(pickle.loads(v["ctx"]), v["plays"], v["mark"] != "bad") for v in labels.values()
               if v["ctx"] is not None and v["tactic"] in T.ATTACK_TACTICS]
    now = threat.params(data)
    if attacks:
        best = None
        for d in DEFENCE_GRID:
            for st in STALL_GRID:
                T.LEARNED = dict(data, threat={"defence": d, "stall": st})
                threat._SEEN.clear()
                agree = 0
                for ctx, plays, good in attacks:
                    j = T.attack_gain(ctx, plays)
                    agree += j is not None and (j["gain"] > 0) == good
                rank = (agree, -abs(d - now["defence"]) - abs(st - now["stall"]))      # 同じなら、今の値に近い方
                if best is None or rank > best[0]:
                    best = (rank, d, st)
        data["threat"] = {"defence": best[1], "stall": best[2]}
        print(f"攻めの評価 {len(attacks)} 件: 見積もりと合うのは {best[0][0]} 件。守りの効率 {now['defence']} → {best[1]}、足止め {now['stall']} → {best[2]}")
    trust = {}
    for v in labels.values():
        trust[v["tactic"]] = min(max(trust.get(v["tactic"], 1.0) * TRUST_STEP[v["mark"]], TRUST_LIMITS[0]), TRUST_LIMITS[1])
    data["trust"] = {k: round(w, 3) for k, w in trust.items()}
    print("戦術ごとの信頼:", data["trust"])
    learning._save(data)


if __name__ == "__main__":
    lines = [a for a in sys.argv[1:]] or [line.strip() for line in sys.stdin if line.strip()]
    refit(add(lines))
