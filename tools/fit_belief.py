"""敵の種類の判定 (crbot/belief.py) の重みを、正解の分かっている個体から学習する。

    .venv/bin/python -m tools.fit_belief sheet <試合> [...]       # 敵の組ごとの写真の一覧を作る (正解を付けるため)
    .venv/bin/python -m tools.fit_belief label <試合> 3=prince 7=none ...   # 一覧の番号に正解を付ける ("ok" は bot の答えどおり)
    .venv/bin/python -m tools.fit_belief truth '<試合>@<秒>:<種類>' ...     # ビューアの訂正 (その時刻に現れた敵の正解)
    .venv/bin/python -m tools.fit_belief harvest <試合> [...]     # 正解の付いた個体の切り出しを、識別器の見本に写す
    .venv/bin/python -m tools.fit_belief cycle                    # 手札の回り方の見込みを、リプレイ (replays/*.npz) から測る
    .venv/bin/python -m tools.fit_belief fit                      # 重みを学習して learned.json に書く

正解は feedback/unit_truth.json に貯まる ({試合, 現れた秒, 場所, 種類})。材料は、保存してある対戦の画面 (_frames/、1 秒に 1 枚) と、
対戦中に残した「確定するまでの切り出し」(looks/) の記録 (snaps/<試合>.belief.pkl)。
"""
import json
import pickle
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from crbot import belief_new as B

TRUTH = Path("feedback/unit_truth.json")
SHEETS = Path("feedback/sheets")
ROWS = Path("feedback/belief_rows.pkl")
TARGET = 0.95                            # 確定のうち、正解であってほしい割合 (確定は見直さないので、ここで決まる)
GRID = (0.9, 0.95, 0.98, 0.99, 0.995, 0.999)
NEAR_SEC, NEAR_TILES = 1.1, 1.0          # 正解と記録を結びつけるときの、時刻と場所のずれの許容


def _truths():
    return json.loads(TRUTH.read_text()) if TRUTH.exists() else []


def _save_truths(rows):
    TRUTH.parent.mkdir(exist_ok=True)
    TRUTH.write_text(json.dumps(rows, ensure_ascii=False, indent=0) + "\n")


def replay(match):
    """試合の画面を読み直して、組ごとの記録 (証拠つき) と、組ごとの写真を返す。"""
    from tools import replay_frames as R
    shots = {}

    def on_look(now, u, crop, bg, probs):
        shots.setdefault(u["id"], []).append((round(now, 1), np.hstack([crop, bg])))

    bl, _ = R.run(match, on_look=on_look)
    records = []
    for sid, rec in sorted(bl.records.items(), key=lambda kv: kv[1]["t"]):
        r = dict(rec)
        r["ids"], r["frozen"] = list(rec["ids"]), bl.groups[sid]["frozen"]
        r["p"] = bl.groups[sid]["p"]
        records.append(r)
    # 「コマではない」とされた個体も、正解を付けられるよう 1 件ずつ記録にする (証拠は無いので、学習には使わない)
    grouped = {i for r in records for i in r["ids"]}
    return records, shots, bl, grouped


def live(match):
    """対戦中に残した記録 (snaps/<試合>.belief.pkl) と、確定するまでの切り出し (looks/<試合>/)。無ければ None。"""
    path = Path("snaps") / f"{match}.belief.pkl"
    if not path.exists():
        return None
    records = pickle.loads(path.read_bytes())["records"]
    files = {}
    for f in sorted((Path("looks") / match).glob("*.png")):
        files.setdefault(int(f.name.split("_")[0]), []).append(f)
    return records, files


def harvest(match):
    """正解の付いた個体の切り出し (looks/<試合>/) を、識別器の見本 (samples/<種類>/) に写す。写した枚数を返す。
    判定器が迷った画面が、そのまま正解つきの見本になる (あとは tools.train_units で学習し直す)。"""
    import shutil
    found = live(match)
    if found is None:
        return 0
    records, files = found
    n = 0
    for i, tr in _assign(records, [t for t in _truths() if t["match"] == match]).items():
        if tr["kind"] not in B.INDEX or tr.get("samples") is False:     # "samples": False = 正解は分かるが、見本には使わない
            continue                                                       # (何体かの組で、別のものが混ざっているとき)
        for uid in records[i]["ids"]:
            for f in files.get(uid, []):
                out = Path("samples") / tr["kind"] / f"K_{match}_{f.name}"
                if not out.exists():
                    out.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy(f, out)
                    n += 1
    return n


def harvest_replay(match):
    """保存してある画面 (1 秒に 1 枚) を読み直して、正解の付いた個体の切り出しを見本に写す。
    1 体だけの組に限る (何体かの組は、別のカードが混ざっていることがあり、正解を取り違える)。"""
    records, shots, bl, _ = replay(match)
    n = 0
    for i, tr in _assign(records, [t for t in _truths() if t["match"] == match]).items():
        ids = [j for j in records[i]["ids"] if j not in bl.none]
        if tr["kind"] not in B.INDEX or len(ids) != 1:
            continue
        for when, both in shots.get(ids[0], []):
            out = Path("samples") / tr["kind"] / f"T_{match}_{ids[0]:04d}_{when:06.1f}.png"
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(both).save(out)
                n += 1
    print(f"{match}: 見本に写した切り出し {n} 枚")


def sheet(match):
    found = live(match)
    if found is not None:                     # 対戦中の記録があれば、それを使う (1 秒に 1 枚の画面より、ずっと細かい)
        records, files = found
        shots = {i: [np.asarray(Image.open(f).convert("RGB"))[:, :96] for f in fs[::max(len(fs) // 4, 1)][:4]] for i, fs in files.items()}

        class _None:
            none = {}
        bl = _None()
        for r in records:
            r.setdefault("p", 0.0)
    else:
        records, shots, bl, _ = replay(match)
    cells, index = [], []
    for r in records:
        pics = [c[1][:, :96] if isinstance(c, tuple) else c for i in r["ids"] if i not in bl.none for c in shots.get(i, [])[:3]][:4]
        if not pics:
            continue
        cell = Image.new("RGB", (4 * 72, 78 + 14), (30, 30, 30))
        for k, c in enumerate(pics):
            cell.paste(Image.fromarray(c).resize((72, 78)), (k * 72, 14))
        ImageDraw.Draw(cell).text((2, 1), f"{len(index)}: {r['final']} {r['p']:.2f} t{r['t']:.0f} n{len(r['ids'])}", fill=(255, 255, 0))
        cells.append(cell)
        index.append({"t": r["t"], "pos": r["pos"], "final": r["final"]})
    for i in sorted(bl.none):                         # コマではないとされた個体
        if not shots.get(i):
            continue
        cell = Image.new("RGB", (4 * 72, 78 + 14), (60, 20, 20))
        for k, c in enumerate(shots[i][:4]):
            cell.paste(Image.fromarray(c[1][:, :96] if isinstance(c, tuple) else c).resize((72, 78)), (k * 72, 14))
        ImageDraw.Draw(cell).text((2, 1), f"{len(index)}: none (id {i})", fill=(255, 160, 160))
        cells.append(cell)
        index.append({"none_id": i, "final": "none"})
    cols = 4
    out = Image.new("RGB", (cols * 290, ((len(cells) + cols - 1) // cols) * 94))
    for k, cell in enumerate(cells):
        out.paste(cell, ((k % cols) * 290, (k // cols) * 94))
    SHEETS.mkdir(parents=True, exist_ok=True)
    out.save(SHEETS / f"{match}.png")
    (SHEETS / f"{match}.json").write_text(json.dumps(index))
    print(f"{match}: {len(cells)} 件 → {SHEETS / (match + '.png')}")


def label(match, pairs):
    index = json.loads((SHEETS / f"{match}.json").read_text())
    rows = [r for r in _truths()]
    for pair in pairs:
        n, kind = pair.split("=")
        item = index[int(n)]
        if "none_id" in item:
            continue                                   # 個体ごとの「コマではない」は、いまは正解を貯めない
        kind = item["final"] if kind == "ok" else kind
        assert kind in B.TYPES or kind == "other", kind
        rows = [r for r in rows if not (r["match"] == match and abs(r["t"] - item["t"]) < 0.05 and r["pos"] == item["pos"])]
        rows.append({"match": match, "t": item["t"], "pos": item["pos"], "kind": kind})
    _save_truths(rows)
    print(f"正解 {len(rows)} 件、見本に写した切り出し {harvest(match)} 枚")


def truth(lines):
    """ビューアの訂正: '<試合>@<秒>:<種類>' または '<試合>@<秒>(<列>,<行>):<種類>'。"""
    rows = _truths()
    for line in lines:
        head, kind = line.rsplit(":", 1)
        match, when = head.split("@")
        pos = None
        if "(" in when:
            when, where = when.split("(")
            pos = [float(v) for v in where.rstrip(")").split(",")]
        assert kind in B.TYPES or kind == "other", kind
        rows = [r for r in rows if not (r["match"] == match and r.get("by") == "user" and abs(r["t"] - float(when)) < 0.05)]
        rows.append({"match": match, "t": float(when), "pos": pos, "kind": kind, "by": "user"})
    _save_truths(rows)
    copied = sum(harvest(m) for m in {line.split("@")[0] for line in lines})
    print(f"正解 {len(rows)} 件、見本に写した切り出し {copied} 枚")


def _assign(records, truths):
    """正解と記録を、時刻と場所の近い順に 1 対 1 で結びつける。{記録の番号: 正解}。"""
    pairs = []
    for i, rec in enumerate(records):
        for j, tr in enumerate(truths):
            dt = abs(tr["t"] - rec["t"])
            d = 0.0 if tr.get("pos") is None else ((tr["pos"][0] - rec["pos"][0]) ** 2 + (tr["pos"][1] - rec["pos"][1]) ** 2) ** 0.5
            loose = 2.5 if tr.get("by") == "user" else 1.0
            if dt <= NEAR_SEC * loose and d <= NEAR_TILES * loose:
                pairs.append((dt + d, i, j))
    out, used = {}, set()
    for _, i, j in sorted(pairs):
        if i not in out and j not in used:
            out[i] = truths[j]
            used.add(j)
    return out


def rows_for(match, truths):
    """試合の、正解つきの組の証拠。対戦中に残した記録 (snaps/<試合>.belief.pkl) があればそれを、無ければ画面を読み直して作る。"""
    path = Path("snaps") / f"{match}.belief.pkl"
    if path.exists():
        records = pickle.loads(path.read_bytes())["records"]
    else:
        records = replay(match)[0]
    out = []
    found = _assign(records, truths)
    for i, rec in enumerate(records):
        tr = found.get(i)
        if tr is None or tr["kind"] not in B.INDEX or not rec["snaps"]:
            continue
        out.append({"match": match, "t": rec["t"], "kind": tr["kind"], "user": tr.get("by") == "user",
                    "snaps": [{"looks": s["looks"], "ev": s["ev"]} for s in rec["snaps"]]})
    return out


def fit(report=True):
    import torch
    truths = _truths()
    matches = sorted({t["match"] for t in truths})
    rows = [r for m in matches for r in rows_for(m, [t for t in truths if t["match"] == m])]
    if not rows:
        print("正解つきの記録がありません")
        return
    ROWS.write_bytes(pickle.dumps(rows))

    def tensors(rs):
        ev, y, wt = [], [], []
        for r in rs:
            for s in r["snaps"]:
                ev.append(np.stack([np.asarray(s["ev"].get(k, np.zeros(len(B.TYPES))), np.float32) for k in B.SOURCES + ("rule",)]))
                if r["kind"] == "none":                # 正解が「コマではない」: 個体ごとの判定 (体数の決まりを使わない) として学習する
                    ev[-1][-1] = 0.0
                y.append(B.INDEX[r["kind"]])
                wt.append((3.0 if r["user"] else 1.0) / len(r["snaps"]))      # 人が訂正した個体は重く。個体ごとの重みは等しく
        return torch.tensor(np.stack(ev)), torch.tensor(y), torch.tensor(wt)

    def train(rs):
        ev, y, wt = tensors(rs)
        ev = ev.clamp(min=-60.0)
        raw = torch.zeros(len(B.SOURCES), requires_grad=True)             # 重み = exp(raw) × 初期値 (負にはならない)
        start = torch.tensor([B.DEFAULT["w"][s] for s in B.SOURCES])
        opt = torch.optim.Adam([raw], lr=0.05)
        for _ in range(400):
            w = start * torch.exp(raw)
            score = (ev[:, :-1] * w[None, :, None]).sum(1) + ev[:, -1]
            loss = (torch.nn.functional.cross_entropy(score, y, reduction="none") * wt).sum() / wt.sum()
            loss = loss + 0.01 * (raw ** 2).sum()                          # 材料が少ないうちは、初期値から大きく離れない
            opt.zero_grad()
            loss.backward()
            opt.step()
        return (start * torch.exp(raw)).detach().numpy()

    def judge_all(rs, w):
        """重み w で、各個体が「何回見た時点で、何に確定するか」。"""
        confirm = B.params()["confirm"]
        out = []
        for r in rs:
            hit = None
            for s in sorted(r["snaps"], key=lambda s: s["looks"]):
                best, p = B.judge(s["ev"], w)
                if p >= confirm:
                    hit = (s["looks"], B.TYPES[best])
                    break
            last, lp = B.judge(r["snaps"][-1]["ev"], w)
            out.append((r, hit, B.TYPES[last], lp))
        return out

    def summary(res):
        done = [x for x in res if x[1]]
        right = sum(1 for r, hit, _, _ in done if hit[1] == r["kind"])
        looks = sorted(hit[0] for _, hit, _, _ in done)
        ans = sum(1 for r, hit, last, lp in res if (hit[1] if hit else (last if lp >= B.ANSWER else "unknown")) == r["kind"])
        return (f"確定 {len(done)}/{len(res)} 体、うち正解 {right} ({right / max(len(done), 1):.0%})、"
                f"確定までに見た回数の中央値 {looks[len(looks) // 2] if looks else '-'}、最後の答えが正解 {ans}/{len(res)}")

    w = train(rows)
    # 確定のしきい値: 学習に使っていない試合で、確定の正解率が TARGET に届く、いちばん低い値
    held = []
    for m in matches:
        rest = [r for r in rows if r["match"] != m]
        if rest and len(rest) < len(rows):
            w_m = train(rest)
            for r in rows:
                if r["match"] == m:
                    held.append((r, w_m))
    def at_threshold(th):
        n = good = 0
        for r, w_m in held:
            for sn in sorted(r["snaps"], key=lambda sn: sn["looks"]):
                best, pr = B.judge(sn["ev"], w_m)
                if pr >= th:
                    n += 1
                    good += B.TYPES[best] == r["kind"]
                    break
        return n, good

    # 確定のしきい値: 「確定のうち正解が TARGET 以上」を、学習に使っていない試合で満たす、いちばん低い値
    # (低いほど早く確定できる。満たす値が無ければ、いちばん厳しい値)
    confirm = next((th for th in GRID if th >= 0.9 and at_threshold(th)[0] and at_threshold(th)[1] / at_threshold(th)[0] >= TARGET), GRID[-1]) if held else None
    if report:
        print(f"材料: {len(rows)} 体 ({len(matches)} 試合)")
        print("  学習前の重み:", {s: B.DEFAULT["w"][s] for s in B.SOURCES}, "→", summary(judge_all(rows, np.array([B.DEFAULT["w"][s] for s in B.SOURCES]))))
        print("  学習した重み:", {s: round(float(v), 2) for s, v in zip(B.SOURCES, w)}, "→", summary(judge_all(rows, w)))
        # 試合を 1 つ抜いて学習し、抜いた試合で確かめる (覚えただけではないか)
        res = [judge_all([r], w_m)[0] for r, w_m in held]
        if res:
            print("  抜き取り試験 (その試合を学習に使わない):", summary(res))
            wrong = [(r["match"][-6:], round(r["t"]), r["kind"], hit[1], hit[0]) for r, hit, _, _ in res if hit and hit[1] != r["kind"]]
            if wrong:
                print("   間違って確定 (試合, 秒, 正解, 答え, 見た回数):", wrong[:14])
            for th in GRID:
                n, good = at_threshold(th)
                print(f"   しきい値 {th}: 確定 {n}/{len(held)}、正解率 {good / max(n, 1):.0%}")
        # 証拠を 1 つずつ外したとき
        for k, s in enumerate(B.SOURCES):
            w2 = w.copy()
            w2[k] = 0.0
            print(f"  {s} を外す:", summary(judge_all(rows, w2)))
    saved = json.loads(B.LEARNED.read_text()) if B.LEARNED.exists() else {}
    saved.setdefault("belief", {})["w"] = {s: round(float(v), 3) for s, v in zip(B.SOURCES, w)}
    if confirm is not None:
        saved["belief"]["confirm"] = confirm
        print(f"確定のしきい値: {confirm} (確定の正解率 {TARGET:.0%} 以上を満たす、いちばん低い値)")
    B.LEARNED.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
    print("learned.json に書きました")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "sheet":
        for m in sys.argv[2:]:
            sheet(m)
    elif cmd == "label":
        label(sys.argv[2], sys.argv[3:])
    elif cmd == "truth":
        truth(sys.argv[2:])
    elif cmd == "harvest":
        for m in sys.argv[2:]:
            harvest_replay(m)
    elif cmd == "fit":
        fit()
    elif cmd == "cycle":
        from tools import fit_cycle
        fit_cycle.main()
    else:
        print(__doc__)
