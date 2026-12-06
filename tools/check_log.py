"""試合の記録 (logs/<試合>.jsonl) に、実物に無いはずの敵がどれだけ載っているかを数える。判定を変えたら、実機の試合でこれを通す。

    .venv/bin/python -m tools.check_log <試合> [...]            # 数だけ
    .venv/bin/python -m tools.check_log <試合> --sheet 出力.png  # 実際の画面 (_frames/) に、bot の記録を重ねた絵も作る

数えるもの (どれも、正解を人が付けなくても分かる「あり得ないこと」):
- 動かない幽霊: 5 秒以上いて 0.7 マスも動かないのに、歩くユニットの種類が付いている敵 (飾りや残骸の読み違い)
- 重なり: 同じ場所に、種類の違う敵が 2 体いる記録 (1 体を 2 体と数えている)
- 種類の入れ替わり: 途中で種類の答えが変わった個体 (ユニットは別のカードに変わらない)
- 「コマではない」が敵として載っている数
"""
import collections
import glob
import json
import sys
from pathlib import Path

ENEMY = json.loads((Path(__file__).parent.parent / "crbot" / "enemydata.json").read_text())


def check(match):
    rows = [json.loads(l) for l in open(f"logs/{match}.jsonl")]
    states = [r for r in rows if r["type"] == "state"]
    life, none, overlap, listed = {}, 0, 0, 0
    for s in states:
        en = [u for u in s["units"] if u["side"] == "enemy" and not u.get("virtual")]
        none += sum(u["type"] == "none" for u in en)
        real = [u for u in en if u["type"] not in ("none", "unknown")]
        listed += len(en)
        for i, a in enumerate(real):
            overlap += sum(1 for b in real[i + 1:] if a["type"] != b["type"]
                           and abs(a["pos"][0] - b["pos"][0]) < 0.8 and abs(a["pos"][1] - b["pos"][1]) < 0.8)
        for u in en:
            if "id" not in u:
                continue
            d = life.setdefault(u["id"], {"t0": s["t"], "t1": s["t"], "p0": u["pos"], "far": 0.0, "types": collections.Counter()})
            d["t1"] = s["t"]
            d["types"][u["type"]] += 1
            d["far"] = max(d["far"], ((u["pos"][0] - d["p0"][0]) ** 2 + (u["pos"][1] - d["p0"][1]) ** 2) ** 0.5)
    ghosts = flips = 0
    for d in life.values():
        named = [k for k in d["types"] if k not in ("none", "unknown")]
        flips += len(named) >= 2
        top = d["types"].most_common(1)[0][0]
        if d["t1"] - d["t0"] >= 5 and d["far"] < 0.7 and top not in ("none", "unknown") and ENEMY.get(top, {}).get("speed", 1) != 0:
            ghosts += 1
    return {"記録": len(states), "敵の個体": len(life), "動かない幽霊": ghosts, "重なり": overlap, "種類の入れ替わり": flips,
            "コマではないが載った数": none, "載った敵の延べ": listed}


def sheet(match, out, times=6):
    from PIL import Image, ImageDraw
    rows = [json.loads(l) for l in open(f"logs/{match}.jsonl")]
    states = [r for r in rows if r["type"] == "state" and any(u["side"] == "enemy" for u in r["units"])]
    frames = sorted(glob.glob(f"_frames/{match}/*.jpg"))
    picks = [states[int(len(states) * (k + 0.5) / times)] for k in range(times)]
    img = Image.new("RGB", (3 * 400, ((times + 2) // 3) * 640))
    for k, s in enumerate(picks):
        path = min(frames, key=lambda p: abs(float(Path(p).stem) - s["t"]))
        im = Image.open(path).convert("RGB").crop((0, 150, 1080, 1878))
        d = ImageDraw.Draw(im)
        for u in s["units"]:
            if u["side"] != "enemy" or "x" not in u:
                continue
            x, y = u.get("bx", u["x"]), u["y"] - 150
            d.rectangle([x - 55, y + 10, x + 55, y + 130], outline=(255, 255, 0), width=5)
            d.rectangle([x - 110, y - 62, x + 130, y - 18], fill=(0, 0, 0))
            d.text((x - 104, y - 58), f"{u['type'][:10]} {u.get('conf', 0):.1f}", fill=(255, 255, 0), font_size=38)
        img.paste(im.resize((400, 640)), ((k % 3) * 400, (k // 3) * 640))
    img.save(out)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--sheet" in sys.argv:
        sheet(args[0], args[1])
    for m in args[:1] if "--sheet" in sys.argv else args:
        print(m, check(m))
