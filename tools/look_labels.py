"""対戦中に残した切り出し (looks/<試合>/<個体の番号>_<秒>.png) に、個体ごとの正解を付けて、識別器の見本に写す。

    .venv/bin/python -m tools.look_labels sheet <試合>                 # 個体ごとの写真の一覧 (bot の答えの順に並ぶ)
    .venv/bin/python -m tools.look_labels label <試合> 12=prince 30-41=goblin 7=none 9=skip ...
    .venv/bin/python -m tools.look_labels harvest <試合> [...]         # 正解の付いた個体の切り出しを samples/<種類>/ に写す
    .venv/bin/python -m tools.look_labels score <試合> [...]           # 正解の付いた切り出しを、いまの識別器で判定した正解率

番号は個体の番号 (追跡の id)。"skip" は見本に使わない (何が写っているか決められない、別のものが混ざっている)。
正解は feedback/look_labels.json に貯まる ({試合: {個体の番号: 種類}})。
"""
import collections
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

LABELS = Path("feedback/look_labels.json")
SHEETS = Path("feedback/sheets")
PER_ROW, PICS = 8, 3


def _labels():
    return json.loads(LABELS.read_text()) if LABELS.exists() else {}


def _files(match):
    files = collections.defaultdict(list)
    for f in sorted((Path("looks") / match).glob("*.png")):
        files[int(f.name.split("_")[0])].append(f)
    return files


def _bot_types(match):
    """個体ごとの、bot がいちばん長く答えていた種類。"""
    seen = collections.defaultdict(collections.Counter)
    for line in open(f"logs/{match}.jsonl"):
        r = json.loads(line)
        if r.get("type") == "state":
            for u in r["units"]:
                if u.get("side") == "enemy" and u.get("id") is not None:
                    seen[u["id"]][u["type"]] += 1
    return {i: c.most_common(1)[0][0] for i, c in seen.items()}


def _look_types(files):
    """個体ごとの、いまの識別器の多数決 (切り出し 8 枚まで)。"""
    from crbot import units as U
    out = {}
    for i, fs in files.items():
        crops = []
        for f in fs[::max(len(fs) // 8, 1)][:8]:
            both = np.asarray(Image.open(f).convert("RGB"))
            crops.append((both[:, :96], both[:, 96:]))
        votes = collections.Counter(U.CLASSES[int(np.argmax(p))] for p in U.classify_probs(crops) if p is not None)
        out[i] = votes.most_common(1)[0][0] if votes else "-"
    return out


def sheet(match, min_crops=1):
    """min_crops を 2 以上にすると、切り出しがそれより少ない個体を省き、識別器の多数決の順に並べる (似たものが並ぶので正解を付けやすい)。"""
    files, done = _files(match), _labels().get(match, {})
    if min_crops > 1:
        files = {i: fs for i, fs in files.items() if len(fs) >= min_crops}
        bot = _look_types(files)
    else:
        bot = _bot_types(match)
    ids = sorted(files, key=lambda i: (bot.get(i, "~"), i))
    cells = []
    for i in ids:
        fs = files[i]
        cell = Image.new("RGB", (PICS * 72, 92), (30, 30, 30))
        for k, f in enumerate(fs[::max(len(fs) // PICS, 1)][:PICS]):
            cell.paste(Image.open(f).convert("RGB").crop((0, 0, 96, 104)).resize((72, 78)), (k * 72, 14))
        text = f"{i}: {bot.get(i, '-')} n{len(fs)}" + (f" = {done[str(i)]}" if str(i) in done else "")
        ImageDraw.Draw(cell).text((2, 1), text, fill=(255, 255, 0))
        cells.append(cell)
    out = Image.new("RGB", (PER_ROW * 290, ((len(cells) + PER_ROW - 1) // PER_ROW) * 94))
    for k, cell in enumerate(cells):
        out.paste(cell, ((k % PER_ROW) * 290, (k // PER_ROW) * 94))
    SHEETS.mkdir(parents=True, exist_ok=True)
    out.save(SHEETS / f"looks_{match}.png")
    print(f"{match}: {len(cells)} 体 → {SHEETS / ('looks_' + match + '.png')} {out.size}")


def label(match, pairs):
    from crbot import units as U
    labels = _labels()
    mine = labels.setdefault(match, {})
    for pair in pairs:
        span, kind = pair.split("=")
        assert kind in U.CLASSES or kind == "skip" or (Path("samples") / kind).is_dir() or kind.startswith("new:"), kind
        kind = kind[4:] if kind.startswith("new:") else kind
        lo, hi = (span.split("-") + [span])[:2] if "-" in span else (span, span)
        for i in range(int(lo), int(hi) + 1):
            mine[str(i)] = kind
    LABELS.parent.mkdir(exist_ok=True)
    LABELS.write_text(json.dumps(labels, ensure_ascii=False, indent=0) + "\n")
    print(f"{match}: 正解 {len(mine)} 体")


def harvest(match):
    files, n = _files(match), collections.Counter()
    for i, kind in _labels().get(match, {}).items():
        if kind == "skip":
            continue
        for f in files.get(int(i), []):
            out = Path("samples") / kind / f"L_{match}_{f.name}"
            if not out.exists():
                out.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(f, out)
                n[kind] += 1
    print(f"{match}: 見本に写した切り出し {sum(n.values())} 枚 {dict(n)}")


def score(matches):
    """正解の付いた個体を、いまの識別器で判定する。個体ごとに、切り出しの多数決が正解と同じかを数える。"""
    from crbot import units as U
    right = total = 0
    wrong = collections.Counter()
    for match in matches:
        files = _files(match)
        for i, kind in _labels().get(match, {}).items():
            fs = files.get(int(i), [])
            if kind == "skip" or not fs:
                continue
            crops = []
            for f in fs[::max(len(fs) // 8, 1)][:8]:
                both = np.asarray(Image.open(f).convert("RGB"))
                crops.append((both[:, :96], both[:, 96:]))
            votes = collections.Counter(U.CLASSES[int(np.argmax(p))] for p in U.classify_probs(crops) if p is not None)
            if not votes:
                continue
            answer = votes.most_common(1)[0][0]
            total += 1
            right += answer == kind
            if answer != kind:
                wrong[(kind, answer)] += 1
    print(f"個体 {total} 体のうち正解 {right} 体 = {right / max(total, 1):.0%}")
    for (kind, answer), n in wrong.most_common(25):
        print(f"  {kind} → {answer}: {n}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "sheet":
        sheet(sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 1)
    elif cmd == "label":
        label(sys.argv[2], sys.argv[3:])
    elif cmd == "harvest":
        for m in sys.argv[2:]:
            harvest(m)
    elif cmd == "score":
        score(sys.argv[2:])
    else:
        print(__doc__)
