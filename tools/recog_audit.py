"""bot の認識を自動で検査する: 保存してある試合の画面ごとに、3 つの見方を突き合わせて、食い違う所を拾う。

    .venv/bin/python -m tools.recog_audit 20261206-190038 [試合 ...]     # 試合ごとの集計と、食い違いの一覧 (seg/audit/<試合>.json)
    .venv/bin/python -m tools.recog_audit check                          # 手で付けてもらった認識違い (採点ページ) を、この道具が拾えているか

3 つの見方:
  bot       … 試合の記録にある、その瞬間の認識 (相手のユニット = レベル表示から。自分のユニット = 出した記憶から)
  検出器    … 輪郭の検出器 (crbot/segment.py の網)。画面の絵だけから、ユニットの輪郭と種類を出す
  背景の差  … その試合の画面の中央値を背景として、背景と違う所 (何かが写っている所)。種類は分からないが、学習に頼らない

拾う食い違い (どれも「候補」。3 つのうち 2 つが同じことを言っていれば、自動で判定する):
  幻        … bot は相手のユニットがいると言うが、検出器も背景の差も、そこに何も見ていない → 自動で「いない」と判定
  種類違い  … bot と検出器が、同じ場所に別の種類を言っている → 人が確かめる
  見落とし  … 検出器が相手のユニットを出しているが、bot の認識に近くのユニットが無い (背景の差もある) → 人が確かめる
  場所違い  … 自分のユニットで、bot の見積もりと検出器の場所が MOVE マス以上離れている → 検出器の場所を候補として出す
検出器が覚えていない種類は拾えない (何も言わないか、別の種類を言う)。背景の差は、置ける範囲の赤い表示やエフェクトでも出る。
"""
import collections
import glob
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from crbot.controller import ARENA_LEFT, RIVER_Y, ROWS, TILE_H, TILE_W
from crbot.segment import CELL, MIN_CELLS, SCALE, Y0, Segmenter, _components
from tools import seg_cutouts as sc

OUT = Path("seg/audit")
TW, TH = TILE_W * SCALE, TILE_H * SCALE       # 縮めた画面での 1 マスの大きさ
NEAR_X, NEAR_Y = 1.4, 2.2                     # 同じ物とみなす、体の中心どうしの差の上限 (マス)
MOVE = 2.0                                    # 自分のユニットの「場所違い」とみなす、見積もりと検出器の差 (マス)
BLOB_CELLS = 12                               # 検出器のかたまりとして数える、出力のマス数の下限
FG_MIN = 0.06                                 # 「何か写っている」とみなす、ユニットの枠の中で背景と違う画素の割合
# 検出器の種類の名前 → (自分か相手か, カード・ユニットの名前)
ALIAS = {"archer": "archers", "bat": "bat"}
# bot の種類の名前で、同じ物を指すもの (検出器と bot で呼び方が違う)
SAME = [{"bat", "bats"}, {"archer", "archers"}, {"skeleton", "skeletons"}, {"goblin", "goblin_gang", "spear_goblin"}]


def same_kind(a, b):
    return a == b or any(a in s and b in s for s in SAME)


def split(cname):
    side, kind = cname.split("_", 1)
    return ("own" if side == "own" else "enemy"), kind


def blobs(seg, frame):
    """検出器が出したかたまり: [{"side", "kind", "x", "y" (縮めた画面での重心), "cells"}]。"""
    pred = seg.predict(frame)
    out = []
    for k, cname in enumerate(seg.classes, 1):
        for ys, xs in _components(pred == k):
            if len(ys) >= BLOB_CELLS:
                side, kind = split(cname)
                out.append({"side": side, "kind": kind, "x": float((xs.mean() + 0.5) * CELL), "y": float((ys.mean() + 0.5) * CELL + Y0),
                            "cells": int(len(ys))})
    return out


def to_tile(x, y):
    return round((x / SCALE - ARENA_LEFT) / TILE_W, 1), round((y / SCALE - RIVER_Y) / TILE_H + ROWS / 2, 1)


def audit(match, seg=None, every=1, times=None):
    seg = seg or Segmenter()
    files = sorted(glob.glob(f"_frames/{match}/*.jpg"))
    states = [r for r in (json.loads(line) for line in open(f"logs/{match}.jsonl")) if r["type"] == "state"]
    if not files or not states:
        return None
    bg = sc.background(files)
    st_t = np.array([s["t"] for s in states])
    flags, n = [], collections.Counter()
    for f in files[::every]:
        ft = float(Path(f).stem)
        if times is not None and not any(abs(ft - t) < 0.8 for t in times):
            continue
        k = int(np.argmin(np.abs(st_t - ft)))
        if abs(st_t[k] - ft) > 0.25:
            continue
        state = states[k]
        frame = np.asarray(Image.open(f).convert("RGB").resize((540, 1170)))
        found = blobs(seg, frame)
        fg = sc.foreground(frame.astype(np.int16), bg)
        used = set()
        # 相手のユニット: bot の認識ごとに、検出器と背景の差を見る
        for u in state.get("units", []):
            if u.get("side") != "enemy":
                continue
            n["bot の相手ユニット"] += 1
            cx, cy = u["bx"] * SCALE, (u["y"] + 64) * SCALE              # 体の中心 (レベル表示の下)
            box = fg[int(cy - 26):int(cy + 26), int(cx - 24):int(cx + 24)]
            seen = float(box.mean()) if box.size else 0.0
            near = [(abs(b["x"] - cx) / TW + abs(b["y"] - cy) / TH, i, b) for i, b in enumerate(found)
                    if abs(b["x"] - cx) <= NEAR_X * TW and abs(b["y"] - cy) <= NEAR_Y * TH]
            base = {"t": round(ft, 1), "bot": u["type"], "pos": u["pos"], "conf": u.get("conf")}
            if not near:
                if seen < FG_MIN:
                    flags.append(dict(base, what="幻", auto=True, note=f"検出器も背景の差も何も見ていない (背景と違う画素 {seen:.0%})"))
                    n["幻 (自動)"] += 1
                else:
                    n["検出器が何も言わない (背景の差はある)"] += 1
                continue
            _, i, b = min(near, key=lambda c: c[0])
            used.add(i)
            if u["type"] == "unknown":
                flags.append(dict(base, what="不明の種類", auto=False, detector=b["kind"], note="bot は不明。検出器の答えを候補として出す"))
                n["不明に検出器の候補あり"] += 1
            elif b["side"] == "enemy" and same_kind(b["kind"], u["type"]):
                n["種類が一致"] += 1
            elif b["side"] == "enemy":
                flags.append(dict(base, what="種類違い", auto=False, detector=b["kind"]))
                n["種類違い (要確認)"] += 1
            else:
                n["検出器は自分のユニットと答えた"] += 1
        # 自分のユニット: bot の見積もりと、検出器の同じカードのかたまり
        for name, col, row, *_ in state.get("own_field") or []:
            cand = [(((to_tile(b["x"], b["y"])[0] - col) ** 2 + (to_tile(b["x"], b["y"])[1] + 1.5 - row) ** 2) ** 0.5, i, b)
                    for i, b in enumerate(found) if b["side"] == "own" and same_kind(b["kind"], name)]
            if not cand:
                continue
            n["自分のユニット (検出器が同じカードを出した)"] += 1
            d, i, b = min(cand, key=lambda c: c[0])
            used.add(i)
            if d >= MOVE:
                tc, tr = to_tile(b["x"], b["y"])
                flags.append({"t": round(ft, 1), "what": "場所違い", "auto": False, "bot": name, "pos": [col, row],
                              "detector_pos": [tc, round(tr + 1.5, 1)], "moved": round(d, 1)})
                n["場所違い (候補)"] += 1
        # 見落とし: 検出器が相手のユニットを出しているのに、bot の認識に対応するものが無い
        for i, b in enumerate(found):
            if i in used or b["side"] != "enemy" or b["cells"] < 2 * BLOB_CELLS:
                continue
            box = fg[int(b["y"] - 20):int(b["y"] + 20), int(b["x"] - 20):int(b["x"] + 20)]
            if box.size and float(box.mean()) >= 3 * FG_MIN:
                flags.append({"t": round(ft, 1), "what": "見落とし", "auto": False, "detector": b["kind"], "pos": list(to_tile(b["x"], b["y"])),
                              "cells": b["cells"]})
                n["見落とし (候補)"] += 1
        n["画面"] += 1
    OUT.mkdir(parents=True, exist_ok=True)
    if times is None:
        (OUT / f"{match}.json").write_text(json.dumps({"match": match, "counts": n, "flags": flags}, ensure_ascii=False, indent=1))
    return n, flags


def check():
    """採点ページで手で付けてもらった認識違いを、この道具が同じ場面で拾えているかを見る。"""
    answers = json.loads(Path("feedback/scene_answers.json").read_text())
    seg = Segmenter()
    for sid, a in sorted(answers.items()):
        if not a.get("bot_misread"):
            continue
        match, t = sid.split("@")
        if not Path(f"_frames/{match}").is_dir():
            continue
        _, flags = audit(match, seg, times=[float(t)])
        print(f"\n{sid}: 人が付けた認識違い")
        for m in a["bot_misread"]:
            print("   ", {k: v for k, v in m.items() if v not in (None, "", [])})
        print("  道具が拾ったもの:")
        for fl in flags:
            print("   ", fl)
        if not flags:
            print("    (なし)")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "check":
        check()
    elif len(sys.argv) > 1 and sys.argv[1] != "prepare":
        seg = Segmenter()
        for m in sys.argv[1:]:
            res = audit(m, seg)
            if res:
                print(m, dict(res[0]), flush=True)
    else:
        print(__doc__)


def prepare(matches, per_match=5, out=Path("seg/eyes")):
    """目で見る検査の材料を作る: 試合ごとに、ユニットがいる画面を per_match 枚選び、bot の認識 (相手 = 赤い四角 E、自分 = 青い四角 O) と
    マス目を重ねた絵 (上半分・下半分) と、認識の一覧 (.txt) を置く。4 場面ごとに batchNN フォルダに分ける。
    場面の一覧 (どの試合のどの時刻か、bot の認識の中身) は scenes.json に残し、あとで結果と結びつける。"""
    from PIL import ImageDraw, ImageFont
    from crbot.controller import COLS
    try:
        font = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 22)
        small = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 18)
    except OSError:
        font = small = None

    def px(c, r):
        return ARENA_LEFT + c * TILE_W, RIVER_Y + (r - ROWS / 2) * TILE_H

    picked = []
    for m in matches:
        files = sorted(glob.glob(f"_frames/{m}/*.jpg"))
        states = [r for r in (json.loads(line) for line in open(f"logs/{m}.jsonl")) if r["type"] == "state"]
        if not files or not states:
            continue
        st = np.array([s["t"] for s in states])
        cand = []
        for f in files:
            ft = float(Path(f).stem)
            k = int(np.argmin(np.abs(st - ft)))
            s = states[k]
            n = sum(u.get("side") == "enemy" for u in s.get("units", [])) + len(s.get("own_field") or [])
            if abs(st[k] - ft) <= 0.2 and n >= 2 and ft > 10:
                cand.append((ft, f, s))
        step = max(len(cand) // per_match, 1)
        picked += [(m,) + c for c in cand[step // 2::step][:per_match]]
    scenes = []
    for n, (m, ft, f, s) in enumerate(picked, 1):
        folder = out / f"batch{(n - 1) // 4 + 1:02d}"
        folder.mkdir(parents=True, exist_ok=True)
        im = Image.open(f).convert("RGB")
        d = ImageDraw.Draw(im)
        for c in range(0, COLS + 1, 2):
            x = px(c, 0)[0]
            d.line([x, px(0, 0)[1], x, px(0, ROWS)[1]], fill=(255, 255, 255), width=1)
            d.text((x + 3, px(0, 0)[1] + 2), str(c), fill=(255, 255, 0), font=small)
        for r in range(0, ROWS + 1, 2):
            y = px(0, r)[1]
            d.line([px(0, 0)[0], y, px(COLS, 0)[0], y], fill=(255, 255, 255), width=1)
            d.text((px(0, 0)[0] + 3, y + 2), str(r), fill=(255, 255, 0), font=small)
        units, legend = [], []
        for i, u in enumerate(u for u in s.get("units", []) if u.get("side") == "enemy"):
            x, y = px(*u["pos"])
            d.rectangle([x - 18, y - 18, x + 18, y + 18], outline=(255, 40, 40), width=4)
            d.text((x + 22, y - 12), f"E{i + 1}", fill=(255, 40, 40), font=font)
            legend.append(f"E{i + 1}: enemy '{u['type']}' at tile ({u['pos'][0]:.1f}, {u['pos'][1]:.1f})")
            units.append({"label": f"E{i + 1}", "side": "enemy", "type": u["type"], "pos": u["pos"], "conf": u.get("conf")})
        for i, u in enumerate(s.get("own_field") or []):
            x, y = px(u[1], u[2])
            d.rectangle([x - 18, y - 18, x + 18, y + 18], outline=(40, 150, 255), width=4)
            d.text((x + 22, y - 12), f"O{i + 1}", fill=(40, 150, 255), font=font)
            legend.append(f"O{i + 1}: own '{u[0]}' at tile ({u[1]:.1f}, {u[2]:.1f})")
            units.append({"label": f"O{i + 1}", "side": "own", "type": u[0], "pos": [u[1], u[2]]})
        y0, ym, y1 = int(px(0, -1)[1]), int(px(0, 16)[1]), int(px(0, 33)[1])
        im.crop((0, y0, 1080, ym + 60)).save(folder / f"scene{n:02d}_top.png")
        im.crop((0, ym - 60, 1080, y1)).save(folder / f"scene{n:02d}_bottom.png")
        (folder / f"scene{n:02d}.txt").write_text("\n".join(legend) if legend else "(the bot recognised no units in this frame)")
        scenes.append({"scene": n, "batch": folder.name, "match": m, "t": ft, "frame": f, "units": units})
    (out / "scenes.json").write_text(json.dumps(scenes, ensure_ascii=False, indent=1))
    print(len(scenes), "場面を", out, "に置いた")
    return scenes


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "prepare":
    prepare(sys.argv[2:])
