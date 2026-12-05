"""bot が自信を持てなかった敵の写真を、番号付きの一覧画像にまとめて人に見てもらい、答えを見本に足す。

    .venv/bin/python -m tools.ask make                    # まだ聞いていない写真から一覧を作る (questions/ask_<番号>.png)
    .venv/bin/python -m tools.ask answer 3 "1=prince 2=ok 4=skip 5=none"
                                                          # 一覧 3 の答えを反映する (名前は bot の種類名)

一覧に載せるもの:
- 種類が「不明」のまま終わった敵 (unknown_units/)
- 判定が途中で入れ替わった敵と、自信を持って答えた敵からの抜き取り (audit_units/)。
  自信があるのに間違っているものは「不明」には出てこないので、こうして人に確かめてもらう
1 件は 1 個体 (同じ個体の写真だけをまとめる)。
答え: 種類名 = その名前で見本に足す / ok = bot の判定どおり (その名前で見本に足す) / none = コマではない / skip = 使わない。
足したあと tools/train_units.py を回すと識別器に反映される。
"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from crbot.units import CROP_W

OUT = Path("questions")
ASKED = OUT / "asked.json"          # もう一覧に載せた写真 (二度聞かない)
SOURCES = (Path("unknown_units"), Path("audit_units"))
PER_SHEET = 24
CHECKS_MIN = 8                      # 一覧のうち、自信のある判定の確認用に空けておく件数
CHECK_PER_TYPE = 1                  # 抜き取りは、種類ごとにこの件数まで
TILE = 2                            # 写真を何倍に拡大して載せるか


def _font():
    """日本語の出るフォント (無ければ既定のフォント)。"""
    from PIL import ImageFont
    for path in ("/System/Library/Fonts/ヒラギノ角ゴシック W3.ttc", "/System/Library/Fonts/Hiragino Sans GB.ttc"):
        try:
            return ImageFont.truetype(path, 13)
        except OSError:
            continue
    return ImageFont.load_default()


def _guess(path):
    """その写真に対する bot の判定 (ファイル名から)。不明なら "unknown"。"""
    if path.parts[0] == "unknown_units":
        return "unknown"
    return path.name.rsplit("_", 1)[0].replace("changed_", "")


def _items(matches):
    """直近 matches 試合ぶんの、聞く候補: [{"guess": bot の判定, "paths": [その個体の写真], "note": 補足}, ...]。
    1 件 = 1 個体。写真をまたいでまとめることはしない (別のコマが混ざった束に 1 つの名前を付けないため)。"""
    out = []
    for folder in sorted(SOURCES[0].glob("2*"))[-matches:]:            # 不明のまま終わった敵
        summary = folder / "summary.json"
        if not summary.exists():
            continue
        for group in json.loads(summary.read_text()):
            for i, traits in group["individuals"].items():
                paths = sorted(str(p) for p in folder.glob(f"{int(i):04d}_*.png"))
                tile = traits.get("first_tile") or [9, 9]
                if not paths or tile[1] <= 2 or (traits["speed"] == 0.0 and not traits["building"]):
                    continue        # 画面の上端のものや、短い間だけ見えて動きも測れなかったものは、背景や表示の見間違いが多い
                kind = "建物" if traits["building"] else ("飛行" if traits["flying"] else "地上")
                out.append({"guess": "unknown", "paths": paths, "seconds": traits["seconds"],
                            "note": f"{kind} {traits['speed']:.1f}/s"})
    out.sort(key=lambda it: -it["seconds"])
    checks, per_type = [], {}
    for folder in sorted(SOURCES[1].glob("2*"))[-matches:]:            # 判定が入れ替わった敵と、自信のある判定からの抜き取り
        for path in sorted(folder.glob("*.png")):
            guess = _guess(path)
            changed = path.name.startswith("changed_")
            if not changed and per_type.get(guess, 0) >= CHECK_PER_TYPE:
                continue
            per_type[guess] = per_type.get(guess, 0) + (not changed)
            checks.append({"guess": guess, "paths": [str(path)], "seconds": 0.0,
                           "note": "途中で判定が変わった" if changed else "抜き取り"})
    checks.sort(key=lambda it: it["note"] != "途中で判定が変わった")
    return out, checks


def make(matches=3):
    OUT.mkdir(exist_ok=True)
    asked = set(json.loads(ASKED.read_text())) if ASKED.exists() else set()
    unknown, checks = _items(matches)
    unknown = [it for it in unknown if not set(it["paths"]) & asked]
    checks = [it for it in checks if not set(it["paths"]) & asked]
    items = (unknown[:PER_SHEET - CHECKS_MIN] + checks)[:PER_SHEET]     # 不明を優先し、残りを確認用に
    if not items:
        print("新しく聞く写真はありません")
        return
    number = len(list(OUT.glob("ask_*.json"))) + 1
    h = np.asarray(Image.open(items[0]["paths"][0])).shape[0]
    tw, th, cols = CROP_W * TILE, h * TILE + 34, 6
    rows = (len(items) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), "white")
    draw = ImageDraw.Draw(sheet)
    font = _font()
    for n, it in enumerate(items):
        x, y = (n % cols) * tw, (n // cols) * th
        crop = Image.open(it["paths"][-1]).convert("RGB").crop((0, 0, CROP_W, h)).resize((tw, h * TILE))   # 出現の時計が消えたあとの写真
        sheet.paste(crop, (x, y))
        draw.rectangle((x, y + h * TILE, x + tw - 1, y + th - 1), fill="black")
        draw.text((x + 6, y + h * TILE + 6), f"{n + 1}", fill="yellow", font=font)
        draw.text((x + 34, y + h * TILE + 2), f"bot: {it['guess']}", fill="white", font=font)
        draw.text((x + 34, y + h * TILE + 17), it["note"], fill=(170, 170, 170), font=font)
    sheet.save(OUT / f"ask_{number}.png")
    (OUT / f"ask_{number}.json").write_text(json.dumps(
        {str(n + 1): {"guess": it["guess"], "paths": it["paths"]} for n, it in enumerate(items)}, indent=1, ensure_ascii=False) + "\n")
    ASKED.write_text(json.dumps(sorted(asked | {p for it in items for p in it["paths"]})) + "\n")
    print(f"{OUT / f'ask_{number}.png'}: {len(items)} 件 (不明 {sum(it['guess'] == 'unknown' for it in items)}、確認 {sum(it['guess'] != 'unknown' for it in items)})")


def answer(number, text):
    groups = json.loads((OUT / f"ask_{number}.json").read_text())
    added = {}
    for item in text.split():
        key, name = item.split("=", 1)
        g = groups[key]
        if name == "skip":
            continue
        if name == "ok":
            name = g["guess"]
            if name == "unknown":
                continue
        store = Path("samples") / name
        store.mkdir(parents=True, exist_ok=True)
        for p in g["paths"]:
            p = Path(p)
            if p.exists():
                p.rename(store / f"Q{number}_{p.parent.name}_{p.name}")
                added[name] = added.get(name, 0) + 1
    print("見本に足しました:", added, "→ tools/train_units.py を回すと反映されます")


if __name__ == "__main__":
    args = sys.argv[1:]
    if args[:1] == ["make"]:
        make()
    elif args[:1] == ["answer"] and len(args) == 3:
        answer(int(args[1]), args[2])
    else:
        print(__doc__)
