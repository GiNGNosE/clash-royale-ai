"""輪郭の検出器が「場所」を間違える原因を、正解の分かる録画で切り分ける。

    .venv/bin/python -m tools.seg_diagnose where      # 検出器の輪郭と、正解の体 (背景との差分) を比べる
    .venv/bin/python -m tools.seg_diagnose ground     # 体の下端と、影 (= 地面の位置) の関係を種類ごとに測る

録画 (tools/seg_record.py) は、自分のカード 1 枚を出した直後の画面。出したカードと場所が分かっていて、
背景との差分でその体を追えるので、「体がどこにあるか」の正解がある (tools/seg_cutouts.py と同じ追い方)。

where: 画面ごとに、検出器がその種類として出したかたまりを、正解の体と比べて、次のどれかに分ける。
  重なった   … 同じ体を出している → 横・下端・上端のずれと、体のうち拾えた割合・はみ出した割合を測る (輪郭の欠け・はみ出し)
  別の物     … 体には重ならないが、3 マス以内に同じ種類のかたまりを出している (別の物を拾っている) → 絵に残して何かを見る
  見つけず   … その種類を出していない
  出してからの時間 (出現の時計が出ている間 / そのあと) で分けて数える。

ground: 影は「背景をそのまま暗くした色」で、ユニットの真下の地面に落ちる。影の中心を地面の位置として、
  体の下端からどれだけ離れているかを種類ごとに測る。輪郭から位置を求める決まり (segment.py の OWN) を、種類ごとに決め直す材料。
"""
import collections
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from tools import seg_cutouts as sc
from tools import seg_train as st

OUT = Path("seg/diagnose")
NAME = {"bats": "own_bat", "archers": "own_archer"}


def tracks(cards=None, every=2):
    """録画ごとに、画面と、正解の体 (アリーナの範囲の mask) を順に返す: (カード, 出してからの秒, 画面, 体の mask, 録画の名前)。"""
    bg = sc.rec_background()
    zones = sc.zone_mask(bg.shape)
    tw, th = sc.TILE_W * sc.SCALE, sc.TILE_H * sc.SCALE
    for folder in sorted((st.ROOT / "rec").glob("*/*")):
        meta = json.loads((folder / "meta.json").read_text())
        card = meta["card"]
        if card in sc.MULTI or card in sc.SKIP_CARDS or (cards and card not in cards):
            continue
        cx, cy = sc.to_px((meta["tile"][0] + 0.5, meta["tile"][1] + 0.5))
        centre, sizes = (cy - th, cx), []
        for f in sorted(folder.glob("*.jpg"))[::every]:
            t = float(f.stem)
            if t < sc.TRACK_FROM:
                continue
            frame = np.asarray(Image.open(f).convert("RGB"))
            ya, yb = max(int(centre[0] - sc.SINGLE_R * th), st.Y0), min(int(centre[0] + sc.SINGLE_R * th), st.Y0 + 816)
            xa, xb = max(int(centre[1] - sc.SINGLE_R * tw), 0), min(int(centre[1] + sc.SINGLE_R * tw), 540)
            if yb - ya < 20 or xb - xa < 20:
                break
            fg = sc.foreground(frame[ya:yb, xa:xb].astype(np.int16), bg[ya:yb, xa:xb])
            comps = sc.components(fg, sc.SINGLE_MIN)
            if not comps:
                continue
            comps.sort(key=lambda c: (ya + np.nonzero(c[1])[0].mean() - centre[0]) ** 2 + (xa + np.nonzero(c[1])[1].mean() - centre[1]) ** 2)
            a, b = comps[0]
            ys, xs = np.nonzero(b)
            centre = (ya + ys.mean(), xa + xs.mean())
            sizes.append(a)
            if b[0].any() or b[-1].any() or b[:, 0].any() or b[:, -1].any() or (b & zones[ya:yb, xa:xb]).any():
                continue
            if len(sizes) >= 4 and not 0.6 < a / float(np.median(sizes)) < 1.6:
                continue
            truth = np.zeros((816, 540), bool)
            truth[ya - st.Y0:yb - st.Y0, xa:xb] = sc.fill(b)
            yield card, t, frame, truth, f"{folder.parent.name}_{folder.name}"


def where(model="model_front.pt"):
    net, classes = st.load(model)
    tw, th = sc.TILE_W * sc.SCALE, sc.TILE_H * sc.SCALE
    OUT.mkdir(parents=True, exist_ok=True)
    stats = collections.defaultdict(lambda: collections.defaultdict(list))
    kinds = collections.defaultdict(collections.Counter)
    wrong = []
    for card, t, frame, truth, rec in tracks():
        cname = NAME.get(card, "own_" + card)
        if cname not in classes:
            continue
        phase = "出現中 (2.6 秒まで)" if t < sc.DEPLOY_SKIP else "そのあと"
        pred = np.kron(st.predict(net, frame), np.ones((4, 4), np.uint8))[:, :540]
        mine = pred == classes.index(cname) + 1
        tys, txs = np.nonzero(truth)
        comps = sc.components(mine, 30) if mine.any() else []
        best = max(comps, key=lambda c: (c[1] & truth).sum(), default=None)
        key = (card, phase)
        if best is not None and (best[1] & truth).sum() > 0:
            ys, xs = np.nonzero(best[1])
            inter = (best[1] & truth).sum()
            kinds[key]["重なった"] += 1
            s = stats[key]
            s["横"].append((xs.mean() - txs.mean()) / tw)
            s["下端"].append((ys.max() - tys.max()) / th)
            s["上端"].append((ys.min() - tys.min()) / th)
            s["拾えた割合"].append(inter / truth.sum())
            s["はみ出し"].append((best[1] & ~truth).sum() / truth.sum())
            continue
        near = [c for c in comps if abs(np.nonzero(c[1])[1].mean() - txs.mean()) < 3 * tw and abs(np.nonzero(c[1])[0].mean() - tys.mean()) < 3 * th]
        if near:
            kinds[key]["別の物"] += 1
            wrong.append((card, t, frame, truth, near[0][1], rec))
        else:
            kinds[key]["見つけず"] += 1
    for key in sorted(kinds):
        k, s = kinds[key], stats[key]
        n = sum(k.values())
        line = f"{key[0]} / {key[1]}: {n} 枚 → 重なった {k['重なった']} ({100 * k['重なった'] / n:.0f}%)、別の物 {k['別の物']}、見つけず {k['見つけず']}"
        if s["下端"]:
            def med(name):
                return f"{np.median(s[name]):+.2f} (ばらつき {np.std(s[name]):.2f})"
            line += (f"\n    重なったときのずれ (マス): 横 {med('横')}、下端 {med('下端')}、上端 {med('上端')}"
                     f"\n    体のうち拾えた割合 {np.median(s['拾えた割合']):.2f}、体の外へはみ出した広さ (体に対して) {np.median(s['はみ出し']):.2f}"
                     f"、下端が 0.5 マス以上ずれた {sum(abs(v) >= 0.5 for v in s['下端'])} 枚")
        print(line, flush=True)
    # 別の物を拾った場面を絵にする: 緑 = 正解の体、赤 = 検出器が出したかたまり
    tiles = []
    for card, t, frame, truth, got, rec in wrong[::max(len(wrong) // 12, 1)][:12]:
        im = frame[st.Y0:st.Y0 + 816].copy()
        for mask, colour in ((truth, (60, 255, 90)), (got, (255, 70, 70))):
            edge = mask & ~(np.roll(mask, 1, 0) & np.roll(mask, -1, 0) & np.roll(mask, 1, 1) & np.roll(mask, -1, 1))
            im[edge] = colour
        ys, xs = np.nonzero(truth | got)
        cy, cx = int(ys.mean()), int(xs.mean())
        y0, x0 = min(max(cy - 110, 0), 816 - 220), min(max(cx - 100, 0), 540 - 200)
        pic = Image.fromarray(im[y0:y0 + 220, x0:x0 + 200])
        from PIL import ImageDraw
        ImageDraw.Draw(pic).text((3, 3), f"{card} {t:.1f}s", fill=(255, 255, 255))
        tiles.append(pic)
    if tiles:
        sheet = Image.new("RGB", (200 * len(tiles), 220))
        for i, p in enumerate(tiles):
            sheet.paste(p, (200 * i, 0))
        sheet.resize((sheet.width * 3 // 2, sheet.height * 3 // 2)).save(OUT / "wrong_object.png")
    print(f"別の物を拾った {len(wrong)} 枚のうち {len(tiles)} 枚を {OUT / 'wrong_object.png'} に", flush=True)


def ground():
    """体の下端から、影の中心 (地面の位置) までの距離を、種類ごとに測る。"""
    bg = sc.rec_background().astype(np.float32)
    tw, th = sc.TILE_W * sc.SCALE, sc.TILE_H * sc.SCALE
    rows = collections.defaultdict(list)
    for card, t, frame, truth, rec in tracks(every=3):
        if t < sc.DEPLOY_SKIP:
            continue
        f, b = frame[st.Y0:st.Y0 + 816].astype(np.float32), bg[st.Y0:st.Y0 + 816]
        sf, sb = f.sum(axis=2) + 3.0, b.sum(axis=2) + 3.0
        hue = np.abs((f + 1.0) / sf[..., None] - (b + 1.0) / sb[..., None]).max(axis=2)
        bright = sf / sb
        shadow = (bright > sc.SHADOW_BRIGHT[0]) & (bright < sc.SHADOW_BRIGHT[1]) & (hue < sc.SHADOW_HUE) & ~truth
        tys, txs = np.nonzero(truth)
        # 影は、体の下の、横に 2 マス・下に 5 マスの範囲で探す (飛んでいるユニットの影は、体からずっと下に落ちる)
        ya, yb = int(tys.min()), min(int(tys.max() + 5 * th), 816)
        xa, xb = max(int(txs.mean() - 2 * tw), 0), min(int(txs.mean() + 2 * tw), 540)
        comps = sc.components(shadow[ya:yb, xa:xb], 60)
        if not comps:
            continue
        ys, xs = np.nonzero(max(comps, key=lambda c: c[0])[1])
        rows[card].append(((xa + xs.mean() - txs.mean()) / tw, (ya + ys.mean() - tys.max()) / th, (ya + ys.mean() - tys.mean()) / th,
                           (tys.max() - tys.min()) / th))
    for card, v in sorted(rows.items()):
        a = np.array(v)
        print(f"{card}: {len(v)} 枚、体の高さ {np.median(a[:, 3]):.2f} マス、影の中心は体の下端から {np.median(a[:, 1]):+.2f} マス "
              f"(4 分位 {np.percentile(a[:, 1], 25):+.2f}〜{np.percentile(a[:, 1], 75):+.2f})、横に {np.median(a[:, 0]):+.2f} マス", flush=True)


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "where":
        where(sys.argv[2] if len(sys.argv) > 2 else "model_front.pt")
    elif cmd == "ground":
        ground()
    elif cmd not in ("clutter", "enemy"):
        print(__doc__)


def clutter(model="model_front.pt", per_card=120):
    """混んだ画面で、別の物を拾うか: 実際の試合の画面 (相手のユニットやエフェクトが写っている) に、学習に使っていない自分のユニットの
    切り抜きを貼り、検出器がその体を出すか、近くの別の物を出すかを数える。貼った場所が正解なので、混み具合ごとに比べられる。
    混み具合 = 貼った場所から 3 マス以内に、bot がその画面で認識していたユニット (相手・自分) の数。"""
    import glob
    import random
    net, classes = st.load(model)
    rng = random.Random(3)
    tw, th = sc.TILE_W * sc.SCALE, sc.TILE_H * sc.SCALE
    hold = st.held_out()
    frames = []
    for m in sorted(Path(p).name for p in glob.glob("_frames/*")):
        if not Path(f"logs/{m}.jsonl").exists():
            continue
        states = {round(r["t"]): r for r in (json.loads(line) for line in open(f"logs/{m}.jsonl")) if r["type"] == "state" and abs(r["t"] - round(r["t"])) < 0.25}
        for p in glob.glob(f"_frames/{m}/*.jpg"):
            k = round(float(Path(p).stem))
            if k in states and k > 8:
                frames.append((p, states[k]))
    rng.shuffle(frames)
    out = collections.defaultdict(collections.Counter)
    for folder, cname in st.SOURCES:
        if not folder.startswith("cutouts_rec") or cname not in ("own_knight", "own_giant", "own_hog_rider", "own_baby_dragon"):
            continue
        cuts = [f for f in sorted((st.ROOT / folder).glob("*.png")) if any(h in f.name for h in hold)]
        if not cuts:
            continue
        cls = classes.index(cname) + 1
        for n in range(per_card):
            path, state = frames[(n * 7 + hash(cname)) % len(frames)]
            a = np.asarray(Image.open(rng.choice(cuts)))
            if rng.random() < 0.5:
                a = a[:, ::-1]
            frame = np.asarray(Image.open(path).convert("RGB").resize((540, 1170))).copy()
            h, w = a.shape[:2]
            units = [u["pos"] for u in state.get("units", [])] + [[u[1], u[2]] for u in state.get("own_field") or []]
            # 半分は、認識されているユニットのそば (混んだ所) に貼る。残りは、どこでも
            if units and n % 2 == 0:
                ux, uy = sc.to_px(rng.choice(units))
                x, y = int(ux + rng.uniform(-2.5, 2.5) * tw - w / 2), int(uy + rng.uniform(-2.5, 1.5) * th - h)
            else:
                x, y = rng.randrange(20, 520 - w), rng.randrange(st.Y0 + 60, st.Y0 + 760 - h)
            if x < 0 or x + w > 540 or y < st.Y0 or y + h > st.Y0 + 816:
                continue
            m = a[..., 3] > 128
            frame[y:y + h, x:x + w][m] = a[..., :3][m]
            truth = np.zeros((816, 540), bool)
            truth[y - st.Y0:y - st.Y0 + h, x:x + w] = m
            cx, cy = x + w / 2, y + h
            near = sum(abs(sc.to_px(u)[0] - cx) < 3 * tw and abs(sc.to_px(u)[1] - cy) < 3 * th for u in units)
            level = "まわりに何もいない" if near == 0 else "1〜2 体いる" if near <= 2 else "3 体以上いる"
            pred = np.kron(st.predict(net, frame), np.ones((4, 4), np.uint8))[:, :540]
            comps = sc.components(pred == cls, 30) if (pred == cls).any() else []
            tys, txs = np.nonzero(truth)
            best = max(comps, key=lambda c: (c[1] & truth).sum(), default=None)
            key = (cname, level)
            if best is not None and (best[1] & truth).sum() > 0.3 * truth.sum():
                ys, xs = np.nonzero(best[1])
                shift = max(abs(xs.mean() - txs.mean()) / tw, abs(ys.max() - tys.max()) / th)
                out[key]["体を出した (ずれ 0.5 マス未満)" if shift < 0.5 else "体を出したが、輪郭がずれた"] += 1
            elif any(abs(np.nonzero(c[1])[1].mean() - txs.mean()) < 3 * tw and abs(np.nonzero(c[1])[0].mean() - tys.mean()) < 3 * th for c in comps):
                out[key]["近くの別の物を出した"] += 1
            else:
                out[key]["出さない"] += 1
    for key in sorted(out):
        n = sum(out[key].values())
        print(f"{key[0]} / {key[1]} ({n} 枚): " + "、".join(f"{k} {v} ({100 * v / n:.0f}%)" for k, v in out[key].most_common()), flush=True)


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "clutter":
    clutter(sys.argv[2] if len(sys.argv) > 2 else "model_front.pt")


def enemy(write=True):
    """相手のユニットの位置のずれを、種類ごとに測る。材料は、CRBOT_SPAWNS=seg/spawns を付けて回した試合で残した、
    出たばかりの相手のユニットの縦長の絵 (上端 = レベル表示の中心、横の中心 = 体の中心)。
    出現の時計 (白い文字盤に赤い扇形) の中心が、ゲームの上でのそのユニットの位置。bot は、どの種類も
    「レベル表示の下端から FEET_DY 画素下」を足元としているので、背の高い種類では足元に届かず、位置が相手側にずれる。
    個体ごとに 1 つの値 (その個体の絵の中央値) にして、種類ごとの中央値を crbot/unit_feet.json に書く
    (6 体以上あり、6 割以上が中央値の ±0.3 マスに収まる種類だけ。何体かで出るカードは、時計が一団に 1 つなので、ばらつきが大きくて入らないことが多い)。"""
    import glob
    from crbot.controller import TILE_H, TILE_W
    from crbot.units import BOX_H, FEET_DY
    feet = BOX_H // 2 + FEET_DY

    def clock(a):
        r, g, b = a[..., 0].astype(int), a[..., 1].astype(int), a[..., 2].astype(int)
        face = ((r > 205) & (g > 200) & (b > 190)) | ((r > 190) & (g < 70) & (b < 80))
        best = None
        for area, m in sc.components(face, 700):
            ys, xs = np.nonzero(m)
            h, w = ys.max() - ys.min() + 1, xs.max() - xs.min() + 1
            if area > 2600 or not 0.8 < h / w < 1.25 or area / (h * w) < 0.62 or not 34 <= w <= 58:
                continue
            cand = (xs.min() + w / 2, ys.min() + h / 2)
            if best is None or abs(cand[0] - 80) < abs(best[0] - 80):
                best = cand
        return best

    logs = sorted(Path(p).stem for p in glob.glob("logs/*.jsonl"))
    per_id = collections.defaultdict(list)
    for folder in sorted(glob.glob("seg/spawns/*")):
        name = Path(folder).name
        near = [name_ for name_ in logs if name_[:8] == name[:8]]
        if not near:
            continue
        lg = min(near, key=lambda name_: abs(int(name_[-6:]) - int(name[-6:])))
        types = collections.defaultdict(collections.Counter)
        for line in open(f"logs/{lg}.jsonl"):
            r = json.loads(line)
            if r["type"] == "state":
                for u in r.get("units", []):
                    if u.get("side") == "enemy" and u.get("type") != "unknown":
                        types[u.get("id")][u["type"]] += u.get("conf", 0)
        for f in sorted(glob.glob(folder + "/*.jpg")):
            uid = int(Path(f).name[:4])
            if uid in types:
                c = clock(np.asarray(Image.open(f).convert("RGB")))
                if c:
                    per_id[(name, uid, types[uid].most_common(1)[0][0])].append(((c[1] - feet) / TILE_H, (c[0] - 80) / TILE_W))
    # 個体ごとの値は、時計が見えていた最後の 3 枚の中央値: 現れた直後は、上から落ちてくる動きの途中で、レベル表示が高い所にある
    # (ジャイアントで、現れて 0.9 秒は +1.27 マス、1.6 秒で +0.67 マスと、時間とともに小さくなる)。着地したあとの値を使う
    rows = collections.defaultdict(list)
    for (_, _, kind), v in per_id.items():
        if len(v) >= 3:
            rows[kind].append(np.median(np.array(v[-3:]), axis=0))
    table = {}
    for kind, v in sorted(rows.items(), key=lambda kv: -len(kv[1])):
        a = np.array(v)
        q1, med, q3 = np.percentile(a[:, 0], [25, 50, 75])
        # 表に入れるのは、6 体以上あって、6 割以上が中央値の ±0.3 マスに収まる種類 (時計の探し違いが少し混ざっても外れないように)
        ok = len(v) >= 6 and float((np.abs(a[:, 0] - med) <= 0.3).mean()) >= 0.6
        print(f"{kind}: {len(v)} 体、時計の中心 − bot の足元 = {med:+.2f} マス (4 分位 {q1:+.2f}〜{q3:+.2f})、横 {np.median(a[:, 1]):+.2f} マス"
              + ("" if ok else "  ← 数が少ないか、ばらつきが大きいので表には入れない"), flush=True)
        if ok:
            table[kind] = {"rows": round(float(med), 2), "n": len(v), "q1": round(float(q1), 2), "q3": round(float(q3), 2)}
    if write:
        Path("crbot/unit_feet.json").write_text(json.dumps({
            "_about": "相手のユニットの位置の直し (行。正 = 自分側へ)。bot はどの種類も「レベル表示の下端から同じ距離」を足元としているので、"
                      "背の高い種類は実際より相手側にずれる。出現の時計の中心 (ゲームの上での位置) と比べて測った値 (tools/seg_diagnose.py enemy)。"
                      "載っていない種類は、まだ測れていない (直さない)",
            "rows": table}, ensure_ascii=False, indent=1) + "\n")
        print("crbot/unit_feet.json に書いた:", {k: v["rows"] for k, v in table.items()})


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "enemy":
    enemy(write="write" in sys.argv)      # 表に書くのは、write を付けたときだけ (値の決め方がまだ固まっていない)
