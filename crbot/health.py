"""個体ごとの体力の記録。画面 1 枚ずつの読み取りを、同じ個体の流れとしてつなぐ。

画面 1 枚だけの読み取りは、殴られて光っている途中や、他の表示が重なったときに外れる。人は前の画面からの続きで見ている
ので迷わない。ここでも同じ決まりで読む:
- 体力は個体のもの。追跡の番号 (EnemyTracker の "id") ごとに覚えて、読めない画面では前の値のまま
- ゲージの長さは種類で決まっていて変わらない。右端が背景や重なりで違う長さに読めても、覚えてある長さで体力を出す
- 値が変わったとみなすのは、同じ値が続けて読めたときだけ (1 枚だけ違う値は、光っている途中の読み違い)
- 体力が下がったら「攻撃を受けた」。その時刻と量を残す (次の攻撃で倒れるかどうかの見込みに使う)
- ユニットは無傷で生まれる。ゲージが出た状態で急に現れた表示は、新しいユニットではなく、少し前に見失った個体の続き
  (同じ側・同じ長さのゲージ・体力が増えていない・歩いて届く距離)。記録を引き継ぐ
"""

SAME = 0.04            # 読むたびのぶれ (実測 ±0.02)。これ以内の差は同じ値
BAR_SAME = 8           # ゲージの長さのぶれ (px、実測 2〜3)。これを超えて違えば別の個体のゲージ
CONFIRM = 2            # 新しい値は、この枚数続けて読めたら採る
FIRST_CONFIRM = 4      # ゲージが出たとみなすのは、同じ長さ・同じ値がこの枚数続けて読めたら
RISE_CONFIRM = 6       # 体力は増えない (回復を除く)。増えた値は、この枚数続いたときだけ採る (それまでの値が読み違いだった)
LOST_KEEP = 6.0        # 見失った個体の記録を、続きが現れるのを待って残しておく秒数
REACH_SPEED = 3.5      # 見失っている間に動ける速さの上限 (タイル / 秒)
REACH_SLACK = 1.0      # 位置の読み取り誤差 (タイル)


class Health:
    def __init__(self):
        self.units = {}        # (側, 追跡の番号) → 記録
        self.lost = []         # 見失った個体の記録 (続きが現れたら引き継ぐ)
        self.joined = 0        # 見失った個体の続きとしてつないだ回数
        self.gone = []         # 続きが現れなかった個体の記録 (試合のあとで数えるために残す)

    def update(self, now, side, units, readings):
        """units: 追跡ずみの表示 ("id", "pos", "bar")。readings: 同じ並びで、この画面で読んだゲージ (levels.read_gauge の値。読めなければ None)。
        各表示に "hp" (流れで決めた体力。ゲージがまだ出ていなければ付けない) を書き込む。"""
        seen = set()
        for u, raw in zip(units, readings):
            if u.get("fresh"):
                continue                              # まだ個体と決まっていない表示 (EnemyTracker が見え続けるのを待っている)
            key = (side, u["id"])
            seen.add(key)
            rec = self.units.get(key)
            if rec is None:
                back = [r for r in self.lost if r["key"] == key]      # 隠れていた個体が、同じ番号で戻ってきた
                if back:
                    rec = self.units[key] = back[0]
                    self.lost.remove(rec)
                else:
                    rec = self.units[key] = self._born(now, side, u, raw)
                    rec["key"] = key
            rec["hidden"] += rec.pop("unseen", 0)     # 見えなかった画面は、また見えたときに「隠れていた」と分かる
            self._observe(rec, now, u, raw)
            if rec["hp"] is not None:
                u["hp"] = round(rec["hp"], 2)
        for rec in [r for k, r in self.units.items() if k[0] == side and k not in seen] + [r for r in self.lost if r["side"] == side]:
            if rec["hp"] is not None:
                rec["unseen"] = rec.get("unseen", 0) + 1
        for key in [k for k in self.units if k[0] == side and k not in seen]:
            rec = self.units[key]
            if now - rec["seen"] > 1.0:               # 追跡が忘れる時間 (EnemyTracker.LOST_SEC) を過ぎた
                self.lost.append(self.units.pop(key))
        self.gone += [r for r in self.lost if now - r["seen"] > LOST_KEEP]
        self.lost = [r for r in self.lost if now - r["seen"] <= LOST_KEEP]

    def died(self, side, tid, when):
        """追跡が「倒された」と決めた個体。記録を閉じる (あとから現れた表示の続きにはしない)。"""
        key = (side, tid)
        rec = self.units.pop(key, None) or next((r for r in self.lost if r.get("key") == key), None)
        if rec is None:
            return
        if rec in self.lost:
            self.lost.remove(rec)
        rec["died"] = when
        rec.pop("unseen", None)                       # 倒されたあとの画面は「隠れていた」ではない
        self.gone.append(rec)

    def _born(self, now, side, u, raw):
        if u.get("bar"):
            # ゲージが出た状態で現れた: 見失った個体の続きを探す
            best = None
            for r in self.lost:
                if r["side"] != side or r["len"] is None or abs(r["len"] - u["bar"]) > BAR_SAME:
                    continue
                if raw is not None and r["hp"] is not None and min(raw[0] / r["len"], 1.0) > r["hp"] + SAME:
                    continue
                d = max(abs(u["pos"][0] - r["pos"][0]), abs(u["pos"][1] - r["pos"][1]))
                if d <= REACH_SPEED * (now - r["seen"]) + REACH_SLACK and (best is None or d < best[0]):
                    best = (d, r)
            if best is not None:
                self.lost.remove(best[1])
                self.joined += 1
                best[1]["gaps"].append((best[1]["seen"], now))
                return best[1]
        return {"side": side, "born": now, "seen": now, "pos": list(u["pos"]), "len": None, "hp": None, "since": None,
                "cand": None, "lens": {}, "hits": [], "gaps": [], "frames": 0, "gauge_frames": 0, "read": 0,
                "no_bar": 0, "other_bar": 0, "lone": 0, "rises": 0, "series": [], "hidden": 0}

    def _observe(self, rec, now, u, gauge):
        """gauge: この画面で読めたゲージ (残っている分の長さ px, 全体の長さ px)。読めなければ None。"""
        rec["seen"], rec["pos"] = now, list(u["pos"])
        rec["frames"] += 1
        if rec["hp"] is not None:
            rec["gauge_frames"] += 1
        if gauge is None:
            if rec["hp"] is not None:
                rec["no_bar"] += 1
            return
        fill, length = gauge
        if rec["hp"] is None and length is None:
            return                                    # 初めてのゲージは、右端まで見えているものだけ
        if rec["hp"] is None:
            # 初めてゲージが読めた。同じ長さ・同じ値が続けて読めてから、ゲージが出たとみなす (背景や隣の表示がゲージに
            # 見えるのは 1〜2 枚だけ。本物のゲージは出たら消えない)
            raw, c = fill / length, rec["cand"]
            if c is not None and abs(raw - c[0]) <= SAME and abs(length - c[3]) <= BAR_SAME:
                rec["cand"] = (raw, c[1], c[2] + 1, length)
                if c[2] + 1 >= FIRST_CONFIRM:
                    rec["len"], rec["hp"], rec["since"], rec["cand"] = length, raw, c[1], None
                    rec["hits"].append((c[1], round(1.0 - raw, 3)))      # 無傷からここまで減った (何発ぶんかは分からない)
                    rec["series"].append((c[1], raw))
                    rec["gauge_frames"] += 1
                    rec["read"] += 1
            else:
                rec["cand"] = (raw, now, 1, length)
            return
        # ゲージの長さは変わらない。右端は背景や重なりで長くも短くも読めるので、覚えてある長さと、残っている分の長さから
        # 体力を出す。残っている分が、覚えてある長さより長く読めたら、重なった別のゲージまで読んでいるので使わない
        if fill > rec["len"] + 3:
            rec["other_bar"] += 1
            return
        raw = min(fill / rec["len"], 1.0)
        rec["read"] += 1
        if abs(raw - rec["hp"]) <= SAME:
            rec["cand"] = None
            return
        c = rec["cand"]
        if c is not None and abs(raw - c[0]) <= SAME:
            c = rec["cand"] = (raw, c[1], c[2] + 1, length)
        else:
            if c is not None and c[2] == 1:
                rec["lone"] += 1                      # 1 枚だけ違う値だった
            c = rec["cand"] = (raw, now, 1, length)
        need = CONFIRM if raw < rec["hp"] else RISE_CONFIRM
        if c[2] >= need:
            if raw < rec["hp"]:
                rec["hits"].append((c[1], round(rec["hp"] - raw, 3)))
            else:
                rec["rises"] += 1
            rec["hp"], rec["since"], rec["cand"] = raw, c[1], None
            rec["series"].append((c[1], raw))

    def all(self):
        return list(self.units.values()) + self.lost + self.gone
