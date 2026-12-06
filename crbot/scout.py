"""見分けられない敵ユニットを、対戦中に記録する。

種類が "unknown" のまま見え続けた敵について、写真 (ユニットの切り出しと、同じ場所の背景) と、
画面から測れる性質 (足の速さ、飛んでいるか、動かない建物か、どこに現れたか) を残す。
試合が終わったら、見た目の似たもの同士をまとめて「新しいコマを検知しました」と知らせる。

写真は unknown_units/<試合の時刻>/ に、要約は同じフォルダの summary.json に入る。
名前を付けて見本に足すのは tools/unit_samples.py (人が写真を見て決める)。
"""
import json
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .units import color_signature, unit_crop

FOLDER = Path("unknown_units")
AUDIT_FOLDER = Path("audit_units")
AUDIT_AT = 22                # 種類が分かった状態でこの回数見えた時点の写真を、検査用に残す (出現の時計が消えたあと)
CHANGED_PER_MATCH = 12       # 判定が途中で入れ替わった個体の写真を、1 試合で残す枚数の上限
AUDIT_PER_TYPE = 3           # 1 試合で、種類ごとに残す枚数の上限
SHOT_AT = (18, 35, 60)       # 同じ個体を、不明のまま見た回数がこの値になったときに写真を撮る (1 体につき最大 3 枚。出現の時計が消える約 1 秒後から)
GROUP_DIST = 0.05            # 見た目の特徴の距離がこれ未満なら同じ種類とみなしてまとめる
MIN_SEEN = 3                 # これより少ない回数しか見えなかった個体は、ちらつきとして捨てる
STILL_SEC, STILL_MOVE = 4.0, 0.5     # これだけの時間ほとんど動かなければ建物とみなす
BRIDGE_COLS = ((2, 5), (13, 16))     # 橋のある列。川の上でこれ以外の列にいたら飛んでいる
RIVER_ROWS = (15.0, 17.0)


def _over_river(pos):
    col, row = pos
    return RIVER_ROWS[0] <= row < RIVER_ROWS[1] and not any(a <= col < b for a, b in BRIDGE_COLS)


class Scout:
    def __init__(self, folder=None):
        self.folder = Path(folder) if folder else FOLDER / time.strftime("%Y%m%d-%H%M%S")
        self.tracks = {}
        self.confident = {}      # 個体の番号 → 種類が分かった状態で見えた回数
        self.audited = {}        # 種類 → この試合で検査用に残した枚数
        self.first = {}          # 個体の番号 → (最初に自信を持って答えた種類, そのときの写真)
        self.changed = 0         # 判定が入れ替わった個体の写真を、この試合で残した枚数

    def observe(self, now, enemies, full_frame, background):
        """今の画面の敵 (EnemyTracker.update の結果) を見て、不明な個体を記録する。"""
        for u in enemies:
            i = u.get("id")
            if i is None:
                continue
            if u.get("type") != "unknown":
                if i in self.tracks:
                    self.tracks[i]["became"] = u["type"]     # 後から種類が分かった個体は、新しいコマではない
                self._audit(i, u, full_frame, background)
                continue
            t = self.tracks.setdefault(i, {"first": now, "seen": 0, "pos": [], "speed": [], "feats": [], "shots": []})
            t["seen"] += 1
            t["last"] = now
            t["pos"].append([round(float(v), 2) for v in u["pos"]])
            vel = u.get("vel")
            if vel:
                t["speed"].append(float((vel[0] ** 2 + vel[1] ** 2) ** 0.5))
            if t["seen"] in SHOT_AT:
                crop = unit_crop(full_frame, u.get("bx", u["x"]), u["y"])
                bg = background.crop(u.get("bx", u["x"]), u["y"]) if background else None
                if crop is None or bg is None:
                    continue
                self.folder.mkdir(parents=True, exist_ok=True)
                path = self.folder / f"{i:04d}_{len(t['shots'])}.png"
                Image.fromarray(np.hstack([crop, bg])).save(path)     # 左がユニット、右が同じ場所の背景
                t["shots"].append(path.name)
                t["feats"].append(color_signature(crop, bg))

    def _audit(self, i, u, full_frame, background):
        """自信を持って種類を答えた個体の写真も、種類ごとに少しだけ残す (audit_units/<試合>/<種類>_<番号>.png)。
        「自信はあるのに間違っている」判定は、不明として記録されないので、こうして抜き取って人が確かめる。"""
        n = self.confident.get(i, 0) + 1
        self.confident[i] = n
        kind = u["type"]
        # 判定が途中で入れ替わった個体: 最初に自信を持って答えたときの写真を、あとで人に確かめてもらえるよう残す
        first = self.first.get(i)
        if first is None:
            if n == AUDIT_AT:
                crop = unit_crop(full_frame, u.get("bx", u["x"]), u["y"])
                bg = background.crop(u.get("bx", u["x"]), u["y"]) if background else None
                if crop is not None and bg is not None:
                    self.first[i] = (kind, np.hstack([crop, bg]))
        elif first[0] != kind and first[1] is not None and self.changed < CHANGED_PER_MATCH:
            folder = AUDIT_FOLDER / self.folder.name
            folder.mkdir(parents=True, exist_ok=True)
            Image.fromarray(first[1]).save(folder / f"changed_{first[0]}_{i:04d}.png")
            self.first[i] = (kind, None)
            self.changed += 1
        if n != AUDIT_AT or self.audited.get(kind, 0) >= AUDIT_PER_TYPE:
            return
        crop = unit_crop(full_frame, u.get("bx", u["x"]), u["y"])
        bg = background.crop(u.get("bx", u["x"]), u["y"]) if background else None
        if crop is None or bg is None:
            return
        folder = AUDIT_FOLDER / self.folder.name
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.hstack([crop, bg])).save(folder / f"{kind}_{i:04d}.png")
        self.audited[kind] = self.audited.get(kind, 0) + 1

    def _traits(self, t):
        pos = np.array(t["pos"])
        moved = float(np.abs(pos - pos[0]).max()) if len(pos) else 0.0
        still = t["last"] - t["first"] >= STILL_SEC and moved < STILL_MOVE
        speeds = sorted(s for s in t["speed"] if s > 0.2)
        return {
            "building": bool(still),
            "flying": bool(any(_over_river(p) for p in t["pos"])),
            "speed": round(speeds[len(speeds) // 2], 2) if speeds and not still else 0.0,
            "first_tile": [int(pos[0][0]), int(pos[0][1])] if len(pos) else None,
            "seconds": round(t["last"] - t["first"], 1),
        }

    def finish(self):
        """試合の終わりに呼ぶ。似た見た目ごとにまとめ、summary.json を書いて、知らせる文を返す (無ければ None)。"""
        tracks = {i: t for i, t in self.tracks.items()
                  if t["seen"] >= MIN_SEEN and t["feats"] and "became" not in t}
        if not tracks:
            return None
        groups = []          # [{"center": 特徴の平均, "ids": [...]}]
        for i, t in tracks.items():
            feat = np.mean(t["feats"], axis=0)
            dist = [float(((g["center"] - feat) ** 2).sum()) for g in groups]
            if dist and min(dist) < GROUP_DIST:
                g = groups[int(np.argmin(dist))]
                g["ids"].append(i)
                g["center"] = np.mean([np.mean(tracks[j]["feats"], axis=0) for j in g["ids"]], axis=0)
            else:
                groups.append({"center": feat, "ids": [i]})
        groups.sort(key=lambda g: -len(g["ids"]))
        summary, lines = [], []
        for n, g in enumerate(groups, 1):
            traits = [self._traits(tracks[i]) for i in g["ids"]]
            speeds = sorted(t["speed"] for t in traits if t["speed"])
            info = {
                "group": n, "count": len(g["ids"]),
                "building": sum(t["building"] for t in traits) * 2 > len(traits),
                "flying": any(t["flying"] for t in traits),
                "speed": speeds[len(speeds) // 2] if speeds else 0.0,
                "photos": [s for i in g["ids"] for s in tracks[i]["shots"]],
                "individuals": {str(i): self._traits(tracks[i]) for i in g["ids"]},
            }
            summary.append(info)
            kind = "建物 (動かない)" if info["building"] else ("飛行" if info["flying"] else "地上")
            speed = "" if info["building"] else f"、速さ 約 {info['speed']:.1f} タイル/秒"
            lines.append(f"  グループ {n}: {info['count']} 体、{kind}{speed}、写真 {info['photos'][0]} ほか {len(info['photos']) - 1} 枚")
        (self.folder / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")
        total = sum(g["count"] for g in summary)
        return "\n".join([f"見分けられないコマを検知しました: {len(summary)} グループ ({total} 体)。写真は {self.folder}/"] + lines)


LOOKS_FOLDER = Path("looks")
BELIEF_FOLDER = Path("snaps")


class Looks:
    """種類がまだ確定していない個体の切り出しを、細かい間隔で残す (looks/<試合>/<個体の番号>_<秒>.png)。

    判定器が迷っている画面こそ、識別器の見本として足りていない画面。画面まるごとの保存 (1 秒に 1 枚) では 1 体あたり
    10 枚ほどしか取れないが、確定するまでの間だけ切り出しを残せば、何倍も集まる。確定した個体はもう残さない。
    同じ材料から、証拠の重み (belief.py) も学習する (tools/fit_belief.py)。
    保存は別スレッドで行う (判断の周回を止めない)。"""

    GAP = 0.1            # 同じ個体を残す間隔 (秒)。これより短い間隔の画面は、ほとんど同じ絵
    PER_TRACK = 80       # 1 体につき残す枚数の上限
    PER_MATCH = 6000     # 1 試合で残す枚数の上限

    def __init__(self, match):
        import queue
        import threading
        self.folder = LOOKS_FOLDER / match
        self.match = match
        self._last, self._count, self._total = {}, {}, 0
        self._queue = queue.Queue()
        self._thread = threading.Thread(target=self._work, daemon=True)
        self._thread.start()

    def add(self, t, uid, pair):
        crop, bg = pair
        if crop is None or bg is None or self._total >= self.PER_MATCH:
            return
        if t - self._last.get(uid, -9.0) < self.GAP or self._count.get(uid, 0) >= self.PER_TRACK:
            return
        self._last[uid] = t
        self._count[uid] = self._count.get(uid, 0) + 1
        self._total += 1
        self._queue.put((self.folder / f"{uid:04d}_{t:07.2f}.png", np.hstack([crop, bg])))

    def _work(self):
        while True:
            item = self._queue.get()
            if item is None:
                return
            path, image = item
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(image).save(path)
            except OSError:
                pass

    def finish(self, beliefs, start):
        """試合の終わりに呼ぶ: 書き残しを片付け、組ごとの記録 (現れた時刻、bot の答え、途中の証拠) を残す。
        正解が分かったとき (ビューアの訂正、名前付け) に、この記録から重みを学習する。"""
        import pickle
        self._queue.put(None)
        self._thread.join(timeout=10.0)
        records = []
        for sid, rec in getattr(beliefs, "records", {}).items():
            r = dict(rec)
            r["squad"], r["ids"], r["t"] = sid, list(rec["ids"]), round(rec["t"] - start, 2)
            records.append(r)
        if not records:
            return
        BELIEF_FOLDER.mkdir(exist_ok=True)
        with open(BELIEF_FOLDER / f"{self.match}.belief.pkl", "wb") as f:
            pickle.dump({"match": self.match, "types": list(__import__("crbot.belief_new", fromlist=["TYPES"]).TYPES),
                         "records": records}, f)
        if self.folder.exists():
            (self.folder / "tracks.json").write_text(json.dumps(
                [{"squad": r["squad"], "ids": r["ids"], "t": r["t"], "pos": r["pos"], "final": r["final"],
                  "frozen_at": r.get("frozen_at")} for r in records], ensure_ascii=False) + "\n")
