"""同じカードから同時に出た敵を 1 つの組として扱い、組の全員を同じ種類に決める。

密集した群れは 1 体ずつの見た目では見分けにくい (重なり、エフェクト)。一方、ゲームの決まりから分かることがある:
- 1 枚のカードから出たユニットは、同じ瞬間に現れ、レベルが同じで、種類も同じ
- 1 枚で同時に出る体数には上限がある (ガーゴイルは最大 6、スケルトンは部隊の 15)
そこで、ほぼ同時に現れた同じレベルの敵を組にまとめ、
- 組の人数より少ない体数しか出せない種類は候補から外す (9 体同時に現れたならガーゴイルではあり得ない)
- 残った候補の中で、組の全員の判定を足し合わせて一番確からしい種類に全員をそろえる
"""
import json
from pathlib import Path

BORN_GAP = 0.8          # 現れた時刻の差がこれ以内なら、同時に出たとみなす (秒)
NEAR = 6.0              # 同じ組とみなす、現れた場所の近さ (タイル)
LINE_ROWS = 1.5         # 横一列に出るカード (親衛隊) 用: 現れた行の差がこれ以内なら、離れていても同じ組
MIN_SQUAD = 2
IGNORE = {"unknown", "none"}

_MAX = None


def max_count(kind):
    """種類 kind が 1 枚で同時に出うる最大の体数。"""
    global _MAX
    if _MAX is None:
        data = json.loads((Path(__file__).parent / "enemydata.json").read_text())
        _MAX = {k: v.get("max_count", v.get("count", 1)) for k, v in data.items()}
    return _MAX.get(kind, 1)


class Squads:
    def __init__(self):
        self._born = {}          # 個体の番号 → (現れた時刻, 現れた場所)
        self._squad = {}         # 個体の番号 → 組の番号
        self._members = {}       # 組の番号 → {"ids": [...], "level": レベル (まだ読めていなければ None), "t": 時刻}
        self._level = {}         # 個体の番号 → 読めたレベル
        self._votes = {}         # 個体の番号 → 種類ごとの判定の合計 (追跡器からの写し)
        self._next = 1

    def update(self, now, enemies, tracker):
        """enemies (追跡とレベル読み取りを済ませた敵) の "type" を、組でそろえた種類に書き換える。"""
        for u in enemies:
            i = u.get("id")
            if i is None or i in self._born:
                continue
            self._born[i] = (now - u.get("age", 0.0), tuple(u["pos"]))
            self._join(i, u)
        live = {u["id"]: u for u in enemies if u.get("id") is not None}
        for i, u in live.items():
            if u.get("level") is not None:
                self._level[i] = u["level"]
            track = tracker._tracks.get(i)
            if track:                             # 追跡が切れたあとも組の判定に使えるよう、判定を写しておく
                self._votes[i] = dict(track["votes"])
        for squad in self._members.values():
            # 同時に現れても、レベルが違えば別のカード: レベルごとに分ける (まだ読めていない個体は、一番多いレベルの側へ)
            parts = {}
            for i in squad["ids"]:
                parts.setdefault(self._level.get(i), []).append(i)
            unread = parts.pop(None, [])
            if parts:
                max(parts.values(), key=len).extend(unread)
            else:
                parts = {None: unread}
            for ids in parts.values():
                size = len(ids)                   # 組の人数は、これまでに見えた延べ数 (倒された分も含む)
                seen = [i for i in ids if i in live]
                if size < MIN_SQUAD or not seen:
                    continue
                pool = {}
                for i in ids:
                    for kind, score in self._votes.get(i, {}).items():
                        if kind not in IGNORE and max_count(kind) >= size:
                            pool[kind] = pool.get(kind, 0.0) + score
                if not pool:
                    continue
                kind = max(pool, key=pool.get)
                for i in seen:
                    live[i]["type"] = kind
                    live[i]["squad"] = size
        for sid in [s for s, q in self._members.items() if now - q["t"] > 60.0 and not any(i in live for i in q["ids"])]:
            for i in self._members.pop(sid)["ids"]:
                self._born.pop(i, None)
                self._squad.pop(i, None)
                self._level.pop(i, None)
                self._votes.pop(i, None)

    def _join(self, i, u):
        t, pos = self._born[i]
        level = u.get("level")
        for sid, squad in self._members.items():
            if abs(squad["t"] - t) > BORN_GAP:
                continue
            near = any(((self._born[j][1][0] - pos[0]) ** 2 + (self._born[j][1][1] - pos[1]) ** 2) ** 0.5 <= NEAR
                       or abs(self._born[j][1][1] - pos[1]) <= LINE_ROWS for j in squad["ids"] if j in self._born)
            if near:
                squad["ids"].append(i)
                self._squad[i] = sid
                return
        self._members[self._next] = {"ids": [i], "level": level, "t": t}
        self._squad[i] = self._next
        self._next += 1
