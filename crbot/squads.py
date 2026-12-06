"""同じカードから同時に出た敵を 1 つの組として扱う (組の全員が同じ種類。種類そのものは belief.py が決める)。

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
SETTLE_SEC = 1.0        # 現れてからこの秒数は、組の人数がまだ固まっていないとみなす
IGNORE = {"unknown", "none"}

_MAX = None


def max_count(kind):
    """種類 kind が 1 枚で同時に出うる最大の体数。"""
    global _MAX
    if _MAX is None:
        data = json.loads((Path(__file__).parent / "enemydata.json").read_text())
        _MAX = {k: v.get("max_count", v.get("count", 1)) for k, v in data.items()}
    return _MAX.get(kind, 1)


_RULES = None


def _rules():
    """ゲームのデータから: 種類ごとの「カードで出るときの最小の体数」と「その種類を 1 体ずつ出す元 (建物や、倒れると出すユニット)」。
    例: バーバリアンはカードなら必ず 5 体。1 体だけ現れるのは、攻城バーバリアンが壊れたときか、バーバリアンの小屋から。"""
    global _RULES
    if _RULES is None:
        from . import arena_sim as A
        data = json.loads((Path(__file__).parent.parent / "data" / "cards_stats.json").read_text())
        least, source = {}, {}
        for t in data["troop"]:
            if t.get("summon_character"):
                least.setdefault(t["summon_character"], []).append(int(t.get("summon_number") or 1))
            if t.get("summon_character_second"):
                least.setdefault(t["summon_character_second"], []).append(int(t.get("summon_character_second_count") or 1))
        for group in ("characters", "building"):
            for c in data[group]:
                for key in ("spawn_character", "death_spawn_character"):
                    if c.get(key):
                        source.setdefault(c[key], set()).add(A._NAME_OF.get(c.get("name"), c.get("name")))
        _RULES = ({k: min(v) for k, v in least.items()}, source, A)
    return _RULES


def min_group(kind):
    """種類 kind がカードで出るときの、最小の体数 (データに無ければ 1)。"""
    least, _, A = _rules()
    card = A.ALIASES.get(kind, kind)
    return least.get(A.CARDS[card][1], 1) if card in A.CARDS else 1


def is_card(kind):
    """種類 kind が、カードとして手札から出せるものか (小屋や、倒れたユニットからしか出ない兵は False)。"""
    _, _, A = _rules()
    return A.ALIASES.get(kind, kind) in A.CARDS


def spawners(kind):
    """種類 kind を 1 体ずつ出しうる元の種類 (建物や、倒れると出すユニット) の名前の集まり。"""
    _, source, A = _rules()
    card = A.ALIASES.get(kind, kind)
    return source.get(A.CARDS[card][1], set()) if card in A.CARDS else set()


class Squads:
    def __init__(self):
        self._born = {}          # 個体の番号 → (現れた時刻, 現れた場所)
        self._squad = {}         # 個体の番号 → 組の番号
        self._members = {}       # 組の番号 → {"ids": [...], "level": レベル (まだ読めていなければ None), "t": 時刻}
        self._level = {}         # 個体の番号 → 読めたレベル
        self._votes = {}         # 個体の番号 → 種類ごとの判定の合計 (追跡器からの写し)
        self._types = set()      # この試合で見た敵の種類 (兵を出す元がいるかの判定に使う)
        self._next = 1

    def update(self, now, enemies, tracker):
        """enemies (追跡とレベル読み取りを済ませた敵) を組に分ける。種類は決めない (belief.py が、組ごとに決める)。"""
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
            if track:                             # 追跡が切れたあとも組の判定に使えるよう、見た目の証拠を写しておく
                self._votes[i] = (dict(track.get("ev") or {}), dict(track.get("evw") or {}))
        for sid in [s for s, q in self._members.items() if now - q["t"] > 60.0 and not any(i in live for i in q["ids"])]:
            for i in self._members.pop(sid)["ids"]:
                self._born.pop(i, None)
                self._squad.pop(i, None)
                self._level.pop(i, None)
                self._votes.pop(i, None)

    def split(self, i):
        """個体 i を、今の組から外して 1 体だけの組にする (同時に近くへ出た、別のカードのユニットだと分かったとき)。"""
        sid = self._squad.get(i)
        if sid is None or len(self._members[sid]["ids"]) < 2:
            return sid
        old = self._members[sid]
        old["ids"].remove(i)
        self._members[self._next] = {"ids": [i], "level": self._level.get(i), "t": old["t"]}
        self._squad[i] = self._next
        self._next += 1
        return self._next - 1

    def _possible(self, kind, size):
        """同時に現れた size 体の組が、種類 kind であり得るか (カードの体数の決まりから)。
        - 1 枚で出る最大の体数より多ければ、あり得ない
        - カードで出る最小の体数の半分にも満たなければ、あり得ない (5 体で出るはずのババが 1 体だけ、など)。
          ただし、その種類を 1 体ずつ出す元 (小屋、ネクロマンサー、攻城バーバリアンなど) をこの試合で見ていれば、あり得る"""
        if max_count(kind) < size:
            return False
        least = min_group(kind)
        if size * 2 >= least:
            return True
        return bool(spawners(kind) & self._types)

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
