"""敵の種類を、手がかりを掛け合わせて決める。

敵の組 (同時に出た同じカードのユニット。1 体だけの組もある) ごとに、種類ごとの確からしさを持つ。
手がかりが届くたびに「その種類なら、この観測はどれくらい起こりやすいか」を掛けて更新する (実際は対数で足す)。

- 出た瞬間に届く手がかり: 見た目 (識別器)、同時に出た体数、レベル、相手のデッキ
- 数秒後に届く手がかり: 歩く速さ、動かない (建物)、飛んでいる
まだ届いていない手がかりは何も掛けないので、出た直後は見た目・体数・レベルだけで仮に決まり、
時間がたつほど絞られる。「いつ、どの情報を使うか」を決める決まりは無い。

重みは、その測定がどれくらいぶれるかで決まる (ぶれる測定は、細かい違いには効かない)。
確からしさが CONFIRM を超えた組は確定とし、以後は見た目の判定をやり直さない (自信の無い個体にだけ計算を使う)。
確定のあとでも、強く矛盾する事実が出て確からしさが REOPEN を下回れば、確定を解く。
"""
import json
import math
from pathlib import Path

from . import squads as Q

ENEMY = json.loads((Path(__file__).parent / "enemydata.json").read_text())
TYPES = [k for k in ENEMY if k != "unknown"]

CONFIRM = 0.95           # 確からしさがこれを超えたら確定
REOPEN = 0.6             # 確定のあと、これを下回ったら確定を解く
CONFIRM_AGE = 1.5        # 出てからこの秒数は、確定しない (仲間が見え切るのと、動き出すのを待つ)
ANSWER = 0.5             # 確からしさがこれ未満なら「不明」と答える
LOOK_FLOOR = 0.02        # 識別器がその種類に 0 を付けても、これだけは残す (識別器の間違いを見込む)
LOOK_FRAMES = 12         # 見た目の手がかりとして数える画面の枚数の上限 (同じ個体の連続した画面は似ているので、枚数ぶんは効かせない)
LOOK_PER_FRAME = 0.4     # 同じく、1 枚あたりの効かせ方
SPEED_SIGMA = 0.35       # 歩く速さの測定のぶれ (タイル/秒)
SPEED_SAMPLES = 4        # 速さの手がかりを使うのに必要な測定の回数
STATIC_SEC = 3.0         # これだけ動かなければ「動かない」という観測
P_STATIC = {"building": 0.95, "troop": 0.08}     # 「STATIC_SEC 動かなかった」が起こる割合 (建物 / 歩くユニットが戦って止まっている)
P_MOVED_BUILDING = 0.001  # 建物が動いて見える割合 (ほぼ無い)
P_RIVER = {"flying": 0.9, "ground": 0.02}        # 「橋以外の川の上にいた」が起こる割合
IMPOSSIBLE = 0.001       # カードの体数の決まりに合わない組み合わせ
LEVEL_MATCH, LEVEL_MISMATCH = 3.0, 0.02          # 読めたレベルが、その種類の覚えてあるレベルと同じ / 違うときの倍率
IN_DECK, OUT_OF_FULL_DECK = 2.0, 0.02            # 相手のデッキで確かめた種類 / デッキ 8 枚が埋まったあとの、それ以外の種類
DECK_SIZE = 8


class Beliefs:
    def __init__(self):
        self.groups = {}         # 組の番号 → {"type", "p", "frozen"}
        self.deck = []           # 相手のデッキで確かめた種類 (確定した順)

    def frozen_ids(self, squads):
        """確定している組に入っている個体の番号。"""
        return {i for sid, g in self.groups.items() if g["frozen"] for i in squads._members.get(sid, {}).get("ids", [])}

    def update(self, now, enemies, tracker, squads, levels):
        """enemies (追跡・レベル読み取り・組分けを済ませた敵) の "type" と "conf" (確からしさ) を書き込む。"""
        live = {u["id"]: u for u in enemies if u.get("id") is not None}
        done = set()
        for u in enemies:
            sid = squads._squad.get(u.get("id"))
            if sid is None or sid in done:
                continue
            done.add(sid)
            squad = squads._members[sid]
            ids = [i for i in squad["ids"] if i in live]
            size = len(squad["ids"])
            g = self.groups.setdefault(sid, {"type": "unknown", "p": 0.0, "frozen": False})
            lp = {t: self._prior(t) for t in TYPES}
            for t in TYPES:
                if not squads._possible(t, size):
                    lp[t] += math.log(IMPOSSIBLE)
            for i in squad["ids"]:
                votes = squads._votes.get(i) or {}
                track = tracker._tracks.get(i)
                level = live[i].get("level") if i in live else None
                self._look(lp, votes)
                if level is not None:
                    for t in TYPES:
                        known = levels.known(t)
                        if known is not None:
                            lp[t] += math.log(LEVEL_MATCH if known == level else LEVEL_MISMATCH)
                if track is not None:
                    self._motion(lp, track, now)
            top = max(lp.values())
            total = sum(math.exp(v - top) for v in lp.values())
            best = max(lp, key=lp.get)
            p = 1.0 / total
            g["type"], g["p"] = best, p
            age = now - squad["t"]
            if not g["frozen"] and p >= CONFIRM and age >= CONFIRM_AGE:
                g["frozen"] = True
                if best not in self.deck:
                    self.deck.append(best)
            elif g["frozen"] and p < REOPEN:
                g["frozen"] = False
            for i in ids:
                live[i]["type"] = best if p >= ANSWER else "unknown"
                live[i]["conf"] = round(p, 2)
                live[i]["squad"] = size

    def _prior(self, t):
        """相手のデッキからの見込み: もう確かめた種類は出やすい。8 枚が埋まったあとは、それ以外はほぼ出ない
        (ただし、デッキのカードが出す兵は別)。"""
        if t in self.deck:
            return math.log(IN_DECK)
        if len(self.deck) >= DECK_SIZE and not (Q.spawners(t) & set(self.deck)):
            return math.log(OUT_OF_FULL_DECK)
        return 0.0

    def _look(self, lp, votes):
        """見た目: 識別器の判定を足し合わせたもの (votes) から。識別器が外すことを見込んで、0 にはしない。"""
        total = sum(v for k, v in votes.items() if k != "none")
        if total <= 0:
            return
        spread = votes.get("unknown", 0.0) / total / len(TYPES)        # 「見本に無い」の分は、全部の種類に薄く配る
        k = min(total, LOOK_FRAMES) * LOOK_PER_FRAME
        for t in TYPES:
            lp[t] += k * math.log(votes.get(t, 0.0) / total + spread + LOOK_FLOOR)

    def _motion(self, lp, track, now):
        """動き: 歩く速さ、動かない、橋以外の川の上にいた。"""
        speeds = track.get("speeds") or []
        if len(speeds) >= SPEED_SAMPLES:
            v = sorted(speeds)[len(speeds) // 2]
            for t in TYPES:
                s = ENEMY[t].get("speed", 0.0)
                lp[t] += math.log(P_MOVED_BUILDING) if s == 0 else -((v - s) ** 2) / (2 * SPEED_SIGMA ** 2)
        elif now - track["born"] >= STATIC_SEC and track.get("moved", 0.0) < 0.5:
            for t in TYPES:
                lp[t] += math.log(P_STATIC["building" if ENEMY[t].get("speed", 0.0) == 0 else "troop"])
        if track.get("river", 0) > 0:
            for t in TYPES:
                lp[t] += math.log(P_RIVER["flying" if ENEMY[t].get("flying") else "ground"])
