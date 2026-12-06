"""敵の種類を、証拠ごとの重みを掛けて足し合わせて決める。確信したら、そこで計算をやめる。

敵の組 (同時に出た同じカードのユニット。1 体だけの組もある) ごとに、種類ごとの点数を持つ:

    点数(種類) = Σ 重み[証拠] × 証拠[証拠](種類)        確からしさ = 点数の softmax

証拠は「その種類なら、この観測はどれくらい起こりやすいか」の対数。重みは、正解の分かっている個体から学習する
(tools/fit_belief.py。ビューアで付けた訂正も同じ学習に入る)。どの証拠をどれだけ信用するかを手で決めない:
当てにならない証拠は重みが 0 に近づき、当てになる証拠は大きくなる。

証拠は 5 つ:
- look     見た目 (識別器の答えの対数の合計)。強く言い切った 1 枚は大きく、迷った 1 枚はほとんど動かさない。
           1 枚が強く言い切っていれば、ほかの弱い反対を押し切る (多数決ではない)
- look_ov  見た目のうち、真下に別のユニットが重なっていたときのもの (写り込みで当てになりにくいので、重みを別に持つ)
- cycle    相手の手札の回り方。カードは出すと山の後ろへ行き、ほかの 4 枚を出すまで戻らない。だから
           「もう確かめたカードのうち、手札に戻っているはずのもの」を優先して疑う。手札 4 枚がすべて分かっているなら、
           ほぼその中から探す。見落とした呪文などで数え方がずれる分は、実測した割合で残してある
- level    読めたレベル。その種類のレベルがもう分かっていれば、合う・合わないが証拠になる。数字が何度も同じに
           読めているほど強く、1 回しか読めていない・読みが割れているなら弱い
- motion   動き (歩く速さ、動かない、川の上を飛んだ)。出てから数秒たたないと届かない。届く前に確信できれば使わない

止め方 (逐次判定): 新しい証拠が届くたびに点数を出し直し、確からしさが CONFIRM を超えたら確定して、その組の見た目の
判定もこの計算もやめる。確定は見直さない。届いていない証拠は待たない: 見た目 1 枚で言い切れるなら 1 枚で決まる。
"""
import json
import math
from pathlib import Path

import numpy as np

from . import squads_new as Q

ENEMY = json.loads((Path(__file__).parent / "enemydata.json").read_text())


def _types():
    """答えの候補: 識別器が見分けられる種類 ("none" = コマではない、を含む)。識別器が知らない新しいコマは、どの候補にも
    強い証拠が付かないので「不明」のまま残る (無理にどれかへ寄せない)。"""
    from . import units
    names = list(units.CLASSES) or [k for k in ENEMY if k != "unknown"]
    return names if "none" in names else names + ["none"]


TYPES = _types()
INDEX = {t: i for i, t in enumerate(TYPES)}
NONE = INDEX["none"]
SOURCES = ("look", "look_ov", "cycle", "level", "motion")
LEARNED = Path(__file__).parent.parent / "learned.json"

ANSWER = 0.5             # 確からしさがこれ未満なら「不明」と答える
LOOK_GAP = 0.06          # 確定していない個体の見た目を判定し直す間隔 (秒)
SLOW_GAP = 0.5           # 見え方の上限まで見ても確定しない個体を、見直す間隔 (秒)
SNAP_AT = (1, 2, 3, 5, 8, 13, 21, 34)    # 学習用に、見た目をこの回数判定した時点の証拠を残す
DECK_SIZE, HAND_SIZE = 8, 4
MAX_LEVEL = 16
LEVEL_READS = 2          # レベルの証拠として数える読みの回数の上限 (同じ表示を読み直しても、同じ読み違いを繰り返すだけ)
SPEED_SIGMA = 0.35       # 歩く速さの測定のぶれ (タイル/秒)
SPEED_SAMPLES = 4        # 速さの手がかりを使うのに必要な測定の回数
STATIC_SEC = 3.0         # これだけ動かなければ「動かない」という観測
P_STATIC = {"building": 0.95, "troop": 0.08}     # 「STATIC_SEC 動かなかった」が起こる割合 (建物 / 歩くユニットが戦って止まっている)
P_MOVED_BUILDING = 0.001  # 建物が動いて見える割合 (ほぼ無い)
P_RIVER = {"flying": 0.9, "ground": 0.02}        # 「橋以外の川の上にいた」が起こる割合
IMPOSSIBLE = 0.001       # カードの体数の決まりに合わない組み合わせ (ゲームの決まりなので、重みは付けない)

# 学習する値の、学習前の初期値 (learned.json の "belief" があれば、そちらを使う)
DEFAULT = {
    # 証拠ごとの重み。tools/fit_belief.py fit の結果 (正解を付けた 180 組、4 試合)
    "w": {"look": 1.43, "look_ov": 1.46, "cycle": 0.6, "level": 0.32, "motion": 0.24},
    # 確からしさがこれを超えたら確定。「確定のうち正解が 95% 以上」を、学習に使っていない試合で満たす、いちばん低い値を
    # fit が選ぶ (直近の学習では、0.95 で正解 93%、0.98 で 93〜95%、0.99 で 95〜98%)
    "confirm": 0.99,
    "looks_max": 4.0,        # 1 体の見た目から得られる「独立した見え方」の枚数の上限。同じ個体は何度見ても似た絵で、識別器は
                             # 同じ向きに外し続ける。上限を超えた分は、平均をならすだけで、確信は増やさない。
                             # 1 秒に 1 枚の画面では 3 以上で差が出ず、値はまだ絞れていない (2 にすると確定の正解率が落ちる)
    "tau": 0.3,              # 続けて見た画面が「別の 1 枚」と数えられるまでの秒数 (units.EnemyTracker.observe_look)。まだ測っていない
    "level_read": 0.92,      # レベルの数字を 1 回読んだとき、合っている割合 (実測: 98 体・948 回の読みのうち、その個体の多数派と同じ読みが 92%)
    # 相手が次に出すカードの出やすさ。「手札に戻っているはずの、確かめ済みのカード」1 枚を 1 としたときの比。
    # tools/fit_belief.py cycle の結果 (リプレイ 8 本、出したカード 147 回。うち 36 回は呪文などで bot には見えない)
    "cycle": {"queue": [0.016, 0.049, 0.127, 0.83],   # 直前に出したカード (新しい順)。本来は山にいて出せないが、見えない呪文の分だけ
                                                       # 数えがずれる。4 枚前のカードは、もう手札に戻っていることが多い
              "new": 0.06,                             # まだ見ていないカード (中身の分からない手札 1 枚につき)
              "new_full": 0.05,                        # 8 枚 (または手札 4 枚) を確かめたあとの、それ以外。まだ測っていない
              "none": 0.1},                            # 見つけた表示が、コマではない割合。まだ測っていない
}
_PARAMS = None

SPEED = np.array([ENEMY.get(t, {}).get("speed", 0.0) for t in TYPES])
STILL = SPEED == 0                                                         # 建物と「コマではない」(飾りは動かない)
FLYING = np.array([bool(ENEMY.get(t, {}).get("flying")) for t in TYPES])


def params(reload=False):
    """学習した値 (無い項目は初期値)。"""
    global _PARAMS
    if _PARAMS is None or reload:
        saved = json.loads(LEARNED.read_text()).get("belief", {}) if LEARNED.exists() else {}
        _PARAMS = {k: ({**v, **saved.get(k, {})} if isinstance(v, dict) else saved.get(k, v)) for k, v in DEFAULT.items()}
    return _PARAMS


def weights():
    w = params()["w"]
    return np.array([w[s] for s in SOURCES])


def cycle_vector(plays, born):
    """相手の手札の回り方からの見込み (対数)。plays = [(時刻, 種類), ...] は確かめた「カードを出した」記録、
    born は、いま判定している組が現れた時刻。"""
    par = params()["cycle"]
    deck = list(dict.fromkeys(k for _, k in plays))                 # 確かめたカード
    recent = []                                                       # 直前に出したカード (新しい順)。まだ山にいるはず
    for t, k in sorted(plays, reverse=True):
        if t < born - 1e-6 and k not in recent:
            recent.append(k)
            if len(recent) == HAND_SIZE:
                break
    hand = [k for k in deck if k not in recent]                      # 手札に戻っているはずのカード
    w = np.zeros(len(TYPES))
    for k in hand:
        w[INDEX[k]] = 1.0
    for rank, k in enumerate(recent):
        w[INDEX[k]] = par["queue"][rank]
    for i, k in enumerate(TYPES):                                    # デッキのカードが出す兵 (小屋のゴブリンなど) は、いつでも現れる
        if w[i] < 1.0 and k != "none" and Q.spawners(k) & set(deck):
            w[i] = 1.0
    unseen = [i for i, k in enumerate(TYPES) if k != "none" and w[i] == 0.0]
    slots = max(HAND_SIZE - len(hand), 0) if len(deck) < DECK_SIZE else 0     # 中身の分からない手札の枚数
    if unseen:
        w[unseen] = max(par["new"] * slots, par["new_full"]) / len(unseen)
    w = w / w.sum() * (1.0 - par["none"])
    w[NONE] = par["none"]
    return np.log(w)


def level_vector(reads, known):
    """レベルの読み reads = {読めた数字: 回数} からの証拠 (対数)。known = {種類: 分かっているレベル}。
    レベルの分かっている種類は「合う・合わない」で差が付く。分かっていない種類は、この相手のほかのカードのレベルの
    散らばりから見込む。読みの回数が少ない・割れているほど、証拠は弱い。"""
    out = np.zeros(len(TYPES))
    total = sum(reads.values())
    if total <= 0:
        return out
    r = params()["level_read"]
    scale = min(total, LEVEL_READS) / total
    prior = np.ones(MAX_LEVEL + 1)                                   # この相手のカードのレベルの散らばり (分かった分 + 1 ずつ)
    for lv in known.values():
        prior[lv] += 1.0
    prior /= prior.sum()

    def given(k):                                                    # その種類のレベルが k のとき、この読みになる確からしさ (対数)
        return scale * sum(n * math.log(r if lv == k else (1.0 - r) / MAX_LEVEL) for lv, n in reads.items())

    per_level = np.array([given(k) for k in range(MAX_LEVEL + 1)])
    top = per_level.max()
    unknown = top + math.log(float((prior * np.exp(per_level - top)).sum()))
    for i, t in enumerate(TYPES):
        out[i] = per_level[known[t]] if t in known else unknown
    out[NONE] = unknown
    return out


def motion_vector(track, now):
    """動きからの証拠 (対数): 歩く速さ、動かない、橋以外の川の上にいた。"""
    out = np.zeros(len(TYPES))
    speeds = track.get("speeds") or []
    if len(speeds) >= SPEED_SAMPLES:
        v = sorted(speeds)[len(speeds) // 2]
        out += np.where(STILL, math.log(P_MOVED_BUILDING), -((v - SPEED) ** 2) / (2 * SPEED_SIGMA ** 2))
    elif now - track["born"] >= STATIC_SEC and track.get("moved", 0.0) < 0.5:
        out += np.where(STILL, math.log(P_STATIC["building"]), math.log(P_STATIC["troop"]))
    if track.get("river", 0) > 0:
        out += np.where(FLYING, math.log(P_RIVER["flying"]), math.log(P_RIVER["ground"]))
    return out


def judge(evidence, w=None):
    """証拠 {名前: 種類ごとの値} から (いちばん確からしい種類の番号, その確からしさ)。"""
    w = weights() if w is None else w
    score = np.zeros(len(TYPES))
    for k, s in enumerate(SOURCES):
        if s in evidence:
            score = score + w[k] * evidence[s]
    score = score + evidence.get("rule", 0.0)
    score = score - score.max()
    p = np.exp(score)
    best = int(p.argmax())
    return best, float(p[best] / p.sum())


class Beliefs:
    def __init__(self):
        self.groups = {}         # 組の番号 → {"type", "p", "frozen"}
        self.none = {}           # 個体の番号 → 「コマではない」と確定したか (True) / そう見えているだけか (False)
        self.plays = []          # 確かめた「カードを出した」記録 [(現れた時刻, 種類), ...]
        self.deck = []           # 相手のデッキで確かめた種類 (確かめた順)
        self.records = {}        # 組の番号 → 学習用の記録 (現れた時刻・場所、途中の証拠、最後の答え)

    def wants_look(self, now, u, tracker, squads):
        """個体 u の見た目を、今回判定するか: まだ確定していなくて、前に見てから LOOK_GAP たっているとき。"""
        i = u.get("id")
        if self.none.get(i):
            return False
        g = self.groups.get(squads._squad.get(i))
        if g is not None and g["frozen"]:
            return False
        track = tracker._tracks.get(i)
        if track is None:
            return False
        # 見え方の上限まで見た個体は、間隔をあけて見る (続けて見ても確信は増えない。向きや姿勢が変わるのを待つ)
        full = sum(track["evw"].values()) >= params()["looks_max"]
        return now - track.get("looked", -9.0) >= (SLOW_GAP if full else LOOK_GAP)

    def update(self, now, enemies, tracker, squads, levels):
        """enemies (追跡・レベル読み取り・組分けを済ませた敵) の "type" と "conf" (確からしさ) を書き込む。
        「コマではない」と判定した個体は "type" が "none" になる (呼ぶ側で外す)。"""
        live = {u["id"]: u for u in enemies if u.get("id") is not None}
        done = set()
        confirm = params()["confirm"]
        for u in enemies:
            sid = squads._squad.get(u.get("id"))
            if sid is None or sid in done:
                continue
            done.add(sid)
            squad = squads._members[sid]
            g = self.groups.setdefault(sid, {"type": "unknown", "p": 0.0, "frozen": False, "looks": -1, "size": 1})
            if not g["frozen"]:
                looks = sum(tracker._tracks[i]["looks"] for i in squad["ids"] if i in tracker._tracks)
                if looks != g["looks"] or now - g.get("at", -9.0) >= 0.5:      # 新しい証拠が無ければ、出し直さない
                    g["looks"], g["at"] = looks, now
                    self._judge_squad(now, sid, squad, g, tracker, squads, levels, confirm)
            for i in squad["ids"]:
                if i not in live:
                    continue
                if i in self.none:
                    live[i]["type"], live[i]["conf"] = "none", 1.0
                else:
                    live[i]["type"] = g["type"] if g["p"] >= ANSWER else "unknown"
                    live[i]["conf"] = round(g["p"], 2)
                live[i]["squad"] = g["size"]

    def _judge_squad(self, now, sid, squad, g, tracker, squads, levels, confirm):
        """組の種類を出し直す。二段で決める:
        1. 個体ごとに「コマか、コマではないか」。同時に現れた表示の中には、エフェクトや飾りの見間違いが混ざる。
           それを組の証拠に足すと、本物のユニットまで巻き込まれるので、先に個体ごとに外す
        2. 残った個体の証拠を足し合わせて、組 (= 1 枚のカード) の種類を決める"""
        cycle = cycle_vector(self.plays, squad["t"])
        own, reads = {}, {}
        for i in squad["ids"]:
            if self.none.get(i):
                continue
            look, weight = squads._votes.get(i) or ({}, {})
            # 見た目の証拠は「平均の見え方 × 枚数 (上限つき)」。弱い答えが同じ向きに何十枚も積もって、確信に化けないように
            cap = params()["looks_max"]
            ev = {k: np.asarray(v) * min(1.0, cap / max(weight.get(k, 1.0), 1e-6)) for k, v in look.items()}
            track = tracker._tracks.get(i)
            if track is not None:
                ev["motion"] = motion_vector(track, now)
            if not look:
                continue
            best, p = judge({**ev, "cycle": cycle})
            if best == NONE and p >= ANSWER:
                # 「コマではない」は、動かないことを確かめてから確定する (本物のユニットを見えないことにする間違いは重い)
                born = track["born"] if track is not None else squad["t"]
                self.none[i] = p >= confirm and now - born >= STATIC_SEC
                continue
            self.none.pop(i, None)
            own[i] = (ev, best, p)
        if not own:
            return
        known = {t: levels.known(t) for t in self.deck}
        known = {t: lv for t, lv in known.items() if lv is not None}
        while True:
            size = g["size"] = len(own)
            evidence = {}
            for i, (ev, _, _) in own.items():
                for k, v in ev.items():
                    evidence[k] = v if k not in evidence else evidence[k] + v
                for lv, n in (levels._votes.get(i) or {}).items():
                    reads[lv] = reads.get(lv, 0) + n
            evidence["cycle"] = cycle
            evidence["level"] = level_vector(reads, known)
            rule = np.array([0.0 if squads._possible(t, size) else math.log(IMPOSSIBLE) for t in TYPES])
            rule[NONE] = -1e9                                     # ここまで残った個体はコマ
            evidence["rule"] = rule
            best, p = judge(evidence)
            # 組は 1 枚のカード。個体だけを見て「別の種類」とはっきり言える個体は、同時に近くへ出た別のカードなので、
            # 組から外す (ジャイアントのすぐ後ろに出たネクロマンサーなど)。外したら、残りで出し直す
            odd = [i for i, (_, b, q) in own.items() if b != best and q >= ANSWER]
            if not odd or len(own) < 2:
                break
            for i in odd[:len(own) - 1]:
                squads.split(i)
                del own[i]
            reads = {}
        g["type"], g["p"] = TYPES[best], p
        self._record(sid, squad, squads, now, g, evidence)
        if p >= confirm:
            g["frozen"] = True
            self.records[sid]["final"], self.records[sid]["frozen_at"] = TYPES[best], round(now - squad["t"], 2)
            self._confirmed(squad, size, TYPES[best], squads)

    def _confirmed(self, squad, size, kind, squads):
        squads._types.add(kind)
        # カードを出した記録に足す。小屋や倒れたユニットから出た兵 (カードの体数に満たない) は、出したカードではない
        if Q.is_card(kind) and size * 2 >= Q.min_group(kind):
            self.plays.append((squad["t"], kind))
            self.plays.sort()
            if kind not in self.deck:
                self.deck.append(kind)

    def _record(self, sid, squad, squads, now, g, evidence):
        """学習用の記録: 見た目を SNAP_AT 回判定した時点ごとの証拠。正解が分かれば (ビューアの訂正など)、重みの学習に使う。"""
        rec = self.records.setdefault(sid, {"t": round(squad["t"], 2), "ids": squad["ids"], "snaps": [], "final": None,
                                            "pos": [round(v, 1) for v in squads._born[squad["ids"][0]][1]]})
        seen = {s["looks"] for s in rec["snaps"]}
        due = max((n for n in SNAP_AT if n <= g["looks"]), default=None)
        if due is not None and due not in seen:
            rec["snaps"].append({"looks": due, "age": round(now - squad["t"], 2),
                                 "ev": {k: np.asarray(v, np.float32) for k, v in evidence.items()}})
        rec["final"] = g["type"] if g["p"] >= ANSWER else "unknown"
