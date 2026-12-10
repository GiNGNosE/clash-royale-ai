"""盤面の記憶: 対戦のあいだ途切れずに保つ、位置付きの盤面 (模擬戦 arena_sim をそのまま使う)。

bot は自分が何をどこに出したかを知っている。出したユニットは、画面に表示が出ていない間 (無傷の間) も、
模擬戦と同じ決まりで動かし続ける: 橋を通り、視界に入った敵に向かい、タワーの上や川の中には入らない。
画面から分かったことは、そのつど上書きする:
- 敵: 毎回、画面で読んだ位置・種類・レベル・体力に置き直す (敵は常に表示が出ているので、画面が正しい)
- 味方: 傷ついて表示が出たら、その表示を個体と結びつけて、位置と体力を画面の値に直す。
  結びつけた表示が消えたら、その個体は倒された
- 味方の体力は、表示が出ていない間は満タン (表示が出ないこと自体が、無傷の証拠)
- タワーの体力: 画面で読んだ値
こうしておくと、「いまの盤面」がいつでも 1 つあり、判断の模擬戦も、記録も、再生も、同じものから作れる。
"""
from . import arena_sim as A
from . import planner

GHOST_SEC = 5.0          # 追跡の知らせ (held / dead) が無いとき (記録から盤面を作り直す道具) だけ使う: 表示が消えた個体を、盤面に残しておく秒数
BIND_DIST = 3.0          # 表示と個体の位置がこれより離れていたら、その個体の表示ではない (位置の読み取り誤差 + 模擬戦のずれの上限、タイル)
BIND_BUILDING = 2.5      # 同じく建物
CATCH_UP = 0.8           # 位置を画面の値へ寄せる速さの上限 (歩く速さの何倍ぶんを上乗せするか)。寄せている間も、歩く速さの 2 倍は超えない
READ_ERROR = 0.6         # 位置の読み取りの誤差 (タイル)。これより小さいずれでは位置を直さない
LOOK_PULL = 4.0          # 見た目がその種類に完全に一致したとき、何タイルぶん近いものとして扱うか
RESOLVE_DIST = 6.0       # 記憶の位置を画面の表示へ置き直してよい距離の上限 (これより遠い表示は、別の物の見間違いを疑う)
HEAL_SLACK = 0.15        # 読んだ体力が記憶よりこの割合以上多ければ、読み違いとして記憶の値を保つ
REACH_SLACK = 2.0        # 歩いて行ける範囲に足す余裕 (位置の読み取り誤差、タイル)
SHIELD = 1e7             # 盤面の記憶を進める間だけタワーに足しておく体力 (記憶の中の戦いでタワーが折れないように)
MAX_STEP = 1.0           # 1 回に進める時間の上限 (秒)。画面が長く途切れたときに暴走させない
LOOK = {"bats": "bat", "skeletons": "skeleton", "goblins": "goblin", "spear_goblins": "spear_goblin"}


class World:
    def __init__(self, cards, king_level=None):
        self.cards = cards                       # bot の性能表 (自分のカードのレベル)
        self.arena = A.Arena(seed=0, king_level=king_level or planner.KING_LEVEL)
        self.now = None
        self.card_of = {}                        # 個体 (模擬戦の番号) → 出したカードの名前
        self._pending = []                       # 出したばかりで、まだ盤面に現れていないカードの名前
        self.bound = {}                          # 画面の表示の番号 → 個体 (模擬戦の番号)
        self.seen_at = {}                        # 個体 → その表示が最後に見えた時刻
        self.hp_seen = {}                        # 個体 → 表示から読んだ残り体力の割合
        self._tower_hp = {}                      # タワー → 画面で最後に読めた体力
        self.origin = {}                         # 個体 → 現れた場所と時刻 (歩いて行ける範囲の確かめに使う)
        self._owed = 0.0                         # まだ進めていない時間 (模擬戦の刻みに満たない端数)
        self.enemy = {}                          # 追跡の番号 → 記憶の中の敵の個体
        self._held, self._dead = None, set()     # 追跡がいまも覚えている表示の番号 / 倒されたと決めた表示の番号
        self.reaped = []                         # 表示が消えたことで盤面から外した個体の記録 (bot が試合の記録に書いて空にする)

    # ── 自分が出したカード ──
    def play(self, name, col, row):
        card = A.ALIASES.get(name, name)
        if card not in A.CARDS and card not in A.MIXED:
            return
        self.arena.add("own", card, col + 0.5, row + 0.5, level=self.cards[name].get("level", 9), at=self.arena.t)
        self._pending.append(name)

    def _own(self):
        return [u for u in self.arena.sides[0] if not u.tower and u.hp > 0.0]

    # ── 1 回ぶん進めて、画面で分かったことを反映する ──
    def step(self, now, enemies, own_seen, towers, held=None, dead=()):
        """now: 時刻。enemies: 画面で読んだ敵。own_seen: 画面に表示が出ている自分のユニット ("id" つき)。
        towers: 読んだタワーの体力 (読めなかったものは None)。
        held: 追跡 (EnemyTracker) がいまも覚えている自分の表示の番号 (見えているもの + 隠れているだけのもの)。
        dead: 追跡が、この回に「倒された」と決めた表示の番号 (その場でエリクサーのしぶきが上がって、戻らなかった)。"""
        self._held, self._dead = (None if held is None else set(held)), self._dead | set(dead)
        arena = self.arena
        dt = 0.0 if self.now is None else min(max(now - self.now, 0.0), MAX_STEP)
        self.now = now
        self._sync_towers(towers)
        self._sync_enemies(enemies)
        known = {u.uid for u in arena.sides[0]}
        # 記憶の中の時間は、実際に経った時間ぶんだけ進める。模擬戦は 0.1 秒刻みなので、端数は持ち越す
        # (持ち越さずに毎回 1 刻み進めると、記憶の中だけ時間が速く流れ、ユニットが速く歩くことになる)
        self._owed += dt
        standing = [t for t in arena.towers.values() if t.hp > 0.0]
        for t in standing:                        # 記憶の中の戦いでは、タワーは折れない (折れたかどうかは画面で確かめる)
            t.hp += SHIELD
        while self._owed >= arena.dt - 1e-9:
            self._owed -= arena.dt
            arena.step()
            for u in arena.sides[0]:              # いま現れた自分の個体に、出したカードの名前を付ける
                if u.uid not in known and not u.tower:
                    known.add(u.uid)
                    if u.uid not in self.card_of:
                        self.card_of[u.uid] = self._spawned_name(u)
                        self.origin[u.uid] = (u.x, u.y, arena.t)      # 現れた場所と時刻
        for t in standing:
            t.hp = max(t.hp - SHIELD, 1.0) if t.hp > SHIELD / 2 else t.hp
        self._sync_towers(None)
        # 自分のユニットの体力: 表示が出ていない間は、記憶の中の戦いで減ったぶんをそのまま信じる (敵やタワーに殴られれば
        # 減り、0 になれば倒れる)。表示が出たら、画面の値で上書きする。「見えていないから無傷」とは決めつけない:
        # 表示の見落としがあると、とっくに倒されたユニットが記憶の中にだけ残り続けてしまう
        self._dt = dt
        self._bind(now, own_seen)
        self._resolve(now, own_seen)
        self._reap(now)

    def _spawned_name(self, u):
        """現れた個体 u が、どのカードから出たものか。出したばかりのカードの中から、ユニットの種類が合うものを取る。
        合うものが無ければ、建物や死に際から出たユニット (墓石のスケルトンなど) なので、種類の名前のまま。"""
        for name in self._pending:
            card = A.ALIASES.get(name, name)
            parts = A.MIXED.get(card) or ((card, A.CARDS[card][2]),)      # 2 種類が出るカードは、どちらの種類でもそのカードのもの
            if any(A.CARDS[part][1] == u.st["cname"] for part, _ in parts):
                group = sum(1 for v in self.arena.sides[0] if self.card_of.get(v.uid) == name and v.born == u.born)
                if group + 1 >= sum(n for _, n in parts):
                    self._pending.remove(name)
                return name
        return u.name

    def _sync_towers(self, towers):
        """タワーの体力は、画面で読んだ値だけを信じる。盤面の記憶の中の戦いでタワーが削れても、画面で確かめるまでは反映しない
        (記憶の中だけでタワーが折れると、ユニットがその上を歩いてしまう)。"""
        for key, hp in (towers or {}).items():
            if hp is not None:
                self._tower_hp[key] = hp
        for key, tower in self.arena.towers.items():
            if tower.hp <= 0.0:
                continue
            hp = self._tower_hp.get(key)
            tower.hp = float(tower.maxhp if hp is None else min(hp, tower.maxhp))
            if tower.hp <= 0.0:
                self.arena._dirty = True
        if self.arena._dirty:
            self.arena._bury()
            self.arena.over = False

    def _sync_enemies(self, enemies):
        """敵を、画面で読んだものに合わせる。同じ個体 (追跡の番号が同じ) は記憶の中でも同じ個体のまま持ち続け、
        位置・種類・体力だけ画面の値にする。毎回作り直すと攻撃の構えが毎回やり直しになり、記憶の中では敵が誰も殴れない。"""
        arena = self.arena
        seen = set()
        for u in enemies:
            if u.get("eta") is not None and u["eta"] > self.now:
                continue                               # まだ現れていない敵 (飛んでいる樽の中身)
            name = planner.stand_in(u, enemies)
            if name is None:
                continue
            key = u.get("id") if u.get("id") is not None else ("v", round(u["pos"][0]), round(u["pos"][1]))
            st = A.unit_stats(A.CARDS[name][1], u.get("level", planner.ENEMY_LEVEL))
            x, y = u.get("pos") or (u["tile"][0] + 0.5, u["tile"][1] + 0.5)
            unit = self.enemy.get(key)
            if unit is not None and (unit.hp <= 0.0 or unit.st is not st):
                self._drop(unit)                       # 種類かレベルの判定が変わった: 作り直す
                unit = None
            if unit is None:
                unit = self.enemy[key] = arena._make(1, st, x, y, 0.0 if u.get("age", 9.0) >= 1.0 else st["deploy"])
            unit.x, unit.y = x, y
            if u.get("hp") is not None:
                # ゲージが読めた: その値にする。ただし体力は増えないので、記憶の値より大きく読めたときは小さいほうを取る
                # (ゲージに何かが重なって、実際より多く読めることがある)
                unit.hp = max(1.0, min(unit.maxhp * u["hp"], unit.hp if unit.hp < unit.maxhp * u["hp"] - unit.maxhp * HEAL_SLACK else unit.maxhp * u["hp"]))
            # ゲージが読めなかったとき: 満タンに戻さない。記憶の中でこちらのユニットやタワーが与えたダメージを、そのまま信じる
            # (ゲージは重なりで読めないことが多く、そのたびに満タンへ戻すと、殴り続けている敵がいつまでも減らない)
            seen.add(key)
        for key in [k for k in self.enemy if k not in seen]:
            self._drop(self.enemy.pop(key))            # 画面からいなくなった敵
        for unit in [u for u in arena.sides[1] if not u.tower and u not in self.enemy.values()]:
            self._drop(unit)                           # 記憶の中だけで生まれた敵 (建物から出た兵など) は、画面で見えるまで持たない

    def _drop(self, unit):
        arena = self.arena
        unit.hp, unit.gone = 0.0, True                 # 味方の狙いから外れるように
        for group in (arena.units, arena.sides[1], arena.layer[0], arena.layer[1], arena.everyone):
            if unit in group:
                group.remove(unit)

    def unsettled(self, own_seen):
        """own_seen ("id" つきの自分の表示) のうち、まだ生きている個体と結びついていないもの。
        見た目の判定 (識別器) が要るのは、これだけ: 結びついた表示は、その個体のものとして追い続ける
        (個体は別のカードに変わらない) ので、毎回判定し直しても何も変わらない。"""
        alive = {u.uid for u in self._own()}
        return [s for s in own_seen if self.bound.get(s.get("id")) not in alive]

    def _bind(self, now, own_seen):
        """画面に出ている自分の表示を、盤面の記憶の個体と結びつけ、位置と体力を画面の値に寄せる。

        守る原則:
        - 個体は別のカードに変わらない。表示は、最初に結びつけた個体のまま追い続ける
        - 自分のカードのレベルは分かっている。表示から読めたレベルが違う個体には結びつけない
          (レベル 9 の表示を、レベル 8 のウィザードに付けることはない)
        - ユニットは瞬間移動も急加速もしない。表示の位置が、その個体が歩いて行ける範囲を超えて離れていたら、
          それは別の個体の表示なので結びつけない。位置を直すときも、歩く速さの範囲で少しずつ寄せる
        """
        alive = {u.uid: u for u in self._own()}
        fallen = [k for k, t in self.arena.towers.items() if t.hp <= 0.0]
        taken = set(self.bound.values())
        dt = self._dt
        # 読めたレベルが、場にいる自分のどのカードのレベルとも違うなら、それは読み違い (10 を 11 と読むなど)。
        # 自分のカードのレベルは分かっているので、あり得ない値は「読めなかった」として扱う
        mine = {u.level for u in alive.values()}
        own_seen = [dict(s, level=s.get("level") if s.get("level") in mine else None) for s in own_seen]
        for s in own_seen:
            i = s.get("id")
            if i is None:
                continue
            uid = self.bound.get(i)
            if uid is not None and (uid not in alive or self._too_far(alive[uid], s)):
                # 結びつけていた個体がもういない、または歩いて行ける範囲を超えて離れた: この表示は別の個体のもの
                del self.bound[i]
                taken.discard(uid)
                uid = None
                if "scores" not in s:
                    continue                      # 見た目をまだ判定していない表示: 次の周で判定してから結びつけ直す
            if uid not in alive:
                best = None
                for u in alive.values():
                    if u.uid in taken or self._too_far(u, s):
                        continue
                    if s.get("level") is not None and u.level != s["level"]:
                        continue                  # レベルが違う: このカードの表示ではない
                    gx, gy = self._ground(s, u)
                    d = ((u.x - gx) ** 2 + (u.y - gy) ** 2) ** 0.5
                    name = self.card_of.get(u.uid, u.name)
                    d -= LOOK_PULL * (s.get("scores") or {}).get(LOOK.get(name, name), 0.0)
                    if best is None or d < best[0]:
                        best = (d, u.uid)
                if best is None:
                    continue
                uid = self.bound[i] = best[1]
                taken.add(uid)
            u = alive[uid]
            self.seen_at[uid] = now
            if not u.building:
                # 位置は、歩く速さの範囲で画面の値へ寄せる (一気に置き換えると、瞬間移動して見える)
                tx, ty = A.legal(*self._ground(s, u), u.flying or u.jumper, fallen, u.r)
                dx, dy = tx - u.x, ty - u.y
                dist = (dx * dx + dy * dy) ** 0.5
                reach = max(u.speed, 1.0) * CATCH_UP * dt
                if dist > READ_ERROR:             # 読み取りの誤差の範囲なら、模擬戦の位置のまま (細かく揺らさない)
                    k = min(1.0, reach / dist)
                    u.x, u.y = A.legal(u.x + dx * k, u.y + dy * k, u.flying or u.jumper, fallen, u.r)
            if s.get("hp") is not None:
                self.hp_seen[uid] = s["hp"]
            if uid in self.hp_seen:
                u.hp = max(1.0, u.maxhp * self.hp_seen[uid])

    def _resolve(self, now, own_seen):
        """まだどの個体とも結びついていない表示が画面にあり、記憶の中に「傷ついているのに表示と結びついていない」同じレベルの
        個体がいれば、その表示はその個体のもの (記憶の位置がずれていた)。その場所へ置き直す。
        これはユニットが動いたのではなく、bot の思い込みを画面に合わせて直しているだけ。"""
        alive = {u.uid: u for u in self._own()}
        fallen = [k for k, t in self.arena.towers.items() if t.hp <= 0.0]
        shown = set(self.bound.values())
        levels = {u.level for u in alive.values()}
        for s in own_seen:
            if s.get("id") is None or s["id"] in self.bound:
                continue
            level = s.get("level") if s.get("level") in levels else None
            # 候補は、出した場所からその表示の場所まで、歩いて行けたはずの個体だけ (瞬間移動はしない)
            cands = [u for u in alive.values() if u.uid not in shown and not u.building and (level is None or u.level == level)
                     and u.hp < u.maxhp - 1.0                                       # 記憶の中でも傷ついている個体だけ
                     and ((self._ground(s, u)[0] - u.x) ** 2 + (self._ground(s, u)[1] - u.y) ** 2) ** 0.5 <= RESOLVE_DIST
                     and self._reachable(u, self._ground(s, u))]
            if not cands:
                continue
            u = min(cands, key=lambda u: (self._ground(s, u)[0] - u.x) ** 2 + (self._ground(s, u)[1] - u.y) ** 2)
            self.bound[s["id"]] = u.uid
            shown.add(u.uid)
            self.seen_at[u.uid] = now
            u.x, u.y = A.legal(*self._ground(s, u), u.flying or u.jumper, fallen, u.r)
            if s.get("hp") is not None:
                self.hp_seen[u.uid] = s["hp"]
                u.hp = max(1.0, u.maxhp * s["hp"])

    def _reachable(self, u, pos):
        """個体 u が、現れた場所から pos まで、これまでの時間で歩いて行けたか。"""
        ox, oy, t0 = self.origin.get(u.uid, (u.x, u.y, self.arena.t))
        walked = max(u.speed, 0.5) * max(self.arena.t - t0, 0.0) + REACH_SLACK
        return ((pos[0] - ox) ** 2 + (pos[1] - oy) ** 2) ** 0.5 <= walked

    def _ground(self, s, u):
        """表示 s が個体 u のものだとしたときの、地面の位置。飛行ユニットは浮いているぶん表示が上に出るので、そのぶん手前へ直す。"""
        name = self.card_of.get(u.uid, u.name)
        return s["pos"][0], s["pos"][1] + planner.ground_shift(name if planner._card(name) else u.name)

    def _too_far(self, u, s):
        """表示 s の位置が、個体 u のいる場所から、あり得ないほど離れているか。"""
        gx, gy = self._ground(s, u)
        d = ((u.x - gx) ** 2 + (u.y - gy) ** 2) ** 0.5
        return d > (BIND_BUILDING if u.building else BIND_DIST)

    def _reap(self, now):
        """表示が消えた個体をどうするか。ユニットは突然消えたりしない。消えるのは倒されたときだけで、そのときは
        その場でエリクサーのしぶきが上がる。追跡 (EnemyTracker.deaths) がそれを見て「倒された」と決める。
        - 結びつけた表示が「倒された」と決まった → その個体は倒された (体力がいくら残っていたかは関係ない)
        - 表示が見えないだけで、追跡がまだ覚えている (隠れている) → 盤面に残す。記憶の中の戦いは続くので、殴られ続ければそこで倒れる
        - 追跡も忘れた (しぶきを見ないまま、長く出てこない) → 倒されたとみなす (しぶきの見逃し。傷ついたユニットは表示が出続けるはず)
        追跡の知らせが無いとき (記録から盤面を作り直す道具) は、GHOST_SEC 見えなければ倒されたとみなす。"""
        alive = {u.uid: u for u in self._own()}
        shown = {}
        for i, uid in self.bound.items():
            shown.setdefault(uid, []).append(i)
        for uid, t in list(self.seen_at.items()):
            if uid not in alive:
                del self.seen_at[uid]
                continue
            if t >= now:
                continue                                    # いま見えている
            ids = shown.get(uid, [])
            if any(i in self._dead for i in ids):
                gone = "burst"                              # しぶきが上がって、倒されたと決まった
            elif self._held is not None:
                gone = None if any(i in self._held for i in ids) else "forgotten"     # 追跡も忘れた
            else:
                gone = "unseen" if now - t > GHOST_SEC else None
            if gone:
                u = alive[uid]
                self.reaped.append({"card": self.card_of.get(uid, u.name), "why": gone, "unseen": round(now - t, 2),
                                    "hp": round(u.hp / u.maxhp, 2), "pos": [round(u.x, 1), round(u.y, 1)]})
                alive[uid].hp = 0.0
                self.arena._dirty = True
                del self.seen_at[uid]
        if self._held is not None:                          # 追跡が忘れた番号は、もう使われない
            self.bound = {i: uid for i, uid in self.bound.items() if i in self._held}
            self._dead &= self._held
        if self.arena._dirty:
            self.arena._bury()
            self.arena.over = False

    # ── 取り出し ──
    def enemy_hp(self):
        """敵の個体 (追跡の番号) ごとの、残り体力の割合の見積もり: ゲージが読めたときはその値、読めない間は
        記憶の中でこちらが与えたダメージを引いた値。"""
        return {k: round(max(u.hp, 0.0) / u.maxhp, 2) for k, u in self.enemy.items() if not isinstance(k, tuple)}

    def own_units(self):
        """いま盤面にいる自分のユニットと建物: [{"uid", "card", "name", "col", "row", "hp" (割合), "seen" (表示で確かめたか)}, ...]。"""
        return [{"uid": u.uid, "card": self.card_of.get(u.uid, u.name), "name": u.name, "col": round(u.x, 2), "row": round(u.y, 2),
                 "hp": round(u.hp / u.maxhp, 2), "level": u.level, "seen": u.uid in self.seen_at}
                for u in self._own()]
