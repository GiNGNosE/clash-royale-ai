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

LOST_SEC = 1.5           # 結びつけた表示がこれだけ見えなければ、その個体は倒された
DYING_HP = 0.5           # 表示が消えたとき、最後に読めた体力がこの割合以下なら、倒されたとみなす
GHOST_SEC = 5.0          # 体力が残っていたのに表示が消えた個体を、盤面に残しておく秒数
BIND_DIST = 3.0          # 表示と個体の位置がこれより離れていたら、その個体の表示ではない (位置の読み取り誤差 + 模擬戦のずれの上限、タイル)
BIND_BUILDING = 2.5      # 同じく建物
CATCH_UP = 0.8           # 位置を画面の値へ寄せる速さの上限 (歩く速さの何倍ぶんを上乗せするか)。寄せている間も、歩く速さの 2 倍は超えない
READ_ERROR = 0.6         # 位置の読み取りの誤差 (タイル)。これより小さいずれでは位置を直さない
LOOK_PULL = 4.0          # 見た目がその種類に完全に一致したとき、何タイルぶん近いものとして扱うか
CONTRADICT_SEC = 6.0     # 「記憶の中では殴られているのに、画面に傷ついた表示が無い」がこれだけ続いたら、記憶を直す (表示の見落としがあるので長めに待つ)
HIT_GAP = 1.5            # 殴られた間隔がこれ以内なら「殴られ続けている」とみなす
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
        self._hurt = {}                          # 個体 → 表示が出ていないのに、記憶の中で殴られ続けている秒数
        self._hit_at = {}                        # 個体 → 記憶の中で最後に殴られた時刻

    # ── 自分が出したカード ──
    def play(self, name, col, row):
        card = A.ALIASES.get(name, name)
        if card not in A.CARDS:
            return
        self.arena.add("own", card, col + 0.5, row + 0.5, level=self.cards[name].get("level", 9), at=self.arena.t)
        self._pending.append(name)

    def _own(self):
        return [u for u in self.arena.sides[0] if not u.tower and u.hp > 0.0]

    # ── 1 回ぶん進めて、画面で分かったことを反映する ──
    def step(self, now, enemies, own_seen, towers):
        """now: 時刻。enemies: 画面で読んだ敵。own_seen: 画面に表示が出ている自分のユニット ("id" つき)。
        towers: 読んだタワーの体力 (読めなかったものは None)。"""
        arena = self.arena
        dt = 0.0 if self.now is None else min(max(now - self.now, 0.0), MAX_STEP)
        self.now = now
        self._sync_towers(towers)
        self._replace_enemies(enemies)
        known = {u.uid for u in arena.sides[0]}
        end = arena.t + dt
        standing = [t for t in arena.towers.values() if t.hp > 0.0]
        for t in standing:                        # 記憶の中の戦いでは、タワーは折れない (折れたかどうかは画面で確かめる)
            t.hp += SHIELD
        while arena.t < end - 1e-9:
            arena.step()
            for u in arena.sides[0]:              # いま現れた自分の個体に、出したカードの名前を付ける
                if u.uid not in known and not u.tower:
                    known.add(u.uid)
                    if u.uid not in self.card_of:
                        self.card_of[u.uid] = self._spawned_name(u)
        for t in standing:
            t.hp = max(t.hp - SHIELD, 1.0) if t.hp > SHIELD / 2 else t.hp
        self._sync_towers(None)
        # 表示が出ていない自分のユニットは無傷のはず。なのに盤面の記憶の中では殴られ続けているなら、記憶のほうが間違っている
        # (本当に殴られていれば、傷ついて表示が出る)。その食い違いが CONTRADICT_SEC 続いたら、画面を信じて直す
        shown = set(self.bound.values())
        for u in self._own():
            if u.decay or u.uid in shown:
                self._hurt.pop(u.uid, None)
                continue
            if u.hp < u.maxhp - 1.0:
                self._hit_at[u.uid] = now                 # 記憶の中で、いま殴られた
            if now - self._hit_at.get(u.uid, -99.0) <= HIT_GAP:
                self._hurt[u.uid] = self._hurt.get(u.uid, 0.0) + dt      # 殴られ続けている時間
            else:
                self._hurt.pop(u.uid, None)
            if u.uid not in self.hp_seen:
                u.hp = u.maxhp
        self._dt = dt
        self._bind(now, own_seen)
        self._resolve(now, own_seen)
        self._reap(now)

    def _spawned_name(self, u):
        """現れた個体 u が、どのカードから出たものか。出したばかりのカードの中から、ユニットの種類が合うものを取る。
        合うものが無ければ、建物や死に際から出たユニット (墓石のスケルトンなど) なので、種類の名前のまま。"""
        for name in self._pending:
            card = A.ALIASES.get(name, name)
            if A.CARDS[card][1] == u.st["cname"]:
                group = sum(1 for v in self.arena.sides[0] if self.card_of.get(v.uid) == name and v.born == u.born)
                if group + 1 >= A.CARDS[card][2]:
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

    def _replace_enemies(self, enemies):
        """敵は毎回、画面で読んだものに置き直す。"""
        arena = self.arena
        for u in [u for u in arena.sides[1] if not u.tower]:
            u.hp, u.gone = 0.0, True                   # 味方の狙いから外れるように
            for group in (arena.units, arena.sides[1], arena.layer[0], arena.layer[1], arena.everyone):
                if u in group:
                    group.remove(u)
        for u in enemies:
            if u.get("eta") is not None and u["eta"] > self.now:
                continue                               # まだ現れていない敵 (飛んでいる樽の中身)
            name = planner.stand_in(u, enemies)
            if name is None:
                continue
            st = A.unit_stats(A.CARDS[name][1], u.get("level", planner.ENEMY_LEVEL))
            x, y = u.get("pos") or (u["tile"][0] + 0.5, u["tile"][1] + 0.5)
            unit = arena._make(1, st, x, y, 0.0 if u.get("age", 9.0) >= 1.0 else st["deploy"])
            if u.get("hp") is not None:
                unit.hp = max(1.0, unit.maxhp * u["hp"])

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
            if uid in alive and self._too_far(alive[uid], s):
                del self.bound[i]                 # 歩いて行ける範囲を超えて離れた: この表示は別の個体のものだった
                taken.discard(uid)
                uid = None
            if uid not in alive:
                best = None
                for u in alive.values():
                    if u.uid in taken or self._too_far(u, s):
                        continue
                    if s.get("level") is not None and u.level != s["level"]:
                        continue                  # レベルが違う: このカードの表示ではない
                    d = ((u.x - s["pos"][0]) ** 2 + (u.y - s["pos"][1]) ** 2) ** 0.5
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
                tx, ty = A.legal(s["pos"][0], s["pos"][1], u.flying or u.jumper, fallen, u.r)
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
        """盤面の記憶と画面の食い違いを直す: 記憶の中では殴られ続けているのに、画面には傷ついた表示が出ていない個体。
        - 画面に、まだどの個体とも結びついていない同じレベルの表示があれば、それがこの個体 (記憶の位置がずれていた)。
          その場所へ置き直す。これはユニットが動いたのではなく、bot の思い込みを直しているだけ
        - そういう表示がどこにも無ければ、この個体はもう倒されている (倒される前の表示を見逃した)
        こうしないと、とっくに倒されたジャイアントが、記憶の中でだけ敵タワーを殴り続けることになる。"""
        alive = {u.uid: u for u in self._own()}
        fallen = [k for k, t in self.arena.towers.items() if t.hp <= 0.0]
        free = [s for s in own_seen if s.get("id") is not None and s["id"] not in self.bound]
        for uid, sec in list(self._hurt.items()):
            u = alive.get(uid)
            if u is None:
                del self._hurt[uid]
                continue
            if sec < CONTRADICT_SEC:
                continue
            del self._hurt[uid]
            mine = {v.level for v in alive.values()}
            match = [s for s in free if s.get("level") == u.level or s.get("level") not in mine]
            if match:
                s = min(match, key=lambda s: (s["pos"][0] - u.x) ** 2 + (s["pos"][1] - u.y) ** 2)
                free.remove(s)
                self.bound[s["id"]] = uid
                self.seen_at[uid] = now
                u.x, u.y = A.legal(s["pos"][0], s["pos"][1], u.flying or u.jumper, fallen, u.r)
                if s.get("hp") is not None:
                    self.hp_seen[uid] = s["hp"]
            else:
                u.hp = 0.0
                self.arena._dirty = True
        if self.arena._dirty:
            self.arena._bury()
            self.arena.over = False

    def _too_far(self, u, s):
        """表示 s の位置が、個体 u のいる場所から、あり得ないほど離れているか。"""
        d = ((u.x - s["pos"][0]) ** 2 + (u.y - s["pos"][1]) ** 2) ** 0.5
        return d > (BIND_BUILDING if u.building else BIND_DIST)

    def _reap(self, now):
        alive = {u.uid: u for u in self._own()}
        # 表示が消えた個体: 倒されたとみなすのは、そうなる理由があるときだけ (ユニットは突然消えたりしない)。
        # - 最後に読めた体力が少なかった → 倒された
        # - 体力が十分あったのに表示が消えた → ほかのユニットに隠れて読めないだけかもしれないので、しばらく盤面に残す。
        #   傷ついたユニットは表示が出続けるはずなので、GHOST_SEC たっても出てこなければ、倒されたとみなす
        for uid, t in list(self.seen_at.items()):
            if uid not in alive:
                del self.seen_at[uid]
                continue
            gone_for = now - t
            if gone_for <= LOST_SEC:
                continue
            if self.hp_seen.get(uid, 1.0) <= DYING_HP or gone_for > GHOST_SEC:
                alive[uid].hp = 0.0
                self.arena._dirty = True
                del self.seen_at[uid]
        if self.arena._dirty:
            self.arena._bury()
            self.arena.over = False

    # ── 取り出し ──
    def own_units(self):
        """いま盤面にいる自分のユニットと建物: [{"uid", "card", "name", "col", "row", "hp" (割合), "seen" (表示で確かめたか)}, ...]。"""
        return [{"uid": u.uid, "card": self.card_of.get(u.uid, u.name), "name": u.name, "col": round(u.x, 2), "row": round(u.y, 2),
                 "hp": round(u.hp / u.maxhp, 2), "level": u.level, "seen": u.uid in self.seen_at}
                for u in self._own()]
