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
BIND_DIST = 5.0          # 新しく出た表示を、盤面の記憶の個体と結びつける距離の上限 (タイル)
LOOK_PULL = 4.0          # 見た目がその種類に完全に一致したとき、何タイルぶん近いものとして扱うか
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
        while arena.t < end - 1e-9:
            arena.step()
            for u in arena.sides[0]:              # いま現れた自分の個体に、出したカードの名前を付ける
                if u.uid not in known and not u.tower:
                    known.add(u.uid)
                    if u.uid not in self.card_of:
                        self.card_of[u.uid] = self._spawned_name(u)
        for u in self._own():                     # 表示が出ていない自分のユニットは無傷
            if u.uid not in self.hp_seen and not u.decay:
                u.hp = u.maxhp
        self._bind(now, own_seen)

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
        for key, hp in (towers or {}).items():
            tower = self.arena.towers.get(key)
            if tower is None or hp is None or tower.hp <= 0.0:
                continue
            tower.hp = float(min(hp, tower.maxhp))
            if hp <= 0:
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
        """画面に出ている自分の表示を、盤面の記憶の個体と結びつけ、位置と体力を画面の値に直す。
        同じ表示は、最初に結びつけた個体のまま追い続ける (毎回近さで選び直すと、隣のユニットと入れ替わる)。"""
        alive = {u.uid: u for u in self._own()}
        fallen = [k for k, t in self.arena.towers.items() if t.hp <= 0.0]
        taken = set(self.bound.values())
        for s in own_seen:
            i = s.get("id")
            if i is None:
                continue
            uid = self.bound.get(i)
            if uid not in alive:
                # 新しい表示: まだどの表示とも結びついていない個体の中から、近くて見た目の合うものを選ぶ
                best = None
                for u in alive.values():
                    if u.uid in taken:
                        continue
                    d = ((u.x - s["pos"][0]) ** 2 + (u.y - s["pos"][1]) ** 2) ** 0.5
                    if d > BIND_DIST:
                        continue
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
                u.x, u.y = A.legal(s["pos"][0], s["pos"][1], u.flying or u.jumper, fallen, u.r)
            if s.get("hp") is not None:
                self.hp_seen[uid] = s["hp"]
            if uid in self.hp_seen:
                u.hp = max(1.0, u.maxhp * self.hp_seen[uid])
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
