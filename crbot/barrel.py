"""飛んでくるゴブリンバレル (樽ゴブ) を見つけて、「着地するとそこにゴブリンが出る」ことを先に知らせる。

樽にはレベル表示が無いので、ユニットの検出 (units.find_units) には掛からない。そこで
- 背景 (何もいないときの絵) と違っていて、木の色をした、樽くらいの大きさのかたまりを探す
- それがユニットにはあり得ない速さで自陣へ向かっていれば樽とみなす (歩くユニットは速くても 2 タイル/秒、
  樽はゲームのデータで約 6.7 タイル/秒)
樽と分かったら、敵キングタワーから樽を通る線にいちばん近い自分のタワーを着地点とし、
着地の時刻 (飛ぶ距離 ÷ 樽の速さ) を付けたゴブリン 3 体を「これから現れる敵」として返す。
守るかどうか・何で守るかは、ほかの敵と同じく模擬戦が決める (planner は着地の時刻にゴブリンを置く)。
"""
import json
from pathlib import Path

import numpy as np

from .controller import tile_xy
from .units import ARENA_Y0, FG_DIFF, pixel_to_pos

RIVER_PX = tile_xy(0, 16)[1]    # 川の位置 (実画面の y)。樽を探すのは、これより上 (敵陣) だけ
COARSE = 2                  # 探すときに、背景の絵 (半分の解像度) からさらに何分の 1 に縮めるか
WINDOW = 48                 # 樽を探す窓の一辺 (半分の解像度の px)。樽の見た目の大きさ
FILL_MIN = 0.4              # 窓の中の「背景と違う木の色」の割合がこれ以上なら樽の候補 (実測: 樽 0.5〜0.57、ほか 0.28 以下)
TRACK_SEC = 1.0             # 候補を覚えておく秒数
MIN_SPAN = 0.15             # 速さを測るのに必要な、最初と最後の候補の時間差 (秒)
HANDOVER_DIST = 3.5         # 着地点からこの距離の中に本物の敵が見えたら、仮のゴブリンを消す (タイル)
HANDOVER_EARLY = 0.5        # 着地の見込みより少し早くても、本物が見えたら切り替える (秒)
LINGER_SEC = 0.5            # 着地してゴブリンが動き出したあと、本物が見つかるまで仮のゴブリンを残す秒数
ENEMY_KING = (9.0, 3.0)
OWN_TARGETS = {"own_left": (3.5, 25.5), "own_right": (14.5, 25.5), "own_king": (9.0, 29.0)}


def _spell():
    """ゲームのデータから: 樽の速さ (タイル/秒)、出てくる体数、着地してから動き出すまでの秒数。"""
    data = json.loads((Path(__file__).parent.parent / "data" / "cards_stats.json").read_text())
    p = next(p for p in data["projectile"] if p.get("name") == "GoblinBarrelSpell")
    return p["speed"] / 60.0, p["spawn_character_count"], p["spawn_character_deploy_time"] / 1000.0


try:
    SPEED, COUNT, WAKE_SEC = _spell()
except Exception:                                   # データが無いときの値 (同じデータからの写し)
    SPEED, COUNT, WAKE_SEC = 400 / 60.0, 3, 1.1
STEPS = 3                   # 樽とみなすのに必要な、続けて見えた回数
MAX_SPEED = SPEED * 4       # 弧を描いて飛ぶので見かけの速さは揺れる。これを超える動きは別の物への飛び移り
MIN_SPEED = SPEED / 2       # これより速く自陣へ向かっていれば樽 (ユニットの最高速との中間)


def find(full_frame, background):
    """画面の中でいちばん樽らしい場所を (割合, x, y) で返す (実画面座標)。背景がまだ無ければ None。

    探すのは敵陣 (川より上) だけ、解像度は 4 分の 1。樽は必ず敵のキングタワーから飛んでくるので、敵陣を飛んでいる
    1 秒あまりの間に見つかれば十分で、自陣まで毎回探す必要はない。全体を半分の解像度で探していたときと比べて、
    樽が写っている画面での値は同じ (0.53〜0.65)、所要時間は 6.1 ms → 0.8 ms、樽ではない物を拾う割合も減った。"""
    if background is None or background.image is None:
        return None
    a = full_frame[ARENA_Y0:RIVER_PX:2 * COARSE, ::2 * COARSE].astype(np.int16)
    g = background.image[:(RIVER_PX - ARENA_Y0) // 2:COARSE, ::COARSE]
    g = g[:a.shape[0], :a.shape[1]]
    a = a[:g.shape[0], :g.shape[1]]
    r, gg, b = a[..., 0], a[..., 1], a[..., 2]
    wood = (r > 110) & (r < 230) & (r - b > 45) & (gg - b > 10) & (r - gg > 15)
    if not wood.any():
        return None
    moved = np.abs(a - g).sum(2) > 3 * FG_DIFF // 2
    m = (wood & moved).astype(np.int32)
    w = WINDOW // COARSE
    if m.shape[0] <= w or m.shape[1] <= w:
        return None
    ii = np.zeros((m.shape[0] + 1, m.shape[1] + 1), np.int32)
    ii[1:, 1:] = m.cumsum(0).cumsum(1)
    s = ii[w:, w:] - ii[:-w, w:] - ii[w:, :-w] + ii[:-w, :-w]
    y, x = np.unravel_index(int(s.argmax()), s.shape)
    return float(s[y, x]) / (w * w), (x + w // 2) * 2 * COARSE, (y + w // 2) * 2 * COARSE + ARENA_Y0


def _landing(pos, towers):
    """敵キングタワーから pos を通る線に、いちばん近い自分のタワー (残っているもの) の位置。"""
    dx, dy = pos[0] - ENEMY_KING[0], pos[1] - ENEMY_KING[1]
    norm = (dx * dx + dy * dy) ** 0.5 or 1.0
    best = None
    for key, (tx, ty) in OWN_TARGETS.items():
        if towers.get(key) == 0:
            continue
        off = abs(dx * (ty - ENEMY_KING[1]) - dy * (tx - ENEMY_KING[0])) / norm
        if best is None or off < best[0]:
            best = (off, (tx, ty))
    return best[1] if best else OWN_TARGETS["own_king"]


class BarrelWatch:
    def __init__(self):
        self._seen = []             # [(時刻, (col, row)), ...] 樽の候補
        self._incoming = None       # {"at": 着地してゴブリンが動き出す時刻, "pos": 着地点}
        self.events = []            # 検知の記録 (あとで試合の記録に書く)

    def _run(self):
        """覚えている候補の最後の STEPS 個が、樽の飛び方 (毎回、樽の速さで自陣へ進む) になっていればそれを返す。
        爆発やタワーなど、木の色でも動かないもの・ばらばらに現れるものは、ここで外れる。"""
        run = self._seen[-STEPS:]
        if len(run) < STEPS or run[-1][0] - run[0][0] < MIN_SPAN:
            return None
        for (t0, p0), (t1, p1) in zip(run, run[1:]):
            v = (p1[1] - p0[1]) / max(t1 - t0, 0.01)
            if not MIN_SPEED <= v <= MAX_SPEED or abs(p1[0] - p0[0]) > abs(p1[1] - p0[1]):
                return None
        return run

    def update(self, now, full_frame, background, towers, enemies=()):
        """今の画面を見て、これから現れるゴブリン (仮の敵) の一覧を返す。樽が無ければ空。"""
        # もう樽を見つけて着地を待っている間は、探さない (同じ樽を探し直しても何も変わらない)
        hit = find(full_frame, background) if self._incoming is None else None
        self._seen = [s for s in self._seen if now - s[0] <= TRACK_SEC]
        if hit and hit[0] >= FILL_MIN:
            self._seen.append((now, pixel_to_pos(hit[1], hit[2])))
            run = self._run()
            if run and self._incoming is None:
                target = _landing(run[-1][1], towers)
                flight = ((target[0] - ENEMY_KING[0]) ** 2 + (target[1] - ENEMY_KING[1]) ** 2) ** 0.5 / SPEED
                self._incoming = {"at": run[0][0] + flight + WAKE_SEC, "pos": target}
                self.events.append({"t": now, "target": list(target), "lands_in": round(self._incoming["at"] - WAKE_SEC - now, 2)})
                print(f"樽を検知: 着地点 {target}、ゴブリンが動き出すまで {self._incoming['at'] - now:.1f} 秒")
        inc = self._incoming
        if inc is None:
            return []
        # 着地して本物のゴブリンが画面に見え始めたら、仮のゴブリンは役目を終える (両方を数えると、敵が倍いることになる)
        if now >= inc["at"] - WAKE_SEC - HANDOVER_EARLY and any(
                ((u["pos"][0] - inc["pos"][0]) ** 2 + (u["pos"][1] - inc["pos"][1]) ** 2) ** 0.5 <= HANDOVER_DIST
                for u in enemies if u.get("pos")):
            self._incoming = None
            return []
        if now > inc["at"] + LINGER_SEC:
            self._incoming = None
            return []
        col, row = inc["pos"]
        return [{"side": "enemy", "type": "goblin", "raw_type": "goblin", "virtual": True,
                 "pos": [col + dx, row - 1.0], "tile": [int(col + dx), int(row - 1.0)],
                 "eta": inc["at"] - WAKE_SEC, "age": 1.0}       # eta は着地の時刻 (動き出すまでの間は模擬戦が足す)
                for dx in ([-0.6, 0.0, 0.6] * COUNT)[:COUNT]]
