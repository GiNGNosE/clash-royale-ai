"""ユニットのレベル表示 (色つきの四角の中の数字) を読む。

模擬戦は相手のレベルで体力と攻撃力を決めるので、仮の値ではなく画面の数字を使いたい。
数字は見本と重ねて比べるのではなく、形の性質で読む (ずれや大きさの違いに強い):
- 穴が 2 つ → 8
- 穴が 1 つ → 穴が上寄りなら 9、下寄りなら 6、真ん中なら 0
- 穴が無い → 細ければ 1、下が細ければ 7、それ以外は 5
2 桁 (10, 11 など) は四角が横に広いので、四角の幅を測ってから数字を左から順に読む。
読めなかったとき (2・3・4 を含むレベルなど、まだ見分けられない形) は None を返す。
"""
import numpy as np

HALF_W, HALF_H = 36, 17      # 四角の中心から切り出す範囲 (2 桁の広い四角まで入る幅)
BADGE_W = 31                 # レベル表示の四角の横幅 (px)。2 桁でも同じ幅で、数字が細くなる
MIN_AREA = 14                # これより小さい白いかたまりは数字ではない (光の点など)
MAX_LEVEL = 16


def _components(mask):
    """True のかたまり (上下左右でつながったもの) ごとの画素の一覧 [(ys, xs), ...]。"""
    seen = np.zeros(mask.shape, bool)
    h, w = mask.shape
    out = []
    for y0, x0 in zip(*np.nonzero(mask)):
        if seen[y0, x0]:
            continue
        stack, ys, xs = [(y0, x0)], [], []
        seen[y0, x0] = True
        while stack:
            y, x = stack.pop()
            ys.append(y)
            xs.append(x)
            for ny, nx in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if 0 <= ny < h and 0 <= nx < w and mask[ny, nx] and not seen[ny, nx]:
                    seen[ny, nx] = True
                    stack.append((ny, nx))
        out.append((np.array(ys), np.array(xs)))
    return out


def _digit(shape):
    """1 つの数字の形 (True/False の小さな画像) を読む。"""
    h, w = shape.shape
    pad = np.zeros((h + 2, w + 2), bool)
    pad[1:-1, 1:-1] = shape
    holes = []
    for ys, xs in _components(~pad):
        if ys.min() == 0 or xs.min() == 0 or ys.max() == h + 1 or xs.max() == w + 1:
            continue                                  # 外側とつながっている背景
        if len(ys) >= 3:
            holes.append((ys.mean() - 1) / h)         # 穴の高さ (0 = 上端、1 = 下端)
    if len(holes) >= 2:
        return 8
    if len(holes) == 1:
        return 9 if holes[0] < 0.42 else (6 if holes[0] > 0.58 else 0)
    if w < 0.5 * h:
        return 1
    # 7 は下が細い斜めの棒だけ、5 は下に横幅いっぱいの丸みがある: 下 3 分の 1 の横幅で見分ける
    low = np.nonzero(shape[-(h // 3):].any(0))[0]
    return 7 if len(low) == 0 or (low.max() - low.min() + 1) < 0.62 * w else 5


def read(full_frame, x, y, side="enemy"):
    """レベル表示の中心 (x, y) の数字を読んで返す。読めなければ None。"""
    x0, y0 = x - HALF_W, y - HALF_H
    if x0 < 0 or y0 < 0:
        return None
    c = full_frame[y0:y + HALF_H, x0:x + HALF_W].astype(np.int16)
    if c.shape[:2] != (2 * HALF_H, 2 * HALF_W):
        return None
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    if side == "enemy":
        color = (g < 90) & (r > 60) & (r - b > 20)
    else:
        color = (b > 95) & (r < 125) & (b - r > 55) & (g > 60)
    digit = (np.minimum(np.minimum(r, g), b) > 150) | ((r > 215) & (g > 140) & (b < 120))
    # 四角の左右の端: 中心から外へ、上の縁と下の縁の両方に四角の色がある列が続くところまで
    # (数字の明るさでは測らない: 氷のアリーナの白い地面まで四角に含めてしまう)
    cols = color[:HALF_H].any(0) & color[HALF_H:].any(0)
    left = right = HALF_W
    while left > 0 and cols[left - 1]:
        left -= 1
    while right < 2 * HALF_W - 1 and cols[right + 1]:
        right += 1
    if right - left < 20:
        return None
    right = min(right, left + BADGE_W)       # 右隣に同じ色の体力バーが続いていることがある。四角の幅までで切る
    rows = np.nonzero(color[:, left:right + 1].mean(1) >= 0.5)[0]      # 四角の上下の縁
    if len(rows) < 2:
        return None
    digit[:rows.min()] = False
    digit[rows.max() + 1:] = False
    inside = digit[:, left:right + 1] & ~color[:, left:right + 1]
    parts = [(xs.min(), ys, xs) for ys, xs in _components(inside) if len(ys) >= MIN_AREA and ys.max() - ys.min() >= 8]
    if not 1 <= len(parts) <= 2:
        return None
    value = 0
    for _, ys, xs in sorted(parts, key=lambda p: p[0]):
        shape = np.zeros((ys.max() - ys.min() + 1, xs.max() - xs.min() + 1), bool)
        shape[ys - ys.min(), xs - xs.min()] = True
        value = value * 10 + _digit(shape)
    return value if 2 <= value <= MAX_LEVEL else None     # 「1」は白い地面の誤読がほとんどなので読めなかった扱い


BAR_X0, BAR_X1 = 15, 80     # 体力ゲージが出る範囲: レベル表示の中心から右へこの px
HEAL_SLACK = 0.15            # 読んだ体力が前よりこれ以上増えていたら、読み違いとして前の値を保つ (回復はほとんど無い)
BAR_MIN = 40                 # ゲージとみなす最小の長さ (px)。これより短いものは別の物


def read_hp(full_frame, x, y, side="enemy"):
    """レベル表示の中心 (x, y) の右に出る体力ゲージを読んで、残り体力の割合 (0〜1) を返す。
    ゲージは傷ついたユニットにだけ出る (満タンのときは出ない)。ゲージが見つからなければ None。"""
    if y < 3 or x + BAR_X1 >= full_frame.shape[1]:
        return None
    rows = full_frame[y - 2:y + 3, x + BAR_X0:x + BAR_X1].astype(np.int16)
    r, g, b = rows[..., 0], rows[..., 1], rows[..., 2]
    if side == "enemy":      # 残っている分は赤〜ピンク (殴られた瞬間は明るく光る)、減った分は暗い赤紫
        full = (r > 170) & (g < 125) & (b > 55) & (r - g > 80)
        empty = (r > 65) & (r < 130) & (g < 65) & (b > 40) & (b < 100)
    else:                    # 自分のユニットは水色と暗い青
        full = (b > 190) & (r < 150) & (g > 140)
        empty = (b > 60) & (b < 150) & (r < 80) & (g < 100)
    full, empty = full.sum(0) >= 3, empty.sum(0) >= 3            # 縦 5 px のうち 3 px 以上がその色の列
    bar = full | empty
    end = 0
    for i, on in enumerate(bar):                                   # 左から、ゲージの色が続いているところまで (2 px までの切れ目は許す)
        if on:
            end = i + 1
        elif i - end >= 3:
            break
    if end < BAR_MIN or not empty[:end].any():
        return None          # ゲージが無い、または減った部分が見えない (満タンか、ゲージではない)
    return float(full[:end].sum()) / max(int(full[:end].sum() + empty[:end].sum()), 1)


class LevelVotes:
    """敵のレベルを決めて覚える。

    - 個体ごと: 読んだレベルを何回か集めて多数決で決める (1 回の読みは、重なりやエフェクトで外れることがある)
    - 種類ごと: 同じ相手の同じ種類のコマは、試合中ずっと同じレベル。一度決まったら覚えておき、
      あとから出てきた同じ種類のコマには、読み直さずにそのレベルを付ける (確かめのために 1〜2 回だけ読む)
    - 見分けの助け: ある個体から読めたレベルが、判定された種類の覚えてあるレベルと違うなら、その判定は怪しい。
      ほかの候補の中に、読めたレベルと合う種類があれば、そちらに直す
    """

    ENOUGH = 8       # 個体ごとに、これだけ読めたらそれ以上は読まない
    CHECK = 2        # 種類のレベルがもう決まっているときに、確かめとして読む回数
    MIN_VOTES = 2    # 同じ値がこの回数読めたら、その個体のレベルとして使う
    TYPE_VOTES = 2   # ある種類について、この数の個体で同じレベルが読めたら、その種類のレベルとして覚える
    SWITCH_SHARE = 0.3   # 見分けを直すとき、直す先の種類が、今の判定の何割以上の票を持っている必要があるか

    def __init__(self):
        self._votes = {}         # 個体の番号 → {レベル: 回数}
        self._counted = {}       # 個体の番号 → 種類ごとの集計に数えた (種類, レベル)
        self.by_type = {}        # 種類 → {レベル: 個体数}
        self._hp = {}            # 個体の番号 → 最後に読めた残り体力の割合

    def known(self, kind):
        """種類 kind の覚えてあるレベル (まだ決まっていなければ None)。"""
        votes = self.by_type.get(kind)
        if not votes:
            return None
        level = max(votes, key=votes.get)
        return level if votes[level] >= self.TYPE_VOTES and votes[level] >= 0.7 * sum(votes.values()) else None

    def update(self, full_frame, enemies):
        """enemies (追跡ずみの敵) に "level" を書き込む。まだ決まらない個体には付けない。"""
        for u in enemies:
            i = u.get("id")
            if i is None or "x" not in u:
                continue
            votes = self._votes.setdefault(i, {})
            limit = self.CHECK if self.known(u.get("type")) is not None else self.ENOUGH
            if sum(votes.values()) < limit:
                level = read(full_frame, u["x"], u["y"], "enemy")
                if level is not None:
                    votes[level] = votes.get(level, 0) + 1
            if votes:
                level = max(votes, key=votes.get)
                if votes[level] >= self.MIN_VOTES:
                    u["level"] = level
            # 体力: ゲージが読めたらその割合を覚える。体力は減る一方なので、読めなかった画面では前の値のまま
            hp = read_hp(full_frame, u["x"], u["y"], "enemy")
            if hp is not None:
                self._hp[i] = min(hp, self._hp.get(i, 1.0)) if hp > self._hp.get(i, 1.0) + HEAL_SLACK else hp
            if i in self._hp:
                u["hp"] = round(self._hp[i], 2)

    def settle(self, enemies, tracker=None):
        """種類が決まったあとに呼ぶ: 種類ごとのレベルを覚え、読めていない個体に付け、読めたレベルと合わない判定を直す。"""
        for u in enemies:
            i, kind = u.get("id"), u.get("type")
            if i is None or kind in (None, "unknown"):
                continue
            own = u.get("level")
            if own is not None and self._counted.get(i) != (kind, own):
                old = self._counted.get(i)
                if old:                                   # 種類かレベルの判定が変わった個体は、前の集計から外す
                    self.by_type[old[0]][old[1]] -= 1
                self.by_type.setdefault(kind, {})
                self.by_type[kind][own] = self.by_type[kind].get(own, 0) + 1
                self._counted[i] = (kind, own)
            known = self.known(kind)
            if known is None:
                continue
            if own is None:
                u["level"] = known                        # 同じ種類のコマは同じレベル: 読み直さずに付ける
            elif own != known and tracker is not None:
                votes = tracker._tracks.get(i, {}).get("votes", {})
                top = votes.get(kind, 0.0)
                better = [(v, k) for k, v in votes.items() if k not in ("unknown", "none", kind)
                          and self.known(k) == own and v >= self.SWITCH_SHARE * top]
                if better:
                    u["type"] = max(better)[1]            # 読めたレベルと合う種類の候補があれば、そちらに直す
                    u["level_fixed"] = True
