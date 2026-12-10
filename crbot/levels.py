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


BAR_X0 = 15                 # 体力ゲージの左端: レベル表示の中心から右へこの px
BAR_SCAN = 150               # ゲージを探す範囲 (px)。実測の長さは 60 前後 (小さいコマ)・92 前後・112 前後 (大きいコマや建物)
BAR_MIN, BAR_MAX = 30, 135   # ゲージとみなす長さの範囲 (px)。これより長く続くものは、背景の赤い壁や絨毯。いちばん短いのは小さいコマ (ゴブリン) の 35 前後
BAR_THICK = 22               # ゲージの太さの上限 (px、実測 9〜17)。これより太い色のかたまりはゲージではない
BADGE_HALF = 14              # レベル表示の四角の、中心から左端までの px
HEAL_SLACK = 0.15            # 読んだ体力が前よりこれ以上増えていたら、読み違いとして前の値を保つ (回復はほとんど無い)


def _bar_colours(px, side):
    """画素が、体力ゲージの「残っている分」「減った分」の色かどうか。
    残っている分は、殴られた瞬間に白 (敵は薄いピンクにも) に光る。実測 (全解像度の映像、2026-12-09): 敵は f5eff7 や f6a4e6、
    自分は f7ffff。減った分は光っても色が変わらない (敵は暗い赤紫、自分は暗い青)。光った画面も「残っている分」として読む。"""
    r, g, b = px[..., 0], px[..., 1], px[..., 2]
    flash = (r > 215) & (g > 130) & (b > 190)          # 白〜薄いピンク
    if side == "enemy":      # 残っている分は赤〜ピンク、減った分は暗い赤紫
        # 減った分は赤紫 (実測 532943〜5f294a: 青が緑より 25 以上強い)。影になった地面の茶色 (5a442c など、緑のほうが強い) と区別する
        return (((r > 170) & (g < 125) & (b > 55) & (r - g > 80)) | flash,
                (r > 65) & (r < 130) & (g < 65) & (b > 40) & (b < 100) & (b - g > 12))
    return ((b > 190) & (r < 150) & (g > 140)) | (flash & (g > 215)), (b > 60) & (b < 150) & (r < 80) & (g < 100)     # 自分のユニットは水色と暗い青


def _bar(full_frame, x, y, side):
    """レベル表示の中心 (x, y) の右に続く体力ゲージ。(長さ px, 残っている分の列, 減った分の列) を返す。無ければ None。"""
    if y < BAR_THICK or y + BAR_THICK >= full_frame.shape[0] or x + BAR_X0 + BAR_MIN >= full_frame.shape[1]:
        return None
    rows = full_frame[y - 2:y + 3, x + BAR_X0:x + BAR_X0 + BAR_SCAN].astype(np.int16)
    full, empty = _bar_colours(rows, side)
    full, empty = full.sum(0) >= 3, empty.sum(0) >= 3            # 縦 5 px のうち 3 px 以上がその色の列
    white = (rows.min(axis=2) > 200).sum(0) >= 3                 # 殴られた瞬間、減った分が白く光る
    bar = full | empty
    end = 0
    for i, on in enumerate(bar):                                   # 左から、ゲージの色が続いているところまで (2 px までの切れ目は許す)
        if on:
            end = i + 1
        elif i - end >= 3 and not white[i]:
            break
    if not BAR_MIN <= end <= BAR_MAX:
        return None
    # 太さ: ゲージの真ん中の列で、上下に同じ色がどこまで続くか。太ければ背景の色 (赤い壁など) で、ゲージではない
    mid = x + BAR_X0 + end // 2
    col = full_frame[y - BAR_THICK:y + BAR_THICK + 1, mid:mid + 1].astype(np.int16)
    f, e = _bar_colours(col, side)
    on = (f | e)[:, 0]
    top = bottom = BAR_THICK
    while top > 0 and on[top - 1]:
        top -= 1
    while bottom < 2 * BAR_THICK and on[bottom + 1]:
        bottom += 1
    if on[BAR_THICK] and bottom - top + 1 > BAR_THICK:
        return None
    return end, full[:end], empty[:end]


def bar_length(full_frame, x, y, side="enemy"):
    """レベル表示の中心 (x, y) の右に出ている体力ゲージの長さ (px)。出ていなければ 0。"""
    found = _bar(full_frame, x, y, side)
    return found[0] if found else 0


def body_x(x, bar):
    """ユニット本体の中心の x。レベル表示と体力ゲージは「ひと続きの表示」として本体の真上に中央ぞろえで出るので、
    ゲージが出ている間は、レベル表示そのものは本体の中心より左に寄っている (ゲージの長さの半分だけ)。"""
    return x + (bar + BAR_X0 - BADGE_HALF) // 2 if bar else x


GAUGE_LEAD = 8      # ゲージの左端の数 px はレベル表示の枠 (暗い色)。「残っている分」はこの px までに始まる
GAUGE_GAP = 2       # 色の切れ目として許す px


def read_gauge(full_frame, x, y, side="enemy"):
    """レベル表示の中心 (x, y) の右に出る体力ゲージを、左から順にたどって読む。
    (残っている分の右端 px, ゲージ全体の右端 px) を返す (どちらもゲージの左端から)。ゲージが見つからなければ None。
    ゲージの形: 左から「残っている分」(明るい色) が続き、境目が 1 つあって、「減った分」(暗い色) が右端まで続く。
    右端より先にある物 (隣のユニットの白い骨、別の表示) は見ない。減った分が、呪文のもやや他の表示で見えないときは、
    全体の右端を None にして返す: ゲージの長さは種類で決まっていて変わらないので、個体を追っている側 (health.py) は
    覚えてある長さと「残っている分」だけで体力を出せる。ゲージは傷ついたユニットにだけ出る (満タンのときは出ない)。"""
    if y < BAR_THICK or y + BAR_THICK >= full_frame.shape[0] or x + BAR_X0 + BAR_MIN >= full_frame.shape[1]:
        return None
    rows = full_frame[y - 2:y + 3, x + BAR_X0:x + BAR_X0 + BAR_SCAN].astype(np.int16)
    full, empty = _bar_colours(rows, side)
    full, empty = full.sum(0) >= 3, empty.sum(0) >= 3            # 縦 5 px のうち 3 px 以上がその色の列
    n = len(full)

    def run(mask, start):
        """start から、mask の列が (GAUGE_GAP px までの切れ目を許して) 続く右端。"""
        end = start
        for i in range(start, n):
            if mask[i]:
                end = i + 1
            elif i - end >= GAUGE_GAP:
                break
        return end

    first = next((i for i in range(min(GAUGE_LEAD, n)) if full[i]), None)
    fill = run(full, first) if first is not None else 0
    if fill > BAR_MAX:
        return None                                              # 長すぎる: 背景の赤い線や絨毯
    if fill:
        # 太さ: ゲージは細い帯 (実測 9〜17 px)。同じ色が上下に太く続くなら、背景やユニットの体
        mid = x + BAR_X0 + (first + fill) // 2
        col = full_frame[y - BAR_THICK:y + BAR_THICK + 1, mid:mid + 1].astype(np.int16)
        on = _bar_colours(col, side)[0][:, 0]
        top = bottom = BAR_THICK
        while top > 0 and on[top - 1]:
            top -= 1
        while bottom < 2 * BAR_THICK and on[bottom + 1]:
            bottom += 1
        if on[BAR_THICK] and bottom - top + 1 > BAR_THICK:
            return None
    start = fill if fill else next((i for i in range(min(GAUGE_LEAD, n)) if empty[i]), None)
    if start is None:
        return None
    gap = next((i for i in range(start, min(start + GAUGE_GAP + 2, n)) if empty[i]), None)
    end = run(empty, gap) if gap is not None else start
    if end - start >= 3 and BAR_MIN <= end <= BAR_MAX:
        return fill, end
    return (fill, None) if fill >= 3 else None


def gauges(full_frame, side, x0=0, y0=0, x1=None, y1=None):
    """範囲 (x0, y0)〜(x1, y1) の中にある体力ゲージを、レベル表示を頼りにせずに探す。[(x, y, 残っている分 px, 全体 px), ...] を返す
    ((x, y) は、そのゲージの左に付いているはずのレベル表示の中心)。
    レベル表示が呪文のもやや他の表示で見えない画面でも、ゲージそのものは見えていることがある。個体を追っている側は、
    その個体のゲージの長さと残りを覚えているので、「いるはずの場所に、その長さのゲージがあるか」で探せる。
    ここで返すのは、形がはっきり読めたものだけ: 明るい「残っている分」が 3 px 以上あり、暗い「減った分」が右端まで続いている。
    残りが見えないゲージ (暗い帯だけ) は返さない: 自分のタワーの土台の影など、暗い青の帯は画面にいくらでもある
    (実測 1 試合: 暗い帯だけで探すと、見つけた 98 枚のうち 76 枚が別の場所)。"""
    h, w = full_frame.shape[:2]
    x0, y0 = max(int(x0) + BAR_X0, 3), max(int(y0), BAR_THICK + 2)
    x1 = min((w if x1 is None else int(x1)) + BAR_X0, w - BAR_MIN)
    y1 = min(h if y1 is None else int(y1), h - BAR_THICK - 2)
    if x1 <= x0 or y1 <= y0:
        return []
    full, empty = _bar_colours(full_frame[y0 - 2:y1 + 2, x0 - 3:x1].astype(np.int16), side)
    on = (full | empty).astype(np.int8)
    row = on[:-4] + on[1:-3] + on[2:-2] + on[3:-1] + on[4:] >= 3          # 縦 5 px のうち 3 px 以上がゲージの色
    start = row[:, 3:] & ~row[:, 2:-1] & ~row[:, 1:-2] & ~row[:, :-3]       # ゲージの色が始まる列
    ys, xs = np.nonzero(start)
    out = []
    for i in np.lexsort((ys, xs)):
        x, y = x0 + int(xs[i]) - BAR_X0, y0 + int(ys[i])
        if any(abs(x - a) <= 3 and abs(y - b) <= BAR_THICK for a, b, _, _ in out):
            continue                                  # 同じゲージの別の段
        g = read_gauge(full_frame, x, y, side)
        if g is None:                                 # ゲージの上の縁では読めないことがある。少し下の段で読み直す
            y += 3
            g = read_gauge(full_frame, x, y, side)
        if g is not None and g[1] is not None and g[0] >= 3:
            out.append((x, y, g[0], g[1]))
    return out


SPLASH_DX, SPLASH_DY = (-35, 35), (25, 105)    # しぶきを見る範囲: 本体の中心から左右、レベル表示の中心から下へ (px)


def splash(full_frame, x, y, bar=0):
    """レベル表示の中心が (x, y)、体力ゲージの長さが bar の個体の、体のあたりで、エリクサーのしぶきの色 (濃いピンク) が占める割合。
    ユニットは倒されると、その場でしぶきを上げる (実測 1 試合・全解像度: 表示が消えて 1〜3 枚後に体の位置で始まり、0.3 秒ほどで
    いちばん濃くなって、1 秒ほど薄く残る)。割合そのものではなく、表示が見えていた間からどれだけ増えたかで見る
    (近くで先に倒れた個体のしぶきが残っていることがある)。"""
    bx = body_x(x, bar)
    c = full_frame[max(y + SPLASH_DY[0], 0):y + SPLASH_DY[1], max(bx + SPLASH_DX[0], 0):bx + SPLASH_DX[1]]
    if c.size == 0:
        return 0.0
    # しぶきは青みの強いピンク (実測の中央: ee35f6、d869ee、ec4af7)。カードを出したときに出る、コストのしずくの印は
    # 赤みが強い (dd0bd4) ので、青が赤以上のものだけを数える (この印が重なった敵を、倒されたと見間違えた)
    return float(((c[..., 0] > 190) & (c[..., 1] < 110) & (c[..., 2] > 190) & (c[..., 2] >= c[..., 0])).mean())


def read_hp(full_frame, x, y, side="enemy"):
    """体力ゲージを読んで、残り体力の割合 (0〜1) を返す (この 1 枚だけで決めた値)。ゲージが見つからなければ None。"""
    found = read_gauge(full_frame, x, y, side)
    if found is None or found[1] is None:
        return None
    return found[0] / found[1]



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
        """種類が決まったあとに呼ぶ: 種類ごとのレベルを覚え、読めていない個体に付ける。
        読めたレベルから種類を付け替えることはしない (それは belief.py が、確定した種類についてだけ、手がかりの 1 つとして使う)。"""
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
