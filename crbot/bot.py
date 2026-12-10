"""戦術ベースのボット。毎回、戦術の一覧 (tactics.py) から点数が一番高い案を選んで実行する。

    .venv/bin/python -m crbot.bot

対戦画面になるまで待ち、対戦が終わったら止まる。
対戦中の状態 (エリクサー、手札、タワー HP、ユニットの位置)、選んだ戦術とその理由、
出したカードを logs/ に記録する。
"""
import dataclasses
import json
import os
import pickle
import time
from pathlib import Path

from .capture import Capture
from .cards import HandReader, slot_art
from .controller import Controller, card_xy, tile_xy
from .matchlog import MatchLog
from .menu import wait_result
from .state import read_elixir
from . import barrel, belief, health, learning, levels, menu, planner, scout, squads, tactics, world
from .towers import TowerTracker
from .units import CLASSES, Background, EnemyTracker, classify_many, classify_probs, find_units, unit_crop

BATTLE_END_SEC = 4.0              # これだけ対戦画面が見えなければ終了とみなす
CONFIRM_SEC = 0.5                 # 出した後、エリクサーが減るのを待つ時間
LOG_EVERY_SEC = 0.5               # 状態をログに書く間隔
SPELL_BEFORE_SEC = 0.15           # 着弾のこれだけ前に「着弾直前の敵」を記録する
SPELL_AFTER_SEC = 1.2             # 着弾のこれだけ後に「着弾後の敵」を見て、消えた敵を数える
DEFENSE_QUIET_SEC = 2.5           # レーンの自陣から敵がこの秒数いなくなったら、防衛 1 回が終わったとみなす
DEFENSE_MAX_SEC = 30.0            # 防衛 1 回の最長。これを超えたら区切る
SAME_UNIT_DIST = 1.5              # 着弾前後で、同じ種類の敵がこの距離以内にいれば同じ個体 (生き残った) とみなす
# 環境変数 CRBOT_FRAMES にフォルダを指定すると、対戦中の画面を FRAME_EVERY_SEC ごとに JPEG で保存する
# (敵ユニットの見本を増やしたり、後から試合を見返したりするため)
FRAME_DIR = os.environ.get("CRBOT_FRAMES")
# 環境変数 CRBOT_VIDEO にフォルダを指定すると、対戦中の映像を解像度も枚数も落とさずに残す (1 試合 約 200 MB)。
# 体力ゲージや倒された瞬間のように、画面の流れで確かめるものの材料
VIDEO_DIR = os.environ.get("CRBOT_VIDEO")
PRESELECT = os.environ.get("CRBOT_PRESELECT", "1") != "0"    # 次に出すつもりのカードを先に選んでおく (出すときのタップが 1 回で済む)
PRESELECT_EVERY = 1.0             # 「エリクサーが足りたら何を出すか」を調べ直す間隔 (秒)。盤面が前に調べたときと同じなら調べ直さない
SNAP_DIR = os.environ.get("CRBOT_SNAPS", "snaps")    # 判断に使った盤面を保存する場所 (空にすると保存しない)
SNAP_EVERY_SEC = 0.5              # 盤面を保存する間隔 (カードを出したときの盤面は、これとは別に必ず保存する)
# タワーの体力が変わりうるのは、相手のユニットが攻撃の届く距離にいるときだけ。いちばん射程の長いユニットの射程に、
# タワーの大きさと余裕を足した距離より遠ければ、そのタワーは毎回は読まない (0.5 秒おきには読む: 呪文は遠くからでも届く)
HOT_DIST = max(d.get("range", 0.0) for d in tactics.ENEMY.values()) + 3.0
FRAME_EVERY_SEC = 1.0
# bot が対戦に気づく (エリクサーのバーが読める) のは、画面の残り時間が動き出してから約 4 秒あと。
# 保存した画面 6 試合ぶんで、bot の時計と画面の「残り時間」を比べて測った値 (どの試合も 3.8〜4.8 秒)。
# 試合の経過時間 (2 倍タイムの始まり、待つ決まりの期限) は、このぶんを足して数える。記録と保存画面の時刻は、これまでどおり bot の時計のまま
START_LAG_SEC = 4.0
# 環境変数 CRBOT_SEG=1 で、輪郭の検出器 (segment.py) を使う: 自分のユニットの位置を画面で確かめて直す。
# 試作で、実機の試合ではまだ確かめていないので、指定したときだけ動く。SEG_EVERY 周に 1 回かける (1 回 8 ミリ秒ほど)
USE_SEG = os.environ.get("CRBOT_SEG") == "1"
# 環境変数 CRBOT_SPAWNS にフォルダを指定すると、出たばかりの相手のユニットの絵 (縦長) を残す (位置の基準を測るための材料)
SPAWN_DIR = os.environ.get("CRBOT_SPAWNS")
_feet_file = Path(__file__).parent / "unit_feet.json"
ENEMY_FEET = {k: v["rows"] for k, v in json.loads(_feet_file.read_text())["rows"].items()} if _feet_file.exists() else {}
SEG_EVERY = 3
STALL_SEC = 4.0                   # 対戦中にこの秒数、新しい画面が届かなければ接続切れとみなす
UNKNOWN_CARD_SEC = 5.0            # 手札のスロットがこの秒数見分けられなければ、知らないカードとみなす
UNKNOWN_CARD_DIR = Path("unknown_cards")


def wait_battle(cap, timeout=120.0):
    end = time.time() + timeout
    while time.time() < end:
        if read_elixir(cap.frame) is not None:
            return True
        time.sleep(0.05)
    return False


def _wait_elixir_drop(cap, before, timeout):
    """エリクサーが before より減るまで待って、今の値を返す。"""
    after = before
    deadline = time.time() + timeout
    while time.time() < deadline:
        after = read_elixir(cap.frame)
        if after is not None and after < before:
            break
        time.sleep(0.02)
    return after


def _near(enemies, aim, radius):
    """狙い aim (タイル) の中心から radius 以内にいる敵: [(種類, col, row), ...]"""
    cx, cy = aim[0] + 0.5, aim[1] + 0.5
    return [(u["type"], u["pos"][0], u["pos"][1]) for u in enemies
            if u["type"] not in tactics.ENEMY_BUILDINGS and ((u["pos"][0] - cx) ** 2 + (u["pos"][1] - cy) ** 2) ** 0.5 <= radius]


def _spell_outcome(p, after, towers_now):
    """着弾前後を比べて、呪文 1 回ぶんの結果をまとめる。"""
    # 着弾後に残っている敵 1 体につき、着弾前の一番近い同じ種類の敵 1 体を「生き残った」とする。
    # 対応が付かなかった着弾前の敵が、倒した敵
    killed = list(p["before"])
    for a in after:
        same = [b for b in killed if b[0] == a[0]
                and ((a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2) ** 0.5 <= SAME_UNIT_DIST]
        if same:
            killed.remove(min(same, key=lambda b: (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2))
    cx, cy = p["aim"][0] + 0.5, p["aim"][1] + 0.5
    tower_damage = 0
    for name, tile in (("enemy_left", tactics.PRINCESS_TILE["left"]), ("enemy_right", tactics.PRINCESS_TILE["right"]),
                       ("enemy_king", tactics.KING_TILE)):
        inside = ((tile[0] + 0.5 - cx) ** 2 + (tile[1] + 0.5 - cy) ** 2) ** 0.5 <= p["radius"] + 1.5
        before_hp, now_hp = p["towers"].get(name), towers_now.get(name)
        if inside and before_hp and now_hp is not None:
            tower_damage += max(0, before_hp - now_hp)
    return {
        "card": p["card"], "aim": list(p["aim"]), "tactic": p["tactic"],
        "target_type": p["info"].get("target_type") or (max({b[0] for b in p["before"]},
                                                             key=[b[0] for b in p["before"]].count)
                                                         if p["before"] else "unknown"),
        "predicted_value": p["info"].get("value"),
        "targets_at_impact": len(p["before"]),
        "killed": len(killed),
        "killed_threat": round(sum(tactics.ENEMY_THREAT.get(k[0], 2.0) for k in killed), 2),
        "tower_damage": tower_damage,
        "cast_row": p["info"].get("cast_row"),
        "aim_row": p["aim"][1] + 0.5,
        "impact_row": round(sum(b[2] for b in p["before"]) / len(p["before"]), 2) if p["before"] else None,
    }


def _lane_threats(enemies, lane):
    """lane の自陣にいる敵。"""
    return [u for u in enemies if u["tile"][1] >= tactics.RIVER_ROW and tactics.lane_of(u["tile"][0]) == lane
            and u["type"] not in tactics.ENEMY_BUILDINGS]


def _defense_outcome(ep, towers_now, now):
    """防衛 1 回ぶんの結果をまとめる。タワーのダメージは、そのレーンのタワー (倒されていればキング) の減り。"""
    damage = 0
    for name in (f"own_{ep['lane']}", "own_king"):
        before, after = ep["towers"].get(name), towers_now.get(name)
        if before and after is not None:
            damage += max(0, before - after)
    return {"lane": ep["lane"], "target_type": ep["target_type"], "threat": round(ep["threat"], 2),
            "spent": ep["spent"], "cards": ep["cards"],
            "tower_damage": damage, "duration": round(now - ep["start"], 1)}


def _hot_towers(enemies, own_field, own_spell):
    """いま体力が変わりうるタワーの名前。自分のタワーは敵のユニットが、敵のタワーは自分のユニットが HOT_DIST 以内に
    いるもの。own_spell: 自分の呪文が飛んでいる (敵のタワーに当たるかもしれない)。"""
    hot = set()
    for key, (tx, ty) in planner.A.TOWER_POS.items():
        if key.startswith("own"):
            spots = [u.get("pos") or u["tile"] for u in enemies]
        else:
            if own_spell:
                hot.add(key)
                continue
            spots = [(col, row) for _name, col, row in own_field]
        if any((x - tx) ** 2 + (y - ty) ** 2 <= HOT_DIST ** 2 for x, y in spots):
            hot.add(key)
    return hot


class Snapshots:
    """判断に使った盤面 (tactics.Context) を、そのまま保存する。同じ盤面をあとで何度でも考え直せるので、
    考え方を変えたときに「答えがどれだけ変わるか、どれだけ速くなるか」を、対戦をせずに測れる (tools/think_bench.py)。"""

    def __init__(self, folder, stem):
        Path(folder).mkdir(parents=True, exist_ok=True)
        self.path = Path(folder) / f"{stem}.pkl"
        self._file = open(self.path, "wb")

    def add(self, kind, ctx):
        """kind: "tick" (決まった間隔で保存した盤面) か "play" (カードを出すと決めたときの盤面)。"""
        try:
            pickle.dump({"kind": kind, "t": round(ctx.match_time, 2), "ctx": ctx}, self._file, protocol=pickle.HIGHEST_PROTOCOL)
            self._file.flush()
        except Exception as e:                    # 保存に失敗しても対戦は続ける
            print(f"盤面の保存に失敗: {e!r}", flush=True)
            self._file = open(os.devnull, "wb")


class Laps:
    """判断 1 周の中の、段階ごとの所要時間を集める (どこで遅れているかを調べるため)。"""

    def __init__(self):
        self.total, self.count, self.worst, self._t = {}, 0, {}, None

    def start(self):
        self._t = time.perf_counter()
        self.count += 1

    def lap(self, name):
        now = time.perf_counter()
        dt = now - self._t
        self.total[name] = self.total.get(name, 0.0) + dt
        self.worst[name] = max(self.worst.get(name, 0.0), dt)
        self._t = now

    def report(self):
        if not self.count:
            return "計測なし"
        whole = sum(self.total.values())
        lines = [f"判断 1 周の内訳 ({self.count} 周、1 周の平均 {whole / self.count * 1000:.0f} ms = 1 秒に {self.count / max(whole, 1e-9):.1f} 回):"]
        for name, t in sorted(self.total.items(), key=lambda kv: -kv[1]):
            lines.append(f"  {name}: 平均 {t / self.count * 1000:.1f} ms、最大 {self.worst[name] * 1000:.0f} ms ({t / whole * 100:.0f}%)")
        return "\n".join(lines)


def run(cap, ctl, log=print, match_log=None):
    """1 試合ぶん回す。出した回数と、出せなかった回数を返す。"""
    if menu.is_replay(cap.full_frame()):
        raise SystemExit("リプレイの再生画面です。対戦ではないので、何も押さずに止まります")
    played = failed = 0
    last_seen = start = time.time()
    segmenter, seg_turn = None, 0
    spawn_last, match_name = {}, time.strftime("%Y%m%d-%H%M%S")
    if USE_SEG:
        from .segment import Segmenter
        segmenter = Segmenter()
    towers = TowerTracker()
    own = tactics.OwnUnits()
    enemy_tracker = EnemyTracker()
    background, last_units = Background(), []     # アリーナの「何もいないときの絵」
    last_defend = {}
    tower_hit = {}
    next_log = 0.0
    loops, loop_time = 0, 0.0
    laps = Laps()
    last_elixir = 0
    tick_elixir, tick_since = None, None      # いまの目盛りと、その目盛りに上がった時刻
    pending_spells = []      # 撃った呪文のうち、結果をまだ確かめていないもの
    defenses = {}            # レーン → 進行中の防衛 (敵が自陣に入ってから消えるまで)
    frames_seen, frame_time = cap.count, time.time()
    enemy_elixir = tactics.EnemyElixir(time.time(), lag=START_LAG_SEC)     # 相手のエリクサーの推定
    enemy_levels = levels.LevelVotes()                   # 敵のレベルを画面の数字から読む (模擬戦の体力・攻撃力に使う)
    board = world.World(tactics.CARDS)                   # 盤面の記憶: 自分のユニットを模擬戦と同じ決まりで動かし続け、見えたら実際の値に直す
    healths = health.Health()                            # 個体ごとの体力の記録 (ゲージの読み取りを流れでつなぐ。攻撃を受けた時刻と量も残す)
    own_tracker = EnemyTracker()                         # 自分のユニットの表示を、個体ごとに追いかける
    own.world = board
    beliefs = belief.Beliefs()                           # 敵の種類を、手がかりを掛け合わせて決める (自信のある個体は判定をやり直さない)
    enemy_squads = squads.Squads()                       # 同時に出た敵を組にして、組の全員を同じ種類にそろえる
    selected, next_preselect = None, 0.0                 # 先に選んであるカード (スロット, 名前)
    preselect_sig, preselect_want = None, None           # 先に選ぶカードを前に調べたときの盤面と、その答え
    hand_reader = HandReader()                           # 手札は、変わったときだけ読み直す
    snaps = next_snap = None
    if SNAP_DIR:
        snaps, next_snap = Snapshots(SNAP_DIR, match_log.path.stem if match_log else time.strftime("%Y%m%d-%H%M%S")), 0.0
    barrels = barrel.BarrelWatch()                      # 飛んでくる樽ゴブを見つけて、着地点に現れるゴブリンを先に知らせる
    unknown_units = scout.Scout()                       # 見分けられない敵の写真と動きを記録する
    match_name = match_log.path.stem if match_log else time.strftime("%Y%m%d-%H%M%S")
    looks = scout.Looks(match_name)                     # 種類が確定するまでの切り出しを、細かい間隔で残す (学習の材料)
    unknown_since, unknown_saved = {}, set()    # 手札の、見分けられないスロット
    frame_dir, next_frame = None, 0.0
    if FRAME_DIR:
        frame_dir = Path(FRAME_DIR) / time.strftime("%Y%m%d-%H%M%S")
        frame_dir.mkdir(parents=True, exist_ok=True)
    if VIDEO_DIR:
        Path(VIDEO_DIR).mkdir(parents=True, exist_ok=True)
        cap.start_video(Path(VIDEO_DIR) / f"{match_name}.h264")
    while True:
        # 同じ画面をもう一度調べても何も変わらない: 新しい画面が届くまで待つ (対戦中は 1 秒に 30 枚届く)
        wait_until = time.time() + 0.1
        while cap.count == frames_seen and time.time() < wait_until:
            time.sleep(0.002)
        laps.start()
        elixir = read_elixir(cap.frame)
        now = time.time()
        # 対戦中は残り時間の表示などで画面が必ず動く。新しい絵が届かないなら、取り込みの接続が切れている
        if cap.count != frames_seen:
            frames_seen, frame_time = cap.count, now
        elif now - frame_time > STALL_SEC:
            raise ConnectionError(f"画面の取り込みが {STALL_SEC:.0f} 秒止まっています")
        hand = hand_reader.read(cap.frame, now, held=selected[0] if selected else None)
        laps.lap("エリクサーと手札を読む")
        if selected is not None and elixir is not None:
            # 先に選んであるカードは少し持ち上がって表示されるので、絵では読まない。選んだときの名前と、エリクサーが
            # 足りているかどうかで決める (カードに色が付くのは、エリクサーがコスト以上になったとき)
            hand[selected[0]] = [selected[1], elixir >= tactics.CARDS[selected[1]]["cost"]]
        # 知らないカードが手札にある (デッキを入れ替えた): 絵を保存して知らせる。名前を付けて
        # templates/ に置き、tools/build_carddata.py の一覧に足せば、次の試合から使える
        for slot, (name, _) in enumerate(hand):
            if name is not None or elixir is None:
                unknown_since.pop(slot, None)
            elif now - unknown_since.setdefault(slot, now) > UNKNOWN_CARD_SEC and slot not in unknown_saved:
                unknown_saved.add(slot)
                from PIL import Image
                UNKNOWN_CARD_DIR.mkdir(exist_ok=True)
                path = UNKNOWN_CARD_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-slot{slot}.png"
                Image.fromarray(slot_art(cap.frame, slot)).save(path)
                print(f"手札に知らないカードがあります (スロット {slot + 1})。絵を保存しました: {path}", flush=True)
        if elixir is None and menu.identify(cap.frame) == "result":
            break                # 結果画面が出た: 対戦は終わり
        if elixir is None and sum(1 for name, _ in hand if name) >= 2:
            # 手札は見えているのにバーが読めない: 満タンの表示がバーに重なっている
            # (1 枚だけ見えた程度では信用しない: 結果画面の後ろで動く絵が、たまたまカードに似て見えることがある)
            elixir = 10 if last_elixir >= 9 else last_elixir
        if elixir is None:
            if now - last_seen > BATTLE_END_SEC:
                break
            time.sleep(0.05)
            continue
        last_elixir = elixir
        last_seen = now
        full = cap.full_frame()
        laps.lap("画面を取り込む")
        background.update(now, full, last_units)
        units = last_units = find_units(full, background, settled=enemy_tracker.rested(now, beliefs.frozen_ids(enemy_squads)))
        laps.lap("ユニットを探して見た目を判定")
        if frame_dir and now >= next_frame:
            next_frame = now + FRAME_EVERY_SEC
            from PIL import Image
            Image.fromarray(full).save(frame_dir / f"{now - start:06.1f}.jpg", quality=90)
        for u in units:
            u["gauge"] = levels.read_gauge(full, u["x"], u["y"], u["side"])      # 体力ゲージ (この 1 枚での読み取り)。追跡も、隠れた個体の続きかどうかを決めるのに使う
        enemies = enemy_tracker.update(now, [u for u in units if u["side"] == "enemy"],
                                       others=[u for u in units if u["side"] == "own"])
        enemies = [u for u in enemies if not u.get("fresh")]     # 現れたばかりで、まだ個体と決まっていない表示 (0.25 秒見え続けるのを待つ) は使わない
        # 体力: 画面 1 枚ずつのゲージの読み取りを、個体ごとの流れとしてつないで決める (health.py)。"hp" が付く
        # 表示が見つからなかった個体は、いるはずの場所でゲージそのものを探す (レベル表示がもやや他の表示で見えないだけのことがある)。
        # 見つけた分は、いまは体力の記録と追跡の位置にだけ使う (種類の判定や盤面の記憶には、まだ渡していない)
        sought = enemy_tracker.seek(now, "enemy", units, lambda *box: levels.gauges(full, "enemy", *box))
        healths.update(now, "enemy", enemies + sought, [u["gauge"] for u in enemies + sought])
        # 倒された個体: 表示が消えた場所でエリクサーのしぶきが上がり、そのまま戻らなかったもの。いまは追跡と体力の記録にだけ使う
        for d in enemy_tracker.deaths(now, lambda x, y, bar: levels.splash(full, x, y, bar)):
            healths.died("enemy", d["id"], d["at"])
        enemy_levels.update(full, enemies)
        enemy_squads.update(now, enemies, enemy_tracker)
        beliefs.update(now, enemies, enemy_tracker, enemy_squads, enemy_levels)
        # 相手の位置を、種類ごとに測ったずれで直す (unit_feet.json)。足元は、どの種類も「レベル表示から同じ距離」で求めているので、
        # 背の高い種類 (ジャイアントなど) は実際より相手側に出る。種類が分かったあとで直す (追跡は、直す前の位置で続ける)
        for u in enemies:
            shift = ENEMY_FEET.get(u.get("type"))
            if shift:
                u["pos"] = [u["pos"][0], round(u["pos"][1] + shift, 2)]
                u["tile"] = [u["tile"][0], int(u["pos"][1])]
        # 種類がまだ確定していない個体の切り出しを、細かい間隔で残す (識別器の見本と、判定の検証の材料)
        settled_ids = beliefs.frozen_ids(enemy_squads)
        for u in enemies:
            if u.get("id") not in settled_ids:
                looks.add(now - start, u["id"], (unit_crop(full, u["bx"], u["y"]), background.crop(u["bx"], u["y"])))
        if SPAWN_DIR:
            # 出たばかりの相手のユニットの、レベル表示から下 340 画素を残す: 出現の時計 (= ゲームの上での位置) が写るので、
            # bot が求めた足元の位置と比べて、種類ごとのずれを測れる (tools/seg_diagnose.py enemy)
            for u in enemies:
                if u.get("age", 9.0) <= 3.2 and now - spawn_last.get(u.get("id"), 0.0) >= 0.12 and 80 <= u["bx"] <= 1000:
                    spawn_last[u.get("id")] = now
                    from PIL import Image
                    folder = Path(SPAWN_DIR) / match_name
                    folder.mkdir(parents=True, exist_ok=True)
                    Image.fromarray(full[u["y"]:u["y"] + 340, u["bx"] - 80:u["bx"] + 80]).save(
                        folder / f"{u.get('id', 0):04d}_{now - start:07.2f}_{u['y']}_{u['bx']}.jpg", quality=90)
        laps.lap("追跡・レベル・組・手がかりの掛け合わせ")
        # タワーの体力: いま変わりうるタワーは毎回読む (続く 2 枚の画面で同じ値なら採用される)。それ以外は 0.5 秒おき
        before_hp = dict(towers.hp)
        towers.update(full, now, _hot_towers(enemies, own.on_field(now), bool(pending_spells)))
        for name, hp in towers.hp.items():
            if hp is not None and before_hp[name] is not None and hp < before_hp[name]:
                tower_hit[name] = now
        laps.lap("タワーの体力を読む")
        enemy_levels.settle(enemies, enemy_tracker)
        planner.legalise(enemies, towers.hp)            # あり得ない位置 (川の中、タワーの上) は、ここで直してから先へ渡す     # 種類ごとのレベルを覚えて使い回す。レベルと合わない判定は直す
        enemy_elixir.update(now, enemies, elixir)
        unknown_units.observe(now, enemies, full, background)
        laps.lap("不明なコマの記録")
        # 防衛の区切り: レーンの自陣に敵が入ったら始め、いなくなって少し経ったら結果をまとめる
        for lane in ("left", "right"):
            threats = _lane_threats(enemies, lane)
            threat = sum(tactics.ENEMY_THREAT.get(u["type"], 2.0) for u in threats)
            ep = defenses.get(lane)
            if ep is None and threat > 0:
                ep = defenses[lane] = {"lane": lane, "start": now, "seen": now, "threat": 0.0, "spent": 0,
                                       "cards": [], "towers": dict(towers.hp), "target_type": "unknown"}
            if ep is None:
                continue
            if threat > 0:
                ep["seen"] = now
                if threat >= ep["threat"]:          # 攻めが一番大きかった時点の、主な敵の種類を覚えておく
                    ep["threat"], ep["target_type"] = threat, tactics.main_type(threats)
            if now - ep["seen"] > DEFENSE_QUIET_SEC or now - ep["start"] > DEFENSE_MAX_SEC:
                del defenses[lane]
                outcome = _defense_outcome(ep, towers.hp, now)
                learned = learning.update_defense(outcome)
                if match_log:
                    match_log.defense_outcome(outcome, learned)
                log(f"         防衛の結果 ({lane}、主な敵 {outcome['target_type']}): 攻め {outcome['threat']}、使用 {outcome['spent']} "
                    f"({', '.join(outcome['cards']) or 'なし'})、タワー被ダメージ {outcome['tower_damage']}。"
                    f"倒しきる目安 {learned['accept_clear_sec']} 秒、任せる下限 {learned['min_threat']}")
        # 撃った呪文の結果を確かめる: 着弾直前にいた敵のうち、着弾後に消えたものを数える
        for p in list(pending_spells):
            if "before" not in p and now >= p["impact"] - SPELL_BEFORE_SEC:
                p["before"] = _near(enemies, p["aim"], p["radius"] + 0.5)
            if "before" in p and now >= p["impact"] + SPELL_AFTER_SEC:
                pending_spells.remove(p)
                outcome = _spell_outcome(p, _near(enemies, p["aim"], p["radius"] + 2.5), towers.hp)
                learned = learning.update_spell(outcome)
                if match_log:
                    match_log.spell_outcome(outcome, learned)
                log(f"         呪文の結果: {outcome['card']} 見込み {outcome['predicted_value']} → "
                    f"{outcome['killed']} 体 (価値 {outcome['killed_threat']})、タワー {outcome['tower_damage']}。"
                    f"先読み倍率 {learned['lead_scale']}、実績の割合 {learned['value_ratio']}")
        # 自分のユニット: 画面の表示 (レベルの数字) を個体ごとに追いかけ、盤面の記憶の個体と結びつける。
        # 見た目の判定 (識別器) をするのは、まだどの個体のものか決まっていない表示だけ。結びついた表示は、
        # その個体のものとして追い続ける (個体は別のカードに変わらない) ので、毎回判定し直しても何も変わらない
        mine = [u for u in units if u["side"] == "own"]
        own_tracker.update(now, mine)
        mine = [u for u in mine if not u.get("fresh")]
        look = mine if own.world is None else board.unsettled(mine)
        for u, sc in zip(look, classify_many([(unit_crop(full, u["bx"], u["y"]), background.crop(u["bx"], u["y"])) for u in look])):
            u["scores"] = {k: round(v, 2) for k, v in sorted(sc.items(), key=lambda kv: -kv[1])[:3]}    # 見た目の判定 (出したカードとの照合に使う)
        sought = own_tracker.seek(now, "own", units, lambda *box: levels.gauges(full, "own", *box))
        healths.update(now, "own", mine + sought, [u["gauge"] for u in mine + sought])
        own_dead = own_tracker.deaths(now, lambda x, y, bar: levels.splash(full, x, y, bar))
        for d in own_dead:
            healths.died("own", d["id"], d["at"])
        own.observe(now, mine, enemies, [k for k, hp in towers.hp.items() if hp == 0])
        if segmenter is not None:
            seg_turn += 1
            if seg_turn % SEG_EVERY == 0:      # 輪郭の検出器で、まだ表示の出ていない自分のユニットの位置を画面に合わせる
                own.observe_shapes(now, segmenter.own_units(cap.frame))
                for fix in getattr(own, "shape_fixes", []):          # どれだけ直したかを、試合の記録に残す (あとで確かめる)
                    if match_log:
                        match_log._write("shape", **fix)
                own.shape_fixes = []
                laps.lap("輪郭の検出器")
        try:
            # 盤面の記憶から自分の個体を消すのは、追跡が「倒された」と決めたとき (しぶき) か、追跡も忘れたときだけ
            board.step(now, enemies, mine, towers.hp, held=own_tracker.held(), dead=[d["id"] for d in own_dead])
            for gone in board.reaped:                     # 表示が消えて盤面から外した自分の個体を、理由つきで記録に残す (あとで確かめる)
                if match_log:
                    match_log._write("own_gone", **gone)
            board.reaped = []
            est = board.enemy_hp()
            for u in enemies:                             # 体力の見積もりを記録にも残す (ゲージが読めない間も、与えたダメージぶん減らした値)
                if u.get("id") in est:
                    u["hp_est"] = est[u["id"]]
        except Exception as e:                           # 盤面の記憶が壊れても対戦は続ける (出した場所からの見積もりに戻る)
            if own.world is not None:
                log(f"盤面の記憶でエラー: {e!r}。見積もりに切り替えます")
            own.world = None     # 自分のユニット・建物が今も場にいるか、画面で確かめる
        if now >= next_log:
            next_log = now + LOG_EVERY_SEC
            if match_log:
                match_log.state(elixir, hand, dict(towers.hp), units, enemy_elixir=round(enemy_elixir.value, 1),
                                own_field=[[n, round(c, 2), round(r, 2), hp] for (n, c, r), hp in zip(own.on_field(now), own.on_field_hp(now))])   # 自分が出して、まだ場にいるとみなしているカード
        incoming = barrels.update(now, full, background, towers.hp, enemies)
        laps.lap("味方の読み取り・盤面の記憶・樽")
        while barrels.events and match_log:               # 樽を検知した時刻と、そのときの手札・エリクサーを記録に残す (反応できたかをあとで調べる)
            ev = barrels.events.pop(0)
            match_log._write("barrel", target=ev["target"], lands_in=ev["lands_in"], elixir=elixir, hand=[n for n, _ in hand])     # 樽が着地すると現れるゴブリン (仮の敵)
        # 目盛りが 1 つ上がった時刻 (上がる瞬間を見たときだけ)。「10 になる少し前に出す」のに使う
        if elixir != tick_elixir:
            tick_since = now if tick_elixir is not None and elixir == tick_elixir + 1 else None
            tick_elixir = elixir
        ctx = tactics.Context(now=now, elixir=elixir, elixir_since=tick_since, hand=hand, towers=dict(towers.hp),
                              enemy_elixir=enemy_elixir.value, match_time=now - start + START_LAG_SEC, enemy_deck=list(beliefs.deck),
                              enemies=[u for u in units if u["side"] == "enemy"] + incoming, own=own,
                              own_seen=[u for u in units if u["side"] == "own"],
                      last_defend=last_defend, tower_hit=tower_hit)
        if snaps and now >= next_snap:
            next_snap = now + SNAP_EVERY_SEC
            snaps.add("tick", ctx)
            laps.lap("盤面の保存")
        choice, candidates = tactics.decide(ctx, dry=True)
        laps.lap("何を出すかの判断 (模擬戦を含む)")
        loops, loop_time = loops + 1, loop_time + (time.time() - now)
        if choice is None:
            # 今は出せるものが無い: 「エリクサーが足りていたら何を出すか」を調べて、そのカードを先に選んでおく。
            # 出せるようになった瞬間に置く場所を 1 回タップするだけで済むので、そのぶん速く出せる
            if PRESELECT and now >= next_preselect:
                sig = tactics.signature(ctx, elixir=False)
                if sig != preselect_sig:                 # 盤面が前に調べたときと同じなら、答えも同じ: 調べ直さない
                    preselect_sig, next_preselect = sig, now + PRESELECT_EVERY
                    want, _ = tactics.decide(dataclasses.replace(
                        ctx, elixir=10, hand=[[n, n is not None] for n, _ in hand]), dry=True)
                    preselect_want = tuple(want.plays[0][:2]) if want is not None and want.plays else None
                # 先に選ぶのは、そのスロットの読みが落ち着いてから (配られる途中の読みで選ぶと、選んだスロットは読み直さないので、
                # 違うカードの名前のまま出してしまう)
                if preselect_want is not None and selected != preselect_want and hand_reader.stable(preselect_want[0], now):
                    ctl.tap(*card_xy(preselect_want[0]))
                    selected = preselect_want
                laps.lap("先に選ぶカードの判断 (模擬戦を含む)")
            time.sleep(0.01)
            continue

        if snaps:
            snaps.add("play", ctx)
        tactics.commit(ctx, choice)
        log(f"{now - start:5.1f}s  [{choice.tactic}] {choice.reason}")
        if match_log:
            match_log.decision(choice, candidates, elixir=elixir, since_tick=None if tick_since is None else now - tick_since)
        for i, (slot, name, (col, row)) in enumerate(choice.plays):
            before = read_elixir(cap.frame) or elixir
            if selected == (slot, name):
                ctl.tap(*tile_xy(col, row))      # もう選んである: 置く場所をタップするだけ
            else:
                ctl.play_card(slot, col, row)
            selected = None                      # 出せても出せなくても、選んだ状態は当てにしない (次は選び直す)
            preselect_sig = None
            hand_reader.played(slot, time.time())   # このスロットには次のカードが入ってくる: 読み直す
            # 続けて出すカードがあるときは長く待たない (呪文 2 枚の着弾をそろえるため)
            after = _wait_elixir_drop(cap, before, 0.3 if i + 1 < len(choice.plays) else CONFIRM_SEC)
            ok = after is not None and after < before
            if ok:
                last_elixir = after      # 出した直後はバーが読めないことがある。そのとき「満タンのまま」と思い込まないように
            played, failed = played + ok, failed + (not ok)
            if hasattr(ctl, "result") and after is not None:     # エリクサーが読めなかった (試合が終わった) ときは数えない
                ctl.result(ok)
            if ok and tactics.CARDS[name]["type"] == "spell":
                pending_spells.append({
                    "card": name, "aim": (col, row), "tactic": choice.tactic, "info": choice.info,
                    "radius": tactics.CARDS[name]["radius"], "towers": dict(towers.hp),
                    "impact": time.time() + tactics.spell_flight(name, col + 0.5, row + 0.5) - tactics.CAST_DELAY,
                })
            if ok and choice.tactic in ("defend", "assist", "cycle", "pull_building", "lure"):
                for lane in choice.lanes or (tactics.lane_of(col),):
                    ep = defenses.setdefault(lane, {"lane": lane, "start": now, "seen": now, "threat": 0.0,
                                                    "spent": 0, "cards": [], "towers": dict(towers.hp),
                                                    "target_type": "unknown"})
                    ep["spent"] += tactics.CARDS[name]["cost"]
                    ep["cards"].append(name)
            if ok:
                own.add(name, col, row, time.time())
                if own.world is not None and tactics.CARDS[name]["type"] in ("troop", "building"):
                    board.play(tactics.real_name(name), col, row)
                for lane in choice.lanes or ((tactics.lane_of(col),) if choice.tactic in ("defend", "assist") else ()):
                    last_defend[lane] = time.time()
            if match_log:
                match_log.action(name, slot, (col, row), before, after, ok, tactic=choice.tactic,
                                 cost=tactics.CARDS[name]["cost"])
            log(f"         {name} -> ({col},{row})  elixir {before} -> {after}{'' if ok else '  (出せなかった)'}")
        time.sleep(0.15)        # 手札の入れ替わりが画面に出るまで待つ
    cap.stop_video()
    looks.finish(beliefs, start)
    found = unknown_units.finish()
    if found:
        print(found, flush=True)     # 見分けられないコマがいた。写真を見て tools/unit_samples.py で名前を付ける
    print(laps.report(), flush=True)
    return played, failed


def main():
    with Capture() as cap, Controller() as ctl:
        cap.wait_frame()
        print("対戦画面を待っています...")
        if not wait_battle(cap):
            raise SystemExit("対戦が始まりませんでした")
        print("対戦開始")
        match_log = MatchLog()
        played, failed = run(cap, ctl, match_log=match_log)
        crowns = wait_result(cap)
        match_log.end(crowns)
        learning.update_exchange(match_log.damage("enemy"), match_log.spent, crowns)
        print(f"王冠 (自分, 相手): {crowns}")
        print(f"対戦終了: {played} 枚出した / {failed} 回出せなかった")
        print(f"与えたダメージ {match_log.damage('enemy')} / 受けたダメージ {match_log.damage('own')}")
        print(f"ログ: {match_log.path}")


if __name__ == "__main__":
    main()
