"""戦術ベースのボット。毎回、戦術の一覧 (tactics.py) から点数が一番高い案を選んで実行する。

    .venv/bin/python -m crbot.bot

対戦画面になるまで待ち、対戦が終わったら止まる。
対戦中の状態 (エリクサー、手札、タワー HP、ユニットの位置)、選んだ戦術とその理由、
出したカードを logs/ に記録する。
"""
import os
import time
from pathlib import Path

from .capture import Capture
from .cards import read_hand
from .controller import Controller
from .matchlog import MatchLog
from .menu import wait_result
from .state import read_elixir
from . import learning, tactics
from .towers import TowerTracker
from .units import EnemyTracker, find_units

BATTLE_END_SEC = 4.0              # これだけ対戦画面が見えなければ終了とみなす
CONFIRM_SEC = 0.5                 # 出した後、エリクサーが減るのを待つ時間
LOG_EVERY_SEC = 0.5               # 状態をログに書く間隔
SPELL_BEFORE_SEC = 0.15           # 着弾のこれだけ前に「着弾直前の敵」を記録する
SPELL_AFTER_SEC = 1.2             # 着弾のこれだけ後に「着弾後の敵」を見て、消えた敵を数える
SAME_UNIT_DIST = 1.5              # 着弾前後で、同じ種類の敵がこの距離以内にいれば同じ個体 (生き残った) とみなす
# 環境変数 CRBOT_FRAMES にフォルダを指定すると、対戦中の画面を FRAME_EVERY_SEC ごとに JPEG で保存する
# (敵ユニットの見本を増やしたり、後から試合を見返したりするため)
FRAME_DIR = os.environ.get("CRBOT_FRAMES")
FRAME_EVERY_SEC = 1.5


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
            if u["type"] != "goblin_hut" and ((u["pos"][0] - cx) ** 2 + (u["pos"][1] - cy) ** 2) ** 0.5 <= radius]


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
        "predicted_value": p["info"].get("value"),
        "targets_at_impact": len(p["before"]),
        "killed": len(killed),
        "killed_threat": round(sum(tactics.ENEMY_THREAT.get(k[0], 2.0) for k in killed), 2),
        "tower_damage": tower_damage,
        "cast_row": p["info"].get("cast_row"),
        "aim_row": p["aim"][1] + 0.5,
        "impact_row": round(sum(b[2] for b in p["before"]) / len(p["before"]), 2) if p["before"] else None,
    }


def run(cap, ctl, log=print, match_log=None):
    """1 試合ぶん回す。出した回数と、出せなかった回数を返す。"""
    played = failed = 0
    last_seen = start = time.time()
    towers = TowerTracker()
    own = tactics.OwnUnits()
    enemy_tracker = EnemyTracker()
    last_defend = {}
    tower_hit = {}
    next_log = 0.0
    loops, loop_time = 0, 0.0
    last_elixir = 0
    pending_spells = []      # 撃った呪文のうち、結果をまだ確かめていないもの
    frame_dir, next_frame = None, 0.0
    if FRAME_DIR:
        frame_dir = Path(FRAME_DIR) / time.strftime("%Y%m%d-%H%M%S")
        frame_dir.mkdir(parents=True, exist_ok=True)
    while True:
        elixir = read_elixir(cap.frame)
        now = time.time()
        hand = read_hand(cap.frame)
        if elixir is None and any(name for name, _ in hand):
            # 手札は見えているのにバーが読めない: 満タンの表示がバーに重なっている
            elixir = 10 if last_elixir >= 9 else last_elixir
        if elixir is None:
            if now - last_seen > BATTLE_END_SEC:
                break
            time.sleep(0.05)
            continue
        last_elixir = elixir
        last_seen = now
        full = cap.full_frame()
        units = find_units(full)
        if frame_dir and now >= next_frame:
            next_frame = now + FRAME_EVERY_SEC
            from PIL import Image
            Image.fromarray(full).save(frame_dir / f"{now - start:06.1f}.jpg", quality=90)
        enemies = enemy_tracker.update(now, [u for u in units if u["side"] == "enemy"])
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
        if now >= next_log:
            next_log = now + LOG_EVERY_SEC
            # 続く 2 フレームで読んで、同じ値なら採用される (TowerTracker)。
            # 間隔を空けると、連続してダメージを受けている間ずっと値が合わず更新が遅れる
            towers.update(full)
            seen = cap.count
            while cap.count == seen and time.time() - now < 0.2:
                time.sleep(0.005)
            before_hp = dict(towers.hp)
            towers.update(cap.full_frame())
            for name, hp in towers.hp.items():
                if hp is not None and before_hp[name] is not None and hp < before_hp[name]:
                    tower_hit[name] = now
            if match_log:
                match_log.state(elixir, hand, dict(towers.hp), units)

        ctx = tactics.Context(now=now, elixir=elixir, hand=hand, towers=dict(towers.hp),
                              enemies=[u for u in units if u["side"] == "enemy"], own=own,
                      last_defend=last_defend, tower_hit=tower_hit)
        choice, candidates = tactics.decide(ctx)
        loops, loop_time = loops + 1, loop_time + (time.time() - now)
        if choice is None:
            time.sleep(0.01)
            continue

        log(f"{now - start:5.1f}s  [{choice.tactic}] {choice.reason}")
        if match_log:
            match_log.decision(choice, candidates)
        for i, (slot, name, (col, row)) in enumerate(choice.plays):
            before = read_elixir(cap.frame) or elixir
            ctl.play_card(slot, col, row)
            # 続けて出すカードがあるときは長く待たない (呪文 2 枚の着弾をそろえるため)
            after = _wait_elixir_drop(cap, before, 0.3 if i + 1 < len(choice.plays) else CONFIRM_SEC)
            ok = after is not None and after < before
            played, failed = played + ok, failed + (not ok)
            if ok and tactics.CARDS[name]["type"] == "spell":
                pending_spells.append({
                    "card": name, "aim": (col, row), "tactic": choice.tactic, "info": choice.info,
                    "radius": tactics.CARDS[name]["radius"], "towers": dict(towers.hp),
                    "impact": time.time() + tactics.spell_flight(name, col + 0.5, row + 0.5) - tactics.CAST_DELAY,
                })
            if ok:
                own.add(name, col, row, time.time())
                for lane in choice.lanes or ((tactics.lane_of(col),) if choice.tactic == "defend" else ()):
                    last_defend[lane] = time.time()
            if match_log:
                match_log.action(name, slot, (col, row), before, after, ok, tactic=choice.tactic)
            log(f"         {name} -> ({col},{row})  elixir {before} -> {after}{'' if ok else '  (出せなかった)'}")
        time.sleep(0.15)        # 手札の入れ替わりが画面に出るまで待つ
    if loops:
        log(f"判断 1 周の平均 {loop_time / loops * 1000:.0f} ms ({loops} 周)")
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
        print(f"王冠 (自分, 相手): {crowns}")
        print(f"対戦終了: {played} 枚出した / {failed} 回出せなかった")
        print(f"与えたダメージ {match_log.damage('enemy')} / 受けたダメージ {match_log.damage('own')}")
        print(f"ログ: {match_log.path}")


if __name__ == "__main__":
    main()
