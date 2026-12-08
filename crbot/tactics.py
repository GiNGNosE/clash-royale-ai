"""戦術の一覧。毎回、使える戦術がそれぞれ「こう出したい」という案 (Proposal) を出し、
点数が一番高い案を実行する。案には理由の文が付くので、ログを見れば何をしようとしたか分かる。

役割 (タンク、補助) はカードごとに固定しない。カード性能表 (carddata.json) の数値から、
「A は B の盾になれるか」をその都度計算する。ジャイアントが手札になければナイトが盾になる。

点数 = 戦術ごとの重み (WEIGHTS) x 状況による係数。重みは crbot/weights.json があればそれで上書きする
(後で対戦結果や人の評価から調整するための入口)。
"""
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

from . import learning, planner, threat

_HERE = Path(__file__).parent
CARDS = json.loads((_HERE / "carddata.json").read_text())
LEARNED = learning.load()         # 対戦結果から直した数字 (試合ごとに読み直される)

WEIGHTS = {
    "spell_finisher": 5.0,   # 呪文で届くタワーを仕留める
    "pull_building": 1.6,    # 建物しか狙わない敵 (ジャイアントなど) を、中央に置いた建物へ誘導する
    "defend": 1.0,           # 自陣に入ってきた敵を止める
    "assist": 1.1,           # 敵に殴られている味方ユニットの所へ、援護を直接出す
    "cycle": 1.0,            # 守れるカードが手札に無いとき、安いカードを出して次の守りのカードを引く
    "lure": 1.05,            # 守れるカードが手札に無いとき、どのユニットでもよいので中央に置いて敵を釣る
    "punish": 1.6,           # 相手のエリクサーが尽きている (と推定できる) ときに、橋前から圧力カードで攻める
    "counter_pressure": 0.9, # 守れるカードが手札に無いとき、逆サイドに攻めを仕掛ける
    "spell_value": 0.9,      # 呪文のコスト以上の敵をまとめて消せるときに撃つ
    "support_tank": 0.8,     # 前にいる盾役の後ろに補助を付ける
    "tank_in_front": 0.8,    # 橋に近づいた補助の前に盾役を置く
    "bridge_push": 0.7,      # 橋前から盾役と補助を続けて出す
    "pressure_push": 0.6,    # 単体でも圧力になる足の速いカードを、橋前から出して攻めを始める
    "tank_push": 0.6,        # 盾役を後ろから出して攻めを始める
    "build": 0.5,            # 余裕があるときに建物を置いておく
    "cycle_hand": 0.35,      # 使い道の無いカードで手札が詰まっているとき、安いカードを出して回す
    "avoid_leak": 0.3,       # エリクサーが溢れる前に何か出す
}
_weights_file = _HERE / "weights.json"
if _weights_file.exists():
    WEIGHTS.update(json.loads(_weights_file.read_text()))

LANE_COL = {"left": 3, "right": 14}
PRINCESS_TILE = {"left": (3, 7), "right": (14, 7)}     # 敵プリンセスタワー (呪文の狙い)
KING_TILE = (8, 3)                                      # 敵キングタワー
RIVER_ROW = 16                # これ以上の row は自陣側
OWN_FIRST_ROW = 17            # 自陣でカードを置ける、いちばん前の row (15 と 16 は川)
BACK_ROW = 30                 # キングタワーの横 (後ろから出して時間を稼ぐ場所)
OWN_KING_COLS = (7, 10)       # 自分のキングタワーが占める列 (行 27〜30)。その上には置けない
BACK_COL = {"left": OWN_KING_COLS[0] - 1, "right": OWN_KING_COLS[1] + 1}      # キングタワーのすぐ横の列 (6 と 11)。後ろから出すときの、いちばん中央寄りの置ける列
ENEMY_TOWER_ROW = 9           # ユニットが敵プリンセスタワーを殴り始めるあたり

TANK_RATIO = 2.0              # A の体力が B の 2 倍以上なら、A は B の盾になれる
OFFENSE_TANK_FIT = 0.8        # 攻めの盾役にするのは、デッキのユニットのこの割合以上の盾になれるカードだけ
                              # (ジャイアントは 1.0。ナイトは 0.6 なので攻めの盾にはせず、守りに取っておく)
TANK_SOAK_MIN = 8.0           # 攻めの盾役は「体力 ÷ 火力」がこれ以上のカードだけ (殴られ役であって、火力役ではない)。
                              # ジャイアント 24、ナイト 10、ミニペッカ 3
SUPPORT_MIN = 90              # 攻めの補助にするのは、補助としての価値がこれ以上のカードだけ
                              # (ナイトは 72 で対象外。火力の出る遠距離・飛行・高火力の近接が対象)
FRAGILE_HP = 300              # 1 体の体力がこれ未満のユニットは、攻めの補助としての価値を割り引く
SPLASH_SUPPORT = 1.5          # 範囲攻撃のユニットの、攻めの補助としての価値に掛ける
MEET_ROW = 14                 # 敵プリンセスタワーの射程に入る row (タワーの row 6.5 + 射程 7.5)。攻めの盾役と補助はここへ同時に着かせる
FLYING_SUPPORT_ROW = 19       # 飛んでいる速い補助は、盾役がこの row (橋の手前) まで進んでから付ける
                              # (1.0 にするとタワーに着くまで追い付かない = かなり後ろに置く)
TIGHT_GAP = 1.0               # 盾役と近接ユニット (ゴブリンなど) の間隔。密着しているほど強い
LOOSE_GAP = 3.0               # 盾役と遠距離ユニットの間隔。離しておくと一緒に巻き込まれにくい
FORM_EARLY_ELIXIR = 9         # エリクサーがここまで貯まったら、直前まで待たずに盾役を前に置く
SUPPORT_AT_ROW = 20           # 後ろから出した盾役がこの row (橋の手前) まで来てから補助を付ける。
                              # それまでは出さずにエリクサーを貯める (早く出すと補助だけ先に処理されやすい)
SUPPORT_EARLY_ELIXIR = 9      # ただしエリクサーがここまで貯まったら、溢れる前に付け始める
SUPPORT_TANK_MIN_ROW = 14     # 盾役がこの row より先 (敵陣の奥) まで進んでいたら、補助は出さない
                              # (今から出しても追い付かず、補助だけが橋前に 1 体で立つことになる)
CLEAR_RADIUS = 5.0            # 攻めのユニットを置く場所から、この距離以内に敵がいたら置かない
# 相手のエリクサーの推定
ELIXIR_START = 5.0            # 試合開始時のエリクサー
ELIXIR_SEC = 2.8              # 1 個貯まる秒数 (通常時)
DOUBLE_ELIXIR_AT = 120.0      # 試合開始からこの秒数で 2 倍速
TRIPLE_ELIXIR_AT = 240.0      # この秒数で 3 倍速 (延長の後半)
ENEMY_CONFIRM_SEC = 0.6       # 新しい敵がこの秒数見え続けたら「相手がカードを出した」と数える (ちらつきを数えない)
REACQUIRE_SEC = 1.5           # 見失った敵のそばにこの秒数以内に現れた敵は、同じ個体の見直し (または中から出た兵) とみなす
REACQUIRE_DIST = 2.5
SPAWN_DIST = 2.5              # 敵の建物からこの距離以内に現れた敵は、建物から出た兵とみなす (カードではない)
PUNISH_ENEMY_ELIXIR = 3.0     # 相手の推定エリクサーがこれ以下なら「守るエリクサーが無い」とみなして攻める
PUNISH_MIN_TIME = 15.0        # 試合開始からこの秒数は推定が当てにならないので、この攻めはしない
TOWER_FRONT_ROW = 25.5        # 自分のプリンセスタワーの前 (敵がここに着くとタワーを殴り始める)
ENGAGE_SEC = 3.5              # 敵がタワーの前に着くまでの残り時間がこれを切ったら守りを出す
SPLASH_WATCH_ROW = 9          # 範囲攻撃の敵がこの row より手前にいたら、脆いユニットは出さない
ENGAGE_ROW = 22               # 守りを出すのは、敵の先頭がこの row まで来てから (タワーのすぐ前まで引きつける)
TANK_ENGAGE_ROW = 24          # 来ているのが遅い盾役だけのときは、ここまで待ってから守る。
                              # 後ろから補助が出てくることが多いので、それを見てから何を出すか決める
DEFEND_ROW = 23               # 近接の守りを置く一番前の row (タワーの目の前)
RANGED_DEFEND_ROW = 25        # 遠距離の守りを置く一番前の row (タワーの横〜後ろ)
QUIET_BACK_BONUS = 2.0        # 相手が仕掛けてきていないとき、後ろから出す攻めの点数に掛ける
QUIET_BRIDGE_PENALTY = 0.5    # 同じく、橋前から急ぐ攻めの点数に掛ける
PUSH_ELIXIR = 8               # 攻めを始めるエリクサー (盾の後に補助を出す余裕を残す)
SPELL_MIN_RATIO = 0.8         # 呪文で消せる敵の脅威が、呪文のコストのこの割合以上なら撃つ
BRIDGE_ROW = 17               # 敵プリンセスタワーが残っているレーンで、一番前に置ける row (橋の手前)
POCKET_ROW = 11               # 敵プリンセスタワーを倒したレーンで、一番前に置ける row (川の向こう 4 マス)
LEAK_ELIXIR = 10
LEAK_MIN = 1.0                # 「あふれて損をする」とみなす、相手より多くあふれる量の下限 (自分のエリクサーは 1 刻みでしか読めないので、それ未満の差は区別できない)


WAIT_UNTIL_SEC = 116.0        # 「相手もあふれているなら待つ」を使うのは、試合開始からこの秒数まで (残り 1 分 4 秒まで)。ユーザーの指示 (2026-12-08):
                              # それ以降は、こちらが出して相手が応じる頃に 2 倍タイムに入るので、待たずに出す。出さないまま止まる不具合への歯止めでもある


PLAY_TIMING = json.loads((Path(__file__).parent / "play_timing.json").read_text())      # 実機で測った値 (tools/measure_play_delay.py)


def full_soon(ctx):
    """満タン、または「今合図を送れば、ちょうど 10 になるところでカードが出る」か。
    バーは 1 目盛りずつ増える。9 に上がった時刻 + 1 個が貯まる秒数 = 10 になる時刻で、合図からエリクサーが減るまでの遅れと
    判断 1 周の時間のぶんだけ前に送る (どれも実機で測った値。9 に上がってから、1 倍で約 2.5 秒後、2 倍で約 1.1 秒後)。
    9 に上がる瞬間を見ていなければ、10 になるまで待つ。"""
    if ctx.elixir >= LEAK_ELIXIR:
        return True
    if ctx.elixir != LEAK_ELIXIR - 1 or ctx.elixir_since is None:
        return False
    speed = 3 if ctx.match_time >= TRIPLE_ELIXIR_AT else 2 if ctx.match_time >= DOUBLE_ELIXIR_AT else 1
    lead = PLAY_TIMING["delay_sec"]["median"] + PLAY_TIMING["loop_sec"]["mean"]
    # 1 個が貯まる秒数は倍率で変わる: 1 倍と 2 倍は実機で測った値、3 倍は測っていないので 1 倍の 1/3 とする
    regen = {1: PLAY_TIMING["regen_sec"]["median"], 2: PLAY_TIMING["regen_sec_x2"]["median"]}.get(speed, PLAY_TIMING["regen_sec"]["median"] / speed)
    return ctx.now - ctx.elixir_since >= regen - lead


def full_elixir(ctx):
    """あふれの計算に使うエリクサー: もうすぐ満タン (full_soon) なら満タンとして数える。"""
    return LEAK_ELIXIR if full_soon(ctx) else ctx.elixir


def leak_free(ctx):
    """待つとあふれて損になるエリクサー。試合開始から WAIT_UNTIL_SEC までは、相手との差で数える (相手も同じだけ
    あふれていれば損ではない)。それ以降は、自分があふれるぶんをそのまま損とする。"""
    return threat.leak(full_elixir(ctx), ctx.enemy_elixir if ctx.match_time < WAIT_UNTIL_SEC else None)


def leaking(ctx):
    """満タンで、待つと損になるか。序盤 (WAIT_UNTIL_SEC まで) は、相手も同じだけあふれているなら待っても損ではない。"""
    return full_soon(ctx) and leak_free(ctx) >= LEAK_MIN
DEFEND_COOLDOWN = 1.5         # 同じレーンに守りを出してから、次を出すまでの秒数 (出した結果が画面に出るのを待つ)

# 敵ユニットの種類ごとの値 (enemydata.json、tools/build_carddata.py が公開データから作る)。
# threat: 1 体あたりエリクサー何個ぶんか (カードのコスト ÷ 体数)、hp、speed (タイル / 秒)、
# flying (飛行)、buildings_only (建物しか狙わない盾役)。見分けられない敵は "unknown" の値を使う
ENEMY = json.loads((_HERE / "enemydata.json").read_text())
ENEMY_THREAT = {k: v["threat"] for k, v in ENEMY.items()}
ENEMY_HP = {k: v["hp"] for k, v in ENEMY.items()}
ENEMY_SPEED = {k: v["speed"] for k, v in ENEMY.items()}
ENEMY_TANKS = {k for k, v in ENEMY.items() if v["buildings_only"]}
ENEMY_FLYING = {k for k, v in ENEMY.items() if v["flying"]}
ENEMY_SPAWNERS = {"witch"}                                             # 歩きながら兵を出し続ける敵
ENEMY_SPAWNED = {k for k, v in ENEMY.items() if v.get("spawned")}       # カードではなく、建物が壊れて出てくる敵
ENEMY_BUILDINGS = {k for k, v in ENEMY.items() if v["speed"] == 0}     # 動かない敵 (小屋、墓石など)
DEFEND_MIN_THREAT = 2.0       # 脅威の合計がこれ未満ならタワーに任せて何も出さない (初期値。結果から学ぶ)
WEAK_TOWER_HP = 500           # 守るタワーの HP がこれ未満なら、小さな脅威でも守る
STOP_ROW = 24.0               # 敵がこの row あたりでこちらのタワーを殴り始めて止まる
INSTANT_SPELL_SPEED = 200.0   # 飛ばずにその場に落ちる呪文 (性能表の speed が 0。ザップなど) はほぼ一瞬で届くとみなす
SPELL_FROM = (8.5, 29.0)      # 呪文が飛んでくる元 (自分のキングタワー)
CAST_DELAY = 0.35             # 決めてから呪文が飛び始めるまで (入力の遅れ)
DEPLOY_DELAY = 1.3            # 決めてからユニットが動き出すまで (入力の遅れ + 出現時間 1 秒)
FINISHER_MIN_HP = 10          # 呪文で仕留めにいくタワーの残り HP の下限 (これ未満は読み違いを疑う)
TOWER_BUSY_SEC = 4.0          # タワーがこの秒数以内に HP を減らしていたら、誰かが殴っている最中とみなす
INCOMING_ROW = 8              # 敵がこの row より手前 (こちら寄り) にいたら「向かってきている」とみなす
OFFENSE = {"punish", "support_tank", "tank_in_front", "bridge_push", "tank_push", "pressure_push", "cycle_hand", "avoid_leak"}
# 守りの「足りているか」の目安。経験則なので、後で対戦結果や人の評価から調整する対象
# 模擬戦 (duel) の設定
DUEL_SEC = 12.0               # ここまで進めて決着が付かなければ打ち切る
DUEL_STEP = 0.1
DEPLOY_SEC = 1.0              # カードを出してから動き出すまで
DUEL_HEAD_MAX = 3.0           # 射程の差で一方的に撃てる時間の上限
DUEL_SPLASH_TARGETS = 5       # 範囲攻撃 1 回に巻き込める最大の体数 (全員が固まっているとは限らないので)
RESERVE_MAX_CARDS = 3         # 守り用に取っておくカードの見積もりで、足していく枚数の上限
COVER_LOSS = 1.0              # 今の守りで受けるタワーのダメージがエリクサーこの個数ぶん以下なら「足りている」
DUEL_TIME_COST = 0.1          # 守りが 1 秒長引くことの損 (エリクサー換算。タワーのダメージとは別に、手がふさがるぶん)
DUEL_LEFT_COST = 2.0          # 倒しきれずに残った敵の脅威 1 あたりの損
DUEL_ALIVE_GAIN = 0.3         # 生き残ったユニットの価値 (コストに対する割合)
# 自分のプリンセスタワーが 1 秒に与えるダメージ (towerdata.json、tools/build_carddata.py がキングレベルから作る)
_tower_file = _HERE / "towerdata.json"
TOWER_DPS = json.loads(_tower_file.read_text())["princess_dps"] if _tower_file.exists() else 60
DEFENDER_LIFE = 8.0           # 守りに出したユニットを「まだ守っている」とみなす秒数
PULL_TILE = {"left": (8, 21), "right": (9, 21)}   # 誘導用の建物を置く場所 (中央、川から 4 マス)
ESCORT_ENGAGE_ROW = 18        # 盾役に付いて来た補助がこの row まで来たら (橋を渡りきったら) 補助を倒しに行く
ESCORT_BEHIND_ROWS = 6        # 盾役の後ろ、この row 数以内にいる敵を「付いて来ている補助」とみなす
PULL_LATEST_ROW = 20          # 盾役がこの row まで来たら、補助の処理を待たずに誘導の建物を置く
CROWD_SIZE = 3                # 同じレーンにこの体数以上の敵が来たら「たくさん来た」とみなす
FAST_CLEAR_SEC = 6.0          # 手札のユニットがこの秒数以内に片付けられるなら、建物より先にそれを出す
# 中央への誘導: 敵のユニット (建物狙い以外) は、近くに出たこちらのユニットへ向きを変えて追ってくる。
# 守りのユニットをレーンの真上ではなく中央寄りに置けば、敵は中央へ曲がり、両方のタワーの射程の中で戦うことになる
LURE_COLS = 3                 # 敵の位置から中央へ寄せるマス数 (敵がこちらに気付く距離 = 5 マスほどの内側に収める)
LURE_AHEAD = 2                # 敵の進む先 (タワー側) へずらすマス数
LURE_ROWS = (19, 23)          # 釣るユニットを置く row の範囲 (両方のタワーの射程が重なるあたり)
LURE_ENGAGE_ROW = 20          # 敵がこの row まで来たら釣りに出る (これより手前だと、釣り場がタワーの射程の外になる)
LURE_LATEST_ROW = 22          # 敵がこの row を過ぎたら、もうタワーを殴り始めるので釣れない
PLANNED_TACTICS = {"tank_in_front", "tank_push"}   # 模擬戦で「ほかの出し方の方が得ではないか」を確かめる攻めの案
PLAN_MARGIN = 2.0             # ほかの出し方がエリクサーこの個数ぶん以上得なら、いまの案は捨てる
REGULATION_SEC = 180.0        # 試合の長さ (延長を除く)
LATE_SEC = 60.0               # 残りがこの秒数を切ったら「終盤」。勝っていなければ、守りに残すぶんを減らし始める
PRESSURE_KEEP = 3             # 圧力カードを単体で出すとき、守りのカード 1 枚ぶんとして残すエリクサー
PUNISH_KEEP = 3               # 攻められている最中に橋前攻めをするなら、守り用にこれだけエリクサーを残す
REINFORCE_ARRIVE_SEC = 5.0    # 橋前から出した加勢が、敵タワーのまわりの戦いに届くまでのおおよその秒数
REINFORCE_GUARD_ROW = 12      # 攻めの加勢で「相手の守り」と数えるのは、この row より奥 (敵タワーのまわり) にいる敵
REINFORCE_KILL_SEC = 6.0      # 加勢に出すのは、相手の守りをこの秒数以内に倒せるカードだけ
BRIDGE_CORNER = 1             # 橋の正面の列から、外側の角までの列数
OPENING_SEC = 25.0            # 試合開始からこの秒数は、相手が動くまで自分から攻めを始めない
TANK_PUSH_ENEMY_ELIXIR = 5.0  # 相手の推定エリクサーがこれ以下なら、満タンでなくても盾役を後ろから出して攻めを始める
TANK_CONFIRM_SEC = 0.6        # 建物狙いの敵と判定された個体が、この秒数見え続けてから誘導の建物を置く
PULL_EARLY_ROWS = 5           # 敵の速さが 1 タイル/秒 速いごとに、誘導の建物をこの row 数だけ早く置く
PULL_FROM_ROW = 15            # 敵の盾役がこの row まで来たら誘導の建物を置く (橋を渡る頃)
BUILD_ELIXIR = 7              # 相手が動いていないときに建物を置いておくエリクサー
RANGED_MIN = 3.0              # 射程がこれ以上のユニットは「遠距離」として、敵から離して置く
RANGE_MARGIN = 1.0            # 射程ぎりぎりではなく、これだけ内側に置く (敵が動いても届くように)
HOME = (8.5, 27.0)            # 自分のキングタワーの前。遠距離はここへ向かう方向に下げて置く
SWARM_SIZE = 3                # これ以上固まっていたら群れとみなして範囲呪文を考える
QUIET_MAX_THREAT = 2.0        # 場の敵ユニットの脅威の合計がこれ未満なら「相手は仕掛けてきていない」
ASSIST_MIN_ROW = 18           # 援護を出すのは、戦っている場所がこの row より手前 (自陣の中、タワーの射程が届くあたり) のときだけ
ASSIST_RANGED_ROW = 22        # 遠距離の援護を置く一番前の row
COUNTER_ROW = 10              # 敵ユニットがこの row より手前に出てきていたら「こちらへ向かってきている」
LEVEL_BONUS = 0.08            # カードのレベルが平均より 1 高いごとに、そのカードを使う案の点数に足す割合
PRESSURE_MIN = 100            # 単体で橋前に出してよいのは、圧力の目安がこれ以上のカードだけ
MIRROR_MIN_COST = 3           # ミラーで写すのは、コストがこれ以上のカードだけ (上乗せ 1 が 3 割強までで済む)
MIRROR_ANY_ELIXIR = 9         # エリクサーがここまで貯まっていれば、安いカードでも写してよい
SECOND_BUILDING_ELIXIR = 9    # 建物が 1 つ残っているときに、2 つ目を置いておくエリクサー
BUILDING_DEFEND_THREAT = 3.0  # 地上の攻めの脅威がこれ以上なら、建物を置いて受け止める
MAX_BUILDINGS = 2             # 同時に置いておく自分の建物の上限
BUILDING_GAP_SEC = 8.0        # 誘導の建物を続けて置くときの間隔 (秒)
DEAD_HAND = 2                 # 手札のうち今は使い道の無いカードがこの枚数以上なら、安いカードを出して手札を回す
HAND_CYCLE_ELIXIR = 7         # そのときに必要なエリクサー (回した後に、引いたカードを出せる余裕を残す)
HAND_CYCLE_MAX_COST = 2       # 手札を回すだけのために出してよいカードのコスト
CYCLE_MAX_COST = 3            # 手札を回すために出してよいカードのコストの上限
FIGHT_RADIUS = 3.0            # ダメージを受けている味方からこの距離以内の敵を「その味方と戦っている敵」とみなす
ASSIST_COOLDOWN = 2.5         # 同じレーンに援護を続けて出すときの間隔 (秒)
COUNTER_COOLDOWN = 4.0        # 逆サイドへの攻め・手札回しを続けて出すときの間隔 (秒)
LINGER_SEC = 10.0             # 敵タワーに着いた後、ユニットが生きているとみなす秒数


def lane_of(col):
    return "left" if col < 9 else "right"


def real_name(name):
    """ミラーなら、いま写しているカードの名前。それ以外はそのまま。"""
    return CARDS[name].get("mirror_of", name)


_DECK_NOW = set()      # 今のデッキのカード名 (decide が毎回更新する)


def level_factor(name):
    """カードのレベルが、使えるカード全体の平均よりどれだけ高いかに応じた点数の倍率。
    レベルが高いカードほど同じコストで強い (相手より数値で勝ちやすい) ので、そのカードを使う案を選びやすくする。
    ミラーは写したカードより 1 レベル高く出る。"""
    # 比べる相手は今のデッキのカード (この試合で手札に見えたもの)。まだ見えていなければ、使えるカード全部
    names = [n for n in _DECK_NOW if n != "mirror"] or [n for n in CARDS if n != "mirror"]
    levels = [CARDS[n]["level"] for n in names if "level" in CARDS[n]]
    if not levels or "level" not in CARDS[name]:
        return 1.0
    level = CARDS[name]["level"] + (1 if CARDS[name].get("mirror_of") else 0)
    return 1.0 + LEVEL_BONUS * (level - sum(levels) / len(levels))


def set_mirror(own, elixir=0):
    """ミラーの中身を決める: 直前に出したカードの写しで、コストは +1 (まだ何も出していなければ使えない)。
    こうしておくと、どの戦術も「手札にもう 1 枚ある、少し高いカード」としてミラーを普通に選べる。

    上乗せの 1 エリクサーは、安いカードほど割高になる (コスト 1 のスケルトンを写すと 2 倍払うことになる)。
    そこで、写して割に合うコスト (MIRROR_MIN_COST) 以上のカードが直前のときだけ使えることにする。
    エリクサーが溢れそうなときは、割高でも使ってよい。
    """
    if "mirror" not in CARDS:
        return
    last = own.last_played()
    worth = last and (CARDS[last]["cost"] >= MIRROR_MIN_COST or elixir >= MIRROR_ANY_ELIXIR)
    CARDS["mirror"] = ({**CARDS[last], "cost": CARDS[last]["cost"] + 1, "mirror_of": last} if worth
                       else {"type": "mirror", "cost": 99})


def is_troop(name):
    return CARDS[name]["type"] == "troop"


def can_tank(a, b):
    """カード a はカード b の盾になれるか (a の体力が b の 1 体ぶんの TANK_RATIO 倍以上)。"""
    return is_troop(a) and is_troop(b) and a != b and CARDS[a]["hp"] >= TANK_RATIO * CARDS[b]["hp"]


def attackers(ctx):
    """相手の攻め: 場に出ている敵ユニット (建物以外)。敵陣の奥に出たばかりのものも、いずれこちらへ来るので含める。"""
    return [u for u in ctx.enemies if u["type"] not in ENEMY_BUILDINGS]


def board_quiet(ctx):
    """相手が何も仕掛けてきていないか。敵ユニットがどこかに出ていて、脅威の合計が守る下限以上なら、
    まだ敵陣にいても「攻めが迫っている」とみなす (その間は、後ろからゆっくり出す展開はしない)。"""
    if any(u["tile"][1] >= RIVER_ROW for u in attackers(ctx)):
        return False         # 川を渡ってこちらの陣地に入った敵がいる。種類を見誤っていても (脅威を小さく見積もっても)、攻めは攻め
    return sum(ENEMY_THREAT.get(u["type"], 2.0) for u in attackers(ctx)) < QUIET_MAX_THREAT


def opening(ctx):
    """試合開始直後か。相手がまだ何も出していないうちは、こちらから高いカードで攻めを始めない
    (相手が先に動いたら、その時点で開始直後の扱いは終わり)。"""
    return ctx.match_time < OPENING_SEC and not attackers(ctx)


def lane_guard(ctx, lane):
    """lane の敵陣側に残っている相手の守り (ユニットと建物) の大きさ。エリクサー換算。"""
    return sum(max(ENEMY_THREAT.get(u["type"], 2.0), ENEMY[u["type"]].get("cost", 0) if u["type"] in ENEMY else 0)
               for u in ctx.enemies if lane_of(u["tile"][0]) == lane and u["tile"][1] <= RIVER_ROW)


def attack_options(ctx, cards):
    """攻めに出すカード cards = [(スロット, カード名), ...] の「出し方」の候補を並べる。
    どれが良いかはここでは決めない (planner が模擬戦で比べる)。候補にするのは意味のある場所だけ:
    両レーンの橋前、川を飛び越えられるカードは盤面の両端、盾役は両レーンの一番後ろ。"""
    out = []
    for slot, name in cards:
        c = CARDS[name]
        for lane in ("left", "right"):
            if ctx.towers.get(f"enemy_{lane}") == 0:
                out.append((slot, name, (LANE_COL[lane], POCKET_ROW)))     # 倒したレーンは、敵陣の中から出せる
                continue
            if c.get("jumps_river"):
                out.append((slot, name, (0 if lane == "left" else 17, BRIDGE_ROW)))     # 得が同じなら端を先に
            out.append((slot, name, (LANE_COL[lane], BRIDGE_ROW)))
            if is_soaker(name):
                out.append((slot, name, (BACK_COL[lane], BACK_ROW)))
    return out


THREAT_GATE = True            # 攻めの案を、脅威の見積もり (threat.py) で測って、得にならないものを捨てる
PLAN_MIN_SEC = 3.0            # 出したユニットが橋に着くまでこれ以上かかるなら、その間に貯まるエリクサーで足す補助も込みで測る
SUPPORT_BEHIND = 3.0          # そのとき補助を置く場所: 先頭の何マス後ろか
GUARD_NAMES = {"swarm": "群れの守り", "single": "硬い単体の守り", "building": "建物", None: "何も出さない"}


def lane_target(ctx, lane):
    """lane から攻めたときに殴るタワー: プリンセスタワーが残っていればそれ、折れていればキングタワー。"""
    if ctx.towers.get(f"enemy_{lane}") == 0:
        k = threat.TOWER["king"]
        return {"row": planner.A.TOWER_POS["enemy_king"][1], "hp": float(ctx.towers.get("enemy_king") or k["hp"]),
                "dps": k["dps"], "range": k["range"]}
    t = threat.TOWER["princess"]
    return {"row": planner.A.TOWER_POS[f"enemy_{lane}"][1], "hp": float(ctx.towers.get(f"enemy_{lane}") or t["hp"]),
            "dps": t["dps"], "range": t["range"]}


def attack_group(ctx, lane, ahead=0.0):
    """lane にいる自分のユニット (建物以外) を、脅威の見積もり用の性能の一覧にする。ahead 秒後の位置で (橋の手前までは進める)。"""
    per_unit = getattr(ctx.own, "world", None) is not None     # 盤面の記憶からは 1 体ずつ来る
    out = []
    for (name, col, row), hp in zip(ctx.own.on_field(ctx.now), ctx.own.on_field_hp(ctx.now)):
        if name not in CARDS or not is_troop(name) or lane_of(col) != lane:
            continue
        if ahead:
            row = max(min(row, BRIDGE_ROW + 0.5), row - CARDS[name]["speed"] * ahead)
        out += [threat.unit(name, CARDS, row, hp) for _ in range(1 if per_unit else CARDS[name]["count"])]
    return out


def lane_guards(ctx, lane):
    """lane の敵陣側にもう出ている相手の守り (ユニットと建物): [{"hp", "dps", "building"}, ...]。"""
    out = []
    for u in ctx.enemies:
        x, y = u.get("pos") or (u["tile"][0] + 0.5, u["tile"][1] + 0.5)
        if "eta" in u or lane_of(x) != lane or y > RIVER_ROW:
            continue
        d = ENEMY.get(u["type"]) or ENEMY["unknown"]
        frac = u.get("hp_est") if u.get("hp_est") is not None else u.get("hp")
        out.append({"hp": d["hp"] * (1.0 if frac is None else max(frac, 0.02)),
                    "dps": (d.get("damage") or 0) / max(d.get("hit_speed") or 1.0, 0.1),
                    "building": u["type"] in ENEMY_BUILDINGS})
    return out


def enemy_has_building(ctx):
    """相手が建物を持っていると分かっているか (今場にあるか、この試合で見たか)。"""
    return (any(u["type"] in ENEMY_BUILDINGS for u in ctx.enemies)
            or any(t in ENEMY_BUILDINGS for t in getattr(ctx, "enemy_deck", ()) or ()))


def attack_gain(ctx, plays):
    """plays = [(スロット, カード名, (col, row)), ...] を攻めとして出したときの得 (エリクサー換算) を、脅威の見積もりで測る。

    得 = 出したあとの一団の価値 - 出す前の一団の価値 - コスト。価値は threat.assess: 相手が平均的な守りを、こちらの得が
    最小になるように出してきたときに残るもの (入ったダメージの価値 + 相手に使わせたエリクサー)。
    後ろから出すカード (橋に着くまで PLAN_MIN_SEC 以上かかる) は、着くまでに貯まるエリクサーで手札から足せる補助も込みで測る
    (その間は相手のエリクサーも同じだけ貯まるので、それも入る)。待つとあふれるエリクサーは、コストから引く。
    ユニットを 1 枚も含まない案 (呪文だけなど) は None。
    返すのは {"gain", "damage", "spend", "guard", "free", "elixir", "follow": 足す予定の補助, "note": 理由の文}。"""
    troops = [(name, tile) for _, name, tile in plays if name in CARDS and is_troop(name)]
    if not troops:
        return None
    per = learning.damage_per_elixir(LEARNED)
    p = threat.params(LEARNED)
    building = enemy_has_building(ctx)
    cost = sum(CARDS[name]["cost"] for _, name, _ in plays if name in CARDS)
    total, main, follow = 0.0, None, []
    for lane in ("left", "right"):
        new = [(name, tile) for name, tile in troops if lane_of(tile[0]) == lane]
        if not new:
            continue
        tower, guards = lane_target(ctx, lane), lane_guards(ctx, lane)

        def added(rows=None):
            return [threat.unit(name, CARDS, (tile[1] + 0.5 + CARDS[name]["speed"] * threat.DEPLOY_SEC) if rows is None else rows)
                    for name, tile in new for _ in range(CARDS[name]["count"])]
        before = threat.assess(attack_group(ctx, lane), tower, ctx.enemy_elixir, per, guards, building, p)
        after = threat.assess(attack_group(ctx, lane) + added(), tower, ctx.enemy_elixir, per, guards, building, p)
        gain = after["value"] - before["value"]
        # 後ろから出すなら、橋に着く頃の姿で測り直す: そのときまでに貯まるエリクサーで、手札の補助を後ろに足せる
        wait = max(max(tile[1] + 0.5 - (BRIDGE_ROW + 0.5), 0.0) / CARDS[name]["speed"] + threat.DEPLOY_SEC for name, tile in new)
        if wait >= PLAN_MIN_SEC:
            budget = min(10.0, ctx.elixir - cost + wait / threat.REGEN_SEC)
            foe = None if ctx.enemy_elixir is None else min(10.0, ctx.enemy_elixir + wait / threat.REGEN_SEC)
            group = attack_group(ctx, lane, wait) + added(BRIDGE_ROW + 0.5)
            planned = threat.assess(group, tower, foe, per, guards, building, p)
            extra, used = [], {name for _, name, _ in plays}
            while True:
                picks = []
                for name, _ok in ctx.hand:
                    if not name or name in used or name not in CARDS or not is_troop(name) or CARDS[name]["cost"] > budget:
                        continue
                    more = [threat.unit(name, CARDS, BRIDGE_ROW + 0.5 + SUPPORT_BEHIND) for _ in range(CARDS[name]["count"])]
                    r = threat.assess(group + more, tower, foe, per, guards, building, p)
                    picks.append((r["value"] - planned["value"] - CARDS[name]["cost"], name, more, r))
                if not picks or max(picks, key=lambda k: k[0])[0] <= 0:
                    break
                _, name, more, planned = max(picks, key=lambda k: k[0])
                group, budget = group + more, budget - CARDS[name]["cost"]
                used.add(name)
                extra.append(name)
            plan_gain = planned["value"] - before["value"] - sum(CARDS[n]["cost"] for n in extra)
            if plan_gain > gain:
                gain, after, follow = plan_gain, planned, follow + extra
        total += gain
        main = after if main is None or after["value"] > main["value"] else main
    free = leak_free(ctx)
    out = dict(main, gain=round(total - max(0.0, cost - free), 2), follow=follow)
    out["note"] = (f"脅威の見積もり: 得 {out['gain']:+.1f} (相手のエリクサー {main['elixir']:.0f} の想定で、相手が "
                   f"{GUARD_NAMES[main['guard']]}{'に ' + str(main['spend']) + ' 使う' if main['spend'] else ''}と、"
                   f"タワーに入るのは {main['damage']:.0f}。何も出されなければ {main['free']:.0f}"
                   + (f"。橋に着く頃に {'、'.join(follow)} を後ろに足す計画" if follow else "")
                   + (f"。待つとあふれる {free:.1f} はコストから引いた" if free > 0 else "") + ")")
    return out


def plan_attack(ctx, cards):
    """cards のうち、いちばん得になる出し方を (得, (スロット, カード名, タイル), 見積もり) で返す。無ければ None。
    得は脅威の見積もり (attack_gain): 相手が平均的な守りを出してくる前提で、どれだけ入り、相手に何エリクサー使わせるか。"""
    best = None
    for opt in attack_options(ctx, cards):
        j = attack_gain(ctx, [opt])
        if j is not None and (best is None or j["gain"] > best[0]):
            best = (j["gain"], opt, dict(j, tower_damage={"enemy": int(j["damage"])}))
    return best


def bridge_tile(name, lane, front):
    """カード name を lane の橋前から単体で出すときの場所。
    建物へまっすぐ走るカードは外側から出す: 中央から遠い側を走らせると、相手が中央に置いた建物に
    引き寄せられにくい。川を飛び越えられるカード (ホグライダー) は盤面の一番端、橋を渡るカード
    (攻城バーバリアン) は橋の外側の角。それ以外のカードは橋の正面。"""
    c = CARDS[name]
    col = LANE_COL[lane]
    if c.get("buildings_only") and not is_soaker(name):
        if c.get("jumps_river"):
            col = 0 if lane == "left" else 17          # 川を飛び越えられるなら、盤面の一番端から
        else:
            col += -BRIDGE_CORNER if lane == "left" else BRIDGE_CORNER
    return col, front


def lone_pressure(name):
    """カード 1 枚を単体で橋前に出したときの、相手への圧力の目安。

    効くのは「タワーに届きやすく、届いたら痛く、処理に手間がかかる」カード:
    - 届きやすさ: 建物しか狙わないカードは寄り道せずタワーまで歩く (1.0)。それ以外は足の速さしだい
      (速さ 2 タイル/秒で 1.0、歩きの遅いカードは途中で処理されて届かない)
    - 痛さ: 火力
    - 手間: 体力 (平方根で効かせる。体力 4 倍で 2 倍の扱い)
    足が遅く火力もそこそこのカード (バルキリー、ナイト) や、すぐ溶けるカード (スケルトン) は低くなる。
    これらは守りのカードで、単体で橋前に出しても相手は少ないエリクサーで処理できる。
    """
    c = CARDS[name]
    if c["type"] != "troop":
        return 0.0
    reach = 1.0 if c["buildings_only"] else min(c["speed"] / 2.0, 1.0)
    return c["dps"] * reach * (c["hp"] * c["count"] / 1000) ** 0.5 / c["count"] ** 0.5


def push_alive(ctx, lane):
    """lane の攻めがまだ続いているか: 敵陣側 (川より向こう) に、画面に見えている味方ユニットがいる。
    味方はダメージを受けると画面に見えるので、敵陣で戦っている味方は見えているはず。"""
    return any(lane_of(u["tile"][0]) == lane and u["tile"][1] < BRIDGE_ROW for u in ctx.own_seen)


def counterattack(ctx, lane):
    """lane を敵ユニットがこちらへ向かってきているか (敵タワーのあたりを離れて、脅威が守る下限以上)。"""
    return sum(ENEMY_THREAT.get(u["type"], 2.0) for u in attackers(ctx)
               if lane_of(u["tile"][0]) == lane and u["tile"][1] >= COUNTER_ROW) >= QUIET_MAX_THREAT


def effective_defenders(names, targets):
    """カード名の一覧のうち、targets を守るのに役立つもの: こちらのユニットを相手にでき、
    攻撃が届く敵 (飛んでいる敵には対空できるカードだけ) が、脅威の半分以上を占めるカード。"""
    total = sum(ENEMY_THREAT.get(u["type"], 2.0) for u in targets)
    out = []
    for n in names:
        if not n or not is_troop(n) or CARDS[n]["buildings_only"]:
            continue
        reach = sum(ENEMY_THREAT.get(u["type"], 2.0) for u in targets
                    if CARDS[n]["hits_air"] or u["type"] not in ENEMY_FLYING)
        if reach >= 0.5 * total:
            out.append(n)
    return out


def tank_fit(name):
    """デッキのほかのユニットのうち、name が盾になれる割合 (0〜1)。"""
    others = [o for o in CARDS if is_troop(o) and o != name]
    return sum(can_tank(name, o) for o in others) / len(others)


def is_soaker(name):
    """攻めの盾役に向くか: ほかのユニットの盾になれて、かつ火力のわりに体力が高い。"""
    c = CARDS[name]
    return is_troop(name) and tank_fit(name) >= OFFENSE_TANK_FIT and c["hp"] / c["dps"] >= TANK_SOAK_MIN


def support_value(name):
    """後ろから火力を出す役としての価値。遠距離と飛行は盾の後ろで殴られにくいので高く見る。"""
    c = CARDS[name]
    if c["buildings_only"]:
        return 0.0                           # 建物へ走って行くカードは、盾の後ろから守りを撃ってはくれない
    safe = c["range"] >= RANGED_MIN or c["flying"]
    if not safe:
        return 0.0                           # 地上の近接は盾役の後ろから攻撃が届かない。後ろに付けても補助にならない
    # 範囲攻撃は相手の守りの群れをまとめて削れるので高く、1 体が脆いユニット (範囲攻撃や呪文 1 回で消える) は低く見る
    sturdy = min(1.0, (c["hp"] / FRAGILE_HP) ** 0.5)
    return c["dps"] * (1.3 if safe else 1.0) * (SPLASH_SUPPORT if c.get("splash") else 1.0) * sturdy


def kill_time(name, targets):
    """カード name が敵 targets (find_units の要素) を全部倒しきるまでのおおよその秒数。小さいほど相性が良い。

    1 体ずつ「倒すのに必要な攻撃回数 x 攻撃間隔」を足し、体数ぶんで割る。
    飛んでいる敵に攻撃できないカードは、倒せない (無限大) とする。
    群れには手数の多いカード、体力の高い相手には一撃の重いカードが自然に選ばれる。
    """
    c = CARDS[name]
    if not c["hits_air"] and any(u["type"] in ENEMY_FLYING for u in targets):
        return float("inf")          # 飛んでいる敵には攻撃が届かない
    each = [math.ceil(ENEMY_HP.get(u["type"], 600) / c["damage"]) for u in targets]
    # 範囲攻撃 (ウィザード、バルキリーなど) は固まった敵をまとめて殴れるので、一番硬い 1 体ぶんの回数で済むとみなす
    hits = max(each) if c.get("splash") and each else sum(each)
    return hits * c["hit_speed"] / c["count"]


def duel(names, enemies, tower_dps=None):
    """こちらのカード names (1 枚の名前か、名前の一覧) を敵 enemies にぶつけたらどうなるかを、
    性能の数字だけから計算する小さな模擬戦。

    使うのは、こちらのカードの体数・体力・攻撃力・攻撃間隔・射程・範囲攻撃・対空・飛行と、
    敵の同じ項目 (enemydata.json)。カードごと・敵ごとの個別ルールは持たない:
    - 群れに範囲攻撃が効くのは、1 回の攻撃が範囲内の全員に入るから
    - 攻撃力の高い単体に群れが効くのは、敵の 1 回の攻撃で 1 体しか倒れないから
    - 範囲攻撃の敵に群れが効かないのは、1 回でまとめて倒されるから
    - 飛んでいる敵に対空できないカードが無意味なのは、攻撃が 1 回も入らないから
    建物は「殴られ役」として入る (攻撃できる建物は攻撃もする)。タワーも一緒に撃つ (tower_dps)。
    DUEL_SEC 秒まで進めて、結果を返す:
    {"time": 敵を全部倒すまでの秒数 (倒しきれなければ DUEL_SEC), "left": 残った敵の脅威の合計,
     "alive": 生き残ったこちらのユニットの割合, "tower_damage": その間にタワーが受けるダメージ}
    こちらのユニットが相手をしていない敵 (ユニットが全滅した後や、空のユニットを殴れない敵) はタワーを殴る。
    """
    names = [names] if isinstance(names, str) else list(names)
    tower_dps = TOWER_DPS if tower_dps is None else tower_dps
    ours = []
    for name in names:
        c = CARDS[name]
        if c["type"] == "building":
            dps = c.get("dps", 0)
            ours.append({"hp": float(c["hp"]), "damage": dps, "every": 1.0, "splash": bool(c.get("splash")),
                         "hits_air": bool(c.get("hits_air")), "flying": False, "range": c.get("range", 0.0),
                         "next": DEPLOY_SEC + 0.5, "building": True, "once": False})
            continue
        if c["type"] != "troop":
            continue
        for _ in range(c["count"]):
            ours.append({"hp": float(c["hp"]), "damage": c["damage"], "every": c["hit_speed"],
                         "splash": bool(c.get("splash")), "hits_air": c["hits_air"], "flying": c["flying"],
                         "range": c["range"], "next": DEPLOY_SEC + c["hit_speed"] / 2, "building": False,
                         "once": bool(c.get("kamikaze"))})
    reach = max((o["range"] for o in ours), default=0.0)
    foes = []
    for u in enemies:
        d = ENEMY.get(u["type"]) or ENEMY["unknown"]
        if d["speed"] == 0:
            continue                                   # 建物は数えない
        # こちらの射程が長いぶん、敵が近づいてくるまで一方的に撃てる
        head = min(max(0.0, reach - d.get("range", 1.2)) / max(d["speed"], 0.5), DUEL_HEAD_MAX)
        foes.append({"hp": float(d["hp"]), "threat": d["threat"], "damage": d.get("damage", 100),
                     "every": d.get("hit_speed", 1.2), "splash": bool(d.get("splash")), "flying": d["flying"],
                     "troops": not d["buildings_only"], "hits_air": d.get("hits_air", True),
                     "once": bool(d.get("kamikaze")),      # 1 回攻撃したら消える敵 (スピリット系)
                     # 射程の長い敵は、こちらが出現する 1 秒の間にも撃ってくる (遠距離の範囲攻撃が怖い理由)。
                     # 近接の敵は、向きを変えて近づくぶん遅れる
                     "next": head + d.get("hit_speed", 1.2) / 2 + (0.0 if d.get("range", 1.2) >= RANGED_MIN else DEPLOY_SEC)})
    total = max(len(ours), 1)
    if not foes:
        return {"time": 0.0, "left": 0.0, "alive": 1.0, "tower_damage": 0}
    tower_damage, t = 0, 0.0
    while t < DUEL_SEC:
        alive = [f for f in foes if f["hp"] > 0]
        if not alive:
            break
        alive[0]["hp"] -= tower_dps * DUEL_STEP        # タワーは先頭の 1 体を撃ち続ける
        for o in ours:
            if o["hp"] <= 0 or t < o["next"] or not o["damage"]:
                continue
            o["next"] += o["every"]
            targets = [f for f in foes if f["hp"] > 0 and (o["hits_air"] or not f["flying"])]
            for f in (targets[:DUEL_SPLASH_TARGETS] if o["splash"] else targets[:1]):
                f["hp"] -= o["damage"]
            if o["once"] and targets:
                o["hp"] = 0.0                          # 1 回攻撃して消えるユニット
        for f in foes:
            if f["hp"] <= 0 or t < f["next"]:
                continue
            f["next"] += f["every"]
            # 殴れる相手: 建物狙いの敵は建物だけ、対空できない敵は地上だけ
            up = [o for o in ours if o["hp"] > 0 and (f["troops"] or o["building"]) and (f["hits_air"] or not o["flying"])]
            if not up:
                tower_damage += f["damage"]            # 相手をするユニットがいない敵は、タワーを殴る
            for o in (up[:DUEL_SPLASH_TARGETS] if f["splash"] else up[:1]):
                o["hp"] -= f["damage"]
            if f["once"]:
                f["hp"] = 0.0                          # 1 回攻撃して消える敵
        t += DUEL_STEP
    left = sum(f["threat"] for f in foes if f["hp"] > 0)
    return {"time": round(t, 1), "left": left, "alive": sum(o["hp"] > 0 for o in ours) / total,
            "tower_damage": tower_damage}


def covered(ctx, lane, enemies):
    """lane に来ている敵 enemies は、もう出してある守り (ユニットと建物) とタワーだけで片付くか。
    模擬戦で、敵を倒しきれて、その間にタワーが受けるダメージがエリクサー COVER_LOSS 個ぶん以下なら足りている。
    足りているなら、それ以上は出さない (余ったエリクサーは攻めに回る)。"""
    names = ctx.own.defending(lane, ctx.now) + ctx.own.standing_buildings(ctx.now)
    if not names:
        return False
    r = duel(names, enemies)
    return not r["left"] and r["tower_damage"] <= COVER_LOSS * learning.damage_per_elixir(LEARNED)


def duel_loss(result, spent=0):
    """模擬戦の結果を「損」(エリクサー換算、小さいほど良い) に直す。spent は新しく出すカードのコスト。
    使うコスト + その間にタワーが受けるダメージ (自分の対戦実績の「エリクサー 1 個 = 何ダメージ」で換算)
    + 片付くまでの時間 + 倒しきれずに残る敵の脅威 - 生き残るぶん (次の攻めや守りに使える)。"""
    return (spent + result["tower_damage"] / learning.damage_per_elixir(LEARNED) + DUEL_TIME_COST * result["time"]
            + DUEL_LEFT_COST * result["left"] - DUEL_ALIVE_GAIN * result["alive"] * spent)


def duel_cost(name, enemies, already=()):
    """カード name を足してその敵を受けたときの (損, 模擬戦の結果)。already は、もう場に出してある守り
    (カード名の一覧)。name が None なら「何も出さない」(場の味方とタワーだけで受ける) 場合。"""
    r = duel(list(already) + ([name] if name else []), enemies)
    return duel_loss(r, CARDS[name]["cost"] if name else 0), r


def main_type(units):
    """units の中で、脅威の合計が一番大きい種類 (学習値をどの種類に付けるかを決める)。"""
    totals = {}
    for u in units:
        totals[u["type"]] = totals.get(u["type"], 0) + ENEMY_THREAT.get(u["type"], 2.0)
    return max(totals, key=totals.get) if totals else "unknown"


def predict(u, dt):
    """敵ユニット u の dt 秒後の位置 (col, row) を予測する。

    測った速度があればそれを使い、なければ種類ごとの速さで自陣へまっすぐ進むとみなす。
    こちらのタワーの前 (STOP_ROW) で止まる。
    """
    col, row = u.get("pos") or (u["tile"][0] + 0.5, u["tile"][1] + 0.5)
    vc, vr = u.get("vel") or (0.0, ENEMY_SPEED.get(u["type"], 1.0))
    new_row = row + vr * dt
    if vr > 0:
        new_row = min(new_row, max(row, STOP_ROW))
    return min(max(col + vc * dt, 0.0), 17.99), min(max(new_row, 0.0), 31.99)


def enemy_speed(u):
    """敵 u の足の速さ (タイル / 秒)。種類ごとの値と、画面で測った速度の大きい方。"""
    measured = (u.get("vel") or (0.0, 0.0))[1]
    return max(ENEMY_SPEED.get(u["type"], 1.0), measured)


def engage_row(u):
    """敵 u がこの row まで来たら守りを出す。タワーの前に着くまでの残り時間で決めるので、
    遅い敵 (ジャイアントなど) は深く引きつけ、速い敵 (ホグ、攻城バーバリアンなど) には早く出す。"""
    return min(max(TOWER_FRONT_ROW - enemy_speed(u) * ENGAGE_SEC, BRIDGE_ROW), TANK_ENGAGE_ROW)


def shredded(name, ctx, lane, from_row=None):
    """カード name を lane に出すと、範囲攻撃の敵に一撃でまとめて倒されるか。
    その敵がまだ後ろに控えているだけでも、前に出たユニットはすぐ射程に入るので数える。
    from_row: この row より手前にいる敵だけを見る (省略時は SPLASH_WATCH_ROW。攻めの加勢では 0 = 敵陣の奥まで)。"""
    c = CARDS[name]
    from_row = SPLASH_WATCH_ROW if from_row is None else from_row
    for e in attackers(ctx):
        d = ENEMY.get(e["type"])
        if not d or not d.get("splash") or lane_of(e["tile"][0]) != lane or e["tile"][1] < from_row:
            continue
        if c["flying"] and not d.get("hits_air"):
            continue
        if c["hp"] <= d["damage"]:
            return e["type"]
    return None


def spell_flight(name, col, row):
    """呪文 name を (col, row) に撃つと決めてから着弾するまでの秒数。"""
    dist = ((col - SPELL_FROM[0]) ** 2 + (row - SPELL_FROM[1]) ** 2) ** 0.5
    return CAST_DELAY + dist / (CARDS[name].get("speed") or INSTANT_SPELL_SPEED)


def lead(u, name):
    """呪文 name が着弾する時点の、敵 u の予測位置。

    先読みする秒数には、これまでの結果から学んだ倍率 (learning の lead_scale) を掛ける。
    倍率は「呪文 x 敵の種類」ごとに別々に持つ。
    """
    col, row = u.get("pos") or (u["tile"][0] + 0.5, u["tile"][1] + 0.5)
    scale = learning.spell(name, u["type"], LEARNED)["lead_scale"]     # 敵の種類ごとに学んだ倍率
    return predict(u, scale * spell_flight(name, *predict(u, scale * spell_flight(name, col, row))))


OWN_MATCH_TROOP = 5.0         # 見えた自分のユニットを、出したカードの見積もり位置と結びつける距離の上限 (タイル)
OWN_MATCH_BUILDING = 2.5      # 同じく建物 (動かないので狭い)
OWN_LOOK = {"bats": "bat", "skeletons": "skeleton", "goblins": "goblin", "spear_goblins": "spear_goblin"}   # 自分のカード名 → 識別器の種類名
OWN_LOOK_PULL = 4.0           # 見た目がそのカードに完全に一致したとき、何タイルぶん近いものとして扱うか
OWN_MEET_COLS = 3.0           # 自分のユニットの進む先にいるとみなす、敵との横のずれの上限 (タイル)
OWN_LOST_SEC = 1.5            # 一度見えた自分のユニット・建物が、これだけ見えなければ倒された (壊された) とみなす


# カードを出す合図を送ってから、ユニットが実際に歩き出すまでの時間は、模擬戦の見込み (出現の 1 秒) より長い。
# 実機の訓練で、出した直後の画面を全部残して測ると (seg/cal、31 回): 合図のあと約 1.4 秒は半透明の姿 (名前とコストの表示) だけが出て、
# そのあと本物が時計の表示と一緒に現れ、歩き出すのは合図から約 2.8 秒後 (ナイト 2.55、ネクロマンサー 2.63、ジャイアント 2.77、
# ホグライダー 2.86、ベビードラゴン 2.87)。この差 (約 1.75 秒) を数えないと、自分のユニットの位置の見積もりが、
# ナイトで約 2 マス、ホグライダーで約 4 マス、実際より前に出る。ランク戦でも同じ長さかは、まだ測っていない
OWN_SPAWN_LAG = 1.75
# 進む先に相手がいるとき、自分のユニットが止まる場所を、射程で決めるか。前は、どのユニットも「相手の 1 マス手前」としていたので、
# 遠距離のユニット (ネクロマンサー、アーチャー、ベビードラゴン) は、実際より射程ぶん前にいることになっていた
OWN_STOP_BY_RANGE = True
# 建物だけを狙うユニットを、相手のユニットの前で止めないか。前は、どのユニットも相手の前で止まるとしていた
OWN_PASS_TROOPS = True
SHAPE_MATCH = 3.0             # 輪郭の検出器の結果を使うのは、見積もりの位置からこのマス数以内のときだけ (保存済みの画面で、4 マス離れた拾い違いがあった)
SHAPE_AFTER = 2.6             # 同じく、出してからこの秒数が過ぎたユニットだけ (録画で測ると、それまでは輪郭が体の 14〜45% しか取れず、下端が 0.8〜1.0 マスずれる)
SHAPE_AGAIN, SHAPE_AGAIN_SEC = 1.0, 0.5     # 2 回続けて見えたとみなす、位置の差の上限 (マス) と、間隔の上限 (秒)
SHAPE_MIN_CELLS = 10          # 同じく、かたまりがこのマス数以上のときだけ (小さいかたまりは拾い違いが多い)


class OwnUnits:
    """自分が出したユニットの記録。無傷の間は画面から位置が読めないので、
    出した場所と移動速度から今いるあたりを推定する (生死は時間で見切る粗い推定)。
    """

    def __init__(self):
        self._units = []     # (カード名, col, row, 出した時刻)
        self.deck = set()    # この試合で手札に見えたカード (8 枚そろえば、次に来るカードが分かる)
        self.played = []     # 出したカードの名前、古い順 (同じカードは最後に出した 1 回だけ残す)
        self.last_counter = -99.0   # 最後に逆サイドへの攻め・手札回しをした時刻

    def add(self, name, col, row, now):
        self.played = [n for n in self.played if n != name] + [name]
        name = real_name(name)               # ミラーで出したなら、写した元のカードとして覚える
        if is_troop(name):
            self._units.append((name, col, row, now))
        if is_troop(name) or CARDS[name].get("type") == "building":
            # 画面で確かめるための記録: seen = 最後に画面で見えた時刻 (まだ見えていなければ None)、pos = そのときの位置
            self._field = getattr(self, "_field", []) + [
                {"name": name, "col": col + 0.5, "row": row + 0.5, "t": now, "seen": None, "pos": None,
                 "building": not is_troop(name)}]

    def _expected(self, e, now):
        """記録 e のユニットが今いるはずの場所 (建物は置いた場所、歩くユニットは前へ進んだ見積もり)。"""
        if e["pos"] is not None:
            return e["pos"]
        if e["building"]:
            return (e["col"], e["row"])
        # まだ傷ついていない (画面に表示が出ない) 間は、模擬戦と同じ道すじ (橋を通る) で進んだ場所を見積もる
        card = planner.A.ALIASES.get(e["name"], e["name"])
        if e.get("anchor"):
            # 輪郭の検出器が画面で見つけた場所 (observe_shapes) から、そのあと歩いたぶんだけ前へ進める
            ac, ar, at = e["anchor"]
            col, row = ac, max(ENEMY_TOWER_ROW, ar - CARDS[e["name"]]["speed"] * max(0.0, now - at))
        elif card in planner.A.CARDS:
            col, row = planner.A.lone_path(card, CARDS[e["name"]].get("level", 9), e["col"], e["row"],
                                           max(0.0, now - e["t"] - OWN_SPAWN_LAG))
        else:
            speed = CARDS[e["name"]]["speed"]
            col, row = e["col"], max(ENEMY_TOWER_ROW, e["row"] - speed * max(0.0, now - e["t"] - 1.0 - OWN_SPAWN_LAG))
        # 進む先に敵がいれば、そこで戦っているはず: 出した場所からその敵の手前までで止める
        flying = CARDS[e["name"]].get("flying")
        # 建物だけを狙うユニット (ジャイアント、ホグライダー) は、相手のユニットがいても止まらずに進む (OWN_PASS_TROOPS)
        foes = () if OWN_PASS_TROOPS and CARDS[e["name"]].get("buildings_only") else getattr(self, "_enemies", ())
        for u in foes:
            ex, ey = u.get("pos") or (u["tile"][0] + 0.5, u["tile"][1] + 0.5)
            if abs(ex - e["col"]) <= OWN_MEET_COLS and row < ey <= e["row"] and (flying or not u.get("flying")):
                # 止まるのは、相手が自分の射程に入った所: 近接は 1 マス手前、遠距離は射程ぶん手前 (OWN_STOP_BY_RANGE)
                gap = max(1.0, CARDS[e["name"]].get("range", 1.0)) if OWN_STOP_BY_RANGE else 1.0
                row, col = max(row, min(ey + gap, e["row"])), e["col"] if ey >= RIVER_ROW + 2 else col
        # 見積もりの位置も、盤面の決まり (川は橋だけ、タワーの上には乗れない) に合わせる
        return planner.A.legal(col, row, bool(flying) or bool(CARDS[e["name"]].get("jumps_river")), getattr(self, "_fallen", ()))

    def observe_shapes(self, now, shapes):
        """輪郭の検出器 (segment.py) が画面で見つけた自分のユニット [{"name", "pos", "cells"}] で、見積もりの位置を合わせ直す。
        対象は、レベル表示でまだ見えていない (傷ついていない) 歩くユニットだけ。見積もりから SHAPE_MATCH マス以内にいる、
        同じカードのかたまりのうち、いちばん近いものを 1 つずつ結びつける (遠いものは、検出器の拾い違いとみなして使わない)。
        生死の判断には使わない (検出器は見落とすことがあるので、見えなくなっても倒されたとはみなさない)。"""
        # 出した直後 (SHAPE_AFTER 秒まで) は使わない: 出現の時計や名前の表示が重なっていて、検出器が別の物を拾うことがある
        # (実機の訓練で、出したばかりのナイトを 2.8 マス離れた相手のユニットの所へ動かした例があった)
        entries = [e for e in getattr(self, "_field", []) if not e["building"] and e["pos"] is None
                   and now - e["t"] >= SHAPE_AFTER and not self._gone(e, now)]
        pairs = []
        for i, s in enumerate(shapes):
            if s.get("cells", 0) < SHAPE_MIN_CELLS:
                continue
            for e in entries:
                if e["name"] != s["name"]:
                    continue
                ex, ey = self._expected(e, now)
                d = ((s["pos"][0] - ex) ** 2 + (s["pos"][1] - ey) ** 2) ** 0.5
                if d <= SHAPE_MATCH:
                    pairs.append((d, i, id(e), e, (ex, ey)))
        used_s, used_e = set(), set()
        for d, i, key, e, was in sorted(pairs, key=lambda p: p[0]):
            if i in used_s or key in used_e:
                continue
            used_s.add(i)
            used_e.add(key)
            # 1 回見えただけでは動かさない: 前の回 (SHAPE_AGAIN_SEC 以内) にも、ほぼ同じ所 (SHAPE_AGAIN マス以内) で見えていたときだけ合わせる。
            # 検出器がたまたま別の物を拾った 1 回では、位置を動かさないため
            last, e["shape_last"] = e.get("shape_last"), (shapes[i]["pos"][0], shapes[i]["pos"][1], now)
            if last is None or now - last[2] > SHAPE_AGAIN_SEC or \
                    ((last[0] - shapes[i]["pos"][0]) ** 2 + (last[1] - shapes[i]["pos"][1]) ** 2) ** 0.5 > SHAPE_AGAIN:
                continue
            e["anchor"] = (shapes[i]["pos"][0], shapes[i]["pos"][1], now)
            # 記録用: 合わせ直す前の見積もりと、合わせた場所 (bot.py が試合の記録に書く)
            self.shape_fixes = getattr(self, "shape_fixes", []) + [
                {"name": e["name"], "was": [round(was[0], 2), round(was[1], 2)],
                 "now": [round(shapes[i]["pos"][0], 2), round(shapes[i]["pos"][1], 2)], "moved": round(d, 2)}]

    def observe(self, now, own_seen, enemies=(), fallen=()):
        """画面に見えている自分のユニット (レベル表示) を、出したカードの記録と結びつける。
        自分のユニットの表示は傷ついてから出るので、「一度見えたのに見えなくなった」ものは倒されたとみなす。
        建物は置いた直後から表示が出るので、見えなくなったら壊されたとみなす。"""
        self._fallen = tuple(fallen)         # 折れたタワーの名前 (その跡には入れる)
        self._enemies = list(enemies)        # 今見えている敵 (見えていない自分のユニットが、どこで足止めされているかの見積もりに使う)
        entries = [e for e in getattr(self, "_field", []) if not self._gone(e, now)]
        pairs = []
        for i, u in enumerate(own_seen):
            for e in entries:
                ex, ey = self._expected(e, now)
                d = ((u["pos"][0] - ex) ** 2 + (u["pos"][1] - ey) ** 2) ** 0.5
                if d <= (OWN_MATCH_BUILDING if e["building"] else OWN_MATCH_TROOP):
                    # 見た目の判定 (識別器) があれば、そのカードらしいほど近いものとして扱う: 位置の見積もりは粗いので、
                    # 近さだけで結びつけると、ホグの表示をナイトの記録に付けるような取り違えが起きる
                    look = (u.get("scores") or {}).get(OWN_LOOK.get(e["name"], e["name"]), 0.0)
                    pairs.append((d - OWN_LOOK_PULL * look, i, id(e), e))
        used_u, used_e = set(), set()
        for d, i, key, e in sorted(pairs, key=lambda p: p[0]):
            if i in used_u or key in used_e:
                continue
            used_u.add(i)
            used_e.add(key)
            e["seen"] = now
            if own_seen[i].get("hp") is not None:
                e["hp"] = own_seen[i]["hp"]               # 体力ゲージから読んだ残り体力の割合
            if not e["building"]:
                e["pos"] = (own_seen[i]["pos"][0], own_seen[i]["pos"][1])
        self._field = entries

    def _gone(self, e, now):
        """記録 e のユニットが、もう場にいないとみなせるか。"""
        if e["building"]:
            if now - e["t"] >= CARDS[e["name"]].get("lifetime", 30):
                return True
            last = e["seen"] if e["seen"] is not None else e["t"] + 1.0     # 置いて 1 秒は出現中
            return now - last > OWN_LOST_SEC
        if e["seen"] is not None:
            return now - e["seen"] > OWN_LOST_SEC
        speed = CARDS[e["name"]]["speed"]
        return now - e["t"] - 1.0 - OWN_SPAWN_LAG > max(0.0, e["row"] - ENEMY_TOWER_ROW) / speed + LINGER_SEC

    def on_field(self, now):
        """今も場にいるとみなせる自分のユニットと建物: [(カード名, col, row), ...] (位置は小数つき)。
        盤面の記憶 (world.py) がつながっていれば、そこから取る: 模擬戦と同じ決まりで動かし続け、表示が出たら実際の値に
        直してあるもの。1 体ずつ返す (コウモリなら 5 体ぶん)。つながっていなければ、出した場所からの見積もり。"""
        world = getattr(self, "world", None)
        if world is not None:
            # 2 種類が出るカード (ゴブリンギャング) の個体は、その個体の種類の名前で返す (カード名では 1 体の性能が決まらない)
            return [(o["card"] if o["card"] in CARDS and o["card"] not in planner.A.MIXED else o["name"], o["col"], o["row"])
                    for o in world.own_units()]
        return [(e["name"],) + tuple(self._expected(e, now)) for e in getattr(self, "_field", []) if not self._gone(e, now)]

    def on_field_hp(self, now):
        """on_field と同じ並びで、残り体力の割合 (ゲージが読めたもの。読めていなければ None = 満タン扱い)。"""
        world = getattr(self, "world", None)
        if world is not None:
            return [o["hp"] for o in world.own_units()]
        return [e.get("hp") for e in getattr(self, "_field", []) if not self._gone(e, now)]

    def last_played(self):
        """直前に出したカード (ミラー自身は除く)。ミラーが写すのはこのカード。まだ何も出していなければ None。"""
        return next((n for n in reversed(self.played) if n != "mirror"), None)

    def see_hand(self, hand):
        self.deck.update(n for n, _ in hand if n)

    def next_card(self, hand):
        """次に手札へ来るカードの名前。分からなければ None。

        出したカードは山の一番後ろに回るので、手札に無いカードのうち「一番昔に出したもの」が次に来る。
        デッキ 8 枚が全部分かっていて、まだ出していないカードが多くて順番を決められないときは None。
        """
        names = [n for n, _ in hand if n]
        if len(self.deck) != 8 or len(names) != 4:
            return None
        waiting = [n for n in self.deck if n not in names]
        fresh = [n for n in waiting if n not in self.played]
        if fresh:
            return fresh[0] if len(fresh) == 1 else None
        return min(waiting, key=self.played.index) if waiting else None

    def active(self, now):
        """今も場にいると推定されるユニット: [(カード名, レーン, 推定 row), ...]"""
        out = []
        for name, col, row, t in self._units:
            speed = CARDS[name]["speed"]
            travel = max(0.0, row - ENEMY_TOWER_ROW) / speed
            age = now - t - 1.0                      # 出してから動き出すまで約 1 秒
            if age > travel + LINGER_SEC:
                continue
            out.append((name, lane_of(col), max(ENEMY_TOWER_ROW, row - speed * max(0.0, age))))
        return out

    def note_defense(self, lane, name, now):
        """守りとして lane に name を出したことを覚えておく。"""
        self._defense = getattr(self, "_defense", []) + [(lane, name, now)]

    def defending(self, lane, now):
        """lane で今も守っているとみなすカード名の一覧。"""
        return [n for ln, n, t in getattr(self, "_defense", []) if ln == lane and now - t <= DEFENDER_LIFE]

    def standing_buildings(self, now):
        """まだ残っているとみなせる自分の建物の名前の一覧。"""
        if hasattr(self, "_field"):          # 画面で確かめた記録があれば、それで答える (壊された建物は数えない)
            return [e["name"] for e in self._field if e["building"] and not self._gone(e, now)]
        return [n for n, t in getattr(self, "_buildings", []) if now - t < CARDS[n].get("lifetime", 30)]

    def note_building(self, name, now):
        self._buildings = getattr(self, "_buildings", []) + [(name, now)]

    def buildings_alive(self, now):
        """まだ残っているとみなせる自分の建物の数。"""
        if hasattr(self, "_field"):
            return len(self.standing_buildings(now))
        return sum(now - t < CARDS[n].get("lifetime", 30) for n, t in getattr(self, "_buildings", []))

    def last_building(self, now):
        """最後に建物を置いてからの秒数 (置いていなければ None)。"""
        times = [now - t for _, t in getattr(self, "_buildings", [])]
        return min(times) if times else None


class EnemyElixir:
    """相手のエリクサーの推定。時間で貯まるぶんを足し、相手が出したカードのコストを引く。

    出したカードは、画面に新しく現れた敵ユニットから数える: 1 体あたりの threat (カードのコスト ÷ 体数) を
    足し合わせると、ちょうどカード 1 枚のコストになる。種類の分からない敵は 1 体 2 として数える。
    見えないもの (呪文) は引けず、見分けを間違えればコストも間違うので、あくまで目安。
    多めに見積もる側に倒してある (引き忘れはあっても、引き過ぎは起きにくいようにしている)。
    """

    def __init__(self, now, lag=0.0):
        self.start, self.t = now - lag, now      # lag: 対戦に気づくのが遅れた秒数 (倍率の切り替わりを、実際の経過時間で数える)
        self.value = ELIXIR_START
        self.first = {}          # 個体の番号 → 最初に見えた時刻
        self.counted = set()     # もう数えた個体
        self.prev = {}           # 直前に見えていた個体 → 位置
        self.lost = []           # 見失った個体の (時刻, 位置)
        self.spent = 0.0

    def update(self, now, enemies, own=None):
        """own: いまの自分のエリクサー (読んだ値)。
        対戦の開始からエリクサーは両者同じ速さで貯まる。だから相手がまだ 1 枚も出していない間は、相手のエリクサーは
        自分より少なくはならない (こちらも出していなければ、ちょうど同じ)。これは見積もりではなく決まりなので、
        時間から数えた値がそれより少なければ、自分の値まで引き上げる: 序盤に自分が満タンになった瞬間、相手も必ず満タン。
        (bot が対戦の開始に気づくのは数秒遅れるので、決まった初期値から数え始めるだけだと、そのぶん少なく見積もる。)"""
        if own is not None and not self.counted:
            self.value = max(self.value, float(own))
        elapsed = now - self.start
        speed = 3 if elapsed >= TRIPLE_ELIXIR_AT else 2 if elapsed >= DOUBLE_ELIXIR_AT else 1
        self.value = min(10.0, self.value + (now - self.t) * speed / ELIXIR_SEC)
        self.t = now
        seen = {u["id"]: u["pos"] for u in enemies if "id" in u}
        self.lost = [(t, p) for t, p in self.lost if now - t <= REACQUIRE_SEC]
        # 見失った個体として覚えるのは、もうコストを数えた個体だけ。数える前にちらついて消えた検出 (同じユニットに枠が 2 つ付いた
        # 片方など) まで覚えると、そのそばに現れた本物の 1 体目が「見直し」扱いになり、相手が出したカードのコストを引き損ねる
        self.lost += [(now, p) for i, p in self.prev.items() if i not in seen and i in self.counted]
        self.prev = seen
        # 兵を出し続ける敵 (小屋や墓石、ネクロマンサー) のそばに現れた敵は、カードではなく出てきた兵
        buildings = [u["pos"] for u in enemies if u["type"] in ENEMY_BUILDINGS or u["type"] in ENEMY_SPAWNERS]
        for u in enemies:
            i = u.get("id")
            if i is None or i in self.counted:
                continue
            if now - self.first.setdefault(i, now) < ENEMY_CONFIRM_SEC:
                continue
            self.counted.add(i)
            cost = self._cost(u, buildings)
            self.spent += cost
            self.value = max(0.0, self.value - cost)
        return self.value

    def _cost(self, u, buildings):
        near = lambda p: ((p[0] - u["pos"][0]) ** 2 + (p[1] - u["pos"][1]) ** 2) ** 0.5
        if u["type"] in ENEMY_BUILDINGS:
            return ENEMY[u["type"]].get("cost", 3)
        if u["type"] in ENEMY_SPAWNED:
            return 0.0                                   # 建物が壊れて出てくる兵
        if any(near(p) <= REACQUIRE_DIST for _, p in self.lost):
            return 0.0                                   # 見失った個体の見直し、または倒れたユニットから出た兵
        if any(near(p) <= SPAWN_DIST for p in buildings):
            return 0.0                                   # 小屋や墓石から出た兵
        return ENEMY_THREAT.get(u["type"], 2.0)


@dataclass
class Context:
    now: float
    elixir: int
    hand: list              # [(カード名 or None, 出せるか), ...] スロット順
    towers: dict            # {"enemy_left": HP, ...}  None は不明 / キング無傷
    enemies: list           # units.find_units() のうち敵のもの
    own: OwnUnits
    last_defend: dict = field(default_factory=dict)    # レーン → 最後に守りを出した時刻
    tower_hit: dict = field(default_factory=dict)      # タワー名 → 最後に HP が減った時刻
    held: tuple = None                                 # 守り用に取っておくカード (名前, コスト, 理由)
    own_seen: list = field(default_factory=list)       # 画面に見えている自分のユニット (ダメージを受けたものだけ見える)
    enemy_elixir: float = None                         # 相手のエリクサーの推定 (分からなければ None)
    match_time: float = 0.0                            # 試合開始からの秒数
    elixir_since: float = None                         # いまの目盛りに上がった時刻 (上がる瞬間を見ていなければ None)
    enemy_deck: list = field(default_factory=list)     # この試合で確かめた、相手のカードの種類

    def ready(self, kind=None):
        """今出せるカード: [(スロット, カード名), ...]。kind は "troop" か "spell"。"""
        return [(s, n) for s, (n, ok) in enumerate(self.hand)
                if n and ok and CARDS[n]["cost"] <= self.elixir
                and (kind is None or CARDS[n]["type"] == kind)]

    def ready_offense(self, kind=None):
        """攻めに使ってよいカード。守り用に取っておくカードと、そのぶんのエリクサーは除く。"""
        if not self.held:
            return self.ready(kind)
        name, cost, _ = self.held
        return [(s, n) for s, n in self.ready(kind) if n != name and CARDS[n]["cost"] <= self.elixir - cost]

    def crowns(self):
        """(自分が取った王冠, 相手が取った王冠)。倒したタワーの数。"""
        own = sum(self.towers.get(f"enemy_{k}") == 0 for k in ("left", "right", "king"))
        enemy = sum(self.towers.get(f"own_{k}") == 0 for k in ("left", "right", "king"))
        return own, enemy

    def keep_for_defence(self, normal):
        """攻めるときに守り用として残すエリクサー。ふだんは normal。残り時間が少なく、勝っていないなら、
        残り時間に比例して減らす: 守って時間切れになれば負け (か引き分け) なので、守りに残す価値が下がる。"""
        own, enemy = self.crowns()
        if own > enemy:
            return normal
        left = REGULATION_SEC - self.match_time
        return normal * min(max(left / LATE_SEC, 0.0), 1.0)

    def push_lane(self):
        """攻めるレーン: 残っている敵プリンセスタワーのうち HP が低い方 (同じなら左)。"""
        hp = {lane: self.towers.get(f"enemy_{lane}") for lane in ("left", "right")}
        alive = {lane: v for lane, v in hp.items() if v is None or v > 0}
        if not alive:
            return "left"
        # 敵の攻めが片方のレーンに来ているなら、攻めるのは逆サイド (同じレーンに出すと、攻めのユニットが
        # 相手の攻めとぶつかって守りに回るだけになる)
        threat = {lane: sum(ENEMY_THREAT.get(u["type"], 2.0) for u in self.enemies
                            if u["type"] not in ENEMY_BUILDINGS and lane_of(u["tile"][0]) == lane)
                  for lane in ("left", "right")}
        hot = max(threat, key=threat.get)
        other = "right" if hot == "left" else "left"
        if threat[hot] >= QUIET_MAX_THREAT and threat[other] < QUIET_MAX_THREAT and other in alive:
            return other
        return min(alive, key=lambda lane: (alive[lane] if alive[lane] is not None else 10**6,
                                            lane != "left"))


@dataclass
class Proposal:
    tactic: str
    score: float
    reason: str
    plays: list             # [(スロット, カード名, (col, row)), ...] この順に出す
    lanes: tuple = ()       # この案が面倒を見るレーン (守りの出し過ぎを防ぐための記録用)
    info: dict = field(default_factory=dict)   # 結果と見比べるための見込み (呪文の価値、狙った敵の位置など)


def spell_finisher(ctx):
    # 着弾が遅い呪文から先に撃つ (同時に当たるように)
    spells = sorted([sn for sn in ctx.ready("spell") if CARDS[sn[1]]["tower_damage"] > 0],      # タワーに届く呪文だけ
                    key=lambda sn: -spell_flight(sn[1], *KING_TILE))
    targets = [("enemy_king", KING_TILE)] + [(f"enemy_{lane}", PRINCESS_TILE[lane])
                                             for lane in ("left", "right")]
    for name, tile in targets:
        hp = ctx.towers.get(name)
        if not hp or hp < FINISHER_MIN_HP:
            continue                 # 1 桁の値は、跡地に立ったユニットのレベル表示の読み違いのことが多い
        if ctx.now - ctx.tower_hit.get(name, -99) < TOWER_BUSY_SEC:
            continue                 # 今ユニットが殴っている。そのまま倒れるなら呪文は無駄になるので待つ
        chosen, damage, cost = [], 0, 0
        for slot, spell in spells:
            if damage >= hp or cost + CARDS[spell]["cost"] > ctx.elixir:
                continue
            chosen.append((slot, spell, tile))
            damage += CARDS[spell]["tower_damage"]
            cost += CARDS[spell]["cost"]
        if chosen and damage >= hp:
            return Proposal("spell_finisher", WEIGHTS["spell_finisher"],
                            f"{name} の残り HP {hp} は呪文の合計ダメージ {damage} 以下で、今は誰も殴っていない。"
                            f"{' → '.join(s for _, s, _ in chosen)} の順に撃って仕留める", chosen)
    return None


RANGED_KEEP_AWAY = 3.0       # 遠距離を置く候補から外す、敵との近さ (タイル)。これより近いと出した直後に殴られる


def ranged_tile(name, target_col, target_row):
    """遠距離ユニット name を、相手 (target) に射程が届く範囲でできるだけ自陣の奥・中央寄りに置く場所。

    相手から自分のキングタワー前へ向かう線の上で、射程 - RANGE_MARGIN だけ離れた点を選ぶ。
    こうすると相手の近接攻撃が届きにくく、タワーの射程の中で一緒に撃てる。
    """
    reach = CARDS[name]["range"] - RANGE_MARGIN
    dx, dy = HOME[0] - target_col, HOME[1] - target_row
    dist = (dx * dx + dy * dy) ** 0.5
    if dist <= reach:                     # 相手がもうキングタワーの目の前。その場 (HOME) に置く
        col, row = HOME
    else:
        col, row = target_col + dx / dist * reach, target_row + dy / dist * reach
    return min(max(round(col), 0), 17), min(max(round(row), RANGED_DEFEND_ROW), 31)


def _centroid(points):
    return (min(max(int(sum(p[0] for p in points) / len(points)), 0), 17),
            min(max(int(sum(p[1] for p in points) / len(points)), 0), 31))


def _lane_threats(ctx, lane):
    return [u for u in ctx.enemies if u["tile"][1] >= RIVER_ROW and lane_of(u["tile"][0]) == lane
            and u["type"] not in ENEMY_BUILDINGS]


def defend_center(ctx):
    """両方のレーンから敵が来ているとき、遠距離ユニットを中央に置いて両側に届かせる。"""
    left, right = _lane_threats(ctx, "left"), _lane_threats(ctx, "right")
    if not left or not right:
        return None
    if any(ctx.now - ctx.last_defend.get(lane, -99) < DEFEND_COOLDOWN for lane in ("left", "right")):
        return None
    threats = left + right
    threat = sum(ENEMY_THREAT.get(u["type"], 2.0) for u in threats)
    if threat < DEFEND_MIN_THREAT or max(predict(u, DEPLOY_DELAY)[1] for u in threats) < ENGAGE_ROW:
        return None
    ranged = [(s, n) for s, n in ctx.ready("troop") if CARDS[n]["range"] >= RANGED_MIN]
    if not ranged:
        return None
    slot, name = max(ranged, key=lambda sn: CARDS[sn[1]]["dps"])
    reach = CARDS[name]["range"] - RANGE_MARGIN
    # 中央の列で、両側の先頭の敵に届く row を選ぶ (届かなければ、より近い方に合わせる)
    fronts = [max(side, key=lambda u: u["tile"][1])["tile"] for side in (left, right)]
    col = 8 if sum(f[0] for f in fronts) / 2 < 8.5 else 9
    row = min(max(round(sum(f[1] for f in fronts) / 2) + 2, RANGED_DEFEND_ROW), 27)
    covered = sum(((f[0] - col) ** 2 + (f[1] - row) ** 2) ** 0.5 <= reach + RANGE_MARGIN for f in fronts)
    urgency = 0.6 + 0.2 * threat
    return Proposal("defend", WEIGHTS["defend"] * urgency * (1.2 if covered == 2 else 0.9),
                    f"左右両方のレーンから敵が来ている (脅威 {threat:.1f})。射程 {CARDS[name]['range']:.0f} の {name} を"
                    f"中央 ({col},{row}) に置いて{'両側' if covered == 2 else '近い側'}に届かせる",
                    [(slot, name, (col, row))], lanes=("left", "right"))


def defend(ctx):
    best = None
    for lane in ("left", "right"):
        threats = _lane_threats(ctx, lane)
        if not threats:
            continue
        if ctx.now - ctx.last_defend.get(lane, -99) < DEFEND_COOLDOWN:
            continue
        threat = sum(ENEMY_THREAT.get(u["type"], 2.0) for u in threats)
        tower_hp = ctx.towers.get(f"own_{lane}")
        weak_tower = tower_hp is not None and 0 < tower_hp < WEAK_TOWER_HP
        learned = learning.defense(main_type(threats), LEARNED)     # 来た敵の主な種類ごとに学んだ基準
        # 「この程度ならタワーに任せる」かどうかは、脅威の数字では決めない: 下で、何も出さない場合と
        # カードを出した場合を模擬戦で比べて決める (樽ゴブリンのように、コストは安くてもタワーの目の前に
        # 落ちてくる敵は、放っておくと大きく削られる)
        kinds = sorted({u["type"] for u in threats})
        front_row = max(u["tile"][1] for u in threats)
        # ユニットが動き出す頃 (DEPLOY_DELAY 秒後) に、先頭がタワーの射程に入っているかで判断する。
        # 足の速い敵ほど早めに出すことになる
        only_tanks = all(u["type"] in ENEMY_TANKS for u in threats)
        escorts = [u for u in threats if u["type"] not in ENEMY_TANKS] if not only_tanks else []
        # 盾役 + 補助で来ているときは、補助が橋を渡りきった時点で仕掛ける (盾役がタワーに着くのを待たない。
        # 盾役はこちらのユニットを殴らないので、補助を先に消せば残りはタワーと建物で削れる)
        escorted = len(escorts) < len(threats) and escorts \
            and max(predict(u, DEPLOY_DELAY)[1] for u in escorts) >= ESCORT_ENGAGE_ROW
        # 建物狙いでない敵は釣れるので、中央の釣り場に届く距離まで来たら仕掛ける
        lurable = not only_tanks and max(predict(u, DEPLOY_DELAY)[1] for u in escorts) >= LURE_ENGAGE_ROW
        due = any(predict(u, DEPLOY_DELAY)[1] >= engage_row(u) for u in threats)
        if not due and not escorted and not lurable:
            continue                 # まだ遠い。タワーの射程に入るまで引きつける
                                     # (遅い盾役だけなら、後ろの補助を見極めるためにさらに待つ)
        urgency = 0.6 + 0.2 * threat + 0.05 * (front_row - RIVER_ROW)

        # 今ある守り (タワー + すでに出したユニット) で足りるなら、これ以上は出さない
        enemy_hp = sum(ENEMY_HP.get(u["type"], 600) for u in threats)
        have = sum(CARDS[n]["dps"] for n in ctx.own.defending(lane, ctx.now))
        # 「何秒で倒しきれれば足りるか」は、防衛の結果から学んだ値を使う
        accept = learned["accept_clear_sec"] / (2 if weak_tower else 1)
        clear_now = enemy_hp / (TOWER_DPS + have)
        if (have and clear_now <= accept) or covered(ctx, lane, threats):
            continue                 # 出してある守りとタワーで片付く。これ以上は出さない

        # 盾役 + 補助で来ているときは、補助から処理する。盾役 (ジャイアント) はこちらのユニットを
        # 殴らないので後回しでよく、後ろの火力を先に消せば盾役はタワーで削れる
        tanks = [u for u in threats if u["type"] in ENEMY_TANKS]
        supports = [u for u in threats if u["type"] not in ENEMY_TANKS]
        if tanks and supports:
            targets, aim = supports, f"盾役 ({tanks[0]['type']}) の後ろにいる補助 {len(supports)} 体から処理する"
        else:
            targets, aim = threats, f"敵 {len(threats)} 体 ({', '.join(kinds)}) を止める"
        # ユニットが動き出す頃 (DEPLOY_DELAY 秒後) に相手がいる位置を基準に置く
        ahead = [predict(u, DEPLOY_DELAY) for u in targets]
        cx = int(sum(p[0] for p in ahead) / len(ahead))
        cy = int(sum(p[1] for p in ahead) / len(ahead))
        # 狙う相手の脅威に見合わない高いカードは使わない
        budget = sum(ENEMY_THREAT.get(u["type"], 2.0) for u in targets) + 1

        # 一撃で倒せる敵が何体も固まっていれば、範囲呪文でまとめて消す (一番多く倒せる呪文、同じなら安い方)
        casts = []
        for s, n in ctx.ready("spell"):
            dead = [u for u in targets if ENEMY_HP.get(u["type"], 600) <= CARDS[n]["damage"]]
            if len(dead) >= SWARM_SIZE:
                casts.append((-len(dead), CARDS[n]["cost"], s, n, dead))
        if casts:
            _, _, s, n, swarm = min(casts, key=lambda c: c[:2])
            p = Proposal("defend", WEIGHTS["defend"] * urgency * 1.2,
                         f"{lane} レーンの自陣に脅威 {threat:.1f}。{aim}。一撃で倒せる敵が {len(swarm)} 体固まっているので "
                         f"{n} でまとめて消す (着弾時の予測位置を狙う)",
                         [(s, n, _centroid([lead(u, n) for u in swarm]))])
        else:
            # 相手に攻撃が届くカードだけを候補にする (飛んでいる敵に地上専用のカードは出さない)
            troops = [(s, n) for s, n in ctx.ready("troop")
                      if not CARDS[n]["buildings_only"] and kill_time(n, targets) != float("inf")]
            if not troops:
                continue
            affordable = [sn for sn in troops if CARDS[sn[1]]["cost"] <= budget]
            pool = affordable or [min(troops, key=lambda sn: CARDS[sn[1]]["cost"])]
            # どのカードで受けるかは、性能の数字から模擬戦 (duel) をして決める: 狙う相手に加えて、
            # 後ろに控えている敵 (範囲攻撃のウィザードなど) も相手に含める。損が一番小さいカードを選ぶ
            field_ = targets + [u for u in attackers(ctx) if lane_of(u["tile"][0]) == lane
                                and u["tile"][1] >= SPLASH_WATCH_ROW and all(u is not x for x in targets)]
            already = ctx.own.defending(lane, ctx.now) + ctx.own.standing_buildings(ctx.now)
            rated = {sn: duel_cost(sn[1], field_, already) for sn in pool}
            slot, name = min(pool, key=lambda sn: rated[sn][0])
            result = rated[(slot, name)][1]
            # 「何も出さない」も候補: 場の味方とタワーだけで受けた方が、どのカードを足すより損が小さければ出さない
            if duel_cost(None, field_, already)[0] <= rated[(slot, name)][0]:
                continue
            secs = result["time"]
            if CARDS[name]["range"] >= RANGED_MIN:
                tile = ranged_tile(name, cx, cy)
                how = f"射程 {CARDS[name]['range']:.0f} が届く範囲で自陣の奥寄り {tile} に置いて撃たせる"
            elif tanks and supports:           # 盾役の後ろの補助を狙う近接は、補助の真上に置く (盾役には殴られない)
                tile = (cx, min(max(cy, BRIDGE_ROW), 31))
                how = f"補助のいる {tile} に直接置いて、盾役より先に倒す"
            elif only_tanks:                   # 建物狙いの敵は釣れない。進む先に直接置いて、着く前から殴る
                tile = (cx, min(max(cy + 1, BRIDGE_ROW), 31))
                how = f"建物狙いで釣れないので、進む先の {tile} に直接置いて止める"
            elif cy < LURE_LATEST_ROW:         # まだタワーに着いていない: 中央寄りに置いて釣る
                tile = lure_tile(lane, cx, cy)
                how = f"中央寄りの {tile} に置いて敵を中央へ釣り、両方のタワーの射程の中で戦わせる"
            else:                              # もうタワーの前。近接は狙う相手のすぐそば、タワー寄りに置く
                tile = (cx, min(max(cy + 1, DEFEND_ROW), 31))
                how = f"タワーの射程内 {tile} に置いて、タワーと一緒に戦わせる"
            # 置く場所は、候補 (上のルールの場所、狙う相手の真上とその 1 マス手前、中央寄り、タワーの前、遠距離の定位置)
            # を位置付きの模擬戦にかけて、一番得な所にする。模擬戦が使えないときは上のルールの場所のまま
            if CARDS[name]["range"] >= RANGED_MIN:
                # 遠距離は、離して置ける場所をいくつか比べる: このレーンの相手に届く定位置に加えて、
                # 場にいる敵ぜんたい (逆サイドも含む) の真ん中に届く場所と、その中央寄り。両サイドから来ているときは、
                # 両方に撃てる真ん中が模擬戦で高く出る。敵のすぐそば (近接に殴られる距離) は明らかに悪いので比べない
                spots = {tile}
                everyone = [u for u in attackers(ctx) if u["tile"][1] >= POCKET_ROW]
                if everyone:
                    mx, my = _centroid([u.get("pos") or u["tile"] for u in everyone])
                    wide = ranged_tile(name, mx, my)
                    spots |= {wide, (PULL_TILE["left"][0], wide[1]), (PULL_TILE["right"][0], wide[1]),
                              (PULL_TILE["left"][0], tile[1]), (PULL_TILE["right"][0], tile[1])}
                    spots = {t for t in spots if t == tile or all(
                        ((t[0] - u["tile"][0]) ** 2 + (t[1] - u["tile"][1]) ** 2) ** 0.5 >= RANGED_KEEP_AWAY for u in everyone)}
            else:
                spots = {tile, (cx, min(max(cy, BRIDGE_ROW), 31)), (cx, min(max(cy + 1, BRIDGE_ROW), 31)),
                         lure_tile(lane, cx, cy), (cx, min(max(cy + 1, DEFEND_ROW), 31))}
            try:
                placed = planner.best(ctx, CARDS, [(slot, name, t) for t in sorted(spots)])
            except Exception:
                placed = None
            if placed is not None and placed[1][2] != tile:
                tile = placed[1][2]
                how = f"置き場所の候補を模擬戦で比べて、一番得な {tile} に置く"
            p = Proposal("defend", WEIGHTS["defend"] * urgency,
                         f"{lane} レーンの自陣に脅威 {threat:.1f}"
                         f"{' (タワーの HP が ' + str(tower_hp) + ' と低い)' if weak_tower else ''}。{aim}。"
                         f"今の守りだと倒しきるのに約 {clear_now:.0f} 秒かかる。手札で模擬戦をすると {name} "
                         f"(コスト {CARDS[name]['cost']}) が一番得: "
                         f"{'約 ' + format(secs, '.0f') + ' 秒で片付き' if not result['left'] else '倒しきれず脅威 ' + format(result['left'], '.1f') + ' が残るが'}"
                         f"、{result['alive']:.0%} が生き残る見込み。{how}",
                         [(slot, name, tile)])
        p.lanes = (lane,)
        if best is None or p.score > best.score:
            best = p
    return best


def lure_tile(lane, cx, cy):
    """lane を (cx, cy) あたりまで来た敵を、中央へ釣るためにユニットを置く場所。"""
    center = PULL_TILE[lane][0]
    col = min(cx + LURE_COLS, center) if cx < center else max(cx - LURE_COLS, center)
    return int(col), int(min(max(cy + LURE_AHEAD, LURE_ROWS[0]), LURE_ROWS[1]))


def enemy_near(ctx, col, row):
    """置こうとしている場所 (col, row) の近くに敵がいるか (敵の目の前に出さないための確認)。"""
    return any(((u["tile"][0] - col) ** 2 + (u["tile"][1] - row) ** 2) ** 0.5 <= CLEAR_RADIUS
               for u in ctx.enemies if u["type"] not in ENEMY_BUILDINGS)


def front_row(ctx, lane):
    """lane でユニットを置ける最前線の row。そのレーンの敵プリンセスタワーを倒していれば、川の向こうまで置ける。"""
    return POCKET_ROW if ctx.towers.get(f"enemy_{lane}") == 0 else BRIDGE_ROW


def formation_gap(follower):
    """盾役と、その後ろに付くユニット follower の間に空けるマス数。近接は密着、遠距離は離す。"""
    return LOOSE_GAP if CARDS[follower]["range"] >= RANGED_MIN else TIGHT_GAP


def support_row(tank, tank_row, support, front=BRIDGE_ROW):
    """補助を置く row。いつも盾役のすぐ後ろ (近接は密着、遠距離は少し離す)。

    補助が盾役より速いと、早く出せば追い越して先に狙われる。後ろへ下げて出すと、歩いてくる間に相手に
    見られて準備される。なので速い補助は「遅く出す」: 盾役が敵タワーの射程 (MEET_ROW) に入る頃に
    ちょうど追い付く時点まで待って、すぐ後ろに出す。まだ早ければ None を返す (待つ)。
    """
    v_tank, v_sup = CARDS[tank]["speed"], CARDS[support]["speed"]
    gap = formation_gap(support)
    if v_sup > v_tank and tank_row > MEET_ROW + gap * v_tank / (v_sup - v_tank):
        return None                  # いま出すと、敵タワーの射程に入る前に追い越してしまう
    return min(max(round(tank_row + gap), front), BACK_ROW)


def support_tank(ctx):
    best = None
    active = ctx.own.active(ctx.now)
    for tank, lane, row in active:
        if not is_troop(tank) or not is_soaker(tank):
            continue                         # 補助を付ける相手は盾役だけ (ホグのような速いカードは、補助を置いて先に行ってしまう)。守りに出した
                                             # ウィザードなどが前へ歩いて行っても、それは攻めではないので補助を付けない
        if row < SUPPORT_TANK_MIN_ROW:
            # 盾役はもう敵陣の奥。途中から出しても着くのが遅くなるだけなので、出すなら必ず一番前 (橋前) から。
            # 出すのは、その先の敵タワーが今も殴られている (味方が生きて戦っている) ときだけ
            # (そのレーンのタワーを倒した後は、キングタワーが殴られているかで見る)
            target = "enemy_king" if ctx.towers.get(f"enemy_{lane}") == 0 else f"enemy_{lane}"
            if ctx.now - ctx.tower_hit.get(target, -99) > TOWER_BUSY_SEC:
                continue
            if not push_alive(ctx, lane) or counterattack(ctx, lane):
                continue                     # 敵陣に味方が見えない = 攻めは終わっている。あるいは敵が出てきている。
                                             # ここで補助を前から足しても、相手の守りのユニットにやられるだけ
            front = front_row(ctx, lane)
            if enemy_near(ctx, LANE_COL[lane], front):
                continue
            # 攻めが届いた後から橋前に 1 枚足しても、相手には守りやすい (単体で歩いてくるだけなので)。
            # 加勢するのは、相手がその攻めを守りに出したユニットがいて、それを倒せるカードがあるときだけ
            # (例: ガーゴイルで守られているところにウィザード)
            guards = [u for u in attackers(ctx) if lane_of(u["tile"][0]) == lane and u["tile"][1] <= REINFORCE_GUARD_ROW]
            if not guards:
                continue
            # 加勢が着く前に、いま殴っている味方だけでタワーが落ちるなら出さない (着いた頃には殴る相手がいない)
            hp_left = ctx.towers.get(target)
            there = sum(CARDS[n]["dps"] for n, ln, r in active if ln == lane and r < SUPPORT_TANK_MIN_ROW and is_troop(n))
            if hp_left is not None and hp_left <= there * REINFORCE_ARRIVE_SEC:
                continue
            for slot, name in ctx.ready_offense("troop"):
                if not can_tank(tank, name) or support_value(name) < SUPPORT_MIN or shredded(name, ctx, lane, 0):
                    continue
                secs = kill_time(name, guards)
                if secs > REINFORCE_KILL_SEC:
                    continue                     # 届かない (対空できない) か、倒すのに時間がかかり過ぎる
                score = WEIGHTS["support_tank"] * (support_value(name) / 100) * CARDS[name]["speed"]
                if best is None or score > best.score:
                    kinds = ", ".join(sorted({u["type"] for u in guards}))
                    best = Proposal("support_tank", score,
                                    f"{lane} レーンで味方が敵タワーを殴っている最中で、相手が {kinds} で守っている。"
                                    f"それを約 {secs:.0f} 秒で倒せる {name} を、置ける最前線 (row {front}) から加勢に出す",
                                    [(slot, name, (LANE_COL[lane], front))])
            continue
        if row > SUPPORT_AT_ROW and ctx.elixir < SUPPORT_EARLY_ELIXIR:
            continue                         # 盾役はまだ後ろを歩いている。橋の手前に来るまで待って貯める
        far_back = row > SUPPORT_AT_ROW      # 盾役がまだ後ろ。ここで足の速い補助を出すと、橋に着く前に追い越してしまう
        if row < BRIDGE_ROW and counterattack(ctx, lane) and not push_alive(ctx, lane):
            continue                         # 盾役は川を渡ったはずなのに姿が見えず、敵がこちらへ来ている = 攻めは終わった。
                                             # 補助は出さず、引きつけて守る
        for slot, name in ctx.ready_offense("troop"):
            if not can_tank(tank, name) or support_value(name) < SUPPORT_MIN:
                continue
            if any(n == name and ln == lane for n, ln, _ in active):
                continue                     # 同じ補助はもう付いている

            behind = support_row(tank, row, name, front_row(ctx, lane))
            if behind is None:
                continue                     # 今出すと盾役を追い越す。盾役が進むのを待つ
            if enemy_near(ctx, LANE_COL[lane], behind):
                continue                     # 置き場所の近くに敵がいる。攻めの補助としては出さない
            score = WEIGHTS["support_tank"] * (support_value(name) / 100)
            if best is None or score > best.score:
                speed = "すぐ後ろの"
                best = Proposal("support_tank", score,
                                f"{lane} レーンで {tank} (体力 {CARDS[tank]['hp']}) が前を進んでいる (row {row:.0f} 付近)。"
                                f"{name} (体力 {CARDS[name]['hp']}) は {tank} を盾にできる。{speed} row {behind} に付ける",
                                [(slot, name, (LANE_COL[lane], behind))])
    return best


def tank_push(ctx):
    """攻め向きの盾役 (体力が飛び抜けて高いカード) を後ろから出して、攻めを始める。

    試合開始直後は出さない (相手の出方を見る前に高いカードを使うと、逆サイドを攻められたときに守れない)。
    それ以降は、エリクサーが貯まっていて、相手のエリクサーが減っている (か、こちらが満タンで溢れる) ときに始める。
    """
    if ctx.elixir < PUSH_ELIXIR or opening(ctx):
        return None
    if not leaking(ctx) and (ctx.enemy_elixir is None or ctx.enemy_elixir > TANK_PUSH_ENEMY_ELIXIR):
        return None                          # 相手にエリクサーが残っている。満タンになるまでは待つ
    tanks = [(s, n) for s, n in ctx.ready_offense("troop") if is_soaker(n)]
    if not tanks:
        return None
    slot, name = max(tanks, key=lambda sn: CARDS[sn[1]]["hp"])
    lane = ctx.push_lane()
    if any(n == name and ln == lane for n, ln, _ in ctx.own.active(ctx.now)):
        return None                          # 同じ盾役がもうそのレーンにいる
    col = BACK_COL[lane]
    quiet = board_quiet(ctx)
    if not quiet:
        return None                          # 敵の攻めが迫っているのに後ろからゆっくり出すのは無意味。守りを優先する
    return Proposal("tank_push", WEIGHTS["tank_push"] * tank_fit(name) * QUIET_BACK_BONUS,
                    f"エリクサー {ctx.elixir}。{name} (体力 {CARDS[name]['hp']}) はデッキのほぼ全ユニットの盾になれる。"
                    f"{'相手が仕掛けてきていないので、' if quiet else ''}ケツからの展開: {lane} レーンの一番後ろから出して、"
                    f"橋に着くまでに補助を出すエリクサーを貯める",
                    [(slot, name, (col, BACK_ROW))])


def pressure_push(ctx):
    """単体でも圧力になるカード (足が速い / 建物へまっすぐ向かう、火力があり処理に手間がかかる) を橋前から出す。

    一番通るのは相手がエリクサーを使い切った直後 (punish が受け持つ)。それ以外でも、こちらの陣地に敵がおらず、
    出した後に守りのカード 1 枚ぶんのエリクサーが残るなら出す: こういうカードは相手に守りを強いるので、
    出し続けること自体が圧力になる。同じカードがまだ場にいない、置く場所の近くに敵がいない、も条件。
    """
    if opening(ctx):
        return None
    if any(u["tile"][1] >= RIVER_ROW for u in attackers(ctx)):
        return None                          # こちらの陣地に敵がいる間は守りが先 (攻め返すのは counter_pressure / punish)
    # 出した後に、守りのカード 1 枚ぶん (PRESSURE_KEEP) のエリクサーが残るカードだけ
    cards = [(s, n) for s, n in ctx.ready_offense("troop")
             if lone_pressure(n) >= PRESSURE_MIN and not is_soaker(n)
             and ctx.elixir - CARDS[n]["cost"] >= ctx.keep_for_defence(PRESSURE_KEEP)]
    if not cards:
        return None
    cards = [sn for sn in cards if not any(real_name(n) == real_name(sn[1]) for n, _, _ in ctx.own.active(ctx.now))]
    # どのレーンの、どこから出すかは模擬戦で決める: 相手の守りや建物、タワーの残り体力、残り時間を踏まえて、
    # 一番得になる出し方を選ぶ。得にならないなら出さない
    plan = plan_attack(ctx, cards)
    if plan is None or plan[0] <= 0:
        return None
    gain, (slot, name, tile), result = plan
    return Proposal("pressure_push", WEIGHTS["pressure_push"] * lone_pressure(name) / 150,
                    f"エリクサー {ctx.elixir}。{name} を {tile} から出すのが、攻めの中で一番得",
                    [(slot, name, tile)], info={"sim_gain": round(gain, 1)})


def bridge_push(ctx):
    """橋前から盾役と補助を続けて出す。両方ぶんのエリクサーがあるときだけ。
    tank_push と同じく、開始直後と、相手にエリクサーが残っていてこちらが満タンでないときは始めない。"""
    if ctx.elixir < PUSH_ELIXIR or opening(ctx):
        return None
    if not leaking(ctx) and (ctx.enemy_elixir is None or ctx.enemy_elixir > TANK_PUSH_ENEMY_ELIXIR):
        return None
    troops = ctx.ready_offense("troop")
    lane = ctx.push_lane()
    best = None
    for t_slot, tank in troops:
        for s_slot, sup in troops:
            reserved = ctx.held[1] if ctx.held else 0
            if not can_tank(tank, sup) or CARDS[tank]["cost"] + CARDS[sup]["cost"] > ctx.elixir - reserved:
                continue
            if not is_soaker(tank) or support_value(sup) < SUPPORT_MIN:
                continue
            front = front_row(ctx, lane)
            row = support_row(tank, front, sup, front)
            if row is None or enemy_near(ctx, LANE_COL[lane], row) or enemy_near(ctx, LANE_COL[lane], front):
                continue
            value = CARDS[tank]["hp"] / 1000 + support_value(sup) / 100
            if best is None or value > best[0]:
                best = (value, t_slot, tank, s_slot, sup, row)
    if best is None:
        return None
    value, t_slot, tank, s_slot, sup, row = best
    if board_quiet(ctx):
        value *= QUIET_BRIDGE_PENALTY    # 相手が動いていないなら急がず、後ろからゆっくり組む方がよい
    return Proposal("bridge_push", WEIGHTS["bridge_push"] * value / 3,
                    f"エリクサー {ctx.elixir} で {tank} と {sup} を両方出せる。{lane} レーンの最前線 (row {front_row(ctx, lane)}) に "
                    f"{tank} を盾として置き、{sup} を追い越さない距離の row {row} に続けて出す",
                    [(t_slot, tank, (LANE_COL[lane], front_row(ctx, lane))), (s_slot, sup, (LANE_COL[lane], row))])


def tank_in_front(ctx):
    """自陣に味方ユニットが溜まっているとき、その先頭の前に盾になれるカードを置く。

    - 盾役は攻め専用のカード (ジャイアント) に限らない。溜まっているユニットの盾になれれば、ナイトでも前に置く
    - 置くのはできるだけ直前: 先頭の味方が橋に着く頃に、ちょうど前に並ぶタイミングで出す。
      足の速い味方ほど早く橋に着くので、そのぶん早く出すことになる。遅い味方なら待ってエリクサーを貯める
    - 間隔は後ろのユニットで変える: 近接 (ゴブリンなど) は密着、遠距離は離す
    """
    if opening(ctx):
        return None                          # 試合開始直後は、相手が動くまで攻めを組み始めない
    best = None
    active = ctx.own.active(ctx.now)
    for lane in ("left", "right"):
        front = front_row(ctx, lane)
        # 盾を付ける相手は、攻めの補助として働くユニットだけ。守りに出したスケルトンのような
        # 脆いユニットが残っていても、それを軸に攻めは組まない
        group = [(n, r) for n, ln, r in active if ln == lane and r >= front
                 and is_troop(n) and support_value(n) >= SUPPORT_MIN]
        if not group:
            continue
        front_name, lead_row = min(group, key=lambda nr: nr[1])       # 一番前にいる味方
        gap = formation_gap(front_name)
        # 盾役が動き出す頃 (DEPLOY_DELAY 秒後) に先頭がいる位置の、gap マス前に置く
        meet_row = lead_row - CARDS[front_name]["speed"] * DEPLOY_DELAY - gap
        if meet_row > front + 1 and ctx.elixir < FORM_EARLY_ELIXIR:
            continue                         # まだ最前線まで距離がある。直前まで待つ
        row = max(front, round(meet_row))
        for slot, tank in ctx.ready_offense("troop"):
            if CARDS[tank]["buildings_only"] and not is_soaker(tank):
                continue                     # 建物へ走って行くカードは、味方を置いて先に行ってしまうので盾にならない
            covered = [n for n, _ in group if can_tank(tank, n)]
            if not covered:
                continue
            if any(can_tank(n, tank) or CARDS[n]["hp"] >= CARDS[tank]["hp"] for n, _ in group
                   if abs(_r(group, n) - lead_row) < 1.5):
                continue                     # 先頭がすでに同等以上に硬い。前に足す必要はない
            if enemy_near(ctx, LANE_COL[lane], row) and row > front + 2:
                continue                     # 置き場所に敵が来ている。それは守りの判断に任せる
            score = WEIGHTS["tank_in_front"] * CARDS[tank]["hp"] / 1000 * (1 + 0.3 * (len(covered) - 1))
            if best is None or score > best.score:
                kind = "遠距離なので間隔を空けて" if gap == LOOSE_GAP else "近接なので密着させて"
                best = Proposal("tank_in_front", score,
                                f"{lane} レーンで味方 {len(group)} 体ぶん (先頭は {front_name}、row {lead_row:.0f} 付近) が"
                                f"橋に着く頃。{tank} (体力 {CARDS[tank]['hp']}) は {', '.join(sorted(set(covered)))} の盾になれる。"
                                f"{kind}、先頭の {gap:.0f} マス前 (row {row}) に置く",
                                [(slot, tank, (LANE_COL[lane], row))])
    return best


def _r(group, name):
    return min(r for n, r in group if n == name)


def spell_value(ctx):
    """呪文 1 枚で、コストに見合う数の敵を消せるときに撃つ (倒しきれる敵だけを数える)。
    敵は動いているので、着弾する時点の予測位置で範囲に入るかを判定し、そこを狙う。
    """
    best = None
    enemies = [u for u in ctx.enemies if u["type"] not in ENEMY_BUILDINGS]
    for slot, name in ctx.ready("spell"):
        spell = CARDS[name]
        future = [(u, lead(u, name)) for u in enemies]
        for _, (col, row) in future:
            if spell.get("own_side"):
                # 自陣に置いて前へ転がる呪文 (バーバリアンバレルなど): 置けるのは自陣だけ。置いた所から reach マス先までの、
                # 幅 radius の帯に入る敵に当たる。狙う敵のすぐ手前 (自陣のいちばん前より手前には置けない) に置く
                place_row = max(float(OWN_FIRST_ROW), row + 1.0)
                if row < place_row - spell["reach"]:
                    continue                                   # 自陣から転がしても届かない
                inside = [(u, p) for u, p in future
                          if abs(p[0] - col) <= spell["radius"] - 0.5 and place_row - spell["reach"] <= p[1] <= place_row]
            else:
                inside = [(u, p) for u, p in future
                          if ((p[0] - col) ** 2 + (p[1] - row) ** 2) ** 0.5 <= spell["radius"] - 0.5]
            killed = [(u, p) for u, p in inside if ENEMY_HP.get(u["type"], 600) <= spell["damage"]]
            if not killed:
                continue
            value = sum(ENEMY_THREAT.get(u["type"], 2.0) for u, _ in killed)
            aim = _centroid([p for _, p in killed])
            if spell.get("own_side"):
                aim = (round(aim[0], 1), place_row)
            tower = next((lane for lane, (tc, tr) in PRINCESS_TILE.items()
                          if ((tc - aim[0]) ** 2 + (tr - aim[1]) ** 2) ** 0.5 <= spell["radius"]
                          and (ctx.towers.get(f"enemy_{lane}") or 0) > 0), None)
            if tower:
                value += learning.TOWER_HIT_VALUE
            # これまでの実績で割り引く: 敵の種類ごとに、見込みの何割を実際に倒せているかを掛ける
            expected = sum(ENEMY_THREAT.get(u["type"], 2.0) * learning.spell(name, u["type"], LEARNED)["value_ratio"]
                           for u, _ in killed) + (learning.TOWER_HIT_VALUE if tower else 0)
            if expected < spell["cost"] * SPELL_MIN_RATIO:
                continue
            score = WEIGHTS["spell_value"] * expected / spell["cost"]
            if best is None or score > best.score:
                now_rows = [(u.get("pos") or (0, u["tile"][1] + 0.5))[1] for u, _ in killed]
                best = Proposal("spell_value", score,
                                f"{name} (コスト {spell['cost']}) が着弾する頃、範囲に倒しきれる敵が {len(killed)} 体入る "
                                f"(脅威の合計 {value:.1f}{'、敵タワーにも当たる' if tower else ''}、"
                                f"これまでの実績で割り引いた見込み {expected:.1f})。予測位置 {aim} を狙って撃つ",
                                [(slot, name, aim)],
                                info={"value": round(value, 2), "cast_row": round(sum(now_rows) / len(now_rows), 2),
                                      "target_type": main_type([u for u, _ in killed])})
    return best


def pull_building(ctx):
    """誘導: 建物しか狙わない敵 (ジャイアントなど) が来たら、中央に建物を置いて引き寄せる。

    敵はタワーへ向かう途中で建物の方へ曲がるので、両方のタワーの射程の中を長く歩かせられる。
    """
    buildings = ctx.ready("building")
    since = ctx.own.last_building(ctx.now)
    if not buildings or ctx.own.buildings_alive(ctx.now) >= MAX_BUILDINGS or (since is not None and since < BUILDING_GAP_SEC):
        return None                  # 建物は 2 つまで。置いたばかりなら、その建物が引き寄せている最中
    # 足の速い建物狙い (ホグ、攻城バーバリアン) は橋からタワーまですぐなので、そのぶん早く (敵陣にいるうちに) 置く
    # 見つけたばかりの個体は種類の判定がまだ固まっていない (1 コマだけ別の種類に見えることがある) ので、
    # TANK_CONFIRM_SEC 秒見え続けたものだけを建物狙いの敵として扱う
    tanks = [u for u in ctx.enemies if u["type"] in ENEMY_TANKS and u.get("age", TANK_CONFIRM_SEC) >= TANK_CONFIRM_SEC
             and u["tile"][1] >= PULL_FROM_ROW - max(0.0, enemy_speed(u) - 1.0) * PULL_EARLY_ROWS]
    if tanks:
        front = max(tanks, key=lambda u: u["tile"][1])
        if front["tile"][1] > 22:
            return None              # もうタワーのそば。今から置いても引き寄せられない
        lane = lane_of(front["tile"][0])
        # 建物狙いの敵は、建物を置けばそちらへ曲がる。遅い盾役 (ジャイアント) でも速いホグでも、橋を渡る頃には
        # 置いておく: 遅れると、曲がる前にタワーへ着いてしまう。後ろの補助への守りは、その後に defend が出す
        # 体力の多い盾役には、攻撃できる建物 (インフェルノタワーなど) があればそれを優先する
        slot, name = max(buildings, key=lambda sn: CARDS[sn[1]].get("dps", 0))
        return Proposal("pull_building", WEIGHTS["pull_building"],
                        f"誘導: {lane} レーンから {front['type']} (建物しか狙わない) が来ている。中央の {PULL_TILE[lane]} に "
                        f"{name} を置いて引き寄せ、両方のタワーの射程の中を歩かせる",
                        [(slot, name, PULL_TILE[lane])], lanes=(lane,))
    # 建物狙いでなくても、地上の敵は近くの建物に寄ってくる。橋を渡ってくる地上の攻めには、
    # 中央に建物を置いて受け止める (敵が建物を殴っている間、両方のタワーが撃てる。墓石や檻は壊れると中から兵が出る)
    ground = [u for u in attackers(ctx) if u["type"] not in ENEMY_FLYING and PULL_FROM_ROW <= u["tile"][1] <= 20]
    threat = sum(ENEMY_THREAT.get(u["type"], 2.0) for u in ground)
    if not ground or threat < BUILDING_DEFEND_THREAT:
        return None
    lane = lane_of(max(ground, key=lambda u: u["tile"][1])["tile"][0])
    if covered(ctx, lane, [u for u in attackers(ctx) if lane_of(u["tile"][0]) == lane and u["tile"][1] >= PULL_FROM_ROW - 4]):
        return None                  # もう出してある守りで足りている。建物まで足さない
    # 敵が何体も来ているなら、まとめて速く倒せるユニット (範囲攻撃のウィザードなど) の方が建物より効く。
    # 手札にそういうカードがあり、もう出せるか、あと少しで出せるなら、建物は置かずにそちらに任せる
    crowd = [u for u in attackers(ctx) if lane_of(u["tile"][0]) == lane and u["tile"][1] >= PULL_FROM_ROW - 4]
    if len(crowd) >= CROWD_SIZE:
        fast = [n for n, _ in ctx.hand if n and CARDS[n]["type"] == "troop" and not CARDS[n]["buildings_only"]
                and kill_time(n, crowd) <= FAST_CLEAR_SEC and ctx.elixir >= CARDS[n]["cost"] - 1]
        if fast:
            return None
    affordable = [(s, n) for s, n in buildings if CARDS[n]["cost"] <= threat + 1]
    if not affordable:
        return None
    slot, name = min(affordable, key=lambda sn: CARDS[sn[1]]["cost"])
    kinds = ", ".join(sorted({u["type"] for u in ground}))
    return Proposal("pull_building", WEIGHTS["defend"] * (0.6 + 0.2 * threat) * 1.1,
                    f"{lane} レーンから地上の敵 ({kinds}、脅威 {threat:.1f}) が橋を渡ってくる。中央の {PULL_TILE[lane]} に "
                    f"{name} (コスト {CARDS[name]['cost']}) を置いて受け止め、両方のタワーの射程の中で戦わせる",
                    [(slot, name, PULL_TILE[lane])], lanes=(lane,))


def build(ctx):
    """相手が仕掛けてきておらず、エリクサーが満タンで溢れるときに、建物を中央寄りに置いておく。
    敵がいないのに置いた建物は、何も受けないまま寿命が減るだけなので、溢れるとき以外は先置きしない
    (建物は、相手の攻めが来てから pull_building で置く)。"""
    buildings = ctx.ready_offense("building")
    if not buildings or not leaking(ctx) or opening(ctx) or not board_quiet(ctx):
        return None
    alive = ctx.own.buildings_alive(ctx.now)
    # 1 つ目は余裕があれば置く。2 つ目は、エリクサーが満タンで手札に建物が残っているときだけ
    # (建物が 2 枚あるデッキで、片方が手札に居座って回らなくなるのを防ぐ)
    if alive >= MAX_BUILDINGS or (alive == 1 and ctx.elixir < SECOND_BUILDING_ELIXIR):
        return None
    lane = ctx.push_lane()
    slot, name = min(buildings, key=lambda sn: CARDS[sn[1]]["cost"])     # 先置きは安い方から (高い建物は守りに取っておく)
    if CARDS[name]["cost"] >= BUILD_ELIXIR - 2 and ctx.elixir < SECOND_BUILDING_ELIXIR:
        return None
    return Proposal("build", WEIGHTS["build"],
                    f"エリクサー {ctx.elixir} で相手は仕掛けてきていない。{name} を中央寄りの {PULL_TILE[lane]} に置いておく",
                    [(slot, name, PULL_TILE[lane])])


def dead_cards(ctx):
    """手札のうち、今は使い道の無いカード: 置ける上限まで建物を置いてある間の建物と、写す相手がいないミラー。"""
    full = ctx.own.buildings_alive(ctx.now) >= 1
    return [n for n, _ in ctx.hand if n and ((CARDS[n]["type"] == "building" and full) or CARDS[n]["type"] == "mirror")]


def cycle_hand(ctx):
    """手札が使い道の無いカードで詰まっているとき、安いカードを出して手札を回す。

    4 枚のうち 2 枚以上が今は出せないカードだと、守りにも攻めにも選べるカードが足りなくなる。
    安いユニットを、進んでいる味方がいればその後ろに、いなければ攻めるレーンの後ろに出して、次のカードを引く。
    """
    dead = dead_cards(ctx)
    if len(dead) < DEAD_HAND or ctx.elixir < HAND_CYCLE_ELIXIR:
        return None
    cheap = [(s, n) for s, n in ctx.ready_offense("troop") if CARDS[n]["cost"] <= HAND_CYCLE_MAX_COST]
    if not cheap:
        return None
    slot, name = min(cheap, key=lambda sn: CARDS[sn[1]]["cost"])
    active = ctx.own.active(ctx.now)
    behind = [(row, lane) for _, lane, row in active if row >= BRIDGE_ROW]
    if behind:
        row, lane = min(behind)
        tile, where = (LANE_COL[lane], min(int(row) + 2, BACK_ROW)), f"{lane} レーンを進んでいる味方の後ろ"
    else:
        lane = ctx.push_lane()
        tile, where = (LANE_COL[lane], RANGED_DEFEND_ROW), f"{lane} レーンのタワーの横"
    return Proposal("cycle_hand", WEIGHTS["cycle_hand"],
                    f"手札 4 枚のうち {len(dead)} 枚 ({', '.join(dead)}) が今は使い道が無い。一番安い {name} "
                    f"(コスト {CARDS[name]['cost']}) を{where}に出して手札を回す",
                    [(slot, name, tile)])


def avoid_leak(ctx):
    if not full_soon(ctx):
        return None
    if not leaking(ctx) and not attackers(ctx):
        return None                          # 相手も同じだけあふれていて、場に相手のユニットもいない。出さずに待って、相手の出方を見る (待ち)
    # 場に相手のユニットがいるなら、相手はもう動いている: 待つ理由が無いので、満タンのときのこれまでどおりの手を出す
    # (相手のエリクサーの見積もりが高すぎても、ここで待ち続けることは無い)
    lane = ctx.push_lane()
    troops = ctx.ready_offense("troop")
    if troops and board_quiet(ctx):
        # 相手が何もしてこないなら、遅いユニットを一番後ろから出す。
        # 橋に着くまで時間がかかるぶん、その間にエリクサーが貯まって攻めが厚くなる
        col = BACK_COL[lane]
        # 相手が何も出していないのに満タン。エリクサーを溢れさせるくらいなら、手札の中で一番「攻めになる」出し方をする:
        # 単体で圧力になるカード (ホグなど) は橋前から、盾役 (ジャイアント) は後ろから展開、どちらも無ければ
        # 一番安いカードを後ろに出して回す。
        # (どれが一番得かは、攻めの模擬戦ができたらそれで決める。今は圧力の目安 ÷ コストで比べている)
        def gain(sn):
            n = sn[1]
            return lone_pressure(n) / CARDS[n]["cost"] if (lone_pressure(n) >= PRESSURE_MIN or is_soaker(n)) else 0.0
        slot, name = max(troops, key=lambda sn: (gain(sn), -CARDS[sn[1]]["cost"]))
        if gain((slot, name)) and not is_soaker(name):
            lanes = [ln for ln in ("left", "right") if ctx.towers.get(f"enemy_{ln}") != 0] or [lane]
            lane = min(lanes, key=lambda ln: (lane_guard(ctx, ln), ln != ctx.push_lane()))
            return Proposal("avoid_leak", WEIGHTS["avoid_leak"],
                            f"エリクサーが満タンで、相手は仕掛けてきていない。単体で圧力になる {name} を "
                            f"{lane} レーンの橋前から出す",
                            [(slot, name, bridge_tile(name, lane, front_row(ctx, lane)))])
        if gain((slot, name)):
            return Proposal("avoid_leak", WEIGHTS["avoid_leak"],
                            f"エリクサーが満タンで、相手は仕掛けてきていない。盾役の {name} を {lane} レーンの後ろから展開する",
                            [(slot, name, (col, BACK_ROW))])
        return Proposal("avoid_leak", WEIGHTS["avoid_leak"],
                        f"エリクサーが満タンで、相手は仕掛けてきていない。攻めの軸になるカードが手札に無いので、一番安い {name} "
                        f"(コスト {CARDS[name]['cost']}) を {lane} レーンの後ろに出して手札を回す",
                        [(slot, name, (col, BACK_ROW))])
    # 敵の攻めが迫っていて満タン: 後ろからは出さない。どうせその攻めを受けるカードが要るので、模擬戦で一番よく
    # 受けられるカードを、攻められているレーンのタワーの前に先に出しておく (守りに取っておいたカードも使ってよい)。
    # 建物へ走るだけのカード (ジャイアント、ホグ) は敵を相手にできないので、ここでは出さない
    fighters = [sn for sn in ctx.ready("troop") if not CARDS[sn[1]]["buildings_only"]]
    if fighters:
        hot = max(("left", "right"), key=lambda ln: sum(ENEMY_THREAT.get(u["type"], 2.0)
                                                         for u in attackers(ctx) if lane_of(u["tile"][0]) == ln))
        foes = [u for u in attackers(ctx) if lane_of(u["tile"][0]) == hot] or attackers(ctx)
        slot, name = min(fighters, key=lambda sn: duel_cost(sn[1], foes)[0])
        return Proposal("avoid_leak", WEIGHTS["avoid_leak"],
                        f"エリクサーが満タンで、敵の攻めが {hot} レーンに迫っている。溢れさせないよう、その攻めを一番よく"
                        f"受けられる {name} をそのレーンのタワーの前に先に出しておく (後ろからの展開はしない)",
                        [(slot, name, (LANE_COL[hot] + (2 if hot == "left" else -2), DEFEND_ROW))], lanes=(hot,))
    spells = [sn for sn in ctx.ready_offense("spell") if CARDS[sn[1]]["tower_damage"] > 0]     # タワーに届かない呪文 (自陣から転がすもの) は撃たない
    if spells:
        slot, name = max(spells, key=lambda sn: CARDS[sn[1]]["tower_damage"])
        return Proposal("avoid_leak", WEIGHTS["avoid_leak"],
                        f"エリクサーが満タンで出せるユニットがない。{name} を {lane} の敵タワーに撃つ",
                        [(slot, name, PRINCESS_TILE[lane])])
    return None


def assist(ctx):
    """味方ユニットが敵を引き受けて戦っている (ダメージを受けている) とき、その場へ援護を直接出す。

    タワーの前まで引きつけて守るのは、味方がまだ誰もいないときの話。味方がすでに敵のタゲを取っているなら、
    やられる前に加勢した方が、その味方ごと生かせる。近接は敵のいる場所へ、遠距離は射程ぶん手前に置く。
    """
    best = None
    for lane in ("left", "right"):
        if ctx.now - ctx.last_defend.get(lane, -99) < ASSIST_COOLDOWN:
            continue
        mine = [u for u in ctx.own_seen if lane_of(u["tile"][0]) == lane]
        fight = [e for e in attackers(ctx) if lane_of(e["tile"][0]) == lane and any(
            ((e["pos"][0] - m["pos"][0]) ** 2 + (e["pos"][1] - m["pos"][1]) ** 2) ** 0.5 <= FIGHT_RADIUS for m in mine)]
        if not fight:
            continue
        targets = [e for e in fight if e["type"] not in ENEMY_TANKS] or fight
        threat = sum(ENEMY_THREAT.get(u["type"], 2.0) for u in fight)
        enemy_hp = sum(ENEMY_HP.get(u["type"], 600) for u in targets)
        have = sum(CARDS[n]["dps"] for n in ctx.own.defending(lane, ctx.now))
        accept = learning.defense(main_type(fight), LEARNED)["accept_clear_sec"]
        if (have and enemy_hp / have <= accept) or covered(ctx, lane, fight):
            continue                 # さっき出した守りで足りている
        names = effective_defenders([n for _, n in ctx.ready("troop")], targets)
        pool = [(s, n) for s, n in ctx.ready("troop") if n in names and CARDS[n]["cost"] <= threat + 1]
        if not pool:
            continue
        # 足りる中で一番安いカードを選ぶ (足りるものが無ければ、一番速く倒せるカード)。
        # 味方がタゲを取っている間は、体力の低い安いユニットでも殴られずに火力を出せる
        enough = [sn for sn in pool if enemy_hp / (have + CARDS[sn[1]]["dps"]) <= accept]
        if enough:
            slot, name = min(enough, key=lambda sn: (CARDS[sn[1]]["cost"], kill_time(sn[1], targets)))
        else:
            slot, name = min(pool, key=lambda sn: (kill_time(sn[1], targets), CARDS[sn[1]]["cost"]))
        cx = int(sum(u["pos"][0] for u in targets) / len(targets))
        cy = int(sum(u["pos"][1] for u in targets) / len(targets))
        front = front_row(ctx, lane)
        if cy < ASSIST_MIN_ROW:
            continue                 # 戦っている場所が橋のあたりか敵陣。そこへ足しても、味方がやられた後に相手の
                                     # ユニットの前へ 1 枚ずつ出す形になる。自陣まで引きつけてから守る (defend に任せる)
        if CARDS[name]["range"] >= RANGED_MIN:
            # 戦っている場所から、射程ぶんだけ自陣側に下がった位置 (同じレーン)。
            # 守りのときのようにタワーの横まで下げると、射程が届かず歩いている間に味方がやられる
            row = min(max(cy + int(CARDS[name]["range"] - RANGE_MARGIN), ASSIST_RANGED_ROW), 31)
            tile = (min(max(cx, 1), 16), row)
            how = f"戦っている場所から射程 {CARDS[name]['range']:.0f} ぶん手前の {tile} に置いて、味方の後ろからすぐ撃たせる"
        else:
            tile = (cx, max(cy, front))
            how = f"敵のいる {tile} に直接当てる" if cy >= front else f"置ける最前線の {tile} に出して、早く届かせる"
        kinds = ", ".join(sorted({u["type"] for u in fight}))
        p = Proposal("assist", WEIGHTS["assist"] * (0.6 + 0.2 * threat),
                     f"{lane} レーンで味方が敵 {len(fight)} 体 ({kinds}、脅威 {threat:.1f}) のタゲを取って戦っている。"
                     f"やられる前に {name} (コスト {CARDS[name]['cost']}) で援護する。{how}",
                     [(slot, name, tile)], lanes=(lane,))
        if best is None or p.score > best.score:
            best = p
    return best


def _cannot_defend(ctx):
    """守れるカードが手札に無い攻めを受けているか。受けていれば (攻められているレーン, 敵の一覧, 脅威) を返す。"""
    incoming = [u for u in attackers(ctx) if u["tile"][1] >= INCOMING_ROW]
    if not incoming:
        return None
    by_lane = {ln: [u for u in incoming if lane_of(u["tile"][0]) == ln] for ln in ("left", "right")}
    lane = max(by_lane, key=lambda ln: sum(ENEMY_THREAT.get(u["type"], 2.0) for u in by_lane[ln]))
    threats = by_lane[lane]
    threat = sum(ENEMY_THREAT.get(u["type"], 2.0) for u in threats)
    if threat < learning.defense(main_type(threats), LEARNED)["min_threat"]:
        return None                          # タワーに任せられる程度
    if effective_defenders([n for n, _ in ctx.hand], threats):
        return None                          # 守れるカードが手札にある (エリクサーが足りないだけなら貯まるのを待つ)
    if ctx.now - ctx.own.last_counter < COUNTER_COOLDOWN:
        return None
    return lane, threats, threat


def cycle(ctx):
    """守れるカードが手札に無いとき、安いカードを出して手札を回し、次に来る守りのカードを引く。"""
    found = _cannot_defend(ctx)
    if not found:
        return None
    lane, threats, threat = found
    coming = ctx.own.next_card(ctx.hand)
    if not coming or not effective_defenders([coming], threats):
        return None                          # 次のカードが分からない / 来ても守れない
    cheap = [(s, n) for s, n in ctx.ready("troop") if CARDS[n]["cost"] <= CYCLE_MAX_COST
             and ctx.elixir - CARDS[n]["cost"] >= CARDS[coming]["cost"] - 2]
    if not cheap:
        return None
    slot, name = min(cheap, key=lambda sn: CARDS[sn[1]]["cost"])
    kinds = ", ".join(sorted({u["type"] for u in threats}))
    tile = (LANE_COL[lane] + (2 if lane == "left" else -2), DEFEND_ROW)
    return Proposal("cycle", WEIGHTS["cycle"] * (0.6 + 0.2 * threat),
                    f"{lane} レーンに敵 ({kinds}、脅威 {threat:.1f}) が来ているが、手札に守れるカードが無い。"
                    f"次に来るカードは {coming} で、これなら守れる。一番安い {name} (コスト {CARDS[name]['cost']}) を"
                    f"タワーの前に出して手札を回す",
                    [(slot, name, tile)], lanes=(lane,))


def counter_pressure(ctx):
    """守れるカードが手札に無いとき、逆サイドに攻めを仕掛ける (相手に守りのエリクサーを使わせる)。"""
    found = _cannot_defend(ctx)
    if not found:
        return None
    lane, threats, threat = found
    other = "right" if lane == "left" else "left"
    troops = ctx.ready("troop")
    if not troops:
        return None
    front = front_row(ctx, other)
    if enemy_near(ctx, LANE_COL[other], front):
        return None
    # 単体で出して圧力になるカードだけを使う。守り向きのカード (足が遅い、火力がそこそこ、すぐ溶ける) を
    # 橋前に 1 枚で出しても、相手に安く処理されてエリクサーを損するだけ
    troops = [sn for sn in troops if lone_pressure(sn[1]) >= PRESSURE_MIN]
    if not troops:
        return None
    slot, name = max(troops, key=lambda sn: lone_pressure(sn[1]))
    kinds = ", ".join(sorted({u["type"] for u in threats}))
    return Proposal("counter_pressure", WEIGHTS["counter_pressure"] * (0.6 + 0.2 * threat),
                    f"{lane} レーンに敵 ({kinds}、脅威 {threat:.1f}) が来ているが、手札に守れるカードが無い。"
                    f"後ろから出しても間に合わないので、逆の {other} レーンの最前線 (row {front}) に、単体でも圧力になる {name} "
                    f"(圧力の目安 {lone_pressure(name):.0f}) を出して攻め返す",
                    [(slot, name, bridge_tile(name, other, front))])


def lure(ctx):
    """守れるカードが手札に無いとき、どのユニットでもよいので中央に置いて敵を釣る。

    敵は近くのユニットを追うので、倒せなくても、中央へ引っ張るだけで両方のタワーが撃てる時間が延びる
    (攻城バーバリアンのような攻め用のカードでも釣れる。釣った後はそのまま攻めに向かう)。
    """
    found = _cannot_defend(ctx)
    if not found:
        return None
    lane, threats, threat = found
    chasers = [u for u in threats if u["type"] not in ENEMY_TANKS and BRIDGE_ROW <= u["tile"][1] < LURE_LATEST_ROW]
    if not chasers or covered(ctx, lane, threats):
        return None                      # まだ橋を渡っていないか、もうタワーに着いた。建物狙いの敵は釣れない
    if (ctx.ready("building") and ctx.own.buildings_alive(ctx.now) < MAX_BUILDINGS
            and any(u["type"] not in ENEMY_FLYING for u in chasers)):
        return None                      # 建物を置けるなら、その方が長く釣れる (pull_building に任せる)
    troops = [sn for sn in ctx.ready("troop") if CARDS[sn[1]]["cost"] <= threat + 1 and not shredded(sn[1], ctx, lane)
              and not CARDS[sn[1]].get("jumps_river")]      # 川を飛び越えて走り去るカード (ホグ) は釣り役にならない
    if not troops:
        return None
    slot, name = min(troops, key=lambda sn: CARDS[sn[1]]["cost"])
    front = max(chasers, key=lambda u: u["tile"][1])
    tile = lure_tile(lane, front["tile"][0], front["tile"][1])
    kinds = ", ".join(sorted({u["type"] for u in chasers}))
    return Proposal("lure", WEIGHTS["lure"] * (0.6 + 0.2 * threat),
                    f"{lane} レーンに敵 ({kinds}、脅威 {threat:.1f}) が来ているが、手札に守れるカードが無い。"
                    f"敵は近くのユニットを追うので、{name} (コスト {CARDS[name]['cost']}) を中央寄りの {tile} に置いて釣り、"
                    f"両方のタワーの射程の中を歩かせる",
                    [(slot, name, tile)], lanes=(lane,))


def punish(ctx):
    """相手のエリクサーが尽きている (と推定できる) ときに、橋前から圧力カードを出して攻める。

    相手は守りのカードを出せないので、単体でもタワーに届くカード (攻城バーバリアンなど) がそのまま通る。
    レーンは、相手の守り (敵陣に残っているユニットや建物) が少ない側を選ぶ。
    """
    if ctx.enemy_elixir is None or ctx.enemy_elixir > PUNISH_ENEMY_ELIXIR or ctx.match_time < PUNISH_MIN_TIME:
        return None
    cards = [sn for sn in ctx.ready_offense("troop") if lone_pressure(sn[1]) >= PRESSURE_MIN]
    # こちらの陣地に敵が入ってきているなら、守りのぶん (PUNISH_KEEP) を残せるカードだけ
    incoming = sum(ENEMY_THREAT.get(u["type"], 2.0) for u in attackers(ctx) if u["tile"][1] >= RIVER_ROW)
    if incoming >= DEFEND_MIN_THREAT:
        cards = [sn for sn in cards if ctx.elixir - CARDS[sn[1]]["cost"] >= PUNISH_KEEP]
    if not cards:
        return None
    plan = plan_attack(ctx, cards)
    if plan is None or plan[0] <= 0:
        return None
    gain, (slot, name, tile), result = plan
    return Proposal("punish", WEIGHTS["punish"] * (1.3 - 0.1 * ctx.enemy_elixir),
                    f"相手のエリクサーは推定 {ctx.enemy_elixir:.1f} で、守りを出しにくい。{name} を {tile} から出すのが、攻めの中で一番得",
                    [(slot, name, tile)], info={"sim_gain": round(gain, 1)})


TACTICS = [spell_finisher, pull_building, defend_center, assist, defend, lure, cycle, counter_pressure, punish, spell_value, support_tank,
           tank_in_front, build, bridge_push, pressure_push, tank_push, cycle_hand, avoid_leak]


def free_tile(col, row):
    """ユニットを置けない場所 (自分のタワーの上) を避けた tile を返す。"""
    if 24 <= row <= 26 and 2 <= col <= 4:
        return 5, row                # 左プリンセスタワーの上 → タワーの内側の横
    if 24 <= row <= 26 and 13 <= col <= 15:
        return 12, row               # 右プリンセスタワーの上
    if 27 <= row <= 30 and 7 <= col <= 10:
        return col, 26               # キングタワーの上 → その前
    return col, row


def reserve(ctx):
    """場に出ている敵に備えて取っておくカードとエリクサー (名前, エリクサー, 理由)。備える相手がいなければ None。

    相手が後ろから出したユニットも、いずれこちらへ来る。それを受けるのに何が要るかを模擬戦で見積もる:
    手札のカードを 1 枚ずつ足していき、タワーと合わせて受けきれるようになるまでの合計コストを取っておく。
    攻めの戦術は、このぶんのエリクサーとカードを残せるときだけ出せる (相手の出方に合わせて守りを残す)。
    """
    incoming = attackers(ctx)
    if not incoming or sum(ENEMY_THREAT.get(u["type"], 2.0) for u in incoming) < DEFEND_MIN_THREAT:
        return None
    hand = [n for n, _ in ctx.hand if n and CARDS[n]["type"] in ("troop", "building") and not CARDS[n].get("buildings_only")]
    already = ctx.own.standing_buildings(ctx.now)
    for lane in ("left", "right"):
        already = already + ctx.own.defending(lane, ctx.now)
    limit = COVER_LOSS * learning.damage_per_elixir(LEARNED)
    need, picked = 0, []
    for _ in range(RESERVE_MAX_CARDS):
        r = duel(already + picked, incoming)
        if not r["left"] and r["tower_damage"] <= limit:
            break                                    # ここまでの守りで受けきれる
        rest = [n for n in hand if n not in picked]
        if not rest:
            break
        best = min(rest, key=lambda n: duel_cost(n, incoming, already + picked)[0])
        picked.append(best)
        need += CARDS[best]["cost"]
    if not picked:
        return None
    kinds = ", ".join(sorted({u["type"] for u in incoming}))
    return picked[0], min(need, LEAK_ELIXIR), (f"場に敵 ({kinds}) がいる。受けるには {', '.join(picked)} (合計 {need}) が要る見込みなので、"
                                              f"そのぶんを守り用に取っておく")


ATTACK_TACTICS = OFFENSE | {"counter_pressure"}      # 攻めとして出す案 (脅威の見積もりで測る)


def _judge_attacks(ctx, proposals):
    """攻めの案を、脅威の見積もりで測る。得にならない案は捨て、残った案には見積もりを理由に書き足す。
    攻めを組む案 (盾役を前に置く、後ろから展開する) は、同じカードをほかの場所から出した方が PLAN_MARGIN 以上得なら捨てる。
    攻めの案が複数残ったら、得がいちばん大きいものを先頭にする (同じ物差しで比べられるので)。"""
    kept, judged = [], []
    for p in proposals:
        # 満タンのときに、来ている攻めへの守りを先に出しておく案 (lanes 付きの avoid_leak) は守りなので、攻めの物差しでは測らない
        j = attack_gain(ctx, p.plays) if p.tactic in ATTACK_TACTICS and not (p.tactic == "avoid_leak" and p.lanes) else None
        if j is None:
            kept.append(p)
            continue
        if j["gain"] <= 0:
            continue
        if p.tactic in PLANNED_TACTICS and len(p.plays) == 1:
            other = plan_attack(ctx, [p.plays[0][:2]])
            if other is not None and other[0] - j["gain"] > PLAN_MARGIN:
                continue
        p.reason += "。" + j["note"]
        p.info = dict(p.info, threat={k: j[k] for k in ("gain", "damage", "spend", "guard", "free", "elixir", "follow")})
        kept.append(p)
        judged.append((j["gain"], p))
    if len(judged) >= 2:
        best = max(judged, key=lambda g: g[0])[1]
        best.score = max(p.score for _, p in judged) * 1.001
    return kept


def decide(ctx, dry=False):
    """全戦術の案を集めて (採用する案 or None, 全案の一覧) を返す。
    dry=True は「もし〜なら何を出すか」を調べるだけの呼び出し: 出したことの記録 (建物、守り) を付けない。"""
    ctx.own.see_hand(ctx.hand)
    _DECK_NOW.clear()
    _DECK_NOW.update(ctx.own.deck)
    set_mirror(ctx.own, ctx.elixir)
    ctx.held = held = reserve(ctx)
    proposals = [p for p in (t(ctx) for t in TACTICS) if p is not None]
    if THREAT_GATE:
        proposals = _judge_attacks(ctx, proposals)
    if held:
        name, cost, why = held
        kept = []
        for p in proposals:
            spend = sum(CARDS[n]["cost"] for _, n, _ in p.plays)
            prepares = p.tactic == "avoid_leak" and p.lanes      # 満タンで、来ている攻めへの守りを先に出す案 (守りそのもの)
            if p.tactic in OFFENSE and not prepares and (any(n == name for _, n, _ in p.plays) or ctx.elixir - spend < cost):
                continue             # 攻めに使うと守りのカードかエリクサーが足りなくなる
            kept.append(p)
        proposals = kept
    for p in proposals:
        p.plays = [(slot, name, free_tile(*tile) if is_troop(name) else tile) for slot, name, tile in p.plays]
        if p.plays:                  # レベルの高いカードを使う案ほど点数を上げる
            p.score *= sum(level_factor(name) for _, name, _ in p.plays) / len(p.plays)
        p.score *= LEARNED.get("trust", {}).get(p.tactic, 1.0)      # 人の評価で動く、戦術ごとの信頼 (tools/feedback.py)
    proposals.sort(key=lambda p: -p.score)
    choice = proposals[0] if proposals else None
    if not dry:
        commit(ctx, choice)
    return choice, proposals


def commit(ctx, choice):
    """採用した案 choice を出すことにした、という記録を付ける (建物を置いた、どのレーンに守りを出した、など)。
    decide(dry=True) で案だけ決めて、あとからこれを呼んでもよい。"""
    if choice is None:
        return
    for _, name, _tile in choice.plays:
        if CARDS[name]["type"] == "building":
            ctx.own.note_building(real_name(name), ctx.now)
    if choice.tactic in ("cycle", "counter_pressure", "lure"):
        ctx.own.last_counter = ctx.now
    if choice.tactic in ("defend", "assist", "lure"):
        for _, name, (col, _row) in choice.plays:
            if is_troop(name):
                for lane in choice.lanes or (lane_of(col),):
                    ctx.own.note_defense(lane, real_name(name), ctx.now)


def signature(ctx, elixir=True):
    """盤面のあらまし。これが前と同じなら、前に考えた結果はそのまま通用する (考え直しても同じ答えになる)。
    敵と味方の種類と、2 マス刻みの位置、手札、折れたタワー、(elixir=True なら) エリクサーと出せるカード。"""
    def cell(x, y):
        return int(x // 2), int(y // 2)
    enemies = sorted((u["type"],) + cell(*(u.get("pos") or u["tile"])) for u in ctx.enemies)
    own = sorted((name,) + cell(col, row) for name, col, row in ctx.own.on_field(ctx.now))
    hand = tuple((n, ok) if elixir else n for n, ok in ctx.hand)
    fallen = tuple(sorted(k for k, hp in ctx.towers.items() if hp == 0))
    return tuple(enemies), tuple(own), hand, fallen, (ctx.elixir if elixir else None)
