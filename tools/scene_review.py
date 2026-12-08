"""実際の試合の場面を切り出して、bot の答えを人が採点し、正しい答えと理由を教えるための道具。

    .venv/bin/python -m tools.scene_review build [試合 ...]     # 場面を切り出して、採点用のページを作る (sim_view/scenes/)
    .venv/bin/python -m tools.scene_review take < 貼った行       # ページで付けた採点 ("scene:{...}" の行) を貯める
    .venv/bin/python -m tools.scene_review check                 # 貯めた場面を、いまの bot に答えさせて点数を出す

場面 1 つ = bot がカードを出すと決めた瞬間。その時の実際の画面、手札、エリクサー、相手のエリクサーの見積もり、
bot が出したカードと場所、bot の理由を見せる。人は 0〜100 点 (自分の思う最善手を 100 点として、どれだけ離れているか)、
何が良くないか、正しい手 (カードと場所。いくつでも、それぞれに点数と理由) を入れる。

採点は feedback/scene_answers.json に貯まる ({場面: {点数, 良くない点, 正解の手の一覧, 採点したときの bot の答え}})。
check は、bot が前と全く同じ答えを出した場面には前の点数をそのまま使い、正解の手のどれかと同じ答えならその手の点数、
それ以外 (新しい答え) は「未採点」として数える (次に build すると、その答えで採点し直せる)。
試合を指定しなければ、負けた試合から選ぶ。
"""
import collections
import functools
import glob
import json
import sys
from pathlib import Path

from PIL import Image

from crbot.controller import ARENA_LEFT, COLS, RIVER_Y, ROWS, TILE_H, TILE_W, card_xy

CARD_DATA = json.loads(Path("crbot/carddata.json").read_text())
OUT = Path("sim_view/scenes")
ANSWERS = Path("feedback/scene_answers.json")
PICS = Path("feedback/scene_pics")          # 場面の絵の保管場所。対戦の画面 (_frames/) は古い試合から消えるので、一度切り出した絵はここに残す
STARTS = Path("feedback/start_hands.json")       # 開幕の手札の採点 {start:<試合>: {hand: "wait"/"cycle"/"play", card, note, cards, next, deck, deck_avg_elixir}}
FRAME_HAND_MIN = 0.85      # 画面から手札を読み直すときの、絵の一致度の下限 (記録より画面を信じるのは、はっきり読めたときだけ)
FRAME_HAND_WIDE = 0.95     # デッキ以外のカードの絵と比べるときの下限 (似た絵に化けないよう、ほぼ同じときだけ)
START_WITHIN = 6.0         # 試合の開始からこの秒数までに手札 4 枚が読めた試合だけ、開幕のケースにする
START_CASES = 40
PER_MATCH = 6              # 1 試合から切り出す場面の数 (試合の始めから終わりまで、等間隔に)
MATCHES = 5                # 試合を指定しないときに使う、負けた試合の数 (新しい順)
CROP_Y = (170, 2300)       # 画面のうち見せる範囲 (上の相手の名前は切る。下は手札とエリクサーまで)
SCALE = 0.75             # 見せる画面の縮め方 (表示は 400px 幅ほど。高精細の画面でもぼやけない大きさ)
FRAME_BEFORE = 1.5         # 決めた時刻より、この秒数まで前の画面を使う (出したあとの画面は使わない)
# カードを置けるマス (この bot のマス目: 列 0〜17 は左から、行 0〜31 は上から)。
# 出どころ: 公開されている別のクラロワ bot (Pbatch/ClashRoyaleBuildABot、MIT ライセンス) の constants/device_screen.py と bot/plays.py の
# 定義 (ALLY_TILES、TOWER_TILES、LEFT/RIGHT_PRINCESS_TILES)。向こうは左下が (0, 0) で上へ数えるので、行を 31 - y に直してある。
# 実機 (訓練、2026-12-08) で確かめたのは 1 点: (2, 16) を押したジャイアントは (2, 17) に出た (行 16 は置けず、行 17 が自陣のいちばん前)。
PLACEABLE = {
    "own_rows": [17, 30],                 # 自陣: この行の範囲は、どの列にも置ける
    "back_row": [31, 6, 11],              # いちばん後ろの行 (31) は、列 6〜11 (キングタワーの後ろ) だけ
    "towers": [[7, 27, 10, 30], [2, 24, 4, 26], [13, 24, 15, 26]],     # 自分のタワーの下 [列の左, 行の上, 列の右, 行の下] には置けない
    # 相手のプリンセスタワーを壊した側で、置けるようになるマス: 橋の上の 2 マスと、川の向こう 4 行 (その側の半分)
    "pocket": {"enemy_left": {"bridge": [[3, 15], [3, 16]], "box": [0, 11, 8, 14]},
               "enemy_right": {"bridge": [[14, 15], [14, 16]], "box": [9, 11, 17, 14]}},
}
MATCH_SEC = 180.0
START_LAG = 4.0            # 記録の時刻 (bot の時計) は、画面の残り時間が動き出してから約 4 秒遅れて始まる (保存画面 6 試合で測った値。crbot/bot.py の START_LAG_SEC と同じ)
NEXT_SETTLE = 2.0          # カードを出してから、次のカードが手札に入りきるまでの秒数
DOUBLE_SEC = 120.0         # エリクサーが 2 倍になる時刻 (残り 1 分から)
TRIPLE_SEC = 240.0         # 3 倍になる時刻 (延長の後半 1 分)


# 理由の選択肢 (名前, 画面に出す言葉[, 説明])。説明は、その言葉だけで通じる用語に付ける (画面では、選択肢に重ねると出る)。
# 1 つ 1 つが「どのカード・どの場面でも計算できる量」に対応する (右の説明)。採点が貯まったら、
# 選択肢ごとに場面を集めて、その量の重みを合わせる。選択肢は、ユーザーが足すと言ったものだけを 1 つずつ足す
# (2026-12-07 の指示。こちらの案で増やさない)。それ以外の理由は補足の文に書いてもらう
GOOD = [   # なぜその手が良いか
    # ケツ展開 (ユーザーの用語、2026-12-07): エリクサーが 10 に貯まる頃に、自陣のいちばん後ろ (キングタワーの後ろ) から出して、
    # 相手の様子をうかがう。歩いている間にエリクサーが貯まり直すので溢れず、相手が先に動けばそれを見てから次の手を選べる。
    # 対応する量: 戦う場所に着くまでの時間 × エリクサーの貯まる速さ (溢れずに済むぶん)、相手が先に手を見せること
    ("back_deploy", "ケツ展開", "エリクサーが 10 に貯まる頃に後ろから出して、相手の様子をうかがう。歩く間にエリクサーが貯まり直し、相手の出方を見てから次を選べる"),
    # 橋前攻め (ユーザーの用語、2026-12-08): 橋の前に、タンクと援護を出して攻める
    ("bridge_push", "橋前攻め", "橋の前にタンクと援護を出して攻める"),
    # 先置き (ユーザーの用語、2026-12-08): 墓石のような建物を、先に置いておく
    ("pre_place", "先置き", "建物を先に置いておく"),
    # 待ち (ユーザーの用語、2026-12-07): 何も出さないのが正解。画面の「何も出さない」という選択肢の代わりに、このラベルで表す
    # 攻め準備 (ユーザーの指示、2026-12-08): 前は良い点だったが、ラベルにした。ラベルは 1 つしか付けられない (ユーザーの指示)。
    # 付けると、準備する攻めのタンクを選べる
    ("prepare", "攻め準備", "次に来るカードを使った攻めの助けになる (今出したユニットが場に残って、その攻めに加わる)"),
    ("wait", "待ち", "何も出さずに待つ"),
]
# 候補手ごとに付ける「良い点・悪い点」(名前, 言葉, 説明, 良い "+" か悪い "-"[, そのラベルの手にだけ出す])。手の種類 (GOOD) とは別に、
# どの種類の手にも付けられる観点。ユーザーが足すと言ったものだけを入れる (2026-12-08)
POINTS = [
    # 牽制: 例) ネクロマンサーをケツ展開すると、相手はそのレーンからカードを出しづらくなる。
    # ユーザーの整理 (2026-12-08): 牽制の強さは、ユニットから取れる数字で決まる:
    #   両レーンに分かれられるか (セパレート)、射程、攻撃力、進む速さ、そしてエリクサー (そのカードのコスト。同じ牽制なら安いほど良く、
    #   出したあとに手元に残るエリクサーも効く)。エリクサーは「非常に重要」とのこと。計算で出せるようになったら、ラベルは答え合わせに使う
    # 先置き (墓石など) も牽制のうち (ユーザーの整理、2026-12-08): 先置きのラベルを付けると、画面が牽制を自動で付ける。画面で外せる
    # 追加の観点 (ユーザーの気づき、2026-12-08、本人も「間違っているかもしれない」とのこと): ネクロマンサーはウィザードより
    #   牽制が少し強く感じる。スケルトンを出し続けるので、迫ってきたときに相手が処理しづらいから。
    #   → 牽制の量には「相手がそのユニットを処理するのにかかる手間 (必要なエリクサー)」も入る。場に残るほど増えるユニット (召喚) はそのぶん上がる。
    #   なお、歩く速さはカードデータでは両方同じ (1.17 マス/秒)。差は速さではなく召喚から来ているはず
    ("deter", "牽制", "そのレーンに守れるユニットがいるので、相手がそちらからカードを出しづらくなる", "+"),
    # 温存: 出してしまったことが悪い。例) ベビードラゴンは、主に防衛からのカウンターに使いたいカード
    ("save", "温存", "ほかの使い道 (防衛からのカウンターなど) のために取っておきたいカードを、出してしまっている", "-"),
    # カウンターを食らいやすい: 橋前攻め用。「守られやすい」も重なりが大きいので、これにまとめる (ユーザーの指示)
    # セパレート (ユーザーの用語、2026-12-08): 何体かで出るユニット (アーチャーなど) を中央のマスから出すと、左右のレーンに分かれる。
    # 汎用的な考え方なのでタグとして持つ。体数が 2 以上のユニットで、場所の候補が全部中央の列 (8 か 9) のとき、
    # 画面が自動で付ける ("auto")。中央でない場所が 1 つでも混ざる手には付けない (分かれることが要点ではないとみなす。ユーザーの指示)。
    # 実際に左右へ分かれるかは体数だけでは決まらない (並び方による) ので、カードごとに訓練で確かめるまでは目安。画面で外せる
    ("separate", "セパレート", "中央から出して、左右のレーンに分かれさせる", "+", None, "auto"),
    # 攻め準備 (ユーザーの用語、2026-12-08): 回す手などで、次に来るカード (ホグライダーなど) を使った攻めの助けになる。
    # 対応する量 (ユーザーと合意): その手そのものの価値 + 次に手札に来るカードを使ったいちばん良い攻めの価値。今出したユニットが
    # 場に残っていれば、その攻めに加わるものとして数える (bot が今も持っている「あとで手札のカードを足す計画」を、次のカードまで広げる)
    ("counter", "カウンターを食らいやすい", "相手に守られやすく、守ったユニットでそのまま攻め返されやすい", "-", ["bridge_push"]),
    # 特攻 (ユーザーの用語): 前は橋前攻めの「種類」だったが、評価に移した (ユーザーの指示、2026-12-08)。橋前攻めのときだけ出る。
    # 良い点 (+) で確定 (ユーザーの確認、2026-12-08)。意味の詳しい説明はまだもらっていない
    ("all_in", "特攻", "特攻", "+", ["bridge_push"]),
    # 回したい対象が存在しない (ユーザーの用語、2026-12-08): 開幕の手札の「回す」用。手札を回しても、引きたいカードが無い
    # (回す意味が無い)。7 番目の項目は、その手 (待ち・回す・出す) のときだけ出す、という印
    # 安い / 高い (ユーザーの指示、2026-12-08): 開幕の手札の「回す」用。回すカードのコストが安い (良い)・高い (悪い)。
    # コストはカードデータにあるが、「この手札・このデッキで回すには安い/高い」という判断として、ユーザーが付ける。片方を付けると、もう片方は外れる
    ("cheap", "安い", "回すカードとして、コストが安い", "+", None, None, ["cycle"]),
    # 「高い」は開幕の「出す」にも付けられる (ユーザーの指示)。「安い」は「回す」だけ
    ("costly", "高い", "そのカードのコストが高い", "-", None, None, ["cycle", "play"]),
    # 「待ち」の手に付けるラベル (ユーザーの指示、2026-12-08): 前は「待ちの理由」だった 3 つは良い点 (+)、「攻めが可能」は悪い点 (-)。
    # 5 番目の項目 ["wait"] は「待ち」のときだけ出す印。待ちの手には、この 5 つだけを出す。「手札OK」と「手札NG」は両立しない
    ("late_game", "2・3 倍タイムで有利なデッキ", "終盤のほうが強いデッキなので、いまは使わずに持ち越す", "+", ["wait"]),
    ("watch", "相手の様子をうかがう", "相手が先に動くのを見てから選ぶ", "+", ["wait"]),
    ("hand_ok", "手札OK", "手札に守りのカードがそろっている", "+", ["wait"]),
    ("can_attack", "攻めが可能", "待たずに攻められる (待つと攻めの機会を逃す)", "-", ["wait"]),
    ("hand_ng", "手札NG", "手札が待ちに向いていない (守りのカードがそろっていない)", "-", ["wait"]),
    # 刺さらない (ユーザーの用語、2026-12-08。採点の補足欄に「評価タグの追加をお願いします」とあった): 攻めの手に付ける悪い点。
    # 意味の詳しい説明はまだもらっていない。説明文は仮 (相手に止められて、タワーに届かない)
    ("no_land", "刺さらない", "攻めが通らない (相手に止められて、タワーに届かない)", "-"),
    ("no_target", "回したい対象が存在しない", "手札を回しても、引きたいカード (回して手札に持ってきたいカード) が無い", "-", None, None, ["cycle"]),
]

# ラベルから推測して入れる場所。ラベルを選ぶと「どのカードで?」を手札から聞き、カードの性質で場所を決める。
# カードの性質は 4 つ: building (建物)、air (飛べる・川を越えられるユニット。そのラベルに air の場所があるときだけ使う)、
# buildings_only (建物だけを狙うユニット)、default (それ以外のユニット)。
# ラベルに書いていない性質のカードは、そのラベルでは選べない (ケツ展開に建物は出ない、先置きにユニットは出ない)。呪文はどれにも出ない。
# 入った場所は画面で 1 つずつ消せる (片側だけにしたいとき)
# ケツ展開 (ユーザーの指示、2026-12-07): 建物だけを狙うユニット (ジャイアントなど) はマップの端、守りにも使えるユニット
# (ネクロマンサーなど) はキングタワーの後ろ。端にする理由は、ユーザーの見立てでは「キングタワーの後ろからだと、より釣られやすい」。
# 模擬戦で測った川までの時間 (レベル 9): ジャイアントは後ろ 20.6 秒・端 18.0 秒、ネクロマンサーは 14.1・12.7、ベビードラゴンは 10.2・9.5。
# 後ろのほうが遅い (貯まるエリクサーは多い)。この数字は bot の模擬戦のもので、実機ではまだ測っていない
# 実機 (訓練、各 1 回、2026-12-08): ジャイアントが橋の中央に着くのは、後ろ (8, 31) から約 21.0 秒、端 (0, 30) から約 18.0 秒。
# これを見たユーザーの決定 (同日): エリクサーが 1 倍のうちは、どのカードもキングタワーの後ろ。2 倍になってからは、
# 建物に釣られるユニット (ジャイアント、ゴーレムなど) だけ端。"from_rate" は、その性質の場所を使い始めるエリクサーの倍率
PLACES = {
    "back_deploy": {"default": [[8, 31], [9, 31]], "buildings_only": [[0, 30], [17, 30]], "from_rate": {"buildings_only": 2},
                    "why": {"default": "キングタワーの後ろ", "buildings_only": "2 倍以降の、建物だけを狙うユニット → マップの端"}},
    # 橋前攻め (ユーザーの指示、2026-12-08): タンクと援護を選ぶ。置くマスはユニットによって少し変わるが、基本は (2, 16) と (15, 16)。
    # "support" を付けたラベルでは、タンクのほかに援護を選べる (何枚でも足せる)。援護には「次のカード」に見えているカードも選べる
    # 援護の場所 (ユーザーの指示、同日): ふつうはタンクと同じ橋の前。空を飛べるユニット (コウモリの群れなど) と川を越えられるユニット
    # (ホグライダーなど) は、さらに端。理由: 橋を通らずに渡れるので、端から出すほうが中央へ釣られにくく、タワーに届いて
    # ダメージを与えやすい。カードごとではなく「飛べるか・川を越えられるか」という性質で決める
    # タンクも同じ (ユーザーの指示、同日): ホグライダーのように橋を通らずに渡れるユニットは、いちばん端 ("air")
    # 行 15・16 は川で置けない (ゲームがいちばん近い置けるマスにずらす) ので、実際に出るマスを書く。いちばん端は列 0 と 17
    # (置けるマスのデータでは、行 17 はどの列にも置ける。実機で (0, 16) を押したコウモリの群れは列 1 のあたりに見えたが、5 体の群れの中心なので
    # 列 0 に置けないとは言えない)
    "bridge_push": {"default": [[2, 17], [15, 17]], "buildings_only": [[2, 17], [15, 17]], "air": [[0, 17], [17, 17]], "support": True,
                    "why": {"default": "橋の前", "buildings_only": "橋の前", "air": "橋を通らずに渡れるユニット → いちばん端"},
                    "support_places": {"default": [[2, 17], [15, 17]], "air": [[0, 17], [17, 17]]},
                    "support_why": {"default": "タンクと同じ橋の前", "air": "橋を通らずに渡れるユニット → さらに端 (中央へ釣られにくい)"}},
    # 攻め準備 (ユーザーの指示、2026-12-08): ラベルは 1 つだけなので、攻め準備も自分の場所の決まりを持つ。
    # この手で出すカードは、準備する攻めのタンクの援護: 橋前の援護の場所 (橋を通らずに渡れるユニットはさらに端)。
    # タンクが次のカードなら、先に出すぶん後ろへ下げる (画面側の prepBack)。追加の援護の欄は出さない
    "prepare": {"default": [[2, 17], [15, 17]], "buildings_only": [[2, 17], [15, 17]], "air": [[0, 17], [17, 17]],
                "why": {"default": "橋の前", "buildings_only": "橋の前", "air": "橋を通らずに渡れるユニット → いちばん端"},
                "support_places": {"default": [[2, 17], [15, 17]], "air": [[0, 17], [17, 17]]},
                "support_why": {"default": "タンクと同じ橋の前", "air": "橋を通らずに渡れるユニット → さらに端 (中央へ釣られにくい)"}},
    # 先置き (ユーザーの指示、2026-12-08): 建物を (8, 21) か (9, 21) に。選べるのは建物だけ
    "pre_place": {"building": [[8, 21], [9, 21]], "why": {"building": "建物 → 自陣の中央"}},
}

# ラベルを選んだときに、その下で選べる理由や変化形 (名前, 言葉[, 説明[, 場所をずらす量]])。ユーザーが挙げたものだけを入れる
SUB = {
    # 先置きの 1 マス前 (ユーザーの指示、2026-12-08): (8, 20) と (9, 20)。逆サイドに出されたホグなども釣れる。
    # そのかわり、相手のユニットから攻撃されやすい。4 つ目は、選ぶと場所をずらす量 [列, 行] (行は小さいほど相手側)
    "pre_place": [("forward1", "1 マス前", "逆サイドに出されたホグなども釣れる。ただし相手のユニットから攻撃されやすい", [0, -1])],
    # 待ちの理由は、良い点・悪い点のラベル (POINTS の「待ち」用) に移した (ユーザーの指示、2026-12-08)
}
# ラベルを選んだときに、最初から付けておく理由 (ユーザーの指示、2026-12-08: 待ちには「相手の様子をうかがう」が必ず付いてくる)
SUB_DEFAULT = {}
POINT_DEFAULT = {"wait": ["watch"]}      # そのラベルを選んだときに、最初から付いている良い点・悪い点 (待ちは「相手の様子をうかがう」)
WAIT_OLD_SUBS = ["late_game", "watch", "hand_ok", "all_in"]      # 前は「待ちの理由」として持っていたもの。取り込みのときに良い点へ読み替える
SUB_TITLE = {"pre_place": "置き方"}      # 画面で、その下の選択肢に付ける見出し (「橋前攻めの種類」など)
NO_PLAY = ["wait"]         # 選ぶと「何も出さない」を意味するラベル (その手にはカードも場所も無い)
BAD = []   # bot の手の何が良くないか (選択肢はまだ無い。補足の文から、ユーザーが足すと言ったものだけを足す)


def _rows(match):
    return [json.loads(line) for line in open(f"logs/{match}.jsonl")]


def _lost(match):
    end = [r for r in _rows(match) if r["type"] == "end"]
    return bool(end) and end[-1]["crowns"][0] < end[-1]["crowns"][1]


def _frame(match, t):
    best = None
    for f in glob.glob(f"_frames/{match}/*.jpg"):
        ft = float(Path(f).stem)
        if t - FRAME_BEFORE <= ft <= t and (best is None or ft > best[0]):
            best = (ft, f)
    return best[1] if best else None


def deck_of(match):
    """その試合で使った自分のデッキ (手札に出てきたカードの集まり) と、平均エリクサー。
    平均エリクサーは「後半 (2・3 倍) ほど有利なデッキか」の目安として、学習の材料に入れる (ユーザーの指示、2026-12-08)。"""
    names = sorted({name for r in _rows(match) if r["type"] == "state" for name, _ in r["hand"] if name in CARD_DATA})
    return names, (round(sum(CARD_DATA[n]["cost"] for n in names) / len(names), 2) if names else None)


_SIGS = {}


@functools.lru_cache(maxsize=None)
def _frame_names(path, deck):
    """保存してある対戦の画面から、手札 4 枚を読み直す: [カード名 or None] * 4。
    記録の手札は bot がその場で読んだもので、配られる途中の読み違いや、先に選んだスロットの名前の固定で、
    画面と食い違うことがある (同じカードが 2 枚、など)。ページに出すのは画面なので、画面から読んだものを正とする。
    照合するのは、その試合のデッキのカードの絵。どれにも似ていないスロット (選んで持ち上がっているカードなど) は None。"""
    import numpy as np
    from crbot import cards
    from crbot.capture import SCALE as FRAME_SCALE
    if not _SIGS:
        for f in sorted((Path(cards.__file__).parent / "templates").glob("*.png")):
            if f.stem.split("@")[0] in CARD_DATA:
                _SIGS[f.stem] = cards._signature(np.asarray(Image.open(f).convert("RGB")))
    im = Image.open(path).convert("RGB")
    frame = np.asarray(im.resize((round(im.width * FRAME_SCALE), round(im.height * FRAME_SCALE))))
    out = []
    for slot in range(4):
        best, wide = (-1.0, None), (-1.0, None)
        for dx, dy in cards.SHIFTS:
            sig = cards._signature(cards.slot_art(frame, slot, dx, dy))
            for key, t in _SIGS.items():
                hit = (float(sig @ t), key.split("@")[0])
                wide = max(wide, hit)
                if hit[1] in deck:
                    best = max(best, hit)
        # デッキは記録の手札から求めているので、bot が 1 度も正しく読めなかったカードは入っていない。
        # デッキのどの絵にも似ていないスロットは、絵のあるカードぜんぶと比べ、ほぼ同じ絵 (FRAME_HAND_WIDE 以上) のときだけ採る
        out.append(best[1] if best[0] >= FRAME_HAND_MIN else wide[1] if wide[0] >= FRAME_HAND_WIDE else None)
    return out


def _pic_matches(pic, match, hand, elixir):
    """保管してある絵 (縮めて切り出したもの) が、その場面の記録と同じ瞬間のものか。
    絵から手札とエリクサーを読み直して、記録と比べる。はっきり読めたスロットが記録と違う、またはエリクサーが 2 以上違うなら、
    別の瞬間の絵 (絵と記録の取り違え)。対戦の画面が消えた古い場面は、絵しか残っていないので、これで確かめる。"""
    import numpy as np
    from crbot.capture import SCALE as FRAME_SCALE
    from crbot.state import read_elixir
    im = Image.open(pic).convert("RGB")
    full = Image.new("RGB", (1080, 2340))
    full.paste(im.resize((1080, round(im.height / SCALE))), (0, CROP_Y[0]))
    tmp = OUT / "_check.png"
    OUT.mkdir(parents=True, exist_ok=True)
    full.save(tmp)
    _frame_names.cache_clear()
    names = _frame_names(str(tmp), frozenset(deck_of(match)[0]))
    seen = read_elixir(np.asarray(full.resize((round(1080 * FRAME_SCALE), round(2340 * FRAME_SCALE)))))
    tmp.unlink()
    if any(a and b and a != b for a, (b, _) in zip(names, hand)):
        return False
    return seen is None or elixir is None or abs(seen - elixir) <= 1


def _checked_hand(match, hand, frames, allow_none=False):
    """記録の手札 hand を、画面 frames (その手札が出ているはずの画面のパス) から読み直したもので確かめて返す。
    スロットごとに、画面からはっきり読めた名前 (いちばん多く読めたもの) があれば、それを使う。
    直したあとも、読めないスロットや、同じカードの重なりが残るなら None (その場面は使わない)。"""
    names = [n for n, _ in hand]
    if frames:
        deck = frozenset(deck_of(match)[0])
        votes = [collections.Counter() for _ in range(4)]
        for f in frames:
            for slot, n in enumerate(_frame_names(f, deck)):
                if n:
                    votes[slot][n] += 1
        names = [v.most_common(1)[0][0] if v else n for v, n in zip(votes, names)]
    known = [n for n in names if n]
    if (not allow_none and len(known) < len(names)) or len(set(known)) < len(known):
        return None                              # 読めないスロットがある (開幕では使えない)、または同じカードが 2 枚 (ミラー以外ではありえない)
    return [[n, ok] for n, (_, ok) in zip(names, hand)]


def _next_card(rows, i):
    """記録の i 行目の時点で、「次のカード」に見えているはずのカード。記録に次のカードは無いので、先を見て求める:
    このあと最初に出したカードのスロットに、そのあと入ってきたカードがそれ (盤面の記録で読めたもの、または、
    そのスロットから次に出したカード)。試合がそこで終わっていれば None。"""
    for j in range(i + 1, len(rows)):
        a = rows[j]
        if a["type"] == "action" and a.get("ok") and a.get("slot") is not None:
            for later in rows[j + 1:]:
                if later["type"] == "action" and later.get("slot") == a["slot"] and later.get("card"):
                    return later["card"]         # 盤面の記録より先に、同じスロットからもう 1 枚出した: それが入ってきたカード
                if later["type"] == "state" and later["t"] >= a["t"] + NEXT_SETTLE:
                    name = later["hand"][a["slot"]][0]
                    if name and name != a["card"]:
                        return name
                    if name:
                        return None              # 同じ名前のまま (ミラーなど): 分からない
                    # まだ読めていない (配られる途中など): もう少し先の記録を見る
            return None
    return None


def _pic(scene_id):
    return PICS / (scene_id.replace(":", "_").replace("@", "_") + ".jpg")


def scenes_of(match):
    """その試合で bot がカードを出すと決めた瞬間の一覧 (実際の画面が残っているものだけ)。"""
    rows, out, state = _rows(match), [], None
    for i, r in enumerate(rows):
        if r["type"] == "state":
            state = r
        elif r["type"] == "decision" and r.get("plays") and state is not None:
            done = [a for a in rows[i + 1:i + 6] if a["type"] == "action" and a.get("ok")]
            frame = _frame(match, r["t"])
            if not done or (frame is None and not _pic(f"{match}@{r['t']:.2f}").exists()):
                continue                         # 対戦の画面も、保管した絵も無い
            if frame is None and not _pic_matches(_pic(f"{match}@{r['t']:.2f}"), match, state["hand"], state["elixir"]):
                continue                         # 保管した絵が、この場面の記録と別の瞬間のもの (取り違え): 採点できないので出さない
            # 記録の手札を、その瞬間の画面で確かめる。同じカードが 2 枚になる場面や、bot が出したと記録したカードが
            # 画面の手札に無い場面 (読み違えたまま別のカードを出している) は、記録が当てにならないので使わない
            hand = _checked_hand(match, state["hand"], [frame] if frame else [], allow_none=True)
            if hand is None or (all(n for n, _ in hand) and r["plays"][0][0] not in [n for n, _ in hand]):
                continue
            out.append({"id": f"{match}@{r['t']:.2f}", "match": match, "t": r["t"], "frame": frame,
                        "elixir": state["elixir"], "enemy_elixir": state.get("enemy_elixir"),
                        "hand": hand, "next": _next_card(rows, i), "towers": state["towers"],
                        "enemies": [{"type": u["type"], "pos": u["pos"]} for u in state["units"] if u.get("side") == "enemy"],
                        # bot がその瞬間に認識していたコマ (画像に重ねて見せる。認識違いの指摘の対象にもなる)。
                        # 相手: 画面から見分けたもの (種類、位置、レベル、確からしさ)。自分: 出した記憶から追っているもの (種類、位置)
                        "seen": [{"k": f"e{n}", "side": "enemy", "type": u["type"], "pos": u["pos"], "level": u.get("level"), "conf": u.get("conf")}
                                 for n, u in enumerate(u for u in state["units"] if u.get("side") == "enemy")]
                                + [{"k": f"o{n}", "side": "own", "type": u[0], "pos": [u[1], u[2]]} for n, u in enumerate(state.get("own_field") or [])],
                        "plays": r["plays"], "tactic": r.get("tactic"), "reason": r.get("reason", "")})
    return out


def start_of(match):
    """試合が始まった瞬間の手札 (4 枚とも読めて、次の記録でも変わらなかった最初の状態) と、そのときの画面。「待ちに向いた手札か」だけを採点するケース用。"""
    rows = _rows(match)
    for i, r in enumerate(rows):
        if r["type"] == "state" and all(name for name, _ in r["hand"]):
            # 配られる途中は、滑ってくるカードが隣のスロットの位置を通るので、一瞬だけ別のカードに読める
            # (例: ホグライダーが 2 枚)。次の記録でも同じ 4 枚だったときだけ、開幕の手札として使う
            later = next((x for x in rows[i + 1:] if x["type"] in ("state", "action")), None)
            names = [n for n, _ in r["hand"]]
            same = later is not None and later["type"] == "state" and [n for n, _ in later["hand"]] == names
            played = later is not None and later["type"] == "action" and later.get("ok") and names[later["slot"]] == later.get("card")   # すぐ出して、そのとおり出た: 読みは合っていた
            if not same and not played:
                if later is not None and later["type"] == "action":
                    return None                  # 手札が落ち着く前にもう何か出している: 開幕の手札としては使わない
                continue
            if r["t"] > START_WITHIN:
                return None                      # 始まってしばらく手札が読めなかった試合は使わない (もう何か出したあとかもしれない)
            frames = sorted((float(Path(f).stem), f) for f in glob.glob(f"_frames/{match}/*.jpg"))
            # 絵は「最初のカードを出す前」のものだけ使う。bot が試合の途中から見始めた記録では、手札が読めたときには
            # もう何か出したあとで、開幕の場面ではない (場にユニットがいて、手札が 1 枚欠けた絵になる)
            first_play = next((x["t"] for x in rows if x["type"] == "action" and x.get("ok")), float("inf"))
            after = [f for t, f in frames if r["t"] <= t < first_play]
            if not after and (not _pic(f"start:{match}").exists() or not any(x["type"] == "state" and r["t"] < x["t"] < first_play for x in rows)):
                return None
            # 記録の手札を、最初のカードを出す前の画面ぜんぶで確かめる (手札が読めた 1 秒前の画面から: 先に選んで持ち上がる前の絵が入る)
            hand = _checked_hand(match, r["hand"], [f for t, f in frames if r["t"] - 1.0 <= t < first_play])
            if hand is None:
                return None
            if after:                             # 絵は、4 枚が配り終わった画面を使う (読み直した手札と食い違わない最初の画面)
                deck = frozenset(deck_of(match)[0])
                fits = [f for f in after if sum(1 for a, (b, _) in zip(_frame_names(f, deck), hand) if a == b) >= 3
                        and all(a in (None, b) for a, (b, _) in zip(_frame_names(f, deck), hand))]
                after = fits or after
            return {"id": f"start:{match}", "match": match, "t": r["t"], "frame": after[0] if after else None, "kind": "start",
                    "elixir": r["elixir"], "enemy_elixir": r.get("enemy_elixir"), "hand": hand,
                    "next": _next_card(rows, i), "towers": r["towers"], "enemies": [], "plays": [], "tactic": None, "reason": ""}
    return None


AROUND_BEFORE, AROUND_AFTER = 4.5, 3.5      # 基準の画面の前後、この秒数ぶんの画面も見られるようにする (保存してある画面は 1 秒に 1 枚ほど)


def _around(s, name, frame):
    """基準の画面の前後の画面を、ページ用に置く。エフェクトでユニットが隠れた 1 枚だけでは、何がいるか判定できないことがある
    (ユーザーの指摘、2026-12-08)。基準の絵はそのままで、前後へ送って確かめられるようにする。
    s["around"] = [[基準からの秒, 絵のパス], ...] (時刻順。基準そのものも 0 秒として入る)。
    切り出した絵は feedback/scene_pics/around/ にも保管し、対戦の画面が消えたあとも使う。"""
    store = PICS / "around"
    key = s["id"].replace(":", "_").replace("@", "_")
    if frame:
        store.mkdir(parents=True, exist_ok=True)
        t0 = float(Path(frame).stem)
        for f in glob.glob(str(Path(frame).parent / "*.jpg")):
            dt = float(Path(f).stem) - t0
            kept = store / f"{key}_{round(dt):+d}.jpg"
            if f == frame or not -AROUND_BEFORE <= dt <= AROUND_AFTER or kept.exists():
                continue
            im = Image.open(f).convert("RGB").crop((0, CROP_Y[0], 1080, CROP_Y[1]))
            im.resize((int(im.width * SCALE), int(im.height * SCALE))).save(kept, quality=72)
    out = [[0, s["img"]]]
    for kept in store.glob(f"{key}_*.jpg") if store.is_dir() else []:
        dt = int(kept.stem.rsplit("_", 1)[1])
        path = f"img/{name}_{'m' if dt < 0 else 'p'}{abs(dt)}.jpg"
        (OUT / path).write_bytes(kept.read_bytes())
        out.append([dt, path])
    s["around"] = sorted(out)


def _picture(s, name, around=False):
    """場面の絵をページ用に置く。保管した絵があればそれを使い、無ければ対戦の画面から切り出して保管もする。"""
    frame, kept = s.pop("frame"), _pic(s["id"])
    if frame:
        # 自分のエリクサーは、見せる画面そのものから読む。記録の値は「決める直前に保存した盤面」のもので、最大 1 秒ほど古い
        # (その間に 1 つ貯まっていると、画面は 10 なのに 9 と出る)。相手の見積もりも、同じぶん進める
        import numpy as np
        from crbot.capture import SCALE as FRAME_SCALE
        from crbot.state import read_elixir
        im0 = Image.open(frame).convert("RGB")
        seen = read_elixir(np.asarray(im0.resize((round(im0.width * FRAME_SCALE), round(im0.height * FRAME_SCALE)))))
        if seen is not None and s.get("elixir") is not None and seen != s["elixir"]:
            if s.get("enemy_elixir") is not None and seen > s["elixir"]:
                s["enemy_elixir"] = round(min(10.0, s["enemy_elixir"] + (seen - s["elixir"])), 1)
            s["elixir"] = seen
    if kept.exists():
        im = Image.open(kept).convert("RGB")
    else:
        im = Image.open(frame).convert("RGB").crop((0, CROP_Y[0], 1080, CROP_Y[1]))
        im = im.resize((int(im.width * SCALE), int(im.height * SCALE)))
        PICS.mkdir(parents=True, exist_ok=True)
        im.save(kept, quality=88)
    s["img"] = f"img/{name}.jpg"
    im.save(OUT / s["img"], quality=88)
    s["size"] = [im.width, im.height]
    if around:
        _around(s, name, frame)


def build(matches):
    from tools.sim_view import NAMES
    if not matches:
        logs = sorted(Path(p).stem for p in glob.glob("logs/*.jsonl"))
        matches = [m for m in reversed(logs) if Path(f"_frames/{m}").is_dir() and _lost(m)][:MATCHES][::-1]
    (OUT / "img").mkdir(parents=True, exist_ok=True)
    for old in (OUT / "img").glob("*.jpg"):      # 前に作った絵は消す
        old.unlink()
    answers = json.loads(ANSWERS.read_text()) if ANSWERS.exists() else {}
    scenes = []
    for m in matches:
        found = scenes_of(m)
        step = max(len(found) / PER_MATCH, 1.0)
        for s in [found[int(k * step)] for k in range(min(PER_MATCH, len(found)))]:
            _picture(s, f"{len(scenes):03d}", around=True)
            s["deck"], s["deck_avg"] = deck_of(m)
            real = s["t"] + START_LAG              # 実際の経過時間 (画面の残り時間と合う)
            s["rate"] = 1 if real < DOUBLE_SEC else 2 if real < TRIPLE_SEC else 3     # エリクサーの倍率
            s["left"] = max(MATCH_SEC - real, 0.0)
            s["overtime"] = real > MATCH_SEC
            before = answers.get(s["id"])
            if before and before.get("bot") == s["plays"]:
                s["before"] = {k: before.get(k) for k in ("score", "bad_tags", "bad", "rights", "bot_tags", "bot_subs", "bot_points", "bot_misread")}
            scenes.append(s)
    # 開幕の手札のケース: 画面の残っている試合すべてから 1 つずつ (新しい順に START_CASES 個まで)。同じ 4 枚の手札は 1 つにまとめる
    judged = json.loads(STARTS.read_text()) if STARTS.exists() else {}
    starts, seen_hands = [], set()
    for m in sorted((Path(p).stem for p in glob.glob("logs/*.jsonl")), reverse=True):
        st = start_of(m)
        key = None if st is None else (tuple(sorted(h[0] for h in st["hand"])), tuple(deck_of(m)[0]))
        if st is None or key in seen_hands or len(starts) >= START_CASES:
            continue
        seen_hands.add(key)
        _picture(st, f"s{len(starts):03d}")
        st["rate"], st["left"], st["overtime"] = 1, MATCH_SEC - st["t"] - START_LAG, False
        st["deck"], st["deck_avg"] = deck_of(m)
        if st["id"] in judged:
            st["before"] = {"hands": [dict(it) for it in judged[st["id"]].get("items", [])]}
        starts.append(st)
    cards = {name: {"type": CARD_DATA[name]["type"], "cost": CARD_DATA[name].get("cost"), "count": CARD_DATA[name].get("count", 1), "own_side": bool(CARD_DATA[name].get("own_side")), "fast": (CARD_DATA[name].get("speed") or 0) >= FAST_SPEED, "speed": CARD_DATA[name].get("speed") or 0, "ranged": CARD_DATA[name]["type"] == "troop" and (CARD_DATA[name].get("range") or 0) >= RANGED_MIN, "bonly": bool(CARD_DATA[name].get("buildings_only")),
                    "air": bool(CARD_DATA[name].get("flying") or CARD_DATA[name].get("jumps_river"))}     # 橋を通らずに川を渡れるか
             for s in scenes + starts for name in [h[0] for h in s["hand"]] + [s.get("next")] + s.get("deck", []) if name in CARD_DATA}
    data = {"cards": cards, "scenes": scenes, "starts": starts, "names": {k: v[1] for k, v in NAMES.items()}, "labels": {"good": GOOD, "bad": BAD, "no_play": NO_PLAY, "sub": SUB, "sub_default": SUB_DEFAULT, "point_default": POINT_DEFAULT, "prep_timing": prep_timing(), "cheap_max": CHEAP_MAX, "costly_min": COSTLY_MIN, "sub_title": SUB_TITLE, "places": PLACES, "points": POINTS},
            "geo": {"left": ARENA_LEFT, "tile_w": TILE_W, "river_y": RIVER_Y, "tile_h": TILE_H, "cols": COLS, "rows": ROWS,
                    "crop_y": CROP_Y[0], "scale": SCALE,
                    "slots": [list(card_xy(i)) for i in range(4)],
                    # 置けるマスの決まり (画面で、押したマスを実際に出るマスへずらすのに使う): ユニットと建物は自陣 (own_first_row 以降) だけ。
                    # 相手のプリンセスタワーを壊した側は pocket_row まで前に置ける。呪文はどこにでも置ける
                    "placeable": PLACEABLE}}     # 画面の下に並ぶ手札 4 枚の中心 (実画面の座標)。絵を押してカードを選べるように
    page = (Path(__file__).parent / "scene_review.html").read_text()
    (OUT / "index.html").write_text(page.replace("/*DATA*/null", json.dumps(data, ensure_ascii=False)))
    print(f"{len(matches)} 試合から場面 {len(scenes)} 個、開幕の手札 {len(starts)} 個 → {OUT / 'index.html'}")


def _state_at(scene_id):
    """その場面の直前の状態の記録 (手札、エリクサーなど)。"""
    match, t = scene_id.split("@")
    last = None
    for r in _rows(match):
        if r["type"] == "state" and r["t"] <= float(t):
            last = r
    return last


def _logged(scene_id):
    match, t = scene_id.split("@")
    for r in _rows(match):
        if r["type"] == "decision" and abs(r["t"] - float(t)) < 0.01:
            return r
    return None


# 手を出すタイミング (学習に渡すときの読み方)。場面は bot がカードを出した瞬間で切っているので、そのままだと
# 「エリクサー 8 のときに出す手」として覚えてしまう。ユーザーの指示 (2026-12-08):
#   ケツ展開と、開幕の手札の「回す」「出す」は、必ず「10 になるちょうどのところで出す手」として学習させる
#   ("before_full"。合図を送る時刻は実機で測った値から決まる: crbot/play_timing.json、tactics.full_soon)。
# それ以外は、その場面の時点で出す手 ("now")。待ちにはタイミングが無い (None)
# 足が速いユニット (ユーザーの指示、2026-12-08): ホグライダーのように足が速いユニットの橋前攻めには、必ず「特攻」が付く。
# 「速い」の線は、ゲームの速さの区分で「とても速い」(2.34 マス/秒: ホグライダー、ゴブリン、コウモリ) と
# 「速い」(1.755 マス/秒: ベビードラゴン、ミニペッカ) の間に置く
FAST_SPEED = 2.0
# 遠距離攻撃ユニット (ユーザーの指示、2026-12-08): ネクロマンサーなどの遠距離攻撃ユニットをケツ展開に選ぶと、牽制が最初から付く (画面で外せる)。
# 「遠距離」の線は射程 3 マス: 近接は 1.6 マス以下 (ガーゴイルまで)、遠距離は 3.5 マス以上 (ベビードラゴン、アーチャー、ネクロマンサーなど)
RANGED_MIN = 3.0
# 回すカードの「安い / 高い」(ユーザーの指示、2026-12-08): コスト 2 以下は「安い」、5 以上は「高い」が最初から付く (画面で外せる)
CHEAP_MAX, COSTLY_MIN = 2, 5
WHEN_FULL_TAGS = ["back_deploy"]


NEXT_ARRIVE_SEC = 1.2      # カードを出してから、次のカードが手札に入って使えるようになるまで (対戦の記録 1035 回の、いちばん短い値)


def prep_timing():
    """攻め準備で、準備する攻めのタンクが「次のカード」のときの、援護を出す場所の計算に使う時間 (秒)。
    援護を先に出すので、タンクが出せるようになるまで (次のカードが手札に入る + 合図の遅れ + 足りないエリクサーが貯まる) と、
    タンクが先に狙われるための間 (gap) のぶんだけ、援護を歩く距離で後ろへ下げる。
    arrive: 記録から求めた値 / command・regen: 実機で測った値 (crbot/play_timing.json) /
    gap: ジャイアントとコウモリで実機で測って決めた 1.7 秒 (crbot/support_timing.json)。ほかの組み合わせにも当てはまるかは未確認"""
    root = Path(__file__).parent.parent / "crbot"
    play = json.loads((root / "play_timing.json").read_text())
    gap = json.loads((root / "support_timing.json").read_text())["entries"][0]["delay"]
    return {"arrive": NEXT_ARRIVE_SEC, "command": play["delay_sec"]["median"], "regen": play["regen_sec"]["median"], "gap": gap}


def when_of(tags=(), kind=None, card=None):
    if kind == "wait" or card == "none" or any(t in NO_PLAY for t in tags or ()):
        return None
    if kind in ("cycle", "play") or any(t in WHEN_FULL_TAGS for t in tags or ()):
        return "before_full"
    return "now"


def one_label(r):
    """ラベルは 1 つだけ (ユーザーの指示、2026-12-08)。前に 2 つ付けていた手は 1 つに絞る:
    橋前攻め + 攻め準備 → 攻め準備 (場所の決まりが同じ)。それ以外で攻め準備と重なっていたら、場所のラベルを残す (場所がそのラベルのものなので)。"""
    tags = r.get("tags") or []
    if len(tags) > 1 and "prepare" in tags:
        r["tags"] = ["prepare"] if set(tags) == {"prepare", "bridge_push"} else [t for t in tags if t != "prepare"][:1]
    elif len(tags) > 1:
        r["tags"] = tags[:1]


def _wait_points(r):
    """前の形 (待ちの理由を subs に持つ) を、良い点 (points) に読み替える。"""
    old = [x for x in r.get("subs") or [] if x in WAIT_OLD_SUBS]
    if old:
        r["subs"] = [x for x in r["subs"] if x not in WAIT_OLD_SUBS]
        r["points"] = (r.get("points") or []) + [x for x in old if x not in (r.get("points") or [])]
    if "prepare" in (r.get("points") or []):      # 攻め準備は、良い点からラベルへ
        r["points"] = [x for x in r["points"] if x != "prepare"]
        r["tags"] = (r.get("tags") or []) + (["prepare"] if "prepare" not in (r.get("tags") or []) else [])
    one_label(r)


def _stamp_when(answers, starts):
    """採点済みの手すべてに、タイミングを書き込む (前に取り込んだものも、同じ決まりで読み替える)。"""
    for a in answers.values():
        for r in a.get("rights", []):
            r["when"] = when_of(r.get("tags"), card=r.get("card"))
            _wait_points(r)
    for st in starts.values():
        for it in st.get("items", []):
            it["when"] = when_of(it.get("tags"), kind=it.get("kind"), card=it.get("card"))
            _wait_points(it)


def take(lines):
    answers = json.loads(ANSWERS.read_text()) if ANSWERS.exists() else {}
    n = 0
    starts = json.loads(STARTS.read_text()) if STARTS.exists() else {}
    for line in lines:
        line = line.strip()
        if line.startswith("start:"):           # 開幕の手札の採点 (「待ちに向いた手札か」だけ)
            a = json.loads(line[len("start:"):])
            st = start_of(a["id"].split(":", 1)[1])
            if st is None:
                print(f"記録に無い開幕: {a['id']}")
                continue
            deck, avg = deck_of(st["match"])
            # items: 考えられる手の一覧 [{kind, card, score, note}]。kind は "wait" (待ち) / "cycle" (回す) / "play" (攻めのカードを出す)、
            # card は回す・出すカード (選んでいれば)。hand は、いちばん点の高い手の kind (集計用)
            items = a.get("items")
            if items is None:                  # 前の形の行 (手が 1 つ)
                items = [{"kind": a.get("hand"), "card": a.get("card"), "score": 100, "note": a.get("hand_note", "")}] if a.get("hand") else []
            best = max(items, key=lambda it: it.get("score", 100), default=None)
            starts[a["id"]] = {"hand": best["kind"] if best else None, "items": items, "cards": [h[0] for h in st["hand"]],
                               "next": st["next"], "deck": deck, "deck_avg_elixir": avg}
            n += 1
            continue
        if not line.startswith("scene:"):
            continue
        a = json.loads(line[len("scene:"):])
        logged = _logged(a["id"])
        if logged is None:
            print(f"記録に無い場面: {a['id']}")
            continue
        rights = a.get("rights")
        if rights is None:                     # 前の形の行 (正解が 1 つ)
            rights = [{"card": a.get("card"), "tile": a.get("tile"), "score": 100, "why": a.get("why", "")}] if a.get("card") or a.get("tile") else []
        for r in rights:                       # 場所は一覧で持つ (前の形の「場所 1 つ」も一覧に直す)
            if "tiles" not in r:
                r["tiles"] = [r["tile"]] if r.get("tile") else []
            r.pop("tile", None)
        answers[a["id"]] = {"score": a.get("score"), "bad_tags": a.get("bad_tags", []), "bad": a.get("bad", ""),
                            # bot が出した手そのものに付けたラベル (候補手と同じラベル・理由・良い点悪い点)
                            "bot_tags": a.get("bot_tags", []), "bot_subs": a.get("bot_subs", []), "bot_points": a.get("bot_points", []),
                            # 認識違いの指摘: どの認識が違うか [{"what": "unit", side, type, pos} / {"what": "missed"} (いるのに認識していない) / {"what": "hand"}]
                            "bot_misread": a.get("bot_misread", []),
                            "hand_cards": [h[0] for h in _state_at(a["id"])["hand"]], "rights": rights, "bot": logged["plays"],
                            "bot_reason": logged.get("reason", ""), "tactic": logged.get("tactic"),
                            "deck": deck_of(a["id"].split("@")[0])[0], "deck_avg_elixir": deck_of(a["id"].split("@")[0])[1]}
        n += 1
    _stamp_when(answers, starts)
    ANSWERS.parent.mkdir(exist_ok=True)
    STARTS.write_text(json.dumps(starts, ensure_ascii=False, indent=1) + "\n")
    if starts:
        print(f"開幕の手札: {len(starts)} 個 (" + "、".join(f"{text} {sum(v['hand'] == key for v in starts.values())}" for key, text in (("wait", "待ち"), ("cycle", "回す"), ("play", "出す"))) + ")")
    ANSWERS.write_text(json.dumps(answers, ensure_ascii=False, indent=1) + "\n")
    scored = [a["score"] for a in answers.values() if a.get("score") is not None]
    print(f"受け取った採点 {n} 件。貯まった場面 {len(answers)} 個、平均 {sum(scored) / max(len(scored), 1):.0f} 点")
    import collections
    bad = collections.Counter(t for a in answers.values() for t in a.get("bad_tags", []))
    good = collections.Counter(t for a in answers.values() for r in a.get("rights", []) for t in r.get("tags", []))
    text = {t[0]: t[1] for t in BAD}, {t[0]: t[1] for t in GOOD}
    print("良くない点:", "、".join(f"{text[0].get(k, k)} {v}" for k, v in bad.most_common()) or "なし")
    print("良い理由:", "、".join(f"{text[1].get(k, k)} {v}" for k, v in good.most_common()) or "なし")
    sub = collections.Counter(t for a in answers.values() for r in a.get("rights", []) for t in r.get("subs", []))
    names = {o[0]: o[1] for options in SUB.values() for o in options}
    points = collections.Counter(t for a in answers.values() for r in a.get("rights", []) for t in r.get("points", []))
    if points:
        print("良い点・悪い点:", "、".join(f"{ {o[0]: o[1] for o in POINTS}.get(k, k)} {v}" for k, v in points.most_common()))
    if sub:
        print("その中の理由:", "、".join(f"{names.get(k, k)} {v}" for k, v in sub.most_common()))


def check():
    """貯めた場面を、いまの bot に答えさせる。前と同じ答えには前の点数、正解と同じ答えには 100 点を付ける。"""
    from tools import feedback as F, think_bench as B
    answers = json.loads(ANSWERS.read_text()) if ANSWERS.exists() else {}
    total, known, fresh = 0.0, 0, []
    for scene_id, a in sorted(answers.items()):
        match, t = scene_id.split("@")
        ctx = F._context(match, float(t))
        if ctx is None:
            continue
        import pickle
        choice = B.think({"ctx": pickle.dumps(ctx)})[0]
        plays = [[name, list(tile)] for _, name, tile in choice.plays] if choice is not None else []
        rights = a.get("rights") or []
        same = [r for r in rights if (r.get("card") == "none" and not plays)
                or (r.get("card") and any(plays[:1] == [[r["card"], list(t)]] for t in r.get("tiles", [])))]
        if plays == a["bot"] and a.get("score") is not None:
            score, how = a["score"], "前と同じ答え"
        elif same:                                 # 正解がいくつもあるときは、それぞれに付いた点数 (付けていなければ 100)
            score, how = max(r.get("score", 100) if r.get("score") is not None else 100 for r in same), "正解の手と同じ答え"
        else:
            fresh.append((scene_id, plays))
            shown = [[r.get("card"), r.get("tiles"), r.get("score")] for r in rights]
            print(f"{scene_id}: 未採点の新しい答え {plays} (前は {a['bot']} で {a.get('score')} 点、正解 {shown})")
            continue
        total += score
        known += 1
        print(f"{scene_id}: {score} 点 ({how}) {plays}")
    print(f"場面 {len(answers)} 個: 点数の付いた {known} 個の平均 {total / max(known, 1):.0f} 点、未採点の新しい答え {len(fresh)} 個")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    if cmd == "build":
        build(sys.argv[2:])
    elif cmd == "take":
        take(sys.argv[2:] or sys.stdin.read().splitlines())
    elif cmd == "check":
        check()
    else:
        print(__doc__)
