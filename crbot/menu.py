"""対戦の外の画面を見分けて、対戦を始める。既定は訓練キャンプ。

画面ごとに決まった場所の絵 (templates/screens/) と見比べ、一致したときだけタップする。
どの画面か分からないときは何も押さない。
メイン画面の「バトル開始」(実プレイヤーとのランク戦) を押すのは、ranked=True を明示したときだけ。
"""
import time
from pathlib import Path

import numpy as np
from PIL import Image

from .state import read_elixir

# 見分けに使う絵: 名前 → フレーム座標 (半分の解像度) の範囲 x0, y0, x1, y1
PATCHES = {
    "result_ok": (205, 972, 335, 1025),        # 対戦結果の OK ボタン (ボタンが 1 つの画面)
    "result_ok_right": (290, 975, 420, 1028),  # 対戦結果の OK ボタン (左に「再戦」が並ぶ画面。ランク戦の後)
    "main_battle": (190, 920, 355, 995),       # メイン画面の「バトル開始」
    "main_battle2": (190, 920, 355, 995),      # 同じ。左にデッキ、右にトロフィーの道が並ぶ配置 (ボタンが狭い)
    "main_menu_button": (468, 125, 518, 175),  # メイン画面右上の ≡
    "menu_training": (220, 338, 430, 386),     # メニュー内の「訓練キャンプ」
    "dialog_text": (150, 568, 390, 590),       # 「訓練対戦を始めますか?」
    "dialog_ok": (310, 660, 428, 708),         # そのダイアログの OK
    "bottom_ok": (215, 1112, 325, 1152),       # 画面の一番下の青い OK (トロフィーの道、アリーナ解放の表示など)
}
# 画面 → (その画面と判定するのに必要な絵, タップする実画面座標)
SCREENS = {
    "result": (("result_ok",), (540, 1990)),
    "result_rematch": (("result_ok_right",), (708, 2000)),            # 右の OK を押す (左の「再戦」は押さない)
    "main": (("main_battle", "main_menu_button"), (984, 300)),        # ≡ を押す
    "main2": (("main_battle2", "main_menu_button"), (984, 300)),      # メイン画面の別の配置
    "menu": (("menu_training",), (646, 714)),
    "training_dialog": (("dialog_text", "dialog_ok"), (736, 1364)),
    "bottom_ok": (("bottom_ok",), (540, 2265)),                       # 下の OK を押してメイン画面に戻る
}
# ランク戦に勝った後の宝箱の画面。背景が 1 色なので四隅で見分け、タップして開け進める (ranked のときだけ)
REWARD_POINTS = ((40, 150), (500, 150), (40, 1100), (500, 1100))   # フレーム座標
REWARD_TAP = (540, 1120)
BATTLE_BUTTON = (540, 1915)    # メイン画面の「バトル開始」(ランク戦)。ranked=True のときだけ押す
MAX_DIFF = 14.0    # 絵の平均の色差がこれ未満なら一致

# 結果画面の王冠 3 つの位置 (フレーム座標)。取った王冠は金色、取れなかった所はクッションで金色が無い
ENEMY_CROWNS = ((143, 297), (267, 287), (392, 297))    # 上段: 相手が取った王冠
OWN_CROWNS = ((143, 592), (267, 582), (392, 592))      # 下段: 自分が取った王冠


def _load():
    folder = Path(__file__).parent / "templates" / "screens"
    return {n: np.asarray(Image.open(folder / f"{n}.png").convert("RGB"), dtype=np.int16)
            for n in PATCHES}


_TEMPLATES = _load()


def _matches(frame, name):
    x0, y0, x1, y1 = PATCHES[name]
    return float(np.abs(frame[y0:y1, x0:x1].astype(np.int16) - _TEMPLATES[name]).mean()) < MAX_DIFF


def _is_reward(frame):
    """宝箱を開ける一連の画面か。背景が 1 色で塗られているので、四隅が「むらのない同じ色」かで見分ける。
    宝箱の等級で背景色が変わる (オレンジ、紫など) ので、色そのものは見ない。
    """
    patches = [frame[y - 10:y + 10, x - 10:x + 10].reshape(-1, 3).astype(np.float32)
               for x, y in REWARD_POINTS]
    if any(p.std(axis=0).mean() > 14 for p in patches):
        return False                                   # むらがある (絵や模様が写っている)
    tl, tr, bl, br = (p.mean(axis=0) for p in patches)
    if np.abs(tl - tr).mean() > 14 or np.abs(bl - br).mean() > 20:
        return False                                   # 左右で色が違う
    return bool(tl.max() - tl.min() > 50)              # 白・黒・灰色の画面 (読み込み中など) は除く


REPLAY_BOX = (15, 110, 85, 165)      # リプレイ画面でだけ、相手のエリクサーのしずく (紫) が出る場所 (実画面座標 x0, y0, x1, y1)
REPLAY_MIN = 0.08                    # その範囲の紫の割合がこれ以上ならリプレイ画面 (実測: リプレイ 0.18、対戦中 0.00)


def is_replay(full_frame):
    """実画面 (1080x2340) がリプレイの再生画面かどうか。リプレイは対戦中とほとんど同じ見た目だが、
    相手の手札とエリクサーが上に出る。ここでは bot は何も押してはいけない (ユーザーが見ている画面を動かしてしまう)。"""
    x0, y0, x1, y1 = REPLAY_BOX
    c = full_frame[y0:y1, x0:x1].astype(int)
    r, g, b = c[..., 0], c[..., 1], c[..., 2]
    return float(((r > 170) & (b > 170) & (g < 120)).mean()) >= REPLAY_MIN


def identify(frame):
    """画面の名前を返す: "battle" / "result" / "main" / "menu" / "training_dialog" / "reward"。不明なら None。"""
    screen = _screen(frame)
    return {"result_rematch": "result", "main2": "main"}.get(screen, screen)


def _screen(frame):
    """identify と同じだが、結果画面の 2 種類 ("result" / "result_rematch") を区別して返す。"""
    if read_elixir(frame) is not None:
        return "battle"
    for screen, (patches, _) in SCREENS.items():
        if all(_matches(frame, p) for p in patches):
            return screen
    if _is_reward(frame):
        return "reward"
    return None


def start_battle(cap, ctl, ranked=False, timeout=120.0, log=None):
    """今の画面から対戦を始める。対戦画面になったら True、時間切れなら False。

    ranked=False: メニューから訓練キャンプを始める。
    ranked=True:  メイン画面の「バトル開始」を押して、実プレイヤーとのランク戦を始める。
    """
    end = time.time() + timeout
    shown = None
    while time.time() < end:
        screen = _screen(cap.frame)
        if screen == "battle":
            return True
        if screen is None or (screen == "reward" and not ranked):
            time.sleep(0.2)
            continue
        if log and screen != shown:
            log(f"画面: {screen}")
            shown = screen
        if screen == "reward":
            ctl.tap(*REWARD_TAP)       # 宝箱を開ける / 次の中身へ進む
            time.sleep(0.6)
            end = max(end, time.time() + 60)    # 開け進めている間は時間切れにしない
            continue
        if screen in ("main", "main2") and ranked:
            ctl.tap(*BATTLE_BUTTON)
            time.sleep(3.0)        # 対戦相手を探す画面に切り替わるのを待つ
            continue
        ctl.tap(*SCREENS[screen][1])
        time.sleep(1.5)            # 画面が切り替わるのを待ってから見直す
    return False


def start_training(cap, ctl, timeout=90.0, log=None):
    """今の画面から訓練対戦を始める。対戦画面になったら True、時間切れなら False。"""
    return start_battle(cap, ctl, ranked=False, timeout=timeout, log=log)


def _is_gold(frame, x, y):
    r, g, b = frame[y - 4:y + 5, x - 4:x + 5].reshape(-1, 3).mean(axis=0)
    return bool(r > 200 and 110 < g < 200 and b < 120)


def read_result(frame):
    """結果画面から (自分の王冠数, 相手の王冠数) を読む。結果画面でなければ None。"""
    if identify(frame) != "result":
        return None
    return (sum(_is_gold(frame, x, y) for x, y in OWN_CROWNS),
            sum(_is_gold(frame, x, y) for x, y in ENEMY_CROWNS))


def wait_result(cap, timeout=20.0):
    """結果画面が出るまで待って (自分の王冠数, 相手の王冠数) を返す。出なければ None。"""
    end = time.time() + timeout
    while time.time() < end:
        result = read_result(cap.frame)
        if result is not None:
            time.sleep(0.5)                 # 表示が落ち着いてから読み直す
            return read_result(cap.frame) or result
        time.sleep(0.2)
    return None
