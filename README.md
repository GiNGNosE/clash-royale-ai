# clash-royale-ai

クラッシュ・ロワイヤルをルールベースでプレイする AI。Android 実機を adb で操作する。

既定では訓練キャンプで動く。実プレイヤーとのランク戦は `--ranked` を付けたときだけ始める。

## 必要なもの

- Android 端末 (USB デバッグ有効)。座標は 1080x2340 の画面で採寸している
- adb (Android SDK platform-tools)
- scrcpy (`brew install scrcpy`)
- Python 3.9 以上

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## 構成

| ファイル | 役割 |
|---|---|
| `crbot/controller.py` | 手札スロットとアリーナのタイル座標、カード配置 (`play_card`) |
| `crbot/capture.py` | scrcpy の映像ストリームから最新フレームを取得 |
| `crbot/state.py` | フレームからエリクサーを読む |
| `crbot/cards.py` | 手札 4 スロットのカード名と、出せる状態かを読む (`templates/` の画像と照合) |
| `crbot/towers.py` | タワー 6 本の HP を画面の数字から読む (`templates/digits/` の数字画像と照合) |
| `crbot/units.py` | アリーナ上のユニットを頭上のレベル表示から見つける (敵は常時、自分はダメージを受けてから)。敵は種類も判定 |
| `crbot/matchlog.py` | 対戦ログ。状態と出したカードを `logs/日時.jsonl` に書く |
| `crbot/menu.py` | 対戦外の画面を見分けて対戦を始める。結果画面から王冠数を読む |
| `crbot/farm.py` | 対戦を自動で繰り返してログを貯める (既定は訓練キャンプ、`--ranked` でランク戦)。試合ごとに `tactics.py` を読み直す |
| `crbot/carddata.json` | デッキ 8 枚の性能表 (`tools/build_carddata.py` で公開データから生成) |
| `crbot/tactics.py` | 戦術の一覧。各戦術が理由つきの案を出し、点数が一番高い案を実行する |
| `crbot/bot.py` | 戦術ベースのボット。状態・選んだ戦術と理由・出したカードをログに書く |
| `crbot/watch.py` | fps とエリクサーの読み取り値を表示する確認用ツール |

タイルは `(col, row)` で指定する。col は 0〜17 (左→右)、row は 0〜31 (敵陣奥→自陣奥)。川は row 15〜16。

## 使い方

```bash
# 手札の左端 (スロット 0) を左の橋の手前 (3, 17) に置く
python3 -m crbot.controller 0 3 17

# 固定ルールのボットを 1 試合動かす (対戦画面になるまで待つ)
.venv/bin/python -m crbot.bot

# 訓練対戦を 10 試合、自動で繰り返してログを貯める
.venv/bin/python -m crbot.farm 10

# 10 秒間、fps とエリクサーを表示する
.venv/bin/python -m crbot.watch 10
```
