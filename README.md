# clash-royale-ai

クラッシュ・ロワイヤルをルールベースでプレイする AI。Android 実機を adb で操作する。

開発と検証は訓練キャンプで行うこと。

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
| `crbot/state.py` | フレームから状態を読む (今はエリクサーのみ) |
| `crbot/bot.py` | 固定ルールのボット (エリクサー 7 以上で手札を順番に左右へ出す) |
| `crbot/watch.py` | fps とエリクサーの読み取り値を表示する確認用ツール |

タイルは `(col, row)` で指定する。col は 0〜17 (左→右)、row は 0〜31 (敵陣奥→自陣奥)。川は row 15〜16。

## 使い方

```bash
# 手札の左端 (スロット 0) を左の橋の手前 (3, 17) に置く
python3 -m crbot.controller 0 3 17

# 固定ルールのボットを 1 試合動かす (対戦画面になるまで待つ)
.venv/bin/python -m crbot.bot

# 10 秒間、fps とエリクサーを表示する
.venv/bin/python -m crbot.watch 10
```
