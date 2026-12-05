"""tools/replay_watch.py が記録したリプレイの素材に、名前を付ける。

    .venv/bin/python -m tools.replay_clips replays/*.npz        # 名前の付いた個体の数を種類ごとに表示し、clips/ に保存

相手がカードを出した時刻 (手札の絵の入れ替わりから読む) の直後に現れた敵を、そのカードのユニットとする。
間違った名前を混ぜないことを優先し、次のものは捨てる:
- 2 枚のカードがほぼ同時に出ていて、どちらのユニットか決められないもの
- 1 枚で 2 種類のユニットが出るカード (ゴブリンギャングなど) と、呪文
- カードの体数より多く現れたもの
名前は、ゲームのデータ上のユニット名 (bot が知っている種類ならその名前) を使う。知らない種類も、そのまま新しい種類として集まる。
"""
import glob
import json
import sys
from pathlib import Path

import numpy as np

from tools.replay_labels import plays_from

APPEAR = (0.9, 2.0)           # 手札からカードが消えてから、ユニットが画面に現れるまでの秒数の範囲 (実測は 1.2〜1.7 秒)
CLASH = 2.0                   # 別のカードがこの秒数以内に出ていたら、どちらのユニットか決められないので捨てる
OUT = Path("clips")


def _cards():
    """カードの名前 (RoyaleAPI の key) → (ユニットの種類名, 1 枚で出る体数)。呪文や 2 種類出るカードは入れない。"""
    data = json.loads(Path("data/cards_stats.json").read_text())
    enemies = json.loads(Path("crbot/enemydata.json").read_text())
    known = {}
    src = Path("tools/build_carddata.py").read_text()
    for key in enemies:                       # bot の種類名 → データ上のユニット名 (build_carddata の ENEMIES から)
        marker = f'"{key}": ("'
        if marker in src:
            known[src.split(marker, 1)[1].split('"', 1)[0]] = key
    def name(char):
        """データ上のユニット名を、bot の種類名に直す (bot が知らない種類は、小文字にした名前のまま新しい種類になる)。"""
        if char in known:
            return known[char]
        snake = "".join("_" + c.lower() if c.isupper() and i else c.lower() for i, c in enumerate(char))
        return snake if snake in enemies else (snake + "s" if snake + "s" in enemies else snake)

    out = {}
    for card in data["troop"]:
        if not card.get("key") or not card.get("summon_character") or card.get("summon_character_second"):
            continue
        char = card["summon_character"]
        out[card["key"]] = (name(char), int(card.get("summon_number") or 1))
    for card in data["building"]:
        if card.get("key") and card.get("name") and card.get("mana_cost") is not None:
            out[card["key"]] = (name(card["name"]), 1)
    return out


def label(path, cards):
    d = np.load(path)
    known = [str(n) for n in d["deck"]] if "deck" in d.files else None       # バトル履歴で読んだ相手のデッキ (あれば)
    deck, plays = plays_from(list(zip(d["hand_t"], d["hand_v"].astype(np.float32))), known)
    born, start = d["born"], d["start"]
    labelled, used = [], set()
    for k, (t, card) in enumerate(plays):
        if card not in cards:
            continue
        if any(j != k and abs(t2 - t) < CLASH for j, (t2, _) in enumerate(plays)):
            continue
        kind, count = cards[card]
        ids = [i for i in range(len(born)) if t + APPEAR[0] <= born[i] <= t + APPEAR[1] and i not in used]
        if not ids or len(ids) > count:
            continue
        for i in ids:
            used.add(i)
            labelled.append((kind, d["x"][start[i]:start[i + 1]], d["t"][start[i]:start[i + 1]], int(d["level"][i])))
    return deck, plays, labelled


if __name__ == "__main__":
    paths = sorted(p for a in sys.argv[1:] for p in glob.glob(a))
    if not paths:
        print(__doc__)
        sys.exit()
    cards = _cards()
    OUT.mkdir(exist_ok=True)
    total = {}
    for path in paths:
        deck, plays, labelled = label(path, cards)
        print(f"{path}: デッキ {', '.join(deck)} / 出したカード {len(plays)} 回 / 名前の付いた個体 {len(labelled)}")
        for n, (kind, x, t, level) in enumerate(labelled):
            total[kind] = total.get(kind, 0) + 1
            np.savez_compressed(OUT / f"{Path(path).stem}_{n:03d}_{kind}.npz", x=x, t=t, level=level, kind=kind)
    print("種類ごとの個体数:", dict(sorted(total.items(), key=lambda kv: -kv[1])))
