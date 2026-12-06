"""相手の手札の回り方の見込み (crbot/belief.py の "cycle") を、リプレイから測る。

    .venv/bin/python -m tools.fit_belief cycle

リプレイ (replays/*.npz) では相手の手札が見えるので、「いつ何を出したか」の正解が分かる (呪文も含む)。
対戦中に bot が見られるのは、盤面に現れるユニットと建物だけ。そこで正解の並びから呪文などを抜いた「bot に見える並び」を作り、
各カードが出た時点で、それが bot の数え方ではどの区分だったかを数える:
- 直前に出した 4 枚のうちの何番目か (本来は山にいて出せないはず。呪文を見落とした分だけ、数えがずれて出てくる)
- 確かめ済みで、手札に戻っているはずのカード
- まだ見ていないカード
区分ごとの出やすさ (「手札に戻っているはずのカード」1 枚を 1 とした比) を、最尤で決める。
"""
import glob
import json

import numpy as np

from crbot import belief_new as B


def events():
    """[(区分の一覧 [(名前, 候補の数), ...], 出たカードの区分), ...]"""
    from tools.replay_clips import _cards
    from tools.replay_labels import plays_from
    cards = _cards()
    out, total, hidden = [], 0, 0
    for path in sorted(glob.glob("replays/*.npz")):
        d = np.load(path)
        known = [str(n) for n in d["deck"]] if "deck" in d.files else None
        _, plays = plays_from(list(zip(d["hand_t"], d["hand_v"].astype(np.float32))), known)
        total += len(plays)
        seen = [cards[c][0] for _, c in plays if c in cards]       # bot に見える並び (ユニットと建物)
        hidden += len(plays) - len(seen)
        deck, recent = [], []
        for kind in seen:
            hand = [k for k in deck if k not in recent]
            slots = max(B.HAND_SIZE - len(hand), 0) if len(deck) < B.DECK_SIZE else 0
            cats = [("hand", len(hand))] + [(f"q{r}", 1) for r in range(len(recent))]
            cats.append(("new", slots) if slots else ("new_full", 1))
            chosen = "hand" if kind in hand else (f"q{recent.index(kind)}" if kind in recent else cats[-1][0])
            out.append((cats, chosen))
            if kind not in deck:
                deck.append(kind)
            recent = ([kind] + [k for k in recent if k != kind])[:B.HAND_SIZE]
    return out, total, hidden


def main():
    import torch
    ev, total, hidden = events()
    names = ["q0", "q1", "q2", "q3", "new", "new_full"]
    raw = torch.zeros(len(names), requires_grad=True)
    opt = torch.optim.Adam([raw], lr=0.05)
    for _ in range(600):
        theta = dict(zip(names, torch.exp(raw)))
        loss = 0.0
        for cats, chosen in ev:
            w = {n: (c * (1.0 if n == "hand" else theta[n])) for n, c in cats}
            z = sum(w.values())
            loss = loss - torch.log(w[chosen] / z + 1e-9)
        loss = loss / len(ev) + 0.001 * (raw ** 2).sum()
        opt.zero_grad()
        loss.backward()
        opt.step()
    theta = {n: float(v) for n, v in zip(names, torch.exp(raw).detach())}
    count = {}
    for _, chosen in ev:
        count[chosen] = count.get(chosen, 0) + 1
    print(f"リプレイ {len(glob.glob('replays/*.npz'))} 本: 出したカード {total} 回、うち bot に見えないもの (呪文など) {hidden} 回")
    print("  出たカードの区分:", dict(sorted(count.items())))
    print("  出やすさ (手札に戻っているはずのカード 1 枚 = 1):", {n: round(v, 3) for n, v in theta.items()})
    saved = json.loads(B.LEARNED.read_text()) if B.LEARNED.exists() else {}
    cyc = saved.setdefault("belief", {}).setdefault("cycle", {})
    cyc.update({"queue": [round(theta[f"q{r}"], 3) for r in range(4)], "new": round(theta["new"], 3)})
    if any(n == "new_full" for cats, _ in ev for n, _ in cats):     # デッキ 8 枚を確かめたあとの場面が、材料にあるときだけ
        cyc["new_full"] = round(max(theta["new_full"], 0.01), 3)
    else:
        cyc.pop("new_full", None)
    B.LEARNED.write_text(json.dumps(saved, indent=1, ensure_ascii=False) + "\n")
    print("learned.json に書きました")


if __name__ == "__main__":
    main()
