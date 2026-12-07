"""対戦ログ: 1 試合を 1 つの JSONL ファイル (logs/日時.jsonl) に書く。1 行が 1 件の記録。

    {"t": 12.5, "type": "state",  "elixir": 7, "hand": [["giant", true], ...], "towers": {...},
                                  "units": [{"side": "enemy", "type": "goblin", "x": 234, "y": 644,
                                             "tile": [3, 9]}, ...]}
    {"t": 12.6, "type": "decision", "tactic": "tank_push", "reason": "エリクサー 8。...",
                                  "plays": [["giant", [5, 30]]],
                                  "candidates": [{"tactic": "tank_push", "score": 0.6, "reason": "..."}, ...]}
    {"t": 12.6, "type": "action", "card": "giant", "slot": 1, "tile": [5, 30], "tactic": "tank_push",
                                  "elixir_before": 8, "elixir_after": 3, "ok": true}
    {"t": 181.0, "type": "end",   "towers": {...}, "damage_dealt": 357, "damage_taken": 3065,
                                  "crowns": [0, 3]}

    {"t": 40.2, "type": "spell_outcome", "card": "fireball", "target_type": "goblin", "aim": [3, 14],
                                  "predicted_value": 2.8,
                                  "killed": 3, "killed_threat": 2.1, "tower_damage": 0, ...,
                                  "learned": {"lead_scale": 1.04, "value_ratio": 0.95, ...}}

crowns は結果画面から読んだ [自分の王冠数, 相手の王冠数]。読めなければ null。

t は対戦開始からの秒数。towers の値は HP で、None はキングタワーが無傷 (数字が出ていない) の意味。
"""
import json
import time
from pathlib import Path

LOG_DIR = Path("logs")


class MatchLog:
    def __init__(self, folder=LOG_DIR):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        self.path = folder / time.strftime("%Y%m%d-%H%M%S.jsonl")
        self._file = open(self.path, "w")
        self._start = time.time()
        self.spent = 0          # この試合で使ったエリクサーの合計
        self._first = {}        # タワーごとの、最初に読めた HP
        self._last = {}

    def _write(self, kind, **fields):
        record = {"t": round(time.time() - self._start, 2), "type": kind, **fields}
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()

    def state(self, elixir, hand, towers, units=None, **extra):
        for name, hp in towers.items():
            if hp is not None:
                self._first.setdefault(name, hp)
        self._last = dict(towers)
        self._write("state", elixir=elixir, hand=hand, towers=towers, units=units or [], **extra)

    def decision(self, chosen, candidates, elixir=None, since_tick=None):
        """採用した案と、そのとき出ていた全案 (tactics.Proposal) を記録する。
        elixir: そのとき読んだエリクサー。since_tick: その目盛りに上がってからの秒数 (上がる瞬間を見ていなければ None)。"""
        self._write("decision", tactic=chosen.tactic, reason=chosen.reason, elixir=elixir,
                    since_tick=None if since_tick is None else round(since_tick, 3),
                    plays=[[name, list(tile)] for _, name, tile in chosen.plays],
                    candidates=[{"tactic": p.tactic, "score": round(p.score, 3), "reason": p.reason}
                                for p in candidates])

    def action(self, card, slot, tile, elixir_before, elixir_after, ok, tactic=None, cost=0):
        if ok:
            self.spent += cost
        self._write("action", card=card, slot=slot, tile=list(tile), tactic=tactic,
                    elixir_before=elixir_before, elixir_after=elixir_after, ok=ok)

    def spell_outcome(self, outcome, learned):
        """呪文の結果 (見込みと実績) と、それで更新した学習値を記録する。"""
        self._write("spell_outcome", **outcome, learned=learned)

    def defense_outcome(self, outcome, learned):
        """防衛 1 回の結果 (攻めの大きさ、使ったエリクサー、受けたダメージ) と、更新した学習値を記録する。"""
        self._write("defense_outcome", **outcome,
                    learned={k: learned[k] for k in ("accept_clear_sec", "min_threat")})

    def damage(self, side):
        """side ("enemy" か "own") のタワーが失った HP の合計。

        各タワーについて「最初に読めた値 - 最後の値」を足す。キングタワーは傷つくまで数字が
        出ないので、数字が出てからの減少ぶんだけを数える。
        """
        return sum(first - self._last[name] for name, first in self._first.items()
                   if name.startswith(side) and self._last.get(name) is not None)

    def end(self, crowns=None):
        self._write("end", towers=self._last, elixir_spent=self.spent, damage_dealt=self.damage("enemy"),
                    damage_taken=self.damage("own"), crowns=list(crowns) if crowns else None)
        self._file.close()
