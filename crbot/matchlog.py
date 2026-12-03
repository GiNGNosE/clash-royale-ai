"""対戦ログ: 1 試合を 1 つの JSONL ファイル (logs/日時.jsonl) に書く。1 行が 1 件の記録。

    {"t": 12.5, "type": "state",  "elixir": 7, "hand": [["giant", true], ...], "towers": {...},
                                  "units": [{"side": "enemy", "type": "goblin", "x": 234, "y": 644,
                                             "tile": [3, 9]}, ...]}
    {"t": 12.6, "type": "action", "card": "giant", "slot": 1, "tile": [3, 17],
                                  "elixir_before": 7, "elixir_after": 2, "ok": true}
    {"t": 181.0, "type": "end",   "towers": {...}, "damage_dealt": 357, "damage_taken": 3065,
                                  "crowns": [0, 3]}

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
        self._first = {}        # タワーごとの、最初に読めた HP
        self._last = {}

    def _write(self, kind, **fields):
        record = {"t": round(time.time() - self._start, 2), "type": kind, **fields}
        self._file.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._file.flush()

    def state(self, elixir, hand, towers, units=None):
        for name, hp in towers.items():
            if hp is not None:
                self._first.setdefault(name, hp)
        self._last = dict(towers)
        self._write("state", elixir=elixir, hand=hand, towers=towers, units=units or [])

    def action(self, card, slot, tile, elixir_before, elixir_after, ok):
        self._write("action", card=card, slot=slot, tile=list(tile),
                    elixir_before=elixir_before, elixir_after=elixir_after, ok=ok)

    def damage(self, side):
        """side ("enemy" か "own") のタワーが失った HP の合計。

        各タワーについて「最初に読めた値 - 最後の値」を足す。キングタワーは傷つくまで数字が
        出ないので、数字が出てからの減少ぶんだけを数える。
        """
        return sum(first - self._last[name] for name, first in self._first.items()
                   if name.startswith(side) and self._last.get(name) is not None)

    def end(self, crowns=None):
        self._write("end", towers=self._last, damage_dealt=self.damage("enemy"),
                    damage_taken=self.damage("own"), crowns=list(crowns) if crowns else None)
        self._file.close()
