"""Built-in opening book for Shogi (SFEN-keyed joseki lines)."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Optional

from .board import Board
from .constants import STARTPOS_SFEN

DEFAULT_EXTERNAL_BOOK_PATH = Path("data/book.json")

# Popular opening lines in USI notation:
# Each entry is a sequence of USI moves from startpos.
_OPENING_LINES: list[tuple[list[str], int]] = [
    # === 1. 角換わり (Bishop Exchange) ===
    # Exact Floodgate Game 1 & 2 move order -> 腰掛け銀 (Koshikakegin)
    (["2g2f", "8c8d", "2f2e", "8d8e", "7g7f", "4a3b", "8h7g", "3c3d", "7i6h", "2b7g+", "6h7g", "3a2b", "3i4h", "7a6b", "4g4f", "5c5d", "4h4g", "6b5c", "6i7h", "6a5b", "5i6h", "5a4b", "6h7i", "5c6d", "3g3f", "6d5e"], 18),
    # Same move order -> 1g1f modern edge pawn Koshikakegin
    (["2g2f", "8c8d", "2f2e", "8d8e", "7g7f", "4a3b", "8h7g", "3c3d", "7i6h", "2b7g+", "6h7g", "3a2b", "1g1f", "7a6b", "3i4h", "1c1d", "4g4f", "5c5d", "4h4g", "6b5c", "9g9f", "9c9d", "6i7h", "6a5b", "5i6h", "5a4b"], 16),
    # Same move order -> 6i7h first -> 3i4h -> 腰掛け銀
    (["2g2f", "8c8d", "2f2e", "8d8e", "7g7f", "4a3b", "8h7g", "3c3d", "7i6h", "2b7g+", "6h7g", "3a2b", "6i7h", "7a6b", "3i4h", "5c5d", "4g4f", "6b5c", "4h4g", "6a5b", "5i6h", "5a4b", "6h7i", "4c4d", "3g3f", "4b3a"], 12),
    # Same move order -> 早繰り銀 (Hayakurigin)
    (["2g2f", "8c8d", "2f2e", "8d8e", "7g7f", "4a3b", "8h7g", "3c3d", "7i6h", "2b7g+", "6h7g", "3a2b", "3i4h", "7a6b", "3g3f", "5c5d", "4h3g", "6b5c", "3g4f", "5a4b", "6i7h", "6a5b", "4f3e", "3d3e", "2e2d", "2c2d", "2h2d"], 12),
    # White defense against early 2e2d break after 1g1f 7a6b
    (["2g2f", "8c8d", "2f2e", "8d8e", "7g7f", "4a3b", "8h7g", "3c3d", "7i6h", "2b7g+", "6h7g", "3a2b", "1g1f", "7a6b", "2e2d", "2c2d", "2h2d", "2b2c", "2d2h", "P*2d", "6i7h", "5c5d", "3i4h", "6b5c"], 10),
    # Modern Kakugawari alternative move order
    (["2g2f", "8c8d", "2f2e", "8d8e", "7g7f", "4a3b", "8h7g", "3c3d", "7i6h", "2b7g+", "6h7g", "3a2b", "3i4h", "7a6b", "4g4f", "5c5d", "4h4g", "6b5c", "6i7h", "6a5b", "5i6h", "5a4b", "6h7i", "4b3a", "1g1f", "1c1d"], 10),
    # 7g7f 8c8d 2g2f 3c3d 8h7g 8d8e 7i6h 2b3c (33銀型角換わり)
    (["7g7f", "8c8d", "2g2f", "3c3d", "8h7g", "8d8e", "7i6h", "2b3c", "2f2e", "4a3b", "3i4h", "7a6b", "4g4f", "5c5d", "4h4g", "6b5c", "6i7h", "6a5b", "5i6i", "5a4b", "6i7i", "5c6d", "3g3f", "6d5e"], 14),
    # Classic 7g7f 8c8d 2g2f 8d8e 8h7g 3c3d 7i6h 2b7g+
    (["7g7f", "8c8d", "2g2f", "8d8e", "8h7g", "3c3d", "7i6h", "2b7g+", "6h7g", "3a2b", "3i4h", "7a6b", "6i7h", "4a3b", "4g4f", "5c5d", "4h4g", "6b5c", "5i6h", "6a5b", "6h7i", "5a4b", "9g9f", "9c9d"], 16),
    # Classic 7g7f 8c8d 2g2f 8d8e 8h7g 3c3d 7i6h 4a3b 6i7h 2b7g+
    (["7g7f", "8c8d", "2g2f", "8d8e", "8h7g", "3c3d", "7i6h", "4a3b", "6i7h", "2b7g+", "6h7g", "3a2b", "2f2e", "7a6b", "3i4h", "5c5d", "4g4f", "6b5c", "4h4g", "6a5b", "5i6h", "5a4b", "6h7i", "5c6d"], 14),
    # Delayed 2e Bishop Exchange
    (["7g7f", "8c8d", "2g2f", "3c3d", "2f2e", "2b3c", "3i4h", "4a3b", "8h7g", "8d8e", "7i6h", "7a6b", "6i7h", "5c5d", "4g4f", "6b5c", "4h4g", "6a5b", "5i6i", "5a4b"], 10),
    # Early 5c5d response after Bishop Exchange
    (["2g2f", "8c8d", "2f2e", "8d8e", "7g7f", "4a3b", "8h7g", "3c3d", "7i6h", "2b7g+", "6h7g", "3a2b", "3i4h", "5c5d", "6i7h", "7a6b", "4g4f", "6b5c", "4h4g", "5a4b"], 10),

    # === 2. 矢倉 (Yagura) ===
    # Classic Yagura (相矢倉)
    (["7g7f", "8c8d", "6g6f", "3c3d", "7i6h", "7a6b", "5g5f", "4a3b", "6i7h", "5c5d", "4i5h", "3a4b", "3i4h", "6a5b", "2g2f", "4c4d", "5i6i", "5a4a", "6i7i", "4b3c", "7h6g", "4a3a", "8h7g", "1c1d"], 14),
    # Modern Yagura (現代矢倉 7i7h)
    (["7g7f", "8c8d", "6g6f", "3c3d", "7i7h", "7a6b", "5g5f", "4a3b", "6i6h", "5c5d", "3i4h", "3a4b", "4g4f", "4c4d", "7h6g", "6b5c", "6h7h", "5a4a", "5i6i", "4a3a"], 12),
    # Yagura vs 8d8e push
    (["7g7f", "8c8d", "6g6f", "3c3d", "7i6h", "7a6b", "5g5f", "4a3b", "6i7h", "8d8e", "8h7g", "5c5d", "7h6g", "6b5c", "3i4h", "3a4b", "4i5h", "4c4d", "5i6i", "5a4a", "6i7i", "4a3a", "7i8h", "4b3c"], 14),
    # Yagura alternative move order
    (["7g7f", "8c8d", "6g6f", "3c3d", "7i6h", "7a6b", "5g5f", "4a3b", "6i7h", "5c5d", "4i5h", "3a4b", "3i4h", "6a5b", "5i6i", "4c4d", "6i7i", "4b3c", "8h7g", "5a4a", "7h6g", "4a3a"], 10),

    # === 3. 雁木 (Gangi) ===
    (["7g7f", "8c8d", "6g6f", "3c3d", "5g5f", "4c4d", "7i6h", "3a4b", "4i3h", "7a6b", "6i7h", "5c5d", "3i4h", "6b5c", "4g4f", "4b3c", "4h4g", "6a5b", "5i6i", "5a4b", "6i7i", "4a3b"], 14),
    (["7g7f", "8c8d", "6g6f", "3c3d", "5g5f", "4c4d", "4i3h", "7a6b", "7i6h", "5c5d", "3i4h", "6b5c", "6i7h", "5a4b", "4g4f", "4a3b", "4h4g", "6a5b", "2g2f", "4b3c"], 12),
    (["2g2f", "8c8d", "7g7f", "3c3d", "6g6f", "4c4d", "5g5f", "4a3b", "7i6h", "3a4b", "6i7h", "7a6b", "3i4h", "5c5d", "4i3h", "6b5c", "4g4f", "4b3c", "4h4g", "6a5b"], 12),

    # === 4. 相掛かり (Aigakari) ===
    (["2g2f", "8c8d", "2f2e", "8d8e", "7g7f", "3c3d", "3i3h", "7a6b", "2e2d", "2c2d", "2h2d", "8e8f", "8g8f", "8b8f", "P*8g", "8f8b", "6i7h", "4a3b", "7i6h", "5c5d", "3g3f", "6b5c", "5i6i", "5a4b"], 14),
    (["2g2f", "8c8d", "2f2e", "8d8e", "7g7f", "3c3d", "2e2d", "2c2d", "2h2d", "8e8f", "8g8f", "8b8f", "P*8g", "8f8b", "6i7h", "4a3b", "3i3h", "3a4b", "7i6h", "7a6b", "5i6i", "5c5d", "3g3f", "6b5c"], 14),
    (["2g2f", "8c8d", "2f2e", "8d8e", "6i7h", "3c3d", "7g7f", "4a3b", "2e2d", "2c2d", "2h2d", "8e8f", "8g8f", "8b8f", "P*8g", "8f8b", "3i3h", "7a6b", "7i6h", "5c5d", "4i5h", "6b5c", "5i6i", "5a4b"], 12),

    # === 5. 横歩取り (Side Pawn Picker) ===
    (["2g2f", "3c3d", "7g7f", "8c8d", "2f2e", "8d8e", "6i7h", "4a3b", "2e2d", "2c2d", "2h2d", "8e8f", "8g8f", "8b8f", "2d3d", "8f8b", "3d3f", "7a6b", "5i5h", "5c5d", "3i4h", "6b5c"], 12),
    (["2g2f", "3c3d", "7g7f", "8c8d", "2f2e", "8d8e", "6i7h", "4a3b", "2e2d", "2c2d", "2h2d", "8e8f", "8g8f", "8b8f", "2d3d", "8f8b", "3d3f", "7a6b", "5i5h", "5c5d", "7i6h", "6a5b", "3i4h", "5a4b"], 12),

    # === 6. 振り飛車対策 (Anti-Furibisha) ===
    # vs 四間飛車 (Black 舟囲い/左美濃, White 美濃囲い)
    (["7g7f", "3c3d", "2g2f", "4c4d", "2f2e", "2b3c", "4i3h", "8b4b", "5i6h", "6a5b", "6h7h", "5a6b", "7i6h", "6b7b", "3i4h", "7b8b", "5g5f", "7a7b", "6i7i", "1c1d", "4h5g", "9c9d"], 16),
    (["7g7f", "3c3d", "2g2f", "4c4d", "2f2e", "2b3c", "4i5h", "8b4b", "5i6h", "5a6b", "6h7h", "6b7b", "7i6h", "7b8b", "6i7i", "7a7b", "3i4h", "6a5b", "9g9f", "9c9d", "5g5f", "5c5d", "4h5g", "1c1d"], 14),
    (["7g7f", "3c3d", "2g2f", "4c4d", "2f2e", "2b3c", "5i6h", "8b4b", "6h7h", "5a6b", "7i6h", "6b7b", "6i7i", "7b8b", "4i5h", "7a7b", "3i4h", "6a5b", "5g5f", "1c1d"], 12),
    # vs 三間飛車 (White 美濃)
    (["7g7f", "3c3d", "2g2f", "4c4d", "2f2e", "2b3c", "5i6h", "8b3b", "6h7h", "5a6b", "7i6h", "6b7b", "6i7i", "7b8b", "4i5h", "7a7b", "3i4h", "6a5b", "5g5f", "1c1d"], 12),
    # vs 向かい飛車 (White 美濃)
    (["7g7f", "3c3d", "2g2f", "4c4d", "2f2e", "2b3c", "5i6h", "8b2b", "6h7h", "5a6b", "7i6h", "6b7b", "6i7i", "7b8b", "4i5h", "7a7b", "3i4h", "6a5b", "5g5f", "1c1d"], 10),
    # vs ゴキゲン中飛車 (solid castle + 3g3f)
    (["7g7f", "3c3d", "2g2f", "5c5d", "2f2e", "8b5b", "6i7h", "5d5e", "5i6h", "5a6b", "4i5h", "6b7b", "3i4h", "7b8b", "5g5f", "7a7b", "3g3f", "4a3b", "4h3g", "1c1d"], 14),
    (["7g7f", "3c3d", "2g2f", "5c5d", "2f2e", "8b5b", "5i6h", "5d5e", "6h7h", "5a6b", "7i6h", "6b7b", "4i5h", "7b8b", "6i7i", "7a7b", "3i4h", "4a3b", "5g5f", "1c1d"], 10),
    # White vs 7g7f 6g6f (Black Shikenbisha -> Mino; White Left Mino/Yagura)
    (["7g7f", "3c3d", "6g6f", "8c8d", "8h7g", "8d8e", "2h6h", "4a3b", "5i4h", "6a5b", "4h3h", "5a4b", "3h2h", "7a6b", "3i3h", "5c5d", "6i5h", "1c1d", "4g4f", "6b5c", "3h4g", "4b3c"], 12),
    # Black Nakabisha (5g5f -> 2h5h)
    (["7g7f", "3c3d", "5g5f", "8c8d", "2h5h", "4a3b", "5i4h", "8d8e", "5f5e", "3a4b", "4h3h", "7a6b", "3h2h", "5c5d", "3i3h", "6b5c", "5h5f", "5a6b", "6i5h", "4b3c"], 10),
    # Black Sangenbisha (2h7h -> 7f7e)
    (["7g7f", "3c3d", "6g6f", "8c8d", "2h7h", "8d8e", "7f7e", "4a3b", "5i4h", "3a4b", "4h3h", "7a6b", "3h2h", "5c5d", "3i3h", "6b5c", "6i5h", "5a6b"], 10),
    # White solid 3c3d vs 2g2f
    (["2g2f", "3c3d", "2f2e", "2b3c", "7g7f", "8c8d", "2h2f", "4a3b", "3i4h", "8d8e", "6i7h", "7a6b", "7i6h", "5c5d", "5i6i", "6b5c", "4i5h", "5a4b"], 10),
    # White 4c4d vs 7g7f 2g2f
    (["7g7f", "3c3d", "2g2f", "4c4d", "3i4h", "8c8d", "2f2e", "8d8e", "6i7h", "3a4b", "5i6h", "4a3b", "4i5h", "7a6b", "5g5f", "5c5d"], 10),
]


class OpeningBook:
    """In-memory SFEN-keyed opening book (built-in curated lines + optional data/book.json)."""

    def __init__(
        self,
        lines: Optional[list[tuple[list[str], int]]] = None,
        external_path: Optional[str | Path] = DEFAULT_EXTERNAL_BOOK_PATH,
    ) -> None:
        self._table: dict[str, dict[str, int]] = {}
        self._rng = random.Random()
        for moves, weight in (lines if lines is not None else _OPENING_LINES):
            self.add_line(moves, weight)
        if external_path is not None:
            p = Path(external_path)
            if p.is_file():
                self.load_json(p)

    def load_json(self, path: str | Path) -> int:
        """Merge external {sfen_key: {move_usi: weight}} entries from a JSON file."""
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        added = 0
        for key, moves_map in data.items():
            if not isinstance(moves_map, dict):
                continue
            bucket = self._table.setdefault(key, {})
            for u, w in moves_map.items():
                wi = int(w)
                if wi > 0:
                    bucket[u] = bucket.get(u, 0) + wi
                    added += 1
        return added

    def add_line(self, usi_moves: list[str], weight: int = 1) -> None:
        board = Board(STARTPOS_SFEN)
        for u in usi_moves:
            key = board.sfen_key()
            try:
                m = board.usi_to_move(u)
            except Exception:
                break
            if not board.is_move_legal(m):
                break
            bucket = self._table.setdefault(key, {})
            bucket[u] = bucket.get(u, 0) + weight
            board.make_move(m)

    def probe(self, board: Board, weighted: bool = True) -> Optional[int]:
        bucket = self._table.get(board.sfen_key())
        if not bucket:
            return None
        if weighted:
            choices = list(bucket.items())
            total = sum(w for _, w in choices)
            r = self._rng.uniform(0, total)
            upto = 0.0
            picked = choices[0][0]
            for u, w in choices:
                upto += w
                if upto >= r:
                    picked = u
                    break
        else:
            picked = max(bucket.items(), key=lambda kv: kv[1])[0]

        try:
            m = board.usi_to_move(picked)
        except Exception:
            return None
        return m if board.is_move_legal(m) else None
