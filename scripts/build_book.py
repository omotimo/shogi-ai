#!/usr/bin/env python3
"""Build a weighted SFEN-keyed opening book (JSON) from .csa game records."""

from __future__ import annotations

import argparse
import glob
import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shogi_ai.board import Board
from shogi_ai.constants import BLACK, STARTPOS_SFEN, WHITE


def collect_csa_paths(spec: str) -> list[Path]:
    p = Path(spec)
    if p.is_dir():
        return sorted(p.glob("*.csa"))
    if p.is_file():
        return [p]
    return [Path(x) for x in sorted(glob.glob(spec))]


def parse_csa_for_book(path: Path, our_user: str = "sisaku1") -> tuple[list[str], Optional[float]]:
    """Return (csa_moves, black_wdl) where black_wdl is 1.0=Black win, 0.0=White win, 0.5=draw."""
    text = path.read_text(encoding="utf-8", errors="replace")
    name_b = ""
    name_w = ""
    moves: list[str] = []
    markers: list[str] = []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("N+"):
            name_b = line[2:].strip()
        elif line.startswith("N-"):
            name_w = line[2:].strip()
        elif line.startswith("+") or line.startswith("-"):
            if len(line) >= 7:
                moves.append(line.split(",", 1)[0].strip())
        elif line.startswith("#") or line.startswith("%"):
            markers.append(line)

    if not moves:
        return [], None

    black_wdl: Optional[float] = None
    if any(m.startswith("#DRAW") or m.startswith("#SENNICHITE") or m.startswith("#MAX_MOVES") for m in markers):
        black_wdl = 0.5
    elif our_user and (name_b == our_user or name_w == our_user):
        our_is_black = name_b == our_user
        if any(m.startswith("#WIN") for m in markers):
            black_wdl = 1.0 if our_is_black else 0.0
        elif any(m.startswith("#LOSE") for m in markers):
            black_wdl = 0.0 if our_is_black else 1.0

    if black_wdl is None and any(m.startswith("#RESIGN") or m.startswith("%TORYO") for m in markers):
        last_mover = BLACK if moves[-1][0] == "+" else WHITE
        black_wdl = 1.0 if last_mover == BLACK else 0.0

    return moves, black_wdl


def build_book_from_csa(
    csa_spec: str,
    max_ply: int = 24,
    min_count: int = 2,
    min_winrate: float = 0.35,
    our_user: str = "sisaku1",
) -> dict[str, dict[str, int]]:
    """Aggregate winning/solid opening moves from .csa files into {sfen_key: {move_usi: weight}}."""
    stats: dict[str, dict[str, dict[str, int]]] = {}
    paths = collect_csa_paths(csa_spec)
    for path in paths:
        moves, black_wdl = parse_csa_for_book(path, our_user=our_user)
        if not moves or black_wdl is None:
            continue
        board = Board(STARTPOS_SFEN)
        for ply, csa_mv in enumerate(moves):
            if ply >= max_ply:
                break
            try:
                m = board.csa_to_move(csa_mv)
                if not board.is_move_legal(m):
                    break
                usi = board.move_to_usi(m)
            except Exception:
                break

            key = board.sfen_key()
            pos_bucket = stats.setdefault(key, {})
            entry = pos_bucket.setdefault(usi, {"count": 0, "wins": 0, "draws": 0, "losses": 0})
            entry["count"] += 1
            stm_wdl = black_wdl if board.turn == BLACK else (1.0 - black_wdl)
            if stm_wdl == 1.0:
                entry["wins"] += 1
            elif stm_wdl == 0.0:
                entry["losses"] += 1
            else:
                entry["draws"] += 1

            board.make_move(m)

    book: dict[str, dict[str, int]] = {}
    for key, moves_map in stats.items():
        filtered: dict[str, int] = {}
        for usi, e in moves_map.items():
            cnt = e["count"]
            if cnt < min_count:
                continue
            wr = (e["wins"] + 0.5 * e["draws"]) / cnt
            if wr < min_winrate:
                continue
            weight = max(1, int(round(cnt * wr)))
            filtered[usi] = weight
        if filtered:
            book[key] = filtered
    return book


def main() -> None:
    parser = argparse.ArgumentParser(description="Build JSON opening book from .csa game records")
    parser.add_argument("--from-csa", required=True, help="Directory, file, or glob of .csa records")
    parser.add_argument("--max-ply", type=int, default=24)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--min-winrate", type=float, default=0.35)
    parser.add_argument("--our-user", default="sisaku1")
    parser.add_argument("--out", default="data/book.json")
    args = parser.parse_args()

    book = build_book_from_csa(
        csa_spec=args.from_csa,
        max_ply=args.max_ply,
        min_count=args.min_count,
        min_winrate=args.min_winrate,
        our_user=args.our_user,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(book, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    total_moves = sum(len(v) for v in book.values())
    print(f"Built opening book: {len(book)} positions, {total_moves} moves -> {out_path}")


if __name__ == "__main__":
    main()
