#!/usr/bin/env python3
"""Build a weighted SFEN-keyed opening book (JSON) from .csa game records."""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shogi_ai.board import Board
from shogi_ai.constants import BLACK, STARTPOS_SFEN, WHITE

ABNORMAL_MARKERS = ("#TIME_UP", "#ILLEGAL_MOVE", "#OUTE_SENNICHITE", "#CHUDAN", "#CENSORED")
ABNORMAL_SUMMARY_TERMS = ("abnormal", "illegal move", "time up", "oute_sennichite", "oute_kaihimore")


def collect_csa_paths(spec: str) -> list[Path]:
    p = Path(spec)
    if p.is_dir():
        return sorted(p.glob("*.csa"))
    if p.is_file():
        return [p]
    return [Path(x) for x in sorted(glob.glob(spec))]


def _parse_rate_elo(line: str) -> Optional[int]:
    parts = line.rsplit(":", 1)
    if len(parts) != 2:
        return None
    try:
        return int(parts[1].strip())
    except ValueError:
        return None


def parse_csa_for_book(
    path: Path,
    our_user: str = "sisaku1",
    min_elo: int = 0,
) -> tuple[list[str], Optional[float]]:
    """Return (csa_moves, black_wdl) where black_wdl is 1.0=Black win, 0.0=White win, 0.5=draw."""
    text = path.read_text(encoding="utf-8", errors="replace")
    name_b = ""
    name_w = ""
    black_elo: Optional[int] = None
    white_elo: Optional[int] = None
    summary_line = ""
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
        elif line.startswith("'black_rate:"):
            black_elo = _parse_rate_elo(line)
        elif line.startswith("'white_rate:"):
            white_elo = _parse_rate_elo(line)
        elif line.startswith("'summary:"):
            summary_line = line
        elif line.startswith("+") or line.startswith("-"):
            if len(line) >= 7:
                moves.append(line.split(",", 1)[0].strip())
        elif line.startswith("#") or line.startswith("%"):
            markers.append(line)

    if not moves:
        return [], None
    if min_elo > 0 and (black_elo is None or white_elo is None or min(black_elo, white_elo) < min_elo):
        return [], None
    if any(any(mk.startswith(ab) for ab in ABNORMAL_MARKERS) for mk in markers):
        return [], None
    if summary_line and any(term in summary_line for term in ABNORMAL_SUMMARY_TERMS):
        return [], None

    black_wdl: Optional[float] = None
    if summary_line:
        if summary_line.startswith("'summary:sennichite"):
            black_wdl = 0.5
        elif summary_line.startswith("'summary:toryo:") or summary_line.startswith("'summary:kachi:"):
            if name_b and f":{name_b} win" in summary_line:
                black_wdl = 1.0
            elif name_w and f":{name_w} win" in summary_line:
                black_wdl = 0.0

    if black_wdl is None and any(m.startswith("#DRAW") or m.startswith("#SENNICHITE") or m.startswith("#MAX_MOVES") for m in markers):
        black_wdl = 0.5
    elif black_wdl is None and our_user and (name_b == our_user or name_w == our_user):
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
    min_elo: int = 0,
    top_k: int = 0,
    stats_out: Optional[dict] = None,
) -> dict[str, dict[str, int]]:
    """Aggregate winning/solid opening moves from .csa files into {sfen_key: {move_usi: weight}}."""
    stats: dict[str, dict[str, dict[str, int]]] = {}
    paths = collect_csa_paths(csa_spec)
    games_used = 0
    for path in paths:
        moves, black_wdl = parse_csa_for_book(path, our_user=our_user, min_elo=min_elo)
        if not moves or black_wdl is None:
            continue
        games_used += 1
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
        filtered: list[tuple[str, int]] = []
        for usi, e in moves_map.items():
            cnt = e["count"]
            if cnt < min_count:
                continue
            wr = (e["wins"] + 0.5 * e["draws"]) / cnt
            if wr < min_winrate:
                continue
            weight = max(1, int(round(cnt * wr)))
            filtered.append((usi, weight))
        if filtered:
            filtered.sort(key=lambda kv: (-kv[1], kv[0]))
            if top_k > 0:
                filtered = filtered[:top_k]
            book[key] = dict(filtered)

    if stats_out is not None:
        stats_out["games_scanned"] = len(paths)
        stats_out["games_used"] = games_used
        stats_out["raw_positions"] = len(stats)
        stats_out["book_positions"] = len(book)
        stats_out["book_moves"] = sum(len(v) for v in book.values())
    return book


def validate_book_dict(book: dict[str, dict[str, int]]) -> None:
    if not book:
        raise ValueError("Opening book is empty")
    for key, moves_map in book.items():
        if not isinstance(key, str) or not isinstance(moves_map, dict) or not moves_map:
            raise ValueError(f"Invalid book entry for key={key!r}")
        for usi, w in moves_map.items():
            if not isinstance(usi, str) or not isinstance(w, int) or w <= 0:
                raise ValueError(f"Invalid book move weight {usi!r}:{w!r} at {key!r}")


def write_book_atomic(book: dict[str, dict[str, int]], out_path: Path, backup: bool = True) -> None:
    validate_book_dict(book)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out_path.with_suffix(".json.tmp")
    payload = json.dumps(book, ensure_ascii=False, indent=2) + "\n"
    tmp_path.write_text(payload, encoding="utf-8")
    # Re-parse written temp file before swapping.
    reloaded = json.loads(tmp_path.read_text(encoding="utf-8"))
    validate_book_dict(reloaded)
    if backup and out_path.exists():
        bak_path = out_path.with_suffix(".json.bak")
        shutil.copy2(out_path, bak_path)
    os.replace(tmp_path, out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build JSON opening book from .csa game records")
    parser.add_argument("--from-csa", required=True, help="Directory, file, or glob of .csa records")
    parser.add_argument("--max-ply", type=int, default=24)
    parser.add_argument("--min-count", type=int, default=2)
    parser.add_argument("--min-winrate", type=float, default=0.35)
    parser.add_argument("--min-elo", type=int, default=0, help="Require both players >= min_elo (Floodgate)")
    parser.add_argument("--top-k", type=int, default=0, help="Keep at most top-K moves per position (0 = all)")
    parser.add_argument("--our-user", default="sisaku1")
    parser.add_argument("--no-backup", action="store_true", help="Skip creating .json.bak before atomic swap")
    parser.add_argument("--out", default="data/book.json")
    args = parser.parse_args()

    build_stats: dict = {}
    book = build_book_from_csa(
        csa_spec=args.from_csa,
        max_ply=args.max_ply,
        min_count=args.min_count,
        min_winrate=args.min_winrate,
        our_user=args.our_user,
        min_elo=args.min_elo,
        top_k=args.top_k,
        stats_out=build_stats,
    )
    out_path = Path(args.out)
    write_book_atomic(book, out_path, backup=not args.no_backup)
    total_moves = sum(len(v) for v in book.values())
    print(
        f"Built opening book: {len(book)} positions, {total_moves} moves "
        f"(used {build_stats.get('games_used', 0):,}/{build_stats.get('games_scanned', 0):,} games, "
        f"raw_pos={build_stats.get('raw_positions', 0):,}) -> {out_path}"
    )


if __name__ == "__main__":
    main()
