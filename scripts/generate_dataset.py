#!/usr/bin/env python3
"""Generate HalfKP NNUE training datasets (JSONL) from CSA game records and/or self-play.

Each output line is:
  {"sfen": "<sfen>", "eval_cp": <int or null>, "wdl": <float in {0.0, 0.5, 1.0}>}
where both `eval_cp` and `wdl` are from the **side-to-move** perspective.
"""

from __future__ import annotations

import argparse
import glob
import json
import multiprocessing
import random
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shogi_ai.board import Board
from shogi_ai.constants import BLACK, MOVE_NONE, STARTPOS_SFEN, WHITE
from shogi_ai.eval import ClassicalEvaluator


def collect_csa_paths(spec: str) -> list[Path]:
    p = Path(spec)
    if p.is_dir():
        return sorted(p.glob("*.csa"))
    if p.is_file():
        return [p]
    return [Path(x) for x in sorted(glob.glob(spec))]


def parse_csa_game(
    path: Path,
    min_ply: int = 8,
    max_ply: int = 220,
    our_user: str = "sisaku1",
) -> list[dict]:
    """Parse a single .csa file into side-to-move JSONL sample dicts."""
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
        return []

    # Determine outcome from BLACK's perspective: 1.0 = Black win, 0.0 = White win, 0.5 = draw
    black_wdl: Optional[float] = None
    has_draw = any(
        m.startswith("#DRAW") or m.startswith("#SENNICHITE") or m.startswith("#MAX_MOVES")
        for m in markers
    )
    if has_draw:
        black_wdl = 0.5
    elif our_user and (name_b == our_user or name_w == our_user):
        our_is_black = name_b == our_user
        if any(m.startswith("#WIN") for m in markers):
            black_wdl = 1.0 if our_is_black else 0.0
        elif any(m.startswith("#LOSE") for m in markers):
            black_wdl = 0.0 if our_is_black else 1.0

    if black_wdl is None and any(m.startswith("#RESIGN") or m.startswith("%TORYO") for m in markers):
        # The side to move after the last recorded move resigned
        last_mover = BLACK if moves[-1][0] == "+" else WHITE
        black_wdl = 1.0 if last_mover == BLACK else 0.0

    if black_wdl is None:
        return []

    board = Board(STARTPOS_SFEN)
    samples: list[dict] = []
    for ply, csa_mv in enumerate(moves):
        if ply >= max_ply:
            break
        if ply >= min_ply:
            stm_wdl = black_wdl if board.turn == BLACK else (1.0 - black_wdl)
            samples.append({"sfen": board.to_sfen(), "eval_cp": None, "wdl": stm_wdl})
        try:
            m = board.csa_to_move(csa_mv)
            if not board.is_move_legal(m):
                break
            board.make_move(m)
        except Exception:
            break

    return samples


def _selfplay_worker(args_tuple: tuple) -> list[dict]:
    """Top-level multiprocessing worker (safe for macOS 'spawn' start method)."""
    num_games, nnue_path, movetime_ms, nodes_limit, random_plies, max_moves, min_ply, seed, worker_id = args_tuple
    return generate_selfplay_samples(
        num_games=num_games,
        threads=1,
        nnue_path=nnue_path,
        movetime_ms=movetime_ms,
        nodes_limit=nodes_limit,
        random_plies=random_plies,
        max_moves=max_moves,
        min_ply=min_ply,
        seed=seed + worker_id * 1009,
        quiet=(worker_id != 0),
    )


def generate_selfplay_samples(
    num_games: int,
    threads: int = 4,
    nnue_path: str = "",
    movetime_ms: int = 40,
    nodes_limit: int = 0,
    random_plies: int = 8,
    max_moves: int = 180,
    min_ply: int = 8,
    seed: int = 42,
    quiet: bool = False,
) -> list[dict]:
    """Generate labeled positions (sfen, eval_cp, wdl) via FastSearchEngine self-play."""
    from shogi_ai.fast_engine import FastSearchEngine

    rng = random.Random(seed)
    engine = FastSearchEngine(num_threads=threads, tt_mb=64, use_book=False, nnue_path=nnue_path)
    evaluator = ClassicalEvaluator()
    all_samples: list[dict] = []

    for g in range(1, num_games + 1):
        board = Board(STARTPOS_SFEN)
        engine.new_game()
        game_records: list[tuple[str, int, int]] = []  # (sfen, turn, eval_cp_stm)
        black_wdl: Optional[float] = None

        for ply in range(max_moves):
            legal = board.generate_legal_moves()
            if not legal:
                black_wdl = 0.0 if board.turn == BLACK else 1.0
                break
            rep = board.is_sennichite()
            if rep == 1:
                black_wdl = 0.5
                break
            if rep == 2:
                black_wdl = 0.0 if board.turn == BLACK else 1.0
                break
            if rep == 3:
                black_wdl = 1.0 if board.turn == BLACK else 0.0
                break

            if ply < random_plies:
                mv = rng.choice(legal)
                board.make_move(mv)
                continue

            if nodes_limit > 0:
                res = engine.search(board, nodes_limit=nodes_limit, max_depth=16, use_book=False)
            else:
                res = engine.search(board, time_limit_ms=movetime_ms, max_depth=16, use_book=False)

            if res.best_move == MOVE_NONE or not board.is_move_legal(res.best_move):
                black_wdl = 0.0 if board.turn == BLACK else 1.0
                break

            score_cp = max(-3000, min(3000, int(res.score)))
            if ply >= min_ply:
                game_records.append((board.to_sfen(), board.turn, score_cp))

            if abs(res.score) >= 2500 and ply >= min_ply + 8:
                winner = board.turn if res.score > 0 else (1 - board.turn)
                black_wdl = 1.0 if winner == BLACK else 0.0
                break

            board.make_move(res.best_move)

        if black_wdl is None:
            ev = evaluator.evaluate(board)
            black_ev = ev if board.turn == BLACK else -ev
            black_wdl = 1.0 if black_ev > 250 else (0.0 if black_ev < -250 else 0.5)

        for sfen, turn, score_cp in game_records:
            stm_wdl = black_wdl if turn == BLACK else (1.0 - black_wdl)
            all_samples.append({"sfen": sfen, "eval_cp": score_cp, "wdl": stm_wdl})

        if not quiet and (g % 10 == 0 or g == num_games):
            print(f"[selfplay] Game {g}/{num_games}: total samples = {len(all_samples)}")

    return all_samples


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate HalfKP NNUE JSONL training dataset")
    parser.add_argument("--from-csa", default="", help="Directory, file, or glob of .csa records")
    parser.add_argument("--our-user", default="sisaku1", help="Username for #WIN/#LOSE mapping in .csa")
    parser.add_argument("--selfplay-games", type=int, default=0, help="Number of self-play games to generate")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--workers", type=int, default=1, help="Parallel self-play worker processes")
    parser.add_argument("--nnue-path", default="")
    parser.add_argument("--movetime", type=int, default=40, help="Self-play movetime (ms) if --nodes=0")
    parser.add_argument("--nodes", type=int, default=0, help="Self-play fixed nodes limit (0 = use --movetime)")
    parser.add_argument("--random-plies", type=int, default=8)
    parser.add_argument("--min-ply", type=int, default=8)
    parser.add_argument("--max-moves", type=int, default=180)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", required=True, help="Output JSONL path")
    args = parser.parse_args()

    samples: list[dict] = []
    if args.from_csa:
        paths = collect_csa_paths(args.from_csa)
        for p in paths:
            s = parse_csa_game(p, min_ply=args.min_ply, max_ply=args.max_moves, our_user=args.our_user)
            samples.extend(s)
        print(f"[csa] Parsed {len(paths)} files -> {len(samples)} samples")

    if args.selfplay_games > 0:
        if args.workers > 1 and args.selfplay_games >= 2:
            n_workers = min(args.workers, args.selfplay_games)
            base_g = args.selfplay_games // n_workers
            rem = args.selfplay_games % n_workers
            tasks = []
            for wid in range(n_workers):
                wg = base_g + (1 if wid < rem else 0)
                tasks.append(
                    (
                        wg,
                        args.nnue_path,
                        args.movetime,
                        args.nodes,
                        args.random_plies,
                        args.max_moves,
                        args.min_ply,
                        args.seed,
                        wid,
                    )
                )
            print(f"[selfplay] Running {args.selfplay_games} games across {n_workers} worker processes...")
            with multiprocessing.Pool(processes=n_workers) as pool:
                chunks = pool.map(_selfplay_worker, tasks)
            for c in chunks:
                samples.extend(c)
        else:
            sp = generate_selfplay_samples(
                num_games=args.selfplay_games,
                threads=args.threads,
                nnue_path=args.nnue_path,
                movetime_ms=args.movetime,
                nodes_limit=args.nodes,
                random_plies=args.random_plies,
                max_moves=args.max_moves,
                min_ply=args.min_ply,
                seed=args.seed,
            )
            samples.extend(sp)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in samples:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Wrote {len(samples)} samples to {out_path}")


if __name__ == "__main__":
    main()
