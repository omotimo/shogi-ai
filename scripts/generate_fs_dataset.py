#!/usr/bin/env python3
"""High-speed 1-pass Fairy-Stockfish self-play dataset generator (sharded .jsonl.gz).

Generates SFEN positions directly labeled with Fairy-Stockfish `Skill_Level=20`
search evaluations AND game outcomes (WDL) in a single pass, writing crash-safe
compressed shards into `--out-dir` for Colab Pro GPU training.
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing
import random
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shogi_ai.board import Board
from shogi_ai.constants import BLACK, STARTPOS_SFEN, WHITE


def _spawn_usi(cmd: list[str], skill: int, hash_mb: int) -> subprocess.Popen:
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        bufsize=1,
    )
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write("usi\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("USI engine exited during startup")
        if line.strip() == "usiok":
            break
    proc.stdin.write("setoption name Threads value 1\n")
    proc.stdin.write(f"setoption name Hash value {hash_mb}\n")
    if skill >= -20:
        proc.stdin.write(f"setoption name Skill_Level value {skill}\n")
    proc.stdin.write("isready\n")
    proc.stdin.flush()
    while True:
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("USI engine exited waiting for readyok")
        if line.strip() == "readyok":
            break
    return proc


def _search_sfen(proc: subprocess.Popen, sfen: str, nodes: int) -> tuple[Optional[str], Optional[int]]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(f"position sfen {sfen}\ngo nodes {nodes}\n")
    proc.stdin.flush()
    last_score: Optional[int] = None
    while True:
        line = proc.stdout.readline()
        if not line:
            return None, None
        s = line.strip()
        if s.startswith("info ") and " score " in s:
            parts = s.split()
            try:
                si = parts.index("score")
                kind = parts[si + 1]
                val = int(parts[si + 2])
                if kind == "cp":
                    last_score = max(-3000, min(3000, val))
                elif kind == "mate":
                    last_score = 2500 if val > 0 else (-2500 if val < 0 else 0)
            except (ValueError, IndexError):
                pass
        elif s.startswith("bestmove"):
            parts = s.split()
            bm = parts[1] if len(parts) >= 2 else None
            return bm, last_score


def _write_shard(out_dir: Path, worker_id: int, shard_idx: int, rows: list[dict]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"train_fs_shard_w{worker_id}_{shard_idx:03d}.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def _selfplay_fs_worker(args_tuple: tuple) -> int:
    """Top-level multiprocessing worker (macOS spawn-safe)."""
    (
        target_samples,
        engine_cmd,
        nodes,
        skill,
        hash_mb,
        random_plies,
        min_ply,
        max_moves,
        shard_size,
        out_dir_str,
        seed,
        worker_id,
    ) = args_tuple

    out_dir = Path(out_dir_str)
    rng = random.Random(seed + worker_id * 10007)
    cmd = engine_cmd.split()
    proc = _spawn_usi(cmd, skill=skill, hash_mb=hash_mb)

    total_written = 0
    shard_idx = 0
    # Resume shard index if partial files exist from an earlier run
    while (out_dir / f"train_fs_shard_w{worker_id}_{shard_idx:03d}.jsonl.gz").exists():
        shard_idx += 1

    buf: list[dict] = []
    games = 0
    t0 = time.monotonic()

    try:
        while total_written + len(buf) < target_samples:
            board = Board(STARTPOS_SFEN)
            games += 1
            game_records: list[tuple[str, int, int]] = []  # (sfen, turn, eval_cp_stm)
            black_wdl: Optional[float] = None
            decisive_streak = 0
            last_black_score = 0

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
                    board.make_move(rng.choice(legal))
                    continue

                sfen = board.to_sfen()
                try:
                    bm_usi, sc = _search_sfen(proc, sfen, nodes)
                except Exception:
                    bm_usi, sc = None, None
                    try:
                        proc.kill()
                    except Exception:
                        pass
                    proc = _spawn_usi(cmd, skill=skill, hash_mb=hash_mb)

                if bm_usi is None or bm_usi == "resign":
                    black_wdl = 0.0 if board.turn == BLACK else 1.0
                    break
                if bm_usi == "win":
                    black_wdl = 1.0 if board.turn == BLACK else 0.0
                    break

                try:
                    move = board.usi_to_move(bm_usi)
                except Exception:
                    black_wdl = 0.0 if board.turn == BLACK else 1.0
                    break
                if not board.is_move_legal(move):
                    black_wdl = 0.0 if board.turn == BLACK else 1.0
                    break

                if sc is not None:
                    last_black_score = sc if board.turn == BLACK else -sc
                    if ply >= min_ply:
                        game_records.append((sfen, board.turn, sc))
                    if abs(sc) >= 2200:
                        decisive_streak += 1
                        if decisive_streak >= 3:
                            winner = board.turn if sc > 0 else (1 - board.turn)
                            black_wdl = 1.0 if winner == BLACK else 0.0
                            break
                    else:
                        decisive_streak = 0

                board.make_move(move)

            if black_wdl is None:
                if last_black_score > 300:
                    black_wdl = 1.0
                elif last_black_score < -300:
                    black_wdl = 0.0
                else:
                    black_wdl = 0.5

            for sfen, turn, sc in game_records:
                stm_wdl = black_wdl if turn == BLACK else (1.0 - black_wdl)
                buf.append({"sfen": sfen, "eval_cp": sc, "wdl": stm_wdl})

            if len(buf) >= shard_size:
                _write_shard(out_dir, worker_id, shard_idx, buf)
                total_written += len(buf)
                shard_idx += 1
                buf = []
                dt = max(0.1, time.monotonic() - t0)
                print(
                    f"[fs-gen w{worker_id}] shard {shard_idx-1:03d} saved | "
                    f"{total_written:,}/{target_samples:,} samples | {games} games | {total_written/dt:.0f} pos/s",
                    flush=True,
                )
            elif worker_id == 0 and games % 25 == 0:
                dt = max(0.1, time.monotonic() - t0)
                cur = total_written + len(buf)
                print(
                    f"[fs-gen w0] {cur:,}/{target_samples:,} samples | {games} games | {cur/dt:.0f} pos/s",
                    flush=True,
                )

        if buf:
            _write_shard(out_dir, worker_id, shard_idx, buf)
            total_written += len(buf)
    finally:
        try:
            assert proc.stdin is not None
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
        if proc.stdin:
            proc.stdin.close()
        if proc.stdout:
            proc.stdout.close()

    return total_written


def generate_fs_dataset(
    target_samples: int,
    out_dir: str | Path,
    engine_cmd: str = "fairy-stockfish",
    nodes: int = 1000,
    skill: int = 20,
    hash_mb: int = 16,
    random_plies: int = 8,
    min_ply: int = 8,
    max_moves: int = 180,
    shard_size: int = 25000,
    workers: int = 4,
    seed: int = 42,
) -> int:
    n_workers = max(1, workers)
    per_w = (target_samples + n_workers - 1) // n_workers
    tasks = [
        (
            per_w,
            engine_cmd,
            nodes,
            skill,
            hash_mb,
            random_plies,
            min_ply,
            max_moves,
            shard_size,
            str(out_dir),
            seed,
            wid,
        )
        for wid in range(n_workers)
    ]
    if n_workers == 1:
        return _selfplay_fs_worker(tasks[0])
    with multiprocessing.Pool(processes=n_workers) as pool:
        counts = pool.map(_selfplay_fs_worker, tasks)
    return sum(counts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate sharded .jsonl.gz dataset via Fairy-Stockfish self-play")
    parser.add_argument("--target-samples", type=int, default=875000)
    parser.add_argument("--out-dir", default="data/fs_1m")
    parser.add_argument("--engine", default="fairy-stockfish")
    parser.add_argument("--nodes", type=int, default=1000)
    parser.add_argument("--skill", type=int, default=20)
    parser.add_argument("--hash-mb", type=int, default=16)
    parser.add_argument("--random-plies", type=int, default=8)
    parser.add_argument("--min-ply", type=int, default=8)
    parser.add_argument("--max-moves", type=int, default=180)
    parser.add_argument("--shard-size", type=int, default=25000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    print(
        f"Generating ~{args.target_samples:,} samples via '{args.engine}' "
        f"(Skill_Level={args.skill}, nodes={args.nodes}, workers={args.workers}) -> {args.out_dir}/",
        flush=True,
    )
    t0 = time.monotonic()
    total = generate_fs_dataset(
        target_samples=args.target_samples,
        out_dir=args.out_dir,
        engine_cmd=args.engine,
        nodes=args.nodes,
        skill=args.skill,
        hash_mb=args.hash_mb,
        random_plies=args.random_plies,
        min_ply=args.min_ply,
        max_moves=args.max_moves,
        shard_size=args.shard_size,
        workers=args.workers,
        seed=args.seed,
    )
    dt = max(0.1, time.monotonic() - t0)
    print(f"Done: wrote {total:,} samples to {args.out_dir}/ in {dt:.1f}s ({total/dt:.0f} pos/s)")


if __name__ == "__main__":
    main()
