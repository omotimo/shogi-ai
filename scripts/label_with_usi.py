#!/usr/bin/env python3
"""Re-label JSONL SFEN positions in parallel using a strong external USI engine.

Default teacher: `fairy-stockfish` with `Skill_Level=20`.
Each output row matches `scripts/generate_dataset.py`:
  {"sfen": "<sfen>", "eval_cp": <int>, "wdl": <float>}
"""

from __future__ import annotations

import argparse
import gzip
import json
import multiprocessing
import random
import subprocess
import time
from pathlib import Path
from typing import Optional


def _open_maybe_gz(path: str, mode: str = "rt"):
    if path.endswith(".gz"):
        return gzip.open(path, mode, encoding="utf-8")
    return open(path, mode, encoding="utf-8")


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


def _eval_sfen(proc: subprocess.Popen, sfen: str, nodes: int) -> Optional[int]:
    assert proc.stdin is not None and proc.stdout is not None
    proc.stdin.write(f"position sfen {sfen}\ngo nodes {nodes}\n")
    proc.stdin.flush()
    last_score: Optional[int] = None
    while True:
        line = proc.stdout.readline()
        if not line:
            return None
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
                    if val > 0:
                        last_score = 2500
                    elif val < 0:
                        last_score = -2500
                    else:
                        last_score = 0
            except (ValueError, IndexError):
                pass
        elif s.startswith("bestmove"):
            return last_score


def _label_chunk(args_tuple: tuple) -> list[dict]:
    """Top-level multiprocessing worker (macOS spawn-safe)."""
    rows, engine_cmd, nodes, skill, hash_mb, worker_id = args_tuple
    cmd = engine_cmd.split()
    proc = _spawn_usi(cmd, skill=skill, hash_mb=hash_mb)
    out: list[dict] = []
    t0 = time.monotonic()
    try:
        for i, (sfen, wdl) in enumerate(rows, 1):
            try:
                sc = _eval_sfen(proc, sfen, nodes)
            except Exception:
                sc = None
                try:
                    proc.kill()
                except Exception:
                    pass
                proc = _spawn_usi(cmd, skill=skill, hash_mb=hash_mb)
            if sc is not None:
                out.append({"sfen": sfen, "eval_cp": sc, "wdl": wdl})
            if worker_id == 0 and (i % 2000 == 0 or i == len(rows)):
                elapsed = max(0.1, time.monotonic() - t0)
                print(
                    f"[label w0] {i:,}/{len(rows):,} ({len(out):,} kept, {i/elapsed:.0f} pos/s)",
                    flush=True,
                )
    finally:
        try:
            assert proc.stdin is not None
            proc.stdin.write("quit\n")
            proc.stdin.flush()
            proc.wait(timeout=3)
        except Exception:
            proc.kill()
    return out


def label_positions(
    rows: list[tuple[str, float]],
    engine_cmd: str = "fairy-stockfish",
    nodes: int = 1500,
    skill: int = 20,
    hash_mb: int = 16,
    workers: int = 4,
) -> list[dict]:
    if not rows:
        return []
    n_workers = max(1, min(workers, len(rows)))
    if n_workers == 1:
        return _label_chunk((rows, engine_cmd, nodes, skill, hash_mb, 0))
    chunks = [rows[i::n_workers] for i in range(n_workers)]
    tasks = [(c, engine_cmd, nodes, skill, hash_mb, wid) for wid, c in enumerate(chunks)]
    with multiprocessing.Pool(processes=n_workers) as pool:
        results = pool.map(_label_chunk, tasks)
    merged: list[dict] = []
    for r in results:
        merged.extend(r)
    return merged


def main() -> None:
    parser = argparse.ArgumentParser(description="Re-label JSONL SFEN dataset using an external USI teacher")
    parser.add_argument("--in", dest="inp", required=True, help="Input JSONL/JSONL.GZ path")
    parser.add_argument("--out", required=True, help="Output JSONL path")
    parser.add_argument("--engine", default="fairy-stockfish", help="External USI engine command")
    parser.add_argument("--nodes", type=int, default=1500, help="Nodes per position for teacher eval")
    parser.add_argument("--skill", type=int, default=20, help="Skill_Level option (-20..20)")
    parser.add_argument("--hash-mb", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-samples", type=int, default=0, help="Optional random subsample size (0 = all)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows: list[tuple[str, float]] = []
    with _open_maybe_gz(args.inp, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            rows.append((row["sfen"], float(row.get("wdl", 0.5))))

    if args.max_samples > 0 and len(rows) > args.max_samples:
        rng = random.Random(args.seed)
        rng.shuffle(rows)
        rows = rows[: args.max_samples]

    print(
        f"Labeling {len(rows):,} positions with '{args.engine}' "
        f"(Skill_Level={args.skill}, nodes={args.nodes}, workers={args.workers})...",
        flush=True,
    )
    t0 = time.monotonic()
    labeled = label_positions(
        rows,
        engine_cmd=args.engine,
        nodes=args.nodes,
        skill=args.skill,
        hash_mb=args.hash_mb,
        workers=args.workers,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in labeled:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    dt = time.monotonic() - t0
    print(f"Wrote {len(labeled):,} labeled samples to {out_path} in {dt:.1f}s ({len(labeled)/max(0.1,dt):.0f} pos/s)")


if __name__ == "__main__":
    main()
