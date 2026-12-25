#!/usr/bin/env python3
"""One-command HalfKP NNUE pipeline: Train -> SPRT -> Static Bench -> FS Ladder -> Dashboard."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run_step(title: str, cmd: list[str]) -> str:
    print(f"\n==================== {title} ====================", flush=True)
    print("$ " + " ".join(cmd), flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines: list[str] = []
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
        lines.append(line)
    rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Step '{title}' failed with exit code {rc}")
    return "".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Automated HalfKP NNUE train & eval pipeline")
    parser.add_argument("--data", default="data/train_v2.jsonl", help="JSONL/JSONL.GZ path or glob")
    parser.add_argument("--label", required=True, help="Benchmark label (e.g. v6_halfkp_v2)")
    parser.add_argument("--out", default="weights/halfkp_v2.nnue", help="Output .nnue path")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--skip-train", action="store_true", help="Skip training and evaluate existing --out")
    parser.add_argument("--sprt-games", type=int, default=12)
    parser.add_argument("--ladder-games", type=int, default=2)
    parser.add_argument("--movetime", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--eval-scale", type=int, default=600)
    parser.add_argument("--min-val-corr", type=float, default=0.70, help="Gate 0 fast-fail threshold (0 disables)")
    args = parser.parse_args()

    py = sys.executable

    if not args.skip_train:
        try:
            run_step(
                "1/5 Local HalfKP NNUE Training + Gate 0 Sanity Check",
                [
                    py,
                    "-u",
                    "scripts/train_halfkp_local.py",
                    "--data",
                    args.data,
                    "--out",
                    args.out,
                    "--epochs",
                    str(args.epochs),
                    "--batch-size",
                    str(args.batch_size),
                    "--lr",
                    str(args.lr),
                    "--eval-scale",
                    str(args.eval_scale),
                    "--min-val-corr",
                    str(args.min_val_corr),
                    "--device",
                    args.device,
                ],
            )
        except RuntimeError as exc:
            if "exit code 2" in str(exc):
                print("\n==================== VERDICT ====================")
                print(f"GATE 0 FAST-FAIL: {args.out} did not pass val_corr sanity check (skipped SPRT/Ladder to save time).")
                return
            raise

    sprt_out = run_step(
        "2/5 Isolated SPRT vs Handcrafted Baseline",
        [
            py,
            "-u",
            "scripts/sprt_match.py",
            "--base",
            "fast",
            "--test",
            "fast",
            "--test-nnue",
            args.out,
            "--games",
            str(args.sprt_games),
            "--movetime",
            str(args.movetime),
            "--threads",
            "2",
        ],
    )

    run_step(
        "3/5 Static Benchmark",
        [
            py,
            "-u",
            "bench_rating.py",
            "--label",
            args.label,
            "--eval",
            "fast",
            "--nnue-path",
            args.out,
            "--threads",
            str(args.threads),
            "--games",
            "4",
            "--movetime",
            "80",
        ],
    )

    run_step(
        "4/5 Fairy-Stockfish High-Tier Ladder",
        [
            py,
            "-u",
            "scripts/benchmark_ladder.py",
            "--label",
            args.label,
            "--nnue-path",
            args.out,
            "--games-per-tier",
            str(args.ladder_games),
            "--movetime",
            str(args.movetime),
            "--threads",
            str(args.threads),
        ],
    )

    run_step("5/5 Refresh HTML Dashboard", [py, "-u", "scripts/report_progress.py"])

    # Determine simple verdict from last SPRT line
    m = re.findall(r"W=(\d+)\s+L=(\d+)\s+D=(\d+)", sprt_out)
    print("\n==================== VERDICT ====================")
    if m:
        w, l, d = map(int, m[-1])
        score = (w + 0.5 * d) / max(1, w + l + d)
        if score > 0.55:
            print(f"PROMOTE: {args.out} beat handcrafted baseline ({w}-{l}-{d}, {score*100:.1f}%)")
        else:
            print(f"KEEP BASELINE: {args.out} did not beat handcrafted baseline ({w}-{l}-{d}, {score*100:.1f}%)")
    else:
        print(f"Evaluation completed for {args.out}. Check benchmarks/dashboard.html.")


if __name__ == "__main__":
    main()
