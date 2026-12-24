#!/usr/bin/env python3
"""CLI tool to measure static Elo rating, NPS, tactical accuracy, and history trend."""

from __future__ import annotations

import argparse
from pathlib import Path

from shogi_ai.benchmark import (
    DEFAULT_HISTORY_PATH,
    append_history,
    format_history_table,
    run_full_benchmark,
    summarize_floodgate_games,
)
from shogi_ai.eval import ClassicalEvaluator
from shogi_ai.nnue import NNUEEvaluator
from shogi_ai.search import SearchEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ShogiAI-Py static Elo and track progress")
    parser.add_argument("--label", default="", help="Label for this benchmark run")
    parser.add_argument("--eval", choices=["classical", "fast", "nnue"], default="fast")
    parser.add_argument("--threads", type=int, default=4, help="Threads for --eval fast")
    parser.add_argument("--nnue-path", default="")
    parser.add_argument("--games", type=int, default=4, help="Number of anchor match games")
    parser.add_argument("--movetime", type=int, default=80, help="Per-move time (ms) in anchor match")
    parser.add_argument("--speed-ms", type=int, default=400, help="Per-position time (ms) for NPS test")
    parser.add_argument("--history", default=str(DEFAULT_HISTORY_PATH))
    parser.add_argument("--games-dir", action="append", default=[], help="Directory of .csa games (repeatable)")
    parser.add_argument("--show", action="store_true", help="Show history table only")
    parser.add_argument("--floodgate", action="store_true", help="Also show Floodgate real-game summary")
    parser.add_argument("--user", default="sisaku1", help="Floodgate username for summary")
    args = parser.parse_args()

    history_path = Path(args.history)

    if not args.show:
        nnue_name = ""
        if args.eval == "fast":
            from shogi_ai.fast_engine import FastSearchEngine

            nnue_file = args.nnue_path if (args.nnue_path and Path(args.nnue_path).is_file()) else ""
            engine = FastSearchEngine(num_threads=args.threads, tt_mb=64, use_book=False, nnue_path=nnue_file)
            nnue_name = Path(nnue_file).name if nnue_file else "handcrafted"
            threads = args.threads
        elif args.eval == "nnue":
            ev = NNUEEvaluator.from_file(args.nnue_path) if (args.nnue_path and Path(args.nnue_path).is_file()) else NNUEEvaluator()
            engine = SearchEngine(evaluator=ev, use_book=False)
            nnue_name = Path(args.nnue_path).name if args.nnue_path else "random"
            threads = 1
        else:
            engine = SearchEngine(evaluator=ClassicalEvaluator(), use_book=False)
            threads = 1

        label = args.label or f"{args.eval}_{threads}T"
        print(f"Running benchmark '{label}' ({args.eval}, threads={threads}, nnue={nnue_name or 'none'}) ...")
        import subprocess
        try:
            git_commit = subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
            ).strip()
        except Exception:
            git_commit = ""
        rec = run_full_benchmark(
            engine,
            label=label,
            engine_type=args.eval,
            threads=threads,
            speed_movetime_ms=args.speed_ms,
            tactical_movetime_ms=200,
            match_games=args.games,
            match_movetime_ms=args.movetime,
            git_commit=git_commit,
            nnue_name=nnue_name,
        )
        append_history(rec, history_path)
        print(
            f"Done: NPS={rec.nps:,}, depth={rec.avg_depth:.1f}, "
            f"tactical={rec.tactical_solved}/{rec.tactical_total}, "
            f"match={rec.match_wins}-{rec.match_losses}-{rec.match_draws}, "
            f"static_Elo={rec.static_elo}"
        )

    print("\n=== 強さの推移（基準アンカー = 1000 Elo） ===")
    print(format_history_table(history_path))

    if args.floodgate:
        gdirs = args.games_dir if args.games_dir else "games"
        summary = summarize_floodgate_games(gdirs, username=args.user)
        print(
            f"\n=== Floodgate 実戦戦績 ({args.user}) ===\n"
            f"対局数: {summary['games']} / 勝: {summary['wins']} / 負: {summary['losses']} / "
            f"引分: {summary['draws']} / 勝率: {summary['win_rate']}%"
        )


if __name__ == "__main__":
    main()
