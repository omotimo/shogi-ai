#!/usr/bin/env python3
"""CLI runner to connect ShogiAI-Py directly to Floodgate (or any CSA server)."""

from __future__ import annotations

import argparse
import logging
import signal
from pathlib import Path

from shogi_ai.csa_client import CSAClient, DEFAULT_FLOODGATE_HOST, DEFAULT_FLOODGATE_PORT
from shogi_ai.eval import ClassicalEvaluator
from shogi_ai.nnue import NNUEEvaluator
from shogi_ai.search import SearchEngine


def main() -> None:
    parser = argparse.ArgumentParser(description="Connect ShogiAI-Py to Floodgate via CSA protocol")
    parser.add_argument("--host", default=DEFAULT_FLOODGATE_HOST, help="CSA server hostname")
    parser.add_argument("--port", type=int, default=DEFAULT_FLOODGATE_PORT, help="CSA server port")
    parser.add_argument("--user", required=True, help="CSA login username (unique ID)")
    parser.add_argument(
        "--password",
        required=True,
        help="CSA password (for Floodgate: e.g. floodgate-300-10F,your_trip_secret)",
    )
    parser.add_argument(
        "--eval",
        choices=["classical", "nnue", "fast"],
        default="classical",
        help="Evaluator/engine type (fast = native C Lazy-SMP engine)",
    )
    parser.add_argument("--threads", type=int, default=4, help="Search threads for --eval fast")
    parser.add_argument("--tt-mb", type=int, default=64, help="Transposition table size in MB for --eval fast")
    parser.add_argument("--nnue-path", default="", help="Path to trained NNUE .npz weights")
    parser.add_argument("--no-book", action="store_true", help="Disable built-in opening book")
    parser.add_argument("--no-ponder", action="store_true", help="Disable opponent-turn pondering")
    parser.add_argument("--games", type=int, default=0, help="Number of games to play (0 = unlimited)")
    parser.add_argument("--delay-ms", type=int, default=1500, help="Network safety buffer in ms")
    parser.add_argument("--log-dir", default="games", help="Directory to save .csa game records")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    if args.eval == "fast":
        from shogi_ai.fast_engine import FastSearchEngine

        nnue_file = args.nnue_path if (args.nnue_path and Path(args.nnue_path).is_file()) else ""
        engine = FastSearchEngine(
            num_threads=args.threads,
            tt_mb=args.tt_mb,
            use_book=not args.no_book,
            nnue_path=nnue_file,
        )
        if nnue_file:
            logging.info(
                "Using native C FastSearchEngine + HalfKP NNUE (%s, threads=%d, tt=%dMB)",
                nnue_file,
                args.threads,
                args.tt_mb,
            )
        else:
            logging.info("Using native C FastSearchEngine (hand-crafted eval, threads=%d, tt=%dMB)", args.threads, args.tt_mb)
    else:
        if args.eval == "nnue":
            if args.nnue_path and Path(args.nnue_path).is_file():
                evaluator = NNUEEvaluator.from_file(args.nnue_path)
                logging.info("Loaded NNUE weights from %s", args.nnue_path)
            else:
                evaluator = NNUEEvaluator()
                logging.warning("NNUE file not found; using randomly initialized NNUE weights")
        else:
            evaluator = ClassicalEvaluator()
        engine = SearchEngine(evaluator=evaluator, use_book=not args.no_book)
    client = CSAClient(
        engine=engine,
        host=args.host,
        port=args.port,
        username=args.user,
        password=args.password,
        delay_ms=args.delay_ms,
        log_dir=args.log_dir,
        enable_ponder=not args.no_ponder,
    )

    stop_count = 0

    def _handle_signal(signum, _frame) -> None:
        nonlocal stop_count
        stop_count += 1
        sig_name = signal.Signals(signum).name
        if stop_count == 1:
            logging.info("Received %s: will exit cleanly after the current game finishes (send again to force quit)", sig_name)
            client.stop()
        else:
            logging.warning("Received second %s: forcing immediate exit", sig_name)
            raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    client.run_forever(max_games=args.games)


if __name__ == "__main__":
    main()
