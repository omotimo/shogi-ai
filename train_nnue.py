#!/usr/bin/env python3
"""CLI tool to train NNUE weights via distillation, self-play, or CSA kifu files."""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from shogi_ai.nnue import NNUEWeights
from shogi_ai.train import (
    generate_distillation_data,
    generate_selfplay_data,
    parse_csa_kifu,
    train_nnue,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train ShogiAI-Py NNUE evaluation weights")
    parser.add_argument("--mode", choices=["distill", "selfplay", "csa"], default="distill")
    parser.add_argument("--games", type=int, default=20, help="Number of self-play games (--mode selfplay)")
    parser.add_argument("--positions", type=int, default=2000, help="Number of positions (--mode distill)")
    parser.add_argument("--nodes", type=int, default=600, help="Nodes per move in self-play")
    parser.add_argument("--csa-dir", default="games", help="Directory containing .csa files (--mode csa)")
    parser.add_argument("--epochs", type=int, default=10, help="Training epochs")
    parser.add_argument("--batch-size", type=int, default=64, help="Mini-batch size")
    parser.add_argument("--lr", type=float, default=2e-3, help="Learning rate")
    parser.add_argument("--wdl-lambda", type=float, default=0.25, help="Blend weight for game outcome")
    parser.add_argument("--init", default="", help="Optional existing .npz weights to continue training from")
    parser.add_argument("--output", default="weights/nnue.npz", help="Output .npz weights file path")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

    if args.mode == "distill":
        samples = generate_distillation_data(num_positions=args.positions, seed=args.seed)
    elif args.mode == "selfplay":
        samples = generate_selfplay_data(
            num_games=args.games,
            nodes_per_move=args.nodes,
            seed=args.seed,
        )
    else:
        csa_files = sorted(Path(args.csa_dir).glob("*.csa"))
        samples = []
        for f in csa_files:
            samples.extend(parse_csa_kifu(f))
        logging.info("Parsed %d samples from %d CSA files", len(samples), len(csa_files))

    if not samples:
        raise SystemExit("No training samples collected.")

    init_weights = NNUEWeights.load(args.init) if args.init and Path(args.init).is_file() else None
    weights, losses = train_nnue(
        samples,
        weights=init_weights,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        wdl_lambda=args.wdl_lambda,
        seed=args.seed,
    )
    weights.save(args.output)
    logging.info("Saved trained NNUE weights to %s (final loss: %.6f)", args.output, losses[-1])


if __name__ == "__main__":
    main()
