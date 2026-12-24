#!/usr/bin/env python3
"""SPRT (Sequential Probability Ratio Test) match runner for objective strength testing."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shogi_ai.board import Board
from shogi_ai.constants import BLACK, MOVE_NONE, STARTPOS_SFEN, WHITE
from shogi_ai.eval import ClassicalEvaluator
from shogi_ai.fast_engine import FastSearchEngine
from shogi_ai.search import SearchEngine


def elo_from_score(score: float) -> float:
    s = max(1e-4, min(1.0 - 1e-4, score))
    return -400.0 * math.log10(1.0 / s - 1.0)


def sprt_llr(wins: int, losses: int, draws: int, elo0: float = 0.0, elo1: float = 10.0) -> float:
    """Simplified trinomial-free Gaussian-approx LLR for SPRT(elo0, elo1)."""
    n = wins + losses + draws
    if n < 2:
        return 0.0
    p_w = wins / n
    p_d = draws / n
    p_l = losses / n
    score = p_w + 0.5 * p_d
    var = p_w * (1.0 - score) ** 2 + p_d * (0.5 - score) ** 2 + p_l * (0.0 - score) ** 2
    if var <= 1e-9:
        return 0.0
    s0 = 1.0 / (1.0 + 10.0 ** (-elo0 / 400.0))
    s1 = 1.0 / (1.0 + 10.0 ** (-elo1 / 400.0))
    return n * ((s1 - s0) * (2.0 * score - s0 - s1)) / (2.0 * var)


def build_engine(kind: str, nnue_path: str, threads: int):
    if kind == "fast":
        return FastSearchEngine(num_threads=threads, tt_mb=64, use_book=False, nnue_path=nnue_path)
    return SearchEngine(evaluator=ClassicalEvaluator(), use_book=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run head-to-head SPRT match between two engine configs")
    parser.add_argument("--base", choices=["classical", "fast"], default="classical")
    parser.add_argument("--test", choices=["classical", "fast"], default="fast")
    parser.add_argument("--base-nnue", default="")
    parser.add_argument("--test-nnue", default="")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--movetime", type=int, default=100)
    parser.add_argument("--max-moves", type=int, default=160)
    parser.add_argument("--elo0", type=float, default=0.0)
    parser.add_argument("--elo1", type=float, default=10.0)
    args = parser.parse_args()

    alpha = 0.05
    beta = 0.05
    lower_bound = math.log(beta / (1.0 - alpha))
    upper_bound = math.log((1.0 - beta) / alpha)

    wins = losses = draws = 0
    for g in range(1, args.games + 1):
        test_color = BLACK if (g % 2 == 1) else WHITE
        board = Board(STARTPOS_SFEN)
        base_eng = build_engine(args.base, args.base_nnue, args.threads)
        test_eng = build_engine(args.test, args.test_nnue, args.threads)
        base_eng.new_game()
        test_eng.new_game()
        outcome: Optional[float] = None

        for ply in range(args.max_moves):
            legal = board.generate_legal_moves()
            if not legal:
                outcome = 0.0 if board.turn == test_color else 1.0
                break
            rep = board.is_sennichite()
            if rep == 1:
                outcome = 0.5
                break
            if rep == 2:
                outcome = 0.0 if board.turn == test_color else 1.0
                break
            if rep == 3:
                outcome = 1.0 if board.turn == test_color else 0.0
                break

            is_test = board.turn == test_color
            eng = test_eng if is_test else base_eng
            res = eng.search(board, time_limit_ms=args.movetime, max_depth=20, use_book=False)
            if res.best_move == MOVE_NONE or not board.is_move_legal(res.best_move):
                outcome = 0.0 if is_test else 1.0
                break
            if abs(res.score) >= 2800 and ply >= 20:
                outcome = (1.0 if res.score > 0 else 0.0) if is_test else (0.0 if res.score > 0 else 1.0)
                break
            board.make_move(res.best_move)

        if outcome is None:
            ev = ClassicalEvaluator().evaluate(board)
            test_ev = ev if board.turn == test_color else -ev
            outcome = 1.0 if test_ev > 250 else (0.0 if test_ev < -250 else 0.5)

        if outcome == 1.0:
            wins += 1
        elif outcome == 0.0:
            losses += 1
        else:
            draws += 1

        n = wins + losses + draws
        score = (wins + 0.5 * draws) / n
        elo = elo_from_score((wins + 0.5 * draws + 0.5) / (n + 1.0))
        llr = sprt_llr(wins, losses, draws, args.elo0, args.elo1)
        print(
            f"Game {g:3d}/{args.games}: W={wins} L={losses} D={draws} "
            f"score={score*100:.1f}% Elo~={elo:+.0f} LLR={llr:+.2f} [{lower_bound:.2f}, {upper_bound:.2f}]"
        )
        if llr >= upper_bound:
            print("SPRT PASSED (H1 accepted: test is stronger)")
            break
        if llr <= lower_bound:
            print("SPRT FAILED (H0 accepted: test is not stronger)")
            break


if __name__ == "__main__":
    main()
