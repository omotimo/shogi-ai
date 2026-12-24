"""NumPy-only NNUE training pipeline (self-play, CSA kifu parsing, distillation, Adam)."""

from __future__ import annotations

import logging
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .board import Board
from .constants import BLACK, MOVE_NONE, STARTPOS_SFEN, WHITE
from .eval import ClassicalEvaluator
from .nnue import (
    EVAL_SCALE,
    FE_DIM,
    L1_DIM,
    L2_DIM,
    L3_DIM,
    NNUEWeights,
    extract_active_features,
)
from .search import SearchEngine

logger = logging.getLogger(__name__)


@dataclass
class TrainingSample:
    """Single position sample from the side-to-move's perspective."""

    own_feats: list[int]
    opp_feats: list[int]
    target_cp: float  # target evaluation in centipawns (side-to-move perspective)
    outcome: float  # 1.0 = side to move wins, 0.5 = draw, 0.0 = side to move loses


def cp_to_wdl(cp: float, scale: float = 400.0) -> float:
    x = max(-20.0, min(20.0, cp / scale))
    return 1.0 / (1.0 + math.exp(-x))


def board_to_sample(board: Board, target_cp: float, black_outcome: float) -> TrainingSample:
    turn = board.turn
    opp = turn ^ 1
    own_feats = extract_active_features(board, turn)
    opp_feats = extract_active_features(board, opp)
    stm_outcome = black_outcome if turn == BLACK else (1.0 - black_outcome)
    return TrainingSample(
        own_feats=own_feats,
        opp_feats=opp_feats,
        target_cp=target_cp,
        outcome=stm_outcome,
    )


def parse_csa_kifu(path: str | Path) -> list[TrainingSample]:
    """Parse a single .csa kifu file into training samples."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]

    pos_lines: list[str] = []
    move_lines: list[str] = []
    black_outcome: Optional[float] = None
    last_mover: Optional[int] = None

    for ln in lines:
        if ln.startswith(("V", "N+", "N-", "$", "'")):
            continue
        if ln.startswith("P"):
            pos_lines.append(ln)
        elif ln in ("+", "-"):
            pos_lines.append(ln)
        elif ln.startswith("+") or ln.startswith("-"):
            move_part = ln.split(",", 1)[0].strip()
            if len(move_part) >= 7:
                move_lines.append(move_part)
                last_mover = BLACK if move_part[0] == "+" else WHITE
        elif ln.startswith("%TORYO") or ln.startswith("%TIME_UP") or ln.startswith("%ILLEGAL_MOVE"):
            # If the side to move resigned, the previous mover won
            if last_mover is not None:
                black_outcome = 1.0 if last_mover == BLACK else 0.0
        elif ln.startswith("%KACHI"):
            if last_mover is not None:
                black_outcome = 0.0 if last_mover == BLACK else 1.0
        elif ln.startswith(("%SENNICHITE", "%HIKIWAKE", "%CHUDAN", "#DRAW", "#SENNICHITE")):
            black_outcome = 0.5
        elif ln.startswith("#WIN"):
            if black_outcome is None and last_mover is not None:
                black_outcome = 1.0 if last_mover == BLACK else 0.0
        elif ln.startswith("#LOSE"):
            if black_outcome is None and last_mover is not None:
                black_outcome = 0.0 if last_mover == BLACK else 1.0

    if black_outcome is None:
        black_outcome = 0.5

    board = Board(STARTPOS_SFEN)
    if pos_lines:
        board.set_csa_position(pos_lines)

    classical = ClassicalEvaluator()
    samples: list[TrainingSample] = []
    for mv in move_lines:
        try:
            m = board.csa_to_move(mv)
        except Exception:
            break
        if board.ply >= 6:
            cp = float(classical.evaluate(board))
            samples.append(board_to_sample(board, cp, black_outcome))
        board.make_move(m)

    return samples


def generate_selfplay_data(
    num_games: int = 10,
    max_moves: int = 160,
    nodes_per_move: int = 600,
    random_opening_plies: int = 6,
    seed: int = 42,
    evaluator=None,
) -> list[TrainingSample]:
    """Generate training samples via fast self-play games."""
    rng = random.Random(seed)
    eval_fn = evaluator if evaluator is not None else ClassicalEvaluator()
    engine = SearchEngine(evaluator=eval_fn, use_book=False, tt_size=16384)
    all_samples: list[TrainingSample] = []

    for g in range(num_games):
        board = Board(STARTPOS_SFEN)
        engine.new_game()
        game_records: list[tuple[list[int], list[int], int, float]] = []
        black_outcome = 0.5

        for ply in range(max_moves):
            legal = board.generate_legal_moves()
            if not legal:
                black_outcome = 0.0 if board.turn == BLACK else 1.0
                break
            if board.can_declare_win():
                black_outcome = 1.0 if board.turn == BLACK else 0.0
                break
            rep = board.is_sennichite()
            if rep == 1:
                black_outcome = 0.5
                break
            if rep == 2:
                black_outcome = 0.0 if board.turn == BLACK else 1.0
                break
            if rep == 3:
                black_outcome = 1.0 if board.turn == BLACK else 0.0
                break

            if ply < random_opening_plies:
                m = rng.choice(legal)
                score = float(eval_fn.evaluate(board))
            else:
                res = engine.search(board, nodes_limit=nodes_per_move, max_depth=4, use_book=False)
                m = res.best_move if res.best_move != MOVE_NONE else rng.choice(legal)
                score = float(res.score)
                # Adjudicate decisive games early
                if abs(score) >= 3500 and ply >= 20:
                    if board.turn == BLACK:
                        black_outcome = 1.0 if score > 0 else 0.0
                    else:
                        black_outcome = 0.0 if score > 0 else 1.0
                    break

            if ply >= 4:
                turn = board.turn
                game_records.append(
                    (
                        extract_active_features(board, turn),
                        extract_active_features(board, turn ^ 1),
                        turn,
                        score,
                    )
                )
            board.make_move(m)
        else:
            # Adjudicate by static evaluation at max_moves
            final_cp = eval_fn.evaluate(board)
            black_cp = final_cp if board.turn == BLACK else -final_cp
            black_outcome = cp_to_wdl(black_cp, scale=350.0)

        for own_f, opp_f, turn, score in game_records:
            stm_out = black_outcome if turn == BLACK else (1.0 - black_outcome)
            all_samples.append(TrainingSample(own_f, opp_f, score, stm_out))

        logger.info("Self-play game %d/%d finished (%d samples so far)", g + 1, num_games, len(all_samples))

    return all_samples


def generate_distillation_data(
    num_positions: int = 500,
    max_walk_plies: int = 80,
    seed: int = 42,
) -> list[TrainingSample]:
    """Generate positions by random legal walks labeled by ClassicalEvaluator."""
    rng = random.Random(seed)
    classical = ClassicalEvaluator()
    samples: list[TrainingSample] = []

    while len(samples) < num_positions:
        board = Board(STARTPOS_SFEN)
        for _ in range(max_walk_plies):
            legal = board.generate_legal_moves()
            if not legal:
                break
            cp = float(classical.evaluate(board))
            outcome = cp_to_wdl(cp, scale=400.0)
            samples.append(board_to_sample(board, cp, outcome if board.turn == BLACK else 1.0 - outcome))
            if len(samples) >= num_positions:
                break
            board.make_move(rng.choice(legal))

    return samples


class AdamOptimizer:
    """Simple NumPy Adam optimizer for NNUEWeights."""

    def __init__(self, weights: NNUEWeights, lr: float = 1e-3, beta1: float = 0.9, beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.w = weights
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.t = 0
        self.names = ("w1", "b1", "w2", "b2", "w3", "b3", "w4", "b4")
        self.m = {k: np.zeros_like(getattr(weights, k)) for k in self.names}
        self.v = {k: np.zeros_like(getattr(weights, k)) for k in self.names}

    def step(self, grads: dict[str, np.ndarray]) -> None:
        self.t += 1
        b1, b2, eps = self.beta1, self.beta2, self.eps
        lr_t = self.lr * math.sqrt(1.0 - b2 ** self.t) / (1.0 - b1 ** self.t)
        for k in self.names:
            g = grads[k]
            m = self.m[k]
            v = self.v[k]
            m *= b1
            m += (1.0 - b1) * g
            v *= b2
            v += (1.0 - b2) * (g * g)
            param = getattr(self.w, k)
            param -= lr_t * m / (np.sqrt(v) + eps)


def train_nnue(
    samples: list[TrainingSample],
    weights: Optional[NNUEWeights] = None,
    epochs: int = 5,
    batch_size: int = 64,
    lr: float = 2e-3,
    wdl_lambda: float = 0.25,
    seed: int = 42,
) -> tuple[NNUEWeights, list[float]]:
    """Train NNUEWeights on TrainingSample list using mini-batch Adam.

    Loss is MSE between predicted normalized score (out) and a blend of:
      (1 - wdl_lambda) * clipped(target_cp / EVAL_SCALE) + wdl_lambda * (2*outcome - 1)*1.5
    Returns (trained_weights, per_epoch_mean_losses).
    """
    if not samples:
        raise ValueError("Cannot train NNUE on empty sample list")

    w = weights if weights is not None else NNUEWeights(seed=seed)
    opt = AdamOptimizer(w, lr=lr)
    rng = random.Random(seed)
    epoch_losses: list[float] = []

    indices = list(range(len(samples)))

    for ep in range(epochs):
        rng.shuffle(indices)
        total_loss = 0.0
        total_count = 0

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            bsz = len(batch_idx)

            x_own = np.zeros((bsz, FE_DIM), dtype=np.float32)
            x_opp = np.zeros((bsz, FE_DIM), dtype=np.float32)
            y_target = np.zeros((bsz, 1), dtype=np.float32)

            for row, s_idx in enumerate(batch_idx):
                s = samples[s_idx]
                x_own[row, s.own_feats] = 1.0
                x_opp[row, s.opp_feats] = 1.0
                cp_norm = max(-3.0, min(3.0, s.target_cp / EVAL_SCALE))
                wdl_norm = (2.0 * s.outcome - 1.0) * 1.5
                y_target[row, 0] = (1.0 - wdl_lambda) * cp_norm + wdl_lambda * wdl_norm

            # Forward pass
            z1_own = x_own @ w.w1 + w.b1
            z1_opp = x_opp @ w.w1 + w.b1
            a1_own = np.clip(z1_own, 0.0, 1.0)
            a1_opp = np.clip(z1_opp, 0.0, 1.0)
            a1 = np.concatenate((a1_own, a1_opp), axis=1)

            z2 = a1 @ w.w2 + w.b2
            a2 = np.clip(z2, 0.0, 1.0)

            z3 = a2 @ w.w3 + w.b3
            a3 = np.clip(z3, 0.0, 1.0)

            pred = a3 @ w.w4 + w.b4
            diff = pred - y_target
            loss = float(np.mean(diff * diff))
            total_loss += loss * bsz
            total_count += bsz

            # Backward pass
            dpred = (2.0 / bsz) * diff
            gw4 = a3.T @ dpred
            gb4 = dpred.sum(axis=0)

            da3 = dpred @ w.w4.T
            dz3 = da3 * ((z3 > 0.0) & (z3 < 1.0))
            gw3 = a2.T @ dz3
            gb3 = dz3.sum(axis=0)

            da2 = dz3 @ w.w3.T
            dz2 = da2 * ((z2 > 0.0) & (z2 < 1.0))
            gw2 = a1.T @ dz2
            gb2 = dz2.sum(axis=0)

            da1 = dz2 @ w.w2.T
            da1_own = da1[:, :L1_DIM]
            da1_opp = da1[:, L1_DIM:]
            dz1_own = da1_own * ((z1_own > 0.0) & (z1_own < 1.0))
            dz1_opp = da1_opp * ((z1_opp > 0.0) & (z1_opp < 1.0))

            gw1 = x_own.T @ dz1_own + x_opp.T @ dz1_opp
            gb1 = (dz1_own + dz1_opp).sum(axis=0)

            opt.step(
                {
                    "w1": gw1,
                    "b1": gb1,
                    "w2": gw2,
                    "b2": gb2,
                    "w3": gw3,
                    "b3": gb3,
                    "w4": gw4,
                    "b4": gb4,
                }
            )

        mean_loss = total_loss / max(1, total_count)
        epoch_losses.append(mean_loss)
        logger.info("Epoch %d/%d - loss: %.6f", ep + 1, epochs, mean_loss)

    return w, epoch_losses
