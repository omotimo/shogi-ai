"""Incrementally-updated NNUE evaluator using NumPy.

Architecture (Piece-Square + Hand dual-perspective NNUE):
  Feature dimension per perspective (FE_DIM = 2478):
    - Board pieces: 2 (friendly/enemy) * 14 (piece types 1..14) * 81 squares = 2268
    - Hand pieces:  2 (friendly/enemy) * 7 (hand piece types) * 15 count levels (1..15) = 210
      Actually implemented as thermometer/unary encoding up to max count per piece type
      so adding/removing 1 piece in hand changes exactly 1 feature!
      Wait: exact per-type counts:
        PAWN: 18, LANCE: 4, KNIGHT: 4, SILVER: 4, GOLD: 4, BISHOP: 2, ROOK: 2 -> sum = 38 per side.
        With 2 sides: 76 hand features.
        Total FE_DIM = 2268 + 76 = 2344.
  Network:
    L1: FE_DIM -> 128 (dual accumulator: own perspective + opp perspective -> 256)
    L2: 256 -> 32 (ClippedReLU)
    L3: 32 -> 32 (ClippedReLU)
    Output: 32 -> 1 (scaled to centipawns)
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from .constants import (
    BISHOP,
    BLACK,
    EMPTY,
    FLIP_SQ,
    GOLD,
    HAND_PIECE_TYPES,
    KNIGHT,
    LANCE,
    NUM_SQ,
    PAWN,
    PIECE_TYPE_MASK,
    ROOK,
    SILVER,
    WHITE,
    WHITE_FLAG,
)

# Exact maximum hand count per piece type (unary/thermometer encoding)
HAND_MAX_COUNT = {
    PAWN: 18,
    LANCE: 4,
    KNIGHT: 4,
    SILVER: 4,
    GOLD: 4,
    BISHOP: 2,
    ROOK: 2,
}

BOARD_FE_DIM = 2 * 14 * NUM_SQ  # 2268
HAND_OFFSET_BY_PT: dict[int, int] = {}
_off = 0
for _pt in HAND_PIECE_TYPES:
    HAND_OFFSET_BY_PT[_pt] = _off
    _off += HAND_MAX_COUNT[_pt]
HAND_SIDE_DIM = _off  # 38
FE_DIM = BOARD_FE_DIM + 2 * HAND_SIDE_DIM  # 2344

L1_DIM = 128
L2_DIM = 32
L3_DIM = 32
EVAL_SCALE = 600.0  # NNUE output 1.0 corresponds to 600 centipawns


def board_feature_index(perspective: int, piece: int, sq: int) -> int:
    """Return feature index for a board piece from `perspective` (BLACK or WHITE)."""
    p_color = piece >> 4
    pt = piece & PIECE_TYPE_MASK  # 1..14
    rel_color = 0 if p_color == perspective else 1
    rel_sq = sq if perspective == BLACK else FLIP_SQ[sq]
    return (rel_color * 14 + (pt - 1)) * NUM_SQ + rel_sq


def hand_feature_index(perspective: int, owner: int, pt: int, rank_1based: int) -> int:
    """Return feature index for the `rank_1based`-th copy of `pt` in `owner`'s hand."""
    rel_color = 0 if owner == perspective else 1
    capped = min(rank_1based, HAND_MAX_COUNT[pt])
    return BOARD_FE_DIM + rel_color * HAND_SIDE_DIM + HAND_OFFSET_BY_PT[pt] + (capped - 1)


def extract_active_features(board, perspective: int) -> list[int]:
    """Extract all active feature indices for `perspective` from a Board."""
    feats: list[int] = []
    pieces = board.pieces
    for sq in range(NUM_SQ):
        p = pieces[sq]
        if p:
            feats.append(board_feature_index(perspective, p, sq))
    for owner in (BLACK, WHITE):
        hand = board.hands[owner]
        for pt in HAND_PIECE_TYPES:
            cnt = min(hand[pt], HAND_MAX_COUNT[pt])
            if cnt > 0:
                base = BOARD_FE_DIM + (0 if owner == perspective else 1) * HAND_SIDE_DIM + HAND_OFFSET_BY_PT[pt]
                for k in range(cnt):
                    feats.append(base + k)
    return feats


class NNUEWeights:
    """Container for NNUE float32 parameters with save/load support."""

    def __init__(self, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.w1 = rng.normal(0.0, 0.05, size=(FE_DIM, L1_DIM)).astype(np.float32)
        self.b1 = np.zeros((L1_DIM,), dtype=np.float32)
        self.w2 = rng.normal(0.0, np.sqrt(2.0 / (L1_DIM * 2)), size=(L1_DIM * 2, L2_DIM)).astype(np.float32)
        self.b2 = np.zeros((L2_DIM,), dtype=np.float32)
        self.w3 = rng.normal(0.0, np.sqrt(2.0 / L2_DIM), size=(L2_DIM, L3_DIM)).astype(np.float32)
        self.b3 = np.zeros((L3_DIM,), dtype=np.float32)
        self.w4 = rng.normal(0.0, np.sqrt(1.0 / L3_DIM), size=(L3_DIM, 1)).astype(np.float32)
        self.b4 = np.zeros((1,), dtype=np.float32)

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            str(p),
            w1=self.w1,
            b1=self.b1,
            w2=self.w2,
            b2=self.b2,
            w3=self.w3,
            b3=self.b3,
            w4=self.w4,
            b4=self.b4,
        )

    @classmethod
    def load(cls, path: str | Path) -> "NNUEWeights":
        data = np.load(str(path))
        obj = cls.__new__(cls)
        obj.w1 = data["w1"].astype(np.float32)
        obj.b1 = data["b1"].astype(np.float32)
        obj.w2 = data["w2"].astype(np.float32)
        obj.b2 = data["b2"].astype(np.float32)
        obj.w3 = data["w3"].astype(np.float32)
        obj.b3 = data["b3"].astype(np.float32)
        obj.w4 = data["w4"].astype(np.float32)
        obj.b4 = data["b4"].astype(np.float32)
        return obj


def _clipped_relu(x: np.ndarray) -> np.ndarray:
    return np.clip(x, 0.0, 1.0)


class NNUEEvaluator:
    """Incrementally-updated NNUE evaluator attached to a Board."""

    def __init__(self, weights: Optional[NNUEWeights] = None, scale: float = EVAL_SCALE) -> None:
        self.weights = weights if weights is not None else NNUEWeights()
        self.scale = scale
        # Accumulator stack: each entry is a tuple (acc_black, acc_white)
        self._acc_stack: list[tuple[np.ndarray, np.ndarray]] = []
        self._hand_counts_stack: list[list[list[int]]] = []

    @classmethod
    def from_file(cls, path: str | Path) -> "NNUEEvaluator":
        return cls(NNUEWeights.load(path))

    def save(self, path: str | Path) -> None:
        self.weights.save(path)

    def refresh(self, board) -> tuple[np.ndarray, np.ndarray]:
        """Compute both perspective accumulators from scratch."""
        w1 = self.weights.w1
        b1 = self.weights.b1
        idx_b = extract_active_features(board, BLACK)
        idx_w = extract_active_features(board, WHITE)
        acc_b = b1.copy()
        acc_w = b1.copy()
        if idx_b:
            acc_b += w1[idx_b].sum(axis=0)
        if idx_w:
            acc_w += w1[idx_w].sum(axis=0)
        return acc_b, acc_w

    def on_reset(self, board) -> None:
        acc_b, acc_w = self.refresh(board)
        self._acc_stack = [(acc_b, acc_w)]
        self._hand_counts_stack = [[board.hands[0].copy(), board.hands[1].copy()]]

    def on_make_move(
        self,
        color: int,
        is_drop: bool,
        from_sq: int,
        to_sq: int,
        moved_piece: int,
        placed_piece: int,
        captured_piece: int,
        cap_hand_pt: int,
        old_cap_cnt: int,
    ) -> None:
        if not self._acc_stack:
            return
        w1 = self.weights.w1
        prev_b, prev_w = self._acc_stack[-1]
        acc_b = prev_b.copy()
        acc_w = prev_w.copy()

        prev_hands = self._hand_counts_stack[-1]
        cur_hands = [prev_hands[0].copy(), prev_hands[1].copy()]

        if is_drop:
            pt = from_sq - 80
            old_cnt = cur_hands[color][pt]
            cur_hands[color][pt] = old_cnt - 1
            if old_cnt <= HAND_MAX_COUNT[pt]:
                acc_b -= w1[hand_feature_index(BLACK, color, pt, old_cnt)]
                acc_w -= w1[hand_feature_index(WHITE, color, pt, old_cnt)]
            acc_b += w1[board_feature_index(BLACK, placed_piece, to_sq)]
            acc_w += w1[board_feature_index(WHITE, placed_piece, to_sq)]
        else:
            acc_b -= w1[board_feature_index(BLACK, moved_piece, from_sq)]
            acc_w -= w1[board_feature_index(WHITE, moved_piece, from_sq)]
            if captured_piece:
                acc_b -= w1[board_feature_index(BLACK, captured_piece, to_sq)]
                acc_w -= w1[board_feature_index(WHITE, captured_piece, to_sq)]
                new_cnt = old_cap_cnt + 1
                cur_hands[color][cap_hand_pt] = new_cnt
                if new_cnt <= HAND_MAX_COUNT[cap_hand_pt]:
                    acc_b += w1[hand_feature_index(BLACK, color, cap_hand_pt, new_cnt)]
                    acc_w += w1[hand_feature_index(WHITE, color, cap_hand_pt, new_cnt)]
            acc_b += w1[board_feature_index(BLACK, placed_piece, to_sq)]
            acc_w += w1[board_feature_index(WHITE, placed_piece, to_sq)]

        self._acc_stack.append((acc_b, acc_w))
        self._hand_counts_stack.append(cur_hands)

    def on_unmake_move(self) -> None:
        if len(self._acc_stack) > 1:
            self._acc_stack.pop()
            self._hand_counts_stack.pop()

    def forward_from_accumulators(self, acc_own: np.ndarray, acc_opp: np.ndarray) -> float:
        """Run L2 -> L3 -> Output forward pass and return raw scalar score."""
        w = self.weights
        x1 = np.concatenate((_clipped_relu(acc_own), _clipped_relu(acc_opp)))
        x2 = _clipped_relu(x1 @ w.w2 + w.b2)
        x3 = _clipped_relu(x2 @ w.w3 + w.b3)
        out = float((x3 @ w.w4 + w.b4)[0])
        return out

    def evaluate_float(self, board) -> float:
        """Return floating-point centipawn evaluation (useful for verifying incremental updates)."""
        if not self._acc_stack:
            self.on_reset(board)
        acc_b, acc_w = self._acc_stack[-1]
        if board.turn == BLACK:
            raw = self.forward_from_accumulators(acc_b, acc_w)
        else:
            raw = self.forward_from_accumulators(acc_w, acc_b)
        return raw * self.scale

    def evaluate_full_float(self, board) -> float:
        """Compute exact float evaluation directly from board state (bypasses accumulator stack)."""
        acc_b, acc_w = self.refresh(board)
        if board.turn == BLACK:
            raw = self.forward_from_accumulators(acc_b, acc_w)
        else:
            raw = self.forward_from_accumulators(acc_w, acc_b)
        return raw * self.scale

    def evaluate(self, board) -> int:
        return int(round(self.evaluate_float(board)))
