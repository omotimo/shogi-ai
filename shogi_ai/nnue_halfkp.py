"""HalfKP NNUE feature extraction and quantized binary (.nnue) export utilities.

Must stay 100% identical to `shogi_ai/native/nnue_halfkp.h`.
"""

from __future__ import annotations

import struct
from pathlib import Path
from typing import Optional

import numpy as np

from .constants import BLACK, FLIP_SQ, HAND_PIECE_TYPES, KING, NUM_SQ, PIECE_TYPE_MASK, WHITE

HALFKP_MAGIC = b"SHOGIAI_HALFKP1\x00"
HALFKP_VERSION = 1
HALFKP_KING_SQ = 81
HALFKP_BOARD_PT_TYPES = 13
HALFKP_BOARD_FE_DIM = 2 * HALFKP_BOARD_PT_TYPES * NUM_SQ  # 2106
HALFKP_HAND_SIDE_DIM = 38
HALFKP_FE_END = HALFKP_BOARD_FE_DIM + 2 * HALFKP_HAND_SIDE_DIM  # 2182
HALFKP_DIMS = HALFKP_KING_SQ * HALFKP_FE_END  # 176742

HALFKP_L1 = 256
HALFKP_L2 = 32
HALFKP_L3 = 32
HALFKP_QA = 127
HALFKP_QB = 64
HALFKP_EVAL_SCALE = 600

# Maps piece_type (1..14) -> 0..12, KING(8) -> -1
HALFKP_PT_IDX = [
    -1,  # 0 EMPTY
    0,   # 1 PAWN
    1,   # 2 LANCE
    2,   # 3 KNIGHT
    3,   # 4 SILVER
    4,   # 5 GOLD
    5,   # 6 BISHOP
    6,   # 7 ROOK
    -1,  # 8 KING
    7,   # 9 PRO_PAWN
    8,   # 10 PRO_LANCE
    9,   # 11 PRO_KNIGHT
    10,  # 12 PRO_SILVER
    11,  # 13 HORSE
    12,  # 14 DRAGON
    -1,
]

HALFKP_HAND_MAX = {
    1: 18,
    2: 4,
    3: 4,
    4: 4,
    5: 4,
    6: 2,
    7: 2,
}
HALFKP_HAND_OFF = {
    1: 0,
    2: 18,
    3: 22,
    4: 26,
    5: 30,
    6: 34,
    7: 36,
}


def halfkp_board_index(persp: int, ksq_raw: int, piece: int, sq: int) -> int:
    pt = piece & PIECE_TYPE_MASK
    pt_idx = HALFKP_PT_IDX[pt]
    if pt_idx < 0:
        return -1
    p_color = piece >> 4
    rel_color = 0 if p_color == persp else 1
    rel_ksq = ksq_raw if persp == BLACK else FLIP_SQ[ksq_raw]
    rel_sq = sq if persp == BLACK else FLIP_SQ[sq]
    fe = (rel_color * HALFKP_BOARD_PT_TYPES + pt_idx) * NUM_SQ + rel_sq
    return rel_ksq * HALFKP_FE_END + fe


def halfkp_hand_index(persp: int, ksq_raw: int, owner: int, pt: int, rank_1based: int) -> int:
    if pt not in HALFKP_HAND_MAX:
        return -1
    max_c = HALFKP_HAND_MAX[pt]
    if rank_1based < 1 or rank_1based > max_c:
        return -1
    rel_color = 0 if owner == persp else 1
    rel_ksq = ksq_raw if persp == BLACK else FLIP_SQ[ksq_raw]
    fe = HALFKP_BOARD_FE_DIM + rel_color * HALFKP_HAND_SIDE_DIM + HALFKP_HAND_OFF[pt] + (rank_1based - 1)
    return rel_ksq * HALFKP_FE_END + fe


def extract_halfkp_features(board, persp: int) -> list[int]:
    ksq = board.king_sq[persp]
    if ksq < 0:
        return []
    feats: list[int] = []
    pieces = board.pieces
    for sq in range(NUM_SQ):
        p = pieces[sq]
        if p and (p & PIECE_TYPE_MASK) != KING:
            idx = halfkp_board_index(persp, ksq, p, sq)
            if idx >= 0:
                feats.append(idx)
    for owner in (BLACK, WHITE):
        hand = board.hands[owner]
        for pt in HAND_PIECE_TYPES:
            cnt = min(hand[pt], HALFKP_HAND_MAX[pt])
            for r in range(1, cnt + 1):
                feats.append(halfkp_hand_index(persp, ksq, owner, pt, r))
    return feats


def save_halfkp_nnue(
    path: str | Path,
    ft_bias: np.ndarray,
    ft_weight: np.ndarray,
    l1_bias: np.ndarray,
    l1_weight: np.ndarray,
    l2_bias: np.ndarray,
    l2_weight: np.ndarray,
    out_bias: np.ndarray,
    out_weight: np.ndarray,
    eval_scale: int = HALFKP_EVAL_SCALE,
) -> Path:
    """Write quantized int16/int8/int32 HalfKP weights in SHOGIAI_HALFKP1 format."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = struct.pack(
        "<8I",
        HALFKP_VERSION,
        HALFKP_FE_END,
        HALFKP_L1,
        HALFKP_L2,
        HALFKP_L3,
        HALFKP_QA,
        HALFKP_QB,
        int(eval_scale),
    )
    with out_path.open("wb") as fp:
        fp.write(HALFKP_MAGIC)
        fp.write(header)
        fp.write(np.asarray(ft_bias, dtype="<i2").tobytes())
        fp.write(np.asarray(ft_weight, dtype="<i2").tobytes())
        fp.write(np.asarray(l1_bias, dtype="<i4").tobytes())
        fp.write(np.asarray(l1_weight, dtype=np.int8).tobytes())
        fp.write(np.asarray(l2_bias, dtype="<i4").tobytes())
        fp.write(np.asarray(l2_weight, dtype=np.int8).tobytes())
        fp.write(np.asarray(out_bias, dtype="<i4").reshape(1).tobytes())
        fp.write(np.asarray(out_weight, dtype=np.int8).reshape(HALFKP_L3).tobytes())
    return out_path


def create_random_halfkp_nnue(path: str | Path, seed: int = 42, eval_scale: int = HALFKP_EVAL_SCALE) -> Path:
    """Generate a small-magnitude random quantized .nnue file for testing."""
    rng = np.random.default_rng(seed)
    ft_bias = rng.integers(-16, 17, size=(HALFKP_L1,), dtype=np.int16)
    ft_weight = rng.integers(-4, 5, size=(HALFKP_DIMS, HALFKP_L1), dtype=np.int16)
    l1_bias = rng.integers(-32, 33, size=(HALFKP_L2,), dtype=np.int32)
    l1_weight = rng.integers(-16, 17, size=(HALFKP_L2, HALFKP_L1 * 2), dtype=np.int8)
    l2_bias = rng.integers(-32, 33, size=(HALFKP_L3,), dtype=np.int32)
    l2_weight = rng.integers(-16, 17, size=(HALFKP_L3, HALFKP_L2), dtype=np.int8)
    out_bias = np.zeros((1,), dtype=np.int32)
    out_weight = rng.integers(-16, 17, size=(HALFKP_L3,), dtype=np.int8)
    return save_halfkp_nnue(
        path, ft_bias, ft_weight, l1_bias, l1_weight, l2_bias, l2_weight, out_bias, out_weight, eval_scale
    )
