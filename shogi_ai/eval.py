"""Classical hand-crafted Shogi evaluator (Material + PST + King Safety)."""

from __future__ import annotations

from .constants import (
    BISHOP,
    BLACK,
    DRAGON,
    EMPTY,
    FLIP_SQ,
    GOLD,
    HAND_PIECE_TYPES,
    HORSE,
    KING,
    KING_STEPS,
    KNIGHT,
    LANCE,
    NUM_SQ,
    PAWN,
    PIECE_TYPE_MASK,
    PIECE_VALUE,
    PRO_KNIGHT,
    PRO_LANCE,
    PRO_PAWN,
    PRO_SILVER,
    ROOK,
    SILVER,
    WHITE,
    WHITE_FLAG,
)

# Hand piece values are slightly higher than board piece values due to drop flexibility
HAND_PIECE_VALUE = {
    PAWN: 105,
    LANCE: 345,
    KNIGHT: 430,
    SILVER: 550,
    GOLD: 625,
    BISHOP: 900,
    ROOK: 1030,
}

# Build Piece-Square Tables (from Black's perspective: rank 0 = opponent camp, rank 8 = own camp)
_PST: list[list[int]] = [[0] * NUM_SQ for _ in range(15)]


def _init_pst() -> None:
    for sq in range(NUM_SQ):
        r = sq // 9
        f = sq % 9
        center_dist = abs(f - 4)
        adv = 8 - r  # 0 at own back rank, 8 at opponent back rank

        # Pawn: reward advancing smoothly
        _PST[PAWN][sq] = adv * 6 + (2 - min(center_dist, 2)) * 2
        if r == 0:
            _PST[PAWN][sq] -= 40

        # Lance: mild advance bonus
        _PST[LANCE][sq] = adv * 4

        # Knight: center files and middle ranks
        _PST[KNIGHT][sq] = (4 - center_dist) * 8 + (adv * 5 if 2 <= r <= 6 else -10)

        # Silver: forward & center
        _PST[SILVER][sq] = adv * 6 + (4 - center_dist) * 6

        # Gold: defensive near own camp or attacking near enemy king
        _PST[GOLD][sq] = (4 - center_dist) * 5 + (12 if 6 <= r <= 8 else (adv * 4))

        # Bishop: center & active diagonals
        _PST[BISHOP][sq] = (4 - center_dist) * 8 + (4 - abs(r - 4)) * 6

        # Rook: active ranks, slight bonus for open/central files
        _PST[ROOK][sq] = (4 - center_dist) * 4 + (18 if r <= 2 else adv * 3)

        # Promoted pieces (horse, dragon, tokin, etc.)
        _PST[PRO_PAWN][sq] = adv * 10 + (4 - center_dist) * 6
        _PST[PRO_LANCE][sq] = adv * 8 + (4 - center_dist) * 5
        _PST[PRO_KNIGHT][sq] = adv * 8 + (4 - center_dist) * 5
        _PST[PRO_SILVER][sq] = adv * 8 + (4 - center_dist) * 5
        _PST[HORSE][sq] = (4 - center_dist) * 10 + (4 - abs(r - 4)) * 8 + (15 if r <= 2 else 0)
        _PST[DRAGON][sq] = (4 - center_dist) * 8 + (25 if r <= 2 else adv * 4)

        # King: prefer castled corner positions in opening/midgame
        king_file_bonus = 18 if f in (1, 2, 6, 7) else (8 if f in (0, 8) else -10)
        king_rank_bonus = 22 if r == 7 else (16 if r == 8 else (0 if r == 6 else -12))
        _PST[KING][sq] = king_file_bonus + king_rank_bonus


_init_pst()

# Precomputed combined piece+pst score from Black's perspective:
# _BOARD_SCORE[colored_piece][sq] (positive favors Black)
_BOARD_SCORE: list[list[int]] = [[0] * NUM_SQ for _ in range(32)]
for _pt in range(1, 15):
    _val = PIECE_VALUE[_pt]
    for _sq in range(NUM_SQ):
        _s = _val + _PST[_pt][_sq]
        _BOARD_SCORE[_pt][_sq] = _s
        _BOARD_SCORE[WHITE_FLAG | _pt][FLIP_SQ[_sq]] = -_s


class ClassicalEvaluator:
    """Fast hand-crafted evaluator compatible with the SearchEngine interface."""

    def __init__(self, tempo_bonus: int = 12) -> None:
        self.tempo_bonus = tempo_bonus

    # Hooks for incremental evaluators (no-op for classical)
    def on_reset(self, board) -> None:
        return None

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
        return None

    def on_unmake_move(self) -> None:
        return None

    def evaluate(self, board) -> int:
        """Return evaluation score from the perspective of `board.turn` (centipawns)."""
        score = 0
        pieces = board.pieces
        bs = _BOARD_SCORE

        for sq in range(NUM_SQ):
            p = pieces[sq]
            if p:
                score += bs[p][sq]

        # Hand material
        bh = board.hands[BLACK]
        wh = board.hands[WHITE]
        for pt in HAND_PIECE_TYPES:
            diff = bh[pt] - wh[pt]
            if diff:
                score += diff * HAND_PIECE_VALUE[pt]

        # King safety: bonus for friendly golds/silvers around king, penalty for enemy pieces nearby
        b_ksq = board.king_sq[BLACK]
        if b_ksq >= 0:
            for adj in KING_STEPS[BLACK][b_ksq]:
                p = pieces[adj]
                if p:
                    pt = p & PIECE_TYPE_MASK
                    if (p & WHITE_FLAG) == 0:
                        if pt in (GOLD, SILVER, PRO_PAWN, PRO_LANCE, PRO_KNIGHT, PRO_SILVER):
                            score += 18
                        elif pt in (HORSE, DRAGON):
                            score += 10
                    else:
                        if pt in (HORSE, DRAGON, ROOK, BISHOP):
                            score -= 32
                        elif pt in (GOLD, SILVER, PRO_PAWN, PRO_LANCE, PRO_KNIGHT, PRO_SILVER):
                            score -= 22
                        else:
                            score -= 10

        w_ksq = board.king_sq[WHITE]
        if w_ksq >= 0:
            for adj in KING_STEPS[WHITE][w_ksq]:
                p = pieces[adj]
                if p:
                    pt = p & PIECE_TYPE_MASK
                    if (p & WHITE_FLAG) != 0:
                        if pt in (GOLD, SILVER, PRO_PAWN, PRO_LANCE, PRO_KNIGHT, PRO_SILVER):
                            score -= 18
                        elif pt in (HORSE, DRAGON):
                            score -= 10
                    else:
                        if pt in (HORSE, DRAGON, ROOK, BISHOP):
                            score += 32
                        elif pt in (GOLD, SILVER, PRO_PAWN, PRO_LANCE, PRO_KNIGHT, PRO_SILVER):
                            score += 22
                        else:
                            score += 10

        if board.turn == WHITE:
            score = -score
        return score + self.tempo_bonus
