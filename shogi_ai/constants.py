"""Constants and precomputed move tables for Shogi."""

from __future__ import annotations

import random

# Colors (turn)
BLACK = 0  # Sente (+)
WHITE = 1  # Gote (-)

# Piece types (uncolored: 0..14)
EMPTY = 0
PAWN = 1       # FU
LANCE = 2      # KY
KNIGHT = 3     # KE
SILVER = 4     # GI
GOLD = 5       # KI
BISHOP = 6     # KA
ROOK = 7       # HI
KING = 8       # OU
PRO_PAWN = 9   # TO
PRO_LANCE = 10 # NY
PRO_KNIGHT = 11 # NK
PRO_SILVER = 12 # NG
HORSE = 13     # UM (promoted bishop)
DRAGON = 14    # RY (promoted rook)

# Color flag for board pieces
WHITE_FLAG = 16
PIECE_TYPE_MASK = 15

# Colored pieces
B_PAWN = PAWN
B_LANCE = LANCE
B_KNIGHT = KNIGHT
B_SILVER = SILVER
B_GOLD = GOLD
B_BISHOP = BISHOP
B_ROOK = ROOK
B_KING = KING
B_PRO_PAWN = PRO_PAWN
B_PRO_LANCE = PRO_LANCE
B_PRO_KNIGHT = PRO_KNIGHT
B_PRO_SILVER = PRO_SILVER
B_HORSE = HORSE
B_DRAGON = DRAGON

W_PAWN = WHITE_FLAG | PAWN
W_LANCE = WHITE_FLAG | LANCE
W_KNIGHT = WHITE_FLAG | KNIGHT
W_SILVER = WHITE_FLAG | SILVER
W_GOLD = WHITE_FLAG | GOLD
W_BISHOP = WHITE_FLAG | BISHOP
W_ROOK = WHITE_FLAG | ROOK
W_KING = WHITE_FLAG | KING
W_PRO_PAWN = WHITE_FLAG | PRO_PAWN
W_PRO_LANCE = WHITE_FLAG | PRO_LANCE
W_PRO_KNIGHT = WHITE_FLAG | PRO_KNIGHT
W_PRO_SILVER = WHITE_FLAG | PRO_SILVER
W_HORSE = WHITE_FLAG | HORSE
W_DRAGON = WHITE_FLAG | DRAGON

# Hand piece types (1..7)
HAND_PIECE_TYPES = (PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK)
NUM_HAND_TYPES = 7

# Promotion mapping
PROMOTE_MAP = {
    PAWN: PRO_PAWN,
    LANCE: PRO_LANCE,
    KNIGHT: PRO_KNIGHT,
    SILVER: PRO_SILVER,
    BISHOP: HORSE,
    ROOK: DRAGON,
}

UNPROMOTE_MAP = {
    PAWN: PAWN,
    LANCE: LANCE,
    KNIGHT: KNIGHT,
    SILVER: SILVER,
    GOLD: GOLD,
    BISHOP: BISHOP,
    ROOK: ROOK,
    KING: KING,
    PRO_PAWN: PAWN,
    PRO_LANCE: LANCE,
    PRO_KNIGHT: KNIGHT,
    PRO_SILVER: SILVER,
    HORSE: BISHOP,
    DRAGON: ROOK,
}

CAN_PROMOTE = [False] * 16
for _pt in PROMOTE_MAP:
    CAN_PROMOTE[_pt] = True

# SFEN piece strings
PT_TO_SFEN = {
    PAWN: "P",
    LANCE: "L",
    KNIGHT: "N",
    SILVER: "S",
    GOLD: "G",
    BISHOP: "B",
    ROOK: "R",
    KING: "K",
    PRO_PAWN: "+P",
    PRO_LANCE: "+L",
    PRO_KNIGHT: "+N",
    PRO_SILVER: "+S",
    HORSE: "+B",
    DRAGON: "+R",
}

SFEN_TO_PT = {v: k for k, v in PT_TO_SFEN.items()}

# CSA piece strings
PT_TO_CSA = {
    PAWN: "FU",
    LANCE: "KY",
    KNIGHT: "KE",
    SILVER: "GI",
    GOLD: "KI",
    BISHOP: "KA",
    ROOK: "HI",
    KING: "OU",
    PRO_PAWN: "TO",
    PRO_LANCE: "NY",
    PRO_KNIGHT: "NK",
    PRO_SILVER: "NG",
    HORSE: "UM",
    DRAGON: "RY",
}

CSA_TO_PT = {v: k for k, v in PT_TO_CSA.items()}

# Japanese symbols for pretty printing
PT_TO_KANJI = {
    EMPTY: "・",
    PAWN: "歩",
    LANCE: "香",
    KNIGHT: "桂",
    SILVER: "銀",
    GOLD: "金",
    BISHOP: "角",
    ROOK: "飛",
    KING: "玉",
    PRO_PAWN: "と",
    PRO_LANCE: "杏",
    PRO_KNIGHT: "圭",
    PRO_SILVER: "全",
    HORSE: "馬",
    DRAGON: "龍",
}

# Startpos SFEN
STARTPOS_SFEN = "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"

# Board geometry:
# sq = rank * 9 + file_idx
# rank: 0 (row 'a', CSA '1', top / White side) .. 8 (row 'i', CSA '9', bottom / Black side)
# file_idx: 0 (file 9, left) .. 8 (file 1, right)
# file_num = 9 - file_idx
NUM_SQ = 81
RANK_CHARS = "abcdefghi"
FILE_CHARS = "987654321"

SQ_TO_USI = [f"{9 - (sq % 9)}{RANK_CHARS[sq // 9]}" for sq in range(NUM_SQ)]
USI_TO_SQ = {s: i for i, s in enumerate(SQ_TO_USI)}

SQ_TO_CSA = [f"{9 - (sq % 9)}{(sq // 9) + 1}" for sq in range(NUM_SQ)]
CSA_TO_SQ = {s: i for i, s in enumerate(SQ_TO_CSA)}

DROP_USI = {
    PAWN: "P*",
    LANCE: "L*",
    KNIGHT: "N*",
    SILVER: "S*",
    GOLD: "G*",
    BISHOP: "B*",
    ROOK: "R*",
}
USI_TO_DROP_PT = {v[0]: k for k, v in DROP_USI.items()}

# Square flip (180-degree rotation for Black <-> White symmetry)
FLIP_SQ = [80 - sq for sq in range(NUM_SQ)]

# Move encoding in a single Python int:
#   bits  0.. 6: to_sq (0..80)
#   bits  7..13: from_sq (0..80 for board move, 81..87 for drop of piece_type = from_sq - 80)
#   bit  14:     promote (0 or 1)
#   bits 15..19: moving piece (colored, 1..30)
#   bits 20..24: captured piece (colored, 0 or 1..30)
DROP_OFFSET = 80
MOVE_NONE = 0


def encode_move(from_sq: int, to_sq: int, promote: int, piece: int, captured: int) -> int:
    return to_sq | (from_sq << 7) | (promote << 14) | (piece << 15) | (captured << 20)


def move_to_sq(m: int) -> int:
    return m & 0x7F


def move_from_sq(m: int) -> int:
    return (m >> 7) & 0x7F


def move_is_drop(m: int) -> bool:
    return ((m >> 7) & 0x7F) >= 81


def move_drop_pt(m: int) -> int:
    return ((m >> 7) & 0x7F) - DROP_OFFSET


def move_is_promote(m: int) -> bool:
    return bool((m >> 14) & 1)


def move_piece(m: int) -> int:
    return (m >> 15) & 0x1F


def move_captured(m: int) -> int:
    return (m >> 20) & 0x1F


def piece_color(p: int) -> int:
    return p >> 4


def piece_type(p: int) -> int:
    return p & PIECE_TYPE_MASK


def make_piece(color: int, pt: int) -> int:
    return (color << 4) | pt


# Direction vectors (d_file_idx, d_rank)
# Note: Black moves UP (d_rank = -1), White moves DOWN (d_rank = +1)
_GOLD_DIRS_B = ((0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0), (0, 1))
_SILVER_DIRS_B = ((0, -1), (-1, -1), (1, -1), (-1, 1), (1, 1))
_KING_DIRS = ((0, -1), (-1, -1), (1, -1), (-1, 0), (1, 0), (0, 1), (-1, 1), (1, 1))
_BISHOP_SLIDE_DIRS = ((-1, -1), (1, -1), (-1, 1), (1, 1))
_ROOK_SLIDE_DIRS = ((0, -1), (0, 1), (-1, 0), (1, 0))
_ORTHO_STEP_DIRS = ((0, -1), (0, 1), (-1, 0), (1, 0))
_DIAG_STEP_DIRS = ((-1, -1), (1, -1), (-1, 1), (1, 1))


def _build_step_table(dirs_b: tuple[tuple[int, int], ...]) -> list[list[tuple[int, ...]]]:
    table: list[list[tuple[int, ...]]] = [[(), ] * NUM_SQ, [(), ] * NUM_SQ]
    for color in (BLACK, WHITE):
        sign = 1 if color == BLACK else -1
        for sq in range(NUM_SQ):
            f = sq % 9
            r = sq // 9
            dests = []
            for df, dr in dirs_b:
                nf = f + df * sign
                nr = r + dr * sign
                if 0 <= nf < 9 and 0 <= nr < 9:
                    dests.append(nr * 9 + nf)
            table[color][sq] = tuple(dests)
    return table


def _build_ray_table(dirs: tuple[tuple[int, int], ...]) -> list[tuple[tuple[int, ...], ...]]:
    table: list[tuple[tuple[int, ...], ...]] = []
    for sq in range(NUM_SQ):
        f = sq % 9
        r = sq // 9
        rays = []
        for df, dr in dirs:
            ray = []
            nf, nr = f + df, r + dr
            while 0 <= nf < 9 and 0 <= nr < 9:
                ray.append(nr * 9 + nf)
                nf += df
                nr += dr
            if ray:
                rays.append(tuple(ray))
        table.append(tuple(rays))
    return table


def _build_lance_ray_table() -> list[list[tuple[int, ...]]]:
    table: list[list[tuple[int, ...]]] = [[(), ] * NUM_SQ, [(), ] * NUM_SQ]
    for color in (BLACK, WHITE):
        dr = -1 if color == BLACK else 1
        for sq in range(NUM_SQ):
            f = sq % 9
            r = sq // 9
            ray = []
            nr = r + dr
            while 0 <= nr < 9:
                ray.append(nr * 9 + f)
                nr += dr
            table[color][sq] = tuple(ray)
    return table


# Precomputed destination tables
PAWN_STEPS = _build_step_table(((0, -1),))
KNIGHT_STEPS = _build_step_table(((-1, -2), (1, -2)))
SILVER_STEPS = _build_step_table(_SILVER_DIRS_B)
GOLD_STEPS = _build_step_table(_GOLD_DIRS_B)
KING_STEPS = _build_step_table(_KING_DIRS)
ORTHO_STEPS = _build_step_table(_ORTHO_STEP_DIRS)
DIAG_STEPS = _build_step_table(_DIAG_STEP_DIRS)

BISHOP_RAYS = _build_ray_table(_BISHOP_SLIDE_DIRS)
ROOK_RAYS = _build_ray_table(_ROOK_SLIDE_DIRS)
LANCE_RAYS = _build_lance_ray_table()

# Reverse attack lookup tables for fast is_square_attacked(sq, attacker_color)
# For a target square sq, if attacker of color c has a piece of type pt at src in ATTACKER_STEP[c][pt][sq],
# it attacks sq. (Since black moves -rank, an attacker below sq attacks sq.)
STEP_ATTACKERS_FROM = {
    PAWN: _build_step_table(((0, 1),)),
    KNIGHT: _build_step_table(((-1, 2), (1, 2))),
    SILVER: _build_step_table(((0, 1), (-1, 1), (1, 1), (-1, -1), (1, -1))),
    GOLD: _build_step_table(((0, 1), (-1, 1), (1, 1), (-1, 0), (1, 0), (0, -1))),
    KING: KING_STEPS,
}

# Maps piece_type -> step table for move generation
STEP_MOVES = {
    PAWN: PAWN_STEPS,
    KNIGHT: KNIGHT_STEPS,
    SILVER: SILVER_STEPS,
    GOLD: GOLD_STEPS,
    PRO_PAWN: GOLD_STEPS,
    PRO_LANCE: GOLD_STEPS,
    PRO_KNIGHT: GOLD_STEPS,
    PRO_SILVER: GOLD_STEPS,
    KING: KING_STEPS,
}

# Promotion zone check: table[color][rank]
IN_PROMO_ZONE = [
    [r <= 2 for r in range(9)],  # BLACK: ranks 0, 1, 2
    [r >= 6 for r in range(9)],  # WHITE: ranks 6, 7, 8
]

# Zobrist hash tables (deterministic seed)
_rng = random.Random(20260401)
ZOBRIST_TURN = _rng.getrandbits(64)
ZOBRIST_BOARD: list[list[int]] = [[0] * NUM_SQ for _ in range(32)]
for _p in range(1, 32):
    if _p in (15, 16):
        continue
    for _sq in range(NUM_SQ):
        ZOBRIST_BOARD[_p][_sq] = _rng.getrandbits(64)

# ZOBRIST_HAND[color][pt][count] for count 0..18
ZOBRIST_HAND: list[list[list[int]]] = [
    [[_rng.getrandbits(64) if _c > 0 else 0 for _c in range(19)] for _pt in range(8)]
    for _color in range(2)
]

# Standard material values (centipawns)
PIECE_VALUE = {
    EMPTY: 0,
    PAWN: 90,
    LANCE: 320,
    KNIGHT: 400,
    SILVER: 520,
    GOLD: 600,
    BISHOP: 850,
    ROOK: 980,
    KING: 15000,
    PRO_PAWN: 540,
    PRO_LANCE: 540,
    PRO_KNIGHT: 550,
    PRO_SILVER: 560,
    HORSE: 1080,
    DRAGON: 1220,
}
