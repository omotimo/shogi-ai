#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "nnue_halfkp.h"

/* ============================================================
 * Constants (identical encoding to shogi_ai/constants.py)
 * ============================================================ */
#define BLACK 0
#define WHITE 1

#define EMPTY 0
#define PAWN 1
#define LANCE 2
#define KNIGHT 3
#define SILVER 4
#define GOLD 5
#define BISHOP 6
#define ROOK 7
#define KING 8
#define PRO_PAWN 9
#define PRO_LANCE 10
#define PRO_KNIGHT 11
#define PRO_SILVER 12
#define HORSE 13
#define DRAGON 14

#define WHITE_FLAG 16
#define PIECE_TYPE_MASK 15
#define NUM_SQ 81
#define DROP_OFFSET 80
#define MOVE_NONE 0u

#define INF 32000
#define MATE_SCORE 30000
#define MATE_THRESHOLD 29000

#define TT_EXACT 0
#define TT_LOWER 1
#define TT_UPPER 2

#define MAX_PLY 128
#define MAX_HIST 1024
#define MAX_MOVES 600
#define MAX_THREADS 16

/* Move encoding (same bit layout as Python) */
static inline uint32_t encode_move(int from_sq, int to_sq, int promo, int piece, int cap) {
    return (uint32_t)(to_sq | (from_sq << 7) | (promo << 14) | (piece << 15) | (cap << 20));
}
static inline int move_to_sq(uint32_t m) { return (int)(m & 0x7Fu); }
static inline int move_from_sq(uint32_t m) { return (int)((m >> 7) & 0x7Fu); }
static inline int move_is_drop(uint32_t m) { return move_from_sq(m) >= 81; }
static inline int move_drop_pt(uint32_t m) { return move_from_sq(m) - DROP_OFFSET; }
static inline int move_is_promote(uint32_t m) { return (int)((m >> 14) & 1u); }
static inline int move_piece(uint32_t m) { return (int)((m >> 15) & 0x1Fu); }
static inline int move_captured(uint32_t m) { return (int)((m >> 20) & 0x1Fu); }

static inline int piece_type(int p) { return p & PIECE_TYPE_MASK; }
static inline int piece_color(int p) { return p >> 4; }
static inline int make_piece(int color, int pt) { return (color << 4) | pt; }

static const int PROMOTE_MAP[16] = {
    0, PRO_PAWN, PRO_LANCE, PRO_KNIGHT, PRO_SILVER, GOLD, HORSE, DRAGON, KING,
    PRO_PAWN, PRO_LANCE, PRO_KNIGHT, PRO_SILVER, HORSE, DRAGON, 0
};
static const int UNPROMOTE_MAP[16] = {
    0, PAWN, LANCE, KNIGHT, SILVER, GOLD, BISHOP, ROOK, KING,
    PAWN, LANCE, KNIGHT, SILVER, BISHOP, ROOK, 0
};
static const int CAN_PROMOTE[16] = {
    0, 1, 1, 1, 1, 0, 1, 1, 0,
    0, 0, 0, 0, 0, 0, 0
};

/* Base material values (centipawns) */
static const int PIECE_VALUE[16] = {
    0, 90, 320, 400, 520, 600, 850, 980, 15000,
    540, 540, 550, 560, 1100, 1250, 0
};
static const int HAND_VALUE[8] = {
    0, 108, 350, 435, 555, 630, 910, 1040
};

/* Tapered endgame bonuses (for pieces that become stronger/weaker in endgame) */
static const int EG_VALUE[16] = {
    0, 100, 300, 420, 540, 620, 820, 1020, 15000,
    600, 580, 580, 590, 1150, 1320, 0
};

/* Shogi capture swing value: PIECE_VALUE[pt] + HAND_VALUE[UNPROMOTE_MAP[pt]] */
static const int CAPTURE_VALUE[16] = {
    0,
    90 + 108,    /* PAWN */
    320 + 350,   /* LANCE */
    400 + 435,   /* KNIGHT */
    520 + 555,   /* SILVER */
    600 + 630,   /* GOLD */
    850 + 910,   /* BISHOP */
    980 + 1040,  /* ROOK */
    15000,       /* KING */
    540 + 108,   /* PRO_PAWN */
    540 + 350,   /* PRO_LANCE */
    550 + 435,   /* PRO_KNIGHT */
    560 + 555,   /* PRO_SILVER */
    1100 + 910,  /* HORSE */
    1250 + 1040, /* DRAGON */
    0
};

static const int PROMO_GAIN[16] = {
    0, 450, 220, 150, 40, 0, 250, 270, 0,
    0, 0, 0, 0, 0, 0, 0
};

/* ============================================================
 * Precomputed Geometry & Zobrist Tables
 * ============================================================ */
typedef struct {
    int count;
    int sq[8];
} StepList;

typedef struct {
    int count;
    int sq[8];
} Ray;

typedef struct {
    int count;
    Ray ray[4];
} RayList;

static StepList PAWN_STEPS[2][NUM_SQ];
static StepList KNIGHT_STEPS[2][NUM_SQ];
static StepList SILVER_STEPS[2][NUM_SQ];
static StepList GOLD_STEPS[2][NUM_SQ];
static StepList KING_STEPS[2][NUM_SQ];
static StepList ORTHO_STEPS[2][NUM_SQ];
static StepList DIAG_STEPS[2][NUM_SQ];

static StepList ATT_PAWN_FROM[2][NUM_SQ];
static StepList ATT_KNIGHT_FROM[2][NUM_SQ];
static StepList ATT_SILVER_FROM[2][NUM_SQ];
static StepList ATT_GOLD_FROM[2][NUM_SQ];

static RayList BISHOP_RAYS[NUM_SQ];
static RayList ROOK_RAYS[NUM_SQ];
static Ray LANCE_RAYS[2][NUM_SQ];

static int IN_PROMO_ZONE[2][9];
static int FLIP_SQ[NUM_SQ];

static uint64_t ZOBRIST_TURN;
static uint64_t ZOBRIST_BOARD[32][NUM_SQ];
static uint64_t ZOBRIST_HAND[2][8][19];

static int LMR_TABLE[64][64];
static int BOARD_SCORE_MG[32][NUM_SQ];
static int BOARD_SCORE_EG[32][NUM_SQ];

static int DIST_CHEBY[NUM_SQ][NUM_SQ];

static uint64_t xorshift64_state = 0x202604019E3779B9ULL;
static uint64_t next_rand64(void) {
    uint64_t x = xorshift64_state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    xorshift64_state = x;
    return x;
}

static void build_step(StepList table[2][NUM_SQ], const int (*dirs)[2], int ndirs) {
    for (int color = 0; color < 2; color++) {
        int sign = (color == BLACK) ? 1 : -1;
        for (int sq = 0; sq < NUM_SQ; sq++) {
            int f = sq % 9, r = sq / 9;
            int cnt = 0;
            for (int d = 0; d < ndirs; d++) {
                int nf = f + dirs[d][0] * sign;
                int nr = r + dirs[d][1] * sign;
                if (nf >= 0 && nf < 9 && nr >= 0 && nr < 9) {
                    table[color][sq].sq[cnt++] = nr * 9 + nf;
                }
            }
            table[color][sq].count = cnt;
        }
    }
}

static void build_rays(RayList table[NUM_SQ], const int (*dirs)[2], int ndirs) {
    for (int sq = 0; sq < NUM_SQ; sq++) {
        int f = sq % 9, r = sq / 9;
        int rcnt = 0;
        for (int d = 0; d < ndirs; d++) {
            int nf = f + dirs[d][0];
            int nr = r + dirs[d][1];
            int scnt = 0;
            while (nf >= 0 && nf < 9 && nr >= 0 && nr < 9) {
                table[sq].ray[rcnt].sq[scnt++] = nr * 9 + nf;
                nf += dirs[d][0];
                nr += dirs[d][1];
            }
            if (scnt > 0) {
                table[sq].ray[rcnt].count = scnt;
                rcnt++;
            }
        }
        table[sq].count = rcnt;
    }
}

static void init_tables(void) {
    static const int pawn_d[1][2] = {{0, -1}};
    static const int knight_d[2][2] = {{-1, -2}, {1, -2}};
    static const int silver_d[5][2] = {{0, -1}, {-1, -1}, {1, -1}, {-1, 1}, {1, 1}};
    static const int gold_d[6][2] = {{0, -1}, {-1, -1}, {1, -1}, {-1, 0}, {1, 0}, {0, 1}};
    static const int king_d[8][2] = {{0, -1}, {-1, -1}, {1, -1}, {-1, 0}, {1, 0}, {0, 1}, {-1, 1}, {1, 1}};
    static const int ortho_d[4][2] = {{0, -1}, {0, 1}, {-1, 0}, {1, 0}};
    static const int diag_d[4][2] = {{-1, -1}, {1, -1}, {-1, 1}, {1, 1}};

    static const int att_pawn_d[1][2] = {{0, 1}};
    static const int att_knight_d[2][2] = {{-1, 2}, {1, 2}};
    static const int att_silver_d[5][2] = {{0, 1}, {-1, 1}, {1, 1}, {-1, -1}, {1, -1}};
    static const int att_gold_d[6][2] = {{0, 1}, {-1, 1}, {1, 1}, {-1, 0}, {1, 0}, {0, -1}};

    build_step(PAWN_STEPS, pawn_d, 1);
    build_step(KNIGHT_STEPS, knight_d, 2);
    build_step(SILVER_STEPS, silver_d, 5);
    build_step(GOLD_STEPS, gold_d, 6);
    build_step(KING_STEPS, king_d, 8);
    build_step(ORTHO_STEPS, ortho_d, 4);
    build_step(DIAG_STEPS, diag_d, 4);

    build_step(ATT_PAWN_FROM, att_pawn_d, 1);
    build_step(ATT_KNIGHT_FROM, att_knight_d, 2);
    build_step(ATT_SILVER_FROM, att_silver_d, 5);
    build_step(ATT_GOLD_FROM, att_gold_d, 6);

    build_rays(BISHOP_RAYS, diag_d, 4);
    build_rays(ROOK_RAYS, ortho_d, 4);

    for (int color = 0; color < 2; color++) {
        int dr = (color == BLACK) ? -1 : 1;
        for (int sq = 0; sq < NUM_SQ; sq++) {
            int f = sq % 9, r = sq / 9;
            int cnt = 0;
            int nr = r + dr;
            while (nr >= 0 && nr < 9) {
                LANCE_RAYS[color][sq].sq[cnt++] = nr * 9 + f;
                nr += dr;
            }
            LANCE_RAYS[color][sq].count = cnt;
        }
    }

    for (int r = 0; r < 9; r++) {
        IN_PROMO_ZONE[BLACK][r] = (r <= 2);
        IN_PROMO_ZONE[WHITE][r] = (r >= 6);
    }
    for (int sq = 0; sq < NUM_SQ; sq++) {
        FLIP_SQ[sq] = 80 - sq;
        int f1 = sq % 9, r1 = sq / 9;
        for (int sq2 = 0; sq2 < NUM_SQ; sq2++) {
            int df = abs(f1 - (sq2 % 9));
            int dr = abs(r1 - (sq2 / 9));
            DIST_CHEBY[sq][sq2] = (df > dr) ? df : dr;
        }
    }

    /* Zobrist */
    ZOBRIST_TURN = next_rand64();
    for (int p = 1; p < 32; p++) {
        if (p == 15 || p == 16) continue;
        for (int sq = 0; sq < NUM_SQ; sq++) {
            ZOBRIST_BOARD[p][sq] = next_rand64();
        }
    }
    for (int c = 0; c < 2; c++) {
        for (int pt = 1; pt < 8; pt++) {
            ZOBRIST_HAND[c][pt][0] = 0ULL;
            for (int cnt = 1; cnt < 19; cnt++) {
                ZOBRIST_HAND[c][pt][cnt] = next_rand64();
            }
        }
    }

    /* LMR table */
    for (int d = 0; d < 64; d++) {
        for (int m = 0; m < 64; m++) {
            if (d >= 3 && m >= 2) {
                LMR_TABLE[d][m] = (int)(0.75 + log((double)d) * log((double)m) / 2.25);
            } else {
                LMR_TABLE[d][m] = 0;
            }
        }
    }

    /* Tapered Piece-Square Tables (Black perspective) */
    for (int sq = 0; sq < NUM_SQ; sq++) {
        int r = sq / 9;
        int f = sq % 9;
        int cdist = abs(f - 4);
        int adv = 8 - r;

        int pst_mg[15] = {0};
        int pst_eg[15] = {0};

        pst_mg[PAWN] = adv * 6 + (2 - (cdist < 2 ? cdist : 2)) * 3 + (r == 0 ? -40 : 0);
        pst_eg[PAWN] = adv * 10 + (r == 0 ? -40 : 0);

        pst_mg[LANCE] = adv * 3 + (r == 8 ? 6 : 0);
        pst_eg[LANCE] = adv * 5;

        pst_mg[KNIGHT] = (4 - cdist) * 8 + ((r >= 2 && r <= 6) ? adv * 6 : -12);
        pst_eg[KNIGHT] = (4 - cdist) * 6 + ((r >= 2 && r <= 5) ? adv * 7 : -10);

        pst_mg[SILVER] = adv * 6 + (4 - cdist) * 7 + ((r >= 6 && r <= 7 && (f == 1 || f == 2 || f == 6 || f == 7)) ? 14 : 0);
        pst_eg[SILVER] = adv * 8 + (4 - cdist) * 5;

        pst_mg[GOLD] = (4 - cdist) * 5 + ((r >= 6 && r <= 8) ? 16 : adv * 4);
        pst_eg[GOLD] = (4 - cdist) * 4 + adv * 6;

        pst_mg[BISHOP] = (4 - cdist) * 9 + (4 - abs(r - 4)) * 7;
        pst_eg[BISHOP] = (4 - cdist) * 7 + (4 - abs(r - 4)) * 5;

        pst_mg[ROOK] = (4 - cdist) * 4 + (r <= 2 ? 22 : adv * 3);
        pst_eg[ROOK] = (4 - cdist) * 4 + (r <= 2 ? 28 : adv * 4);

        pst_mg[PRO_PAWN] = adv * 11 + (4 - cdist) * 6;
        pst_eg[PRO_PAWN] = adv * 14 + (4 - cdist) * 5;
        pst_mg[PRO_LANCE] = adv * 9 + (4 - cdist) * 5;
        pst_eg[PRO_LANCE] = adv * 11 + (4 - cdist) * 5;
        pst_mg[PRO_KNIGHT] = adv * 9 + (4 - cdist) * 5;
        pst_eg[PRO_KNIGHT] = adv * 11 + (4 - cdist) * 5;
        pst_mg[PRO_SILVER] = adv * 9 + (4 - cdist) * 5;
        pst_eg[PRO_SILVER] = adv * 11 + (4 - cdist) * 5;

        pst_mg[HORSE] = (4 - cdist) * 11 + (4 - abs(r - 4)) * 8 + (r <= 2 ? 18 : 0);
        pst_eg[HORSE] = (4 - cdist) * 9 + (4 - abs(r - 4)) * 7 + (r <= 2 ? 22 : 0);
        pst_mg[DRAGON] = (4 - cdist) * 8 + (r <= 2 ? 28 : adv * 5);
        pst_eg[DRAGON] = (4 - cdist) * 8 + (r <= 2 ? 32 : adv * 6);

        int k_file = (f == 1 || f == 2 || f == 6 || f == 7) ? 24 : ((f == 0 || f == 8) ? 10 : -14);
        int k_rank = (r == 7) ? 26 : ((r == 8) ? 20 : ((r == 6) ? 2 : -18));
        pst_mg[KING] = k_file + k_rank;
        pst_eg[KING] = ((r >= 5 && r <= 7) ? 10 : -6) + (4 - cdist) * 2;

        for (int pt = 1; pt <= 14; pt++) {
            int mg = PIECE_VALUE[pt] + pst_mg[pt];
            int eg = EG_VALUE[pt] + pst_eg[pt];
            BOARD_SCORE_MG[pt][sq] = mg;
            BOARD_SCORE_EG[pt][sq] = eg;
            BOARD_SCORE_MG[WHITE_FLAG | pt][FLIP_SQ[sq]] = -mg;
            BOARD_SCORE_EG[WHITE_FLAG | pt][FLIP_SQ[sq]] = -eg;
        }
    }
}

/* ============================================================
 * Board & Move Operations
 * ============================================================ */
typedef struct {
    uint32_t move;
    uint64_t prev_hash;
    int prev_material;
    int8_t old_ksq_b;
    int8_t old_ksq_w;
    int8_t cap_hand_pt;
    int8_t old_cap_cnt;
} UndoEntry;

typedef struct {
    int8_t pieces[NUM_SQ];
    int8_t hands[2][8];
    int turn;
    int king_sq[2];
    uint64_t bb_lo[2]; /* squares 0..63 */
    uint64_t bb_hi[2]; /* squares 64..80 (bits 0..16) */
    int material;
    uint64_t hash;
    int ply;

    int hist_len;
    UndoEntry undo[MAX_HIST];
    uint64_t hash_hist[MAX_HIST];
    int8_t check_hist[MAX_HIST];
    NNUEState *nnue;
} Board;

static inline void bb_set(Board *b, int c, int sq) {
    if (sq < 64) b->bb_lo[c] |= (1ULL << sq);
    else b->bb_hi[c] |= (1ULL << (sq - 64));
}

static inline void bb_clr(Board *b, int c, int sq) {
    if (sq < 64) b->bb_lo[c] &= ~(1ULL << sq);
    else b->bb_hi[c] &= ~(1ULL << (sq - 64));
}

static uint64_t compute_full_hash(const Board *b) {
    uint64_t h = 0ULL;
    for (int sq = 0; sq < NUM_SQ; sq++) {
        int p = b->pieces[sq];
        if (p) h ^= ZOBRIST_BOARD[p][sq];
    }
    for (int c = 0; c < 2; c++) {
        for (int pt = 1; pt < 8; pt++) {
            int cnt = b->hands[c][pt];
            if (cnt > 0 && cnt < 19) h ^= ZOBRIST_HAND[c][pt][cnt];
        }
    }
    if (b->turn == WHITE) h ^= ZOBRIST_TURN;
    return h;
}

static const uint32_t ATK_GOLD_MASK[2] = {
    (1u << GOLD) | (1u << PRO_PAWN) | (1u << PRO_LANCE) | (1u << PRO_KNIGHT) | (1u << PRO_SILVER),
    (1u << (WHITE_FLAG | GOLD)) | (1u << (WHITE_FLAG | PRO_PAWN)) | (1u << (WHITE_FLAG | PRO_LANCE)) |
    (1u << (WHITE_FLAG | PRO_KNIGHT)) | (1u << (WHITE_FLAG | PRO_SILVER))
};
static const uint32_t ATK_KING_MASK[2] = {
    (1u << KING) | (1u << HORSE) | (1u << DRAGON),
    (1u << (WHITE_FLAG | KING)) | (1u << (WHITE_FLAG | HORSE)) | (1u << (WHITE_FLAG | DRAGON))
};
static const uint32_t ATK_BISHOP_MASK[2] = {
    (1u << BISHOP) | (1u << HORSE),
    (1u << (WHITE_FLAG | BISHOP)) | (1u << (WHITE_FLAG | HORSE))
};
static const uint32_t ATK_ROOK_MASK[2] = {
    (1u << ROOK) | (1u << DRAGON),
    (1u << (WHITE_FLAG | ROOK)) | (1u << (WHITE_FLAG | DRAGON))
};

static int is_square_attacked(const Board *b, int sq, int attacker) {
    const int8_t *pieces = b->pieces;
    int flag = (attacker == WHITE) ? WHITE_FLAG : 0;

    int p_pawn = flag | PAWN;
    const StepList *sl = &ATT_PAWN_FROM[attacker][sq];
    for (int i = 0; i < sl->count; i++) {
        if (pieces[sl->sq[i]] == p_pawn) return 1;
    }

    int p_knight = flag | KNIGHT;
    sl = &ATT_KNIGHT_FROM[attacker][sq];
    for (int i = 0; i < sl->count; i++) {
        if (pieces[sl->sq[i]] == p_knight) return 1;
    }

    int p_silver = flag | SILVER;
    sl = &ATT_SILVER_FROM[attacker][sq];
    for (int i = 0; i < sl->count; i++) {
        if (pieces[sl->sq[i]] == p_silver) return 1;
    }

    const uint32_t gold_mask = ATK_GOLD_MASK[attacker];
    sl = &ATT_GOLD_FROM[attacker][sq];
    for (int i = 0; i < sl->count; i++) {
        int p = (unsigned char)pieces[sl->sq[i]];
        if (p && ((gold_mask >> p) & 1u)) return 1;
    }

    const uint32_t king_mask = ATK_KING_MASK[attacker];
    sl = &KING_STEPS[attacker][sq];
    for (int i = 0; i < sl->count; i++) {
        int p = (unsigned char)pieces[sl->sq[i]];
        if (p && ((king_mask >> p) & 1u)) return 1;
    }

    const uint32_t bishop_mask = ATK_BISHOP_MASK[attacker];
    const RayList *rl = &BISHOP_RAYS[sq];
    for (int r = 0; r < rl->count; r++) {
        const Ray *ray = &rl->ray[r];
        for (int i = 0; i < ray->count; i++) {
            int p = (unsigned char)pieces[ray->sq[i]];
            if (p) {
                if ((bishop_mask >> p) & 1u) return 1;
                break;
            }
        }
    }

    const uint32_t rook_mask = ATK_ROOK_MASK[attacker];
    rl = &ROOK_RAYS[sq];
    for (int r = 0; r < rl->count; r++) {
        const Ray *ray = &rl->ray[r];
        for (int i = 0; i < ray->count; i++) {
            int p = (unsigned char)pieces[ray->sq[i]];
            if (p) {
                if ((rook_mask >> p) & 1u) return 1;
                break;
            }
        }
    }

    int p_lance = flag | LANCE;
    int defender = attacker ^ 1;
    const Ray *lray = &LANCE_RAYS[defender][sq];
    for (int i = 0; i < lray->count; i++) {
        int p = pieces[lray->sq[i]];
        if (p) {
            if (p == p_lance) return 1;
            break;
        }
    }
    return 0;
}

static inline int is_in_check(const Board *b, int color) {
    int ksq = b->king_sq[color];
    if (ksq < 0) return 0;
    return is_square_attacked(b, ksq, color ^ 1);
}

static void make_move(Board *b, uint32_t m) {
    int color = b->turn;
    int opp = color ^ 1;
    int from_sq = move_from_sq(m);
    int to_sq = move_to_sq(m);
    int promo = move_is_promote(m);
    int p = move_piece(m);
    int cap = move_captured(m);

    UndoEntry *u = &b->undo[b->hist_len];
    u->move = m;
    u->prev_hash = b->hash;
    u->prev_material = b->material;
    u->old_ksq_b = (int8_t)b->king_sq[0];
    u->old_ksq_w = (int8_t)b->king_sq[1];
    u->cap_hand_pt = 0;
    u->old_cap_cnt = 0;

    uint64_t h = b->hash;
    int is_drop = (from_sq >= 81);
    int placed = p;
    int old_drop_cnt = 0;
    int sign = (color == BLACK) ? 1 : -1;

    if (is_drop) {
        int pt = from_sq - DROP_OFFSET;
        old_drop_cnt = b->hands[color][pt];
        b->hands[color][pt] = (int8_t)(old_drop_cnt - 1);
        h ^= ZOBRIST_HAND[color][pt][old_drop_cnt] ^ ZOBRIST_HAND[color][pt][old_drop_cnt - 1];
        b->pieces[to_sq] = (int8_t)p;
        bb_set(b, color, to_sq);
        h ^= ZOBRIST_BOARD[p][to_sq];
        b->material += sign * (PIECE_VALUE[pt] - HAND_VALUE[pt]);
    } else {
        b->pieces[from_sq] = EMPTY;
        bb_clr(b, color, from_sq);
        h ^= ZOBRIST_BOARD[p][from_sq];
        if (cap) {
            bb_clr(b, opp, to_sq);
            h ^= ZOBRIST_BOARD[cap][to_sq];
            int cpt = UNPROMOTE_MAP[cap & PIECE_TYPE_MASK];
            int old_cnt = b->hands[color][cpt];
            b->hands[color][cpt] = (int8_t)(old_cnt + 1);
            h ^= ZOBRIST_HAND[color][cpt][old_cnt] ^ ZOBRIST_HAND[color][cpt][old_cnt + 1];
            u->cap_hand_pt = (int8_t)cpt;
            u->old_cap_cnt = (int8_t)old_cnt;
            b->material += sign * (PIECE_VALUE[cap & PIECE_TYPE_MASK] + HAND_VALUE[cpt]);
        }
        placed = promo ? make_piece(color, PROMOTE_MAP[p & PIECE_TYPE_MASK]) : p;
        b->pieces[to_sq] = (int8_t)placed;
        bb_set(b, color, to_sq);
        h ^= ZOBRIST_BOARD[placed][to_sq];
        if (promo) {
            b->material += sign * (PIECE_VALUE[placed & PIECE_TYPE_MASK] - PIECE_VALUE[p & PIECE_TYPE_MASK]);
        }
        if ((p & PIECE_TYPE_MASK) == KING) {
            b->king_sq[color] = to_sq;
        }
    }

    h ^= ZOBRIST_TURN;
    b->turn = opp;
    b->hash = h;
    b->ply++;
    b->hist_len++;
    b->hash_hist[b->hist_len] = h;
    b->check_hist[b->hist_len] = (int8_t)is_in_check(b, opp);

    if (b->nnue && g_nnue_loaded) {
        nnue_push_move(
            b->nnue,
            b->king_sq,
            color,
            is_drop,
            from_sq,
            to_sq,
            p,
            placed,
            cap,
            u->cap_hand_pt,
            u->old_cap_cnt,
            old_drop_cnt
        );
    }
}

static void unmake_move(Board *b) {
    if (b->nnue && g_nnue_loaded) {
        nnue_pop_move(b->nnue);
    }
    b->hist_len--;
    const UndoEntry *u = &b->undo[b->hist_len];
    uint32_t m = u->move;
    int color = b->turn ^ 1;
    b->turn = color;
    b->ply--;

    int from_sq = move_from_sq(m);
    int to_sq = move_to_sq(m);
    int p = move_piece(m);
    int cap = move_captured(m);

    if (from_sq >= 81) {
        int pt = from_sq - DROP_OFFSET;
        b->pieces[to_sq] = EMPTY;
        bb_clr(b, color, to_sq);
        b->hands[color][pt]++;
    } else {
        b->pieces[from_sq] = (int8_t)p;
        b->pieces[to_sq] = (int8_t)cap;
        bb_clr(b, color, to_sq);
        bb_set(b, color, from_sq);
        if (cap) {
            bb_set(b, color ^ 1, to_sq);
            b->hands[color][u->cap_hand_pt] = u->old_cap_cnt;
        }
    }

    b->king_sq[0] = u->old_ksq_b;
    b->king_sq[1] = u->old_ksq_w;
    b->material = u->prev_material;
    b->hash = u->prev_hash;
}

static void make_null_move(Board *b) {
    UndoEntry *u = &b->undo[b->hist_len];
    u->move = MOVE_NONE;
    u->prev_hash = b->hash;
    b->turn ^= 1;
    b->hash ^= ZOBRIST_TURN;
    b->ply++;
    b->hist_len++;
    b->hash_hist[b->hist_len] = b->hash;
    b->check_hist[b->hist_len] = 0;
}

static void unmake_null_move(Board *b) {
    b->hist_len--;
    b->turn ^= 1;
    b->hash = b->undo[b->hist_len].prev_hash;
    b->ply--;
}

static inline void emit_board_move(
    uint32_t *moves, int *count, int color, int from_sq, int to_sq,
    int p, int pt, int cap, int captures_only
) {
    int to_r = to_sq / 9;
    int from_r = from_sq / 9;
    int can_promo = CAN_PROMOTE[pt] && (IN_PROMO_ZONE[color][to_r] || IN_PROMO_ZONE[color][from_r]);

    if (can_promo) {
        int must_promo = 0;
        if (color == BLACK) {
            if ((pt == PAWN || pt == LANCE) && to_r == 0) must_promo = 1;
            else if (pt == KNIGHT && to_r <= 1) must_promo = 1;
        } else {
            if ((pt == PAWN || pt == LANCE) && to_r == 8) must_promo = 1;
            else if (pt == KNIGHT && to_r >= 7) must_promo = 1;
        }
        moves[(*count)++] = encode_move(from_sq, to_sq, 1, p, cap);
        if (!must_promo && (!captures_only || cap)) {
            moves[(*count)++] = encode_move(from_sq, to_sq, 0, p, cap);
        }
    } else {
        if (!captures_only || cap) {
            moves[(*count)++] = encode_move(from_sq, to_sq, 0, p, cap);
        }
    }
}

static inline void gen_piece_moves(
    const int8_t *pieces, uint32_t *moves, int *count,
    int color, int opp_flag, int sq, int p, int captures_only
) {
    int pt = p & PIECE_TYPE_MASK;
    const StepList *sl = NULL;
    switch (pt) {
        case PAWN: sl = &PAWN_STEPS[color][sq]; break;
        case KNIGHT: sl = &KNIGHT_STEPS[color][sq]; break;
        case SILVER: sl = &SILVER_STEPS[color][sq]; break;
        case GOLD:
        case PRO_PAWN:
        case PRO_LANCE:
        case PRO_KNIGHT:
        case PRO_SILVER:
            sl = &GOLD_STEPS[color][sq]; break;
        case KING: sl = &KING_STEPS[color][sq]; break;
        default: break;
    }

    if (sl != NULL) {
        for (int i = 0; i < sl->count; i++) {
            int to_sq = sl->sq[i];
            int tp = pieces[to_sq];
            if (tp == EMPTY || (tp & WHITE_FLAG) == opp_flag) {
                emit_board_move(moves, count, color, sq, to_sq, p, pt, tp, captures_only);
            }
        }
    } else if (pt == LANCE) {
        const Ray *ray = &LANCE_RAYS[color][sq];
        for (int i = 0; i < ray->count; i++) {
            int to_sq = ray->sq[i];
            int tp = pieces[to_sq];
            if (tp == EMPTY) {
                emit_board_move(moves, count, color, sq, to_sq, p, pt, EMPTY, captures_only);
            } else {
                if ((tp & WHITE_FLAG) == opp_flag) {
                    emit_board_move(moves, count, color, sq, to_sq, p, pt, tp, captures_only);
                }
                break;
            }
        }
    } else if (pt == BISHOP || pt == HORSE) {
        const RayList *rl = &BISHOP_RAYS[sq];
        for (int r = 0; r < rl->count; r++) {
            const Ray *ray = &rl->ray[r];
            for (int i = 0; i < ray->count; i++) {
                int to_sq = ray->sq[i];
                int tp = pieces[to_sq];
                if (tp == EMPTY) {
                    emit_board_move(moves, count, color, sq, to_sq, p, pt, EMPTY, captures_only);
                } else {
                    if ((tp & WHITE_FLAG) == opp_flag) {
                        emit_board_move(moves, count, color, sq, to_sq, p, pt, tp, captures_only);
                    }
                    break;
                }
            }
        }
        if (pt == HORSE) {
            const StepList *os = &ORTHO_STEPS[color][sq];
            for (int i = 0; i < os->count; i++) {
                int to_sq = os->sq[i];
                int tp = pieces[to_sq];
                if (tp == EMPTY || (tp & WHITE_FLAG) == opp_flag) {
                    if (!captures_only || tp) {
                        moves[(*count)++] = encode_move(sq, to_sq, 0, p, tp);
                    }
                }
            }
        }
    } else if (pt == ROOK || pt == DRAGON) {
        const RayList *rl = &ROOK_RAYS[sq];
        for (int r = 0; r < rl->count; r++) {
            const Ray *ray = &rl->ray[r];
            for (int i = 0; i < ray->count; i++) {
                int to_sq = ray->sq[i];
                int tp = pieces[to_sq];
                if (tp == EMPTY) {
                    emit_board_move(moves, count, color, sq, to_sq, p, pt, EMPTY, captures_only);
                } else {
                    if ((tp & WHITE_FLAG) == opp_flag) {
                        emit_board_move(moves, count, color, sq, to_sq, p, pt, tp, captures_only);
                    }
                    break;
                }
            }
        }
        if (pt == DRAGON) {
            const StepList *ds = &DIAG_STEPS[color][sq];
            for (int i = 0; i < ds->count; i++) {
                int to_sq = ds->sq[i];
                int tp = pieces[to_sq];
                if (tp == EMPTY || (tp & WHITE_FLAG) == opp_flag) {
                    if (!captures_only || tp) {
                        moves[(*count)++] = encode_move(sq, to_sq, 0, p, tp);
                    }
                }
            }
        }
    }
}

static int gen_pseudo_legal(const Board *b, uint32_t *moves, int captures_only) {
    int count = 0;
    const int8_t *pieces = b->pieces;
    int color = b->turn;
    int my_flag = (color == WHITE) ? WHITE_FLAG : 0;
    int opp_flag = (color == WHITE) ? 0 : WHITE_FLAG;
    int my_pawn = my_flag | PAWN;
    uint16_t pawn_file_mask = 0;

    uint64_t x = b->bb_lo[color];
    while (x) {
        int sq = __builtin_ctzll(x);
        x &= x - 1;
        int p = pieces[sq];
        if (p == my_pawn) pawn_file_mask |= (uint16_t)(1u << (sq % 9));
        gen_piece_moves(pieces, moves, &count, color, opp_flag, sq, p, captures_only);
    }
    x = b->bb_hi[color];
    while (x) {
        int sq = 64 + __builtin_ctzll(x);
        x &= x - 1;
        int p = pieces[sq];
        if (p == my_pawn) pawn_file_mask |= (uint16_t)(1u << (sq % 9));
        gen_piece_moves(pieces, moves, &count, color, opp_flag, sq, p, captures_only);
    }

    if (!captures_only) {
        uint64_t empty_lo = ~(b->bb_lo[0] | b->bb_lo[1]);
        uint64_t empty_hi = ~(b->bb_hi[0] | b->bb_hi[1]) & 0x1FFFFULL;
        if (empty_lo | empty_hi) {
            const int8_t *hand = b->hands[color];
            for (int pt = PAWN; pt <= ROOK; pt++) {
                if (hand[pt] <= 0) continue;
                int p = my_flag | pt;
                int drop_from = DROP_OFFSET + pt;
                uint64_t elo = empty_lo;
                uint64_t ehi = empty_hi;
                if (pt == PAWN || pt == LANCE) {
                    if (color == BLACK) elo &= ~0x1FFULL;
                    else ehi &= ~0x1FF00ULL;
                } else if (pt == KNIGHT) {
                    if (color == BLACK) elo &= ~0x3FFFFULL;
                    else { elo &= ~(1ULL << 63); ehi &= ~0x1FFFFULL; }
                }
                if (pt == PAWN) {
                    while (elo) {
                        int to_sq = __builtin_ctzll(elo);
                        elo &= elo - 1;
                        if (pawn_file_mask & (1u << (to_sq % 9))) continue;
                        moves[count++] = encode_move(drop_from, to_sq, 0, p, EMPTY);
                    }
                    while (ehi) {
                        int to_sq = 64 + __builtin_ctzll(ehi);
                        ehi &= ehi - 1;
                        if (pawn_file_mask & (1u << (to_sq % 9))) continue;
                        moves[count++] = encode_move(drop_from, to_sq, 0, p, EMPTY);
                    }
                } else {
                    while (elo) {
                        int to_sq = __builtin_ctzll(elo);
                        elo &= elo - 1;
                        moves[count++] = encode_move(drop_from, to_sq, 0, p, EMPTY);
                    }
                    while (ehi) {
                        int to_sq = 64 + __builtin_ctzll(ehi);
                        ehi &= ehi - 1;
                        moves[count++] = encode_move(drop_from, to_sq, 0, p, EMPTY);
                    }
                }
            }
        }
    }
    return count;
}

static inline void make_move_legality(Board *b, uint32_t m, int *cap_hand_pt, int *old_cap_cnt) {
    int color = b->turn;
    int from_sq = move_from_sq(m);
    int to_sq = move_to_sq(m);
    int promo = move_is_promote(m);
    int p = move_piece(m);
    int cap = move_captured(m);

    if (from_sq >= 81) {
        int pt = from_sq - DROP_OFFSET;
        b->hands[color][pt]--;
        b->pieces[to_sq] = (int8_t)p;
        bb_set(b, color, to_sq);
    } else {
        b->pieces[from_sq] = EMPTY;
        bb_clr(b, color, from_sq);
        if (cap) {
            bb_clr(b, color ^ 1, to_sq);
            int cpt = UNPROMOTE_MAP[cap & PIECE_TYPE_MASK];
            *cap_hand_pt = cpt;
            *old_cap_cnt = b->hands[color][cpt];
            b->hands[color][cpt]++;
        }
        b->pieces[to_sq] = (int8_t)(promo ? make_piece(color, PROMOTE_MAP[p & PIECE_TYPE_MASK]) : p);
        bb_set(b, color, to_sq);
        if ((p & PIECE_TYPE_MASK) == KING) {
            b->king_sq[color] = to_sq;
        }
    }
    b->turn = color ^ 1;
}

static inline void unmake_move_legality(Board *b, uint32_t m, int old_ksq_b, int old_ksq_w, int cap_hand_pt, int old_cap_cnt) {
    int color = b->turn ^ 1;
    b->turn = color;
    int from_sq = move_from_sq(m);
    int to_sq = move_to_sq(m);
    int p = move_piece(m);
    int cap = move_captured(m);

    if (from_sq >= 81) {
        b->pieces[to_sq] = EMPTY;
        bb_clr(b, color, to_sq);
        b->hands[color][from_sq - DROP_OFFSET]++;
    } else {
        b->pieces[from_sq] = (int8_t)p;
        b->pieces[to_sq] = (int8_t)cap;
        bb_clr(b, color, to_sq);
        bb_set(b, color, from_sq);
        if (cap) {
            bb_set(b, color ^ 1, to_sq);
            b->hands[color][cap_hand_pt] = (int8_t)old_cap_cnt;
        }
    }
    b->king_sq[0] = old_ksq_b;
    b->king_sq[1] = old_ksq_w;
}

static inline int is_aligned_with(int sq, int ksq) {
    if (ksq < 0) return 0;
    int df = (sq % 9) - (ksq % 9);
    int dr = (sq / 9) - (ksq / 9);
    return (df == 0 || dr == 0 || df == dr || df == -dr);
}

static int has_legal_move(Board *b) {
    uint32_t pseudo[MAX_MOVES];
    int n = gen_pseudo_legal(b, pseudo, 0);
    int color = b->turn;
    int opp = color ^ 1;
    int my_ksq = b->king_sq[color];
    int opp_ksq = b->king_sq[opp];
    int in_chk = is_in_check(b, color);
    int old_kb = b->king_sq[0], old_kw = b->king_sq[1];

    for (int i = 0; i < n; i++) {
        uint32_t m = pseudo[i];
        int from_sq = move_from_sq(m);
        int is_drop = (from_sq >= 81);
        int is_pdrop = is_drop && (from_sq - DROP_OFFSET == PAWN);
        int to_sq = move_to_sq(m);
        int pdrop_front = is_pdrop && opp_ksq >= 0 &&
            ((color == BLACK && to_sq == opp_ksq + 9) || (color == WHITE && to_sq == opp_ksq - 9));

        if (!in_chk) {
            if (is_drop) {
                if (!pdrop_front) return 1;
            } else if (from_sq != my_ksq && !is_aligned_with(from_sq, my_ksq)) {
                return 1;
            }
        }

        int chp = 0, occ = 0;
        make_move_legality(b, m, &chp, &occ);
        int illegal = is_in_check(b, color);
        if (!illegal && pdrop_front) {
            if (!has_legal_move(b)) illegal = 1;
        }
        unmake_move_legality(b, m, old_kb, old_kw, chp, occ);
        if (!illegal) return 1;
    }
    return 0;
}

static int gen_legal_moves(Board *b, uint32_t *out_moves, int captures_only) {
    uint32_t pseudo[MAX_MOVES];
    int n = gen_pseudo_legal(b, pseudo, captures_only);
    int legal_cnt = 0;
    int color = b->turn;
    int opp = color ^ 1;
    int my_ksq = b->king_sq[color];
    int opp_ksq = b->king_sq[opp];
    int in_chk = b->check_hist[b->hist_len];
    int old_kb = b->king_sq[0], old_kw = b->king_sq[1];

    for (int i = 0; i < n; i++) {
        uint32_t m = pseudo[i];
        int from_sq = move_from_sq(m);
        int is_drop = (from_sq >= 81);
        int is_pdrop = is_drop && (from_sq - DROP_OFFSET == PAWN);
        int to_sq = move_to_sq(m);
        int pdrop_front = is_pdrop && opp_ksq >= 0 &&
            ((color == BLACK && to_sq == opp_ksq + 9) || (color == WHITE && to_sq == opp_ksq - 9));

        if (!in_chk) {
            if (is_drop) {
                if (!pdrop_front) {
                    out_moves[legal_cnt++] = m;
                    continue;
                }
            } else if (from_sq != my_ksq && !is_aligned_with(from_sq, my_ksq)) {
                out_moves[legal_cnt++] = m;
                continue;
            }
        }

        int chp = 0, occ = 0;
        make_move_legality(b, m, &chp, &occ);
        if (!is_in_check(b, color)) {
            int uchifuzume = 0;
            if (pdrop_front) {
                if (!has_legal_move(b)) uchifuzume = 1;
            }
            if (!uchifuzume) {
                out_moves[legal_cnt++] = m;
            }
        }
        unmake_move_legality(b, m, old_kb, old_kw, chp, occ);
    }
    return legal_cnt;
}

static int is_sennichite(const Board *b) {
    int n = b->hist_len + 1;
    if (n < 13) return 0;
    uint64_t cur_h = b->hash;
    int count = 1;
    int first_idx = b->hist_len;
    for (int i = b->hist_len - 2; i >= 0; i -= 2) {
        if (b->hash_hist[i] == cur_h) {
            count++;
            first_idx = i;
            if (count >= 4) break;
        }
    }
    if (count < 4) return 0;
    int my_chk_all = 1, opp_chk_all = 1;
    for (int i = first_idx; i <= b->hist_len; i += 2) {
        if (!b->check_hist[i]) my_chk_all = 0;
    }
    for (int i = first_idx + 1; i <= b->hist_len; i += 2) {
        if (!b->check_hist[i]) opp_chk_all = 0;
    }
    if (my_chk_all && !opp_chk_all) return 3;
    if (opp_chk_all && !my_chk_all) return 2;
    return 1;
}

/* ============================================================
 * Enhanced Tapered Evaluator (Attack Map + Castles + Hanging + Files)
 * ============================================================ */
static const uint8_t PIECE_TIER[16] = {
    0, 1, 3, 4, 5, 6, 7, 8, 9,
    2, 5, 5, 5, 8, 9, 0
};

static const int HANGING_PEN[16] = {
    0, 6, 14, 16, 20, 22, 30, 34, 0,
    18, 20, 20, 20, 32, 36, 0
};

static const int THREAT_PEN[16] = {
    0, 4, 14, 18, 24, 26, 38, 42, 0,
    22, 24, 24, 24, 42, 46, 0
};

static inline int rel_sq(int color, int rf, int ff) {
    return (color == BLACK) ? (rf * 9 + ff) : ((8 - rf) * 9 + (8 - ff));
}

static inline int is_gold_like_pt(int pt) {
    return (pt == GOLD || pt == PRO_PAWN || pt == PRO_LANCE || pt == PRO_KNIGHT || pt == PRO_SILVER);
}

static inline int has_my_pt(const int8_t *pieces, int color, int rf, int ff, int pt) {
    int p = pieces[rel_sq(color, rf, ff)];
    return (p == make_piece(color, pt));
}

static inline int has_my_gold(const int8_t *pieces, int color, int rf, int ff) {
    int p = pieces[rel_sq(color, rf, ff)];
    if (!p || (p >> 4) != color) return 0;
    return is_gold_like_pt(p & PIECE_TYPE_MASK);
}

static int eval_castle_shape(const int8_t *pieces, int color, int ksq) {
    int kr = (color == BLACK) ? (ksq / 9) : (8 - ksq / 9);
    if (kr < 6) return 0;
    int kf = (color == BLACK) ? (ksq % 9) : (8 - ksq % 9);
    int best = 0;

    for (int side = 0; side < 2; side++) {
        int mkf = side ? (8 - kf) : kf;
        /* Macro-friendly lambda via inline helper expressions */
        #define MF(x) (side ? (8 - (x)) : (x))

        /* 1. Yagura (矢倉): K around 8h/7i/8i/8g */
        if (kr >= 6 && kr <= 8 && mkf >= 1 && mkf <= 2) {
            int sc = 0;
            int s7g = has_my_pt(pieces, color, 6, MF(2), SILVER);
            int g7h = has_my_gold(pieces, color, 7, MF(2));
            int g6g = has_my_gold(pieces, color, 6, MF(3));
            if (s7g) sc += 20;
            if (g7h) sc += 20;
            if (g6g) sc += 20;
            if (s7g && g7h && g6g) sc += 26;
            if (has_my_pt(pieces, color, 5, MF(2), PAWN)) sc += 7;
            if (has_my_pt(pieces, color, 6, MF(1), PAWN)) sc += 7;
            if (has_my_pt(pieces, color, 5, MF(3), PAWN)) sc += 5;
            if (sc > best) best = sc;
        }

        /* 2. Mino / High Mino / Katamino (美濃 / 高美濃 / 片美濃): K around 8h/8i/7i (or mirrored 2h/2i/3i) */
        if (kr >= 7 && kr <= 8 && mkf >= 1 && mkf <= 2) {
            int sc = 0;
            int s7h = has_my_pt(pieces, color, 7, MF(2), SILVER);
            int g6i = has_my_gold(pieces, color, 8, MF(3));
            int g6h = has_my_gold(pieces, color, 7, MF(3));
            int g6g = has_my_gold(pieces, color, 6, MF(3));
            int g5h = has_my_gold(pieces, color, 7, MF(4));
            if (s7h) sc += 20;
            if (g6i) sc += 20;
            else if (g6g) sc += 18;
            else if (g6h) sc += 15;
            if (g5h) sc += 20;
            if (s7h && g5h && (g6i || g6g || g6h)) sc += 28;
            else if (s7h && (g6i || g6g || g5h)) sc += 12;
            if (has_my_pt(pieces, color, 6, MF(1), PAWN)) sc += 6;
            if (has_my_pt(pieces, color, 6, MF(2), PAWN)) sc += 6;
            if (sc > best) best = sc;
        }

        /* 3. Anaguma (穴熊): K at 9i/8i/9h (mirrored 1i/2i/1h) */
        if (kr >= 7 && kr <= 8 && mkf <= 1) {
            int sc = 0;
            int l9h = has_my_pt(pieces, color, 7, MF(0), LANCE);
            int s8h = has_my_pt(pieces, color, 7, MF(1), SILVER) || has_my_pt(pieces, color, 8, MF(1), SILVER);
            int g_cnt = has_my_gold(pieces, color, 7, MF(2)) + has_my_gold(pieces, color, 8, MF(2)) +
                        has_my_gold(pieces, color, 7, MF(1)) + has_my_gold(pieces, color, 6, MF(2));
            if (kr == 8 && mkf == 0) sc += 16;
            if (l9h) sc += 18;
            if (s8h) sc += 24;
            sc += (g_cnt >= 2 ? 42 : g_cnt * 18);
            if (kr == 8 && mkf == 0 && l9h && s8h && g_cnt >= 2) sc += 36;
            if (sc > best) best = sc;
        }

        #undef MF
    }

    /* 4. Gangi (雁木) */
    if (kr >= 7 && kr <= 8 && kf >= 2 && kf <= 4) {
        int sc = 0;
        int s6g = has_my_pt(pieces, color, 6, 3, SILVER);
        int s4g = has_my_pt(pieces, color, 6, 5, SILVER);
        int g7h = has_my_gold(pieces, color, 7, 2);
        int g5h = has_my_gold(pieces, color, 7, 4);
        if (s6g) sc += 15;
        if (s4g) sc += 15;
        if (g7h) sc += 14;
        if (g5h) sc += 14;
        if (s6g && s4g && g7h && g5h) sc += 20;
        if (has_my_pt(pieces, color, 5, 3, PAWN)) sc += 5;
        if (has_my_pt(pieces, color, 5, 4, PAWN)) sc += 5;
        if (has_my_pt(pieces, color, 5, 5, PAWN)) sc += 5;
        if (sc > best) best = sc;
    }

    return best;
}

static inline void mark_atk(uint8_t *ac, uint8_t *am, int to_sq, uint8_t tier) {
    ac[to_sq]++;
    if (tier < am[to_sq]) am[to_sq] = tier;
}

static inline int evaluate_material_only(const Board *b) {
    return (b->turn == BLACK) ? b->material : -b->material;
}

static int g_nnue_clamp_override = -1;     /* -1 = auto (500 for v1, 0 for v2); >=0 = explicit clamp (0 disables) */
static int g_nnue_mat_pct_override = -1;   /* -1 = auto (100 for v1, 50 for v2); >=0 = explicit percent */
static int g_nnue_scale_pct = 100;         /* final eval multiplier percent (e.g. 100, 150, 200) */

static int evaluate(const Board *b) {
    if (g_nnue_loaded) {
        int res;
        if (b->nnue) {
            res = nnue_evaluate_state(b->nnue, b->pieces, b->hands, b->king_sq, b->turn);
        } else {
            int16_t acc_own[HALFKP_MAX_L1] __attribute__((aligned(16)));
            int16_t acc_opp[HALFKP_MAX_L1] __attribute__((aligned(16)));
            nnue_refresh_perspective(acc_own, b->pieces, b->hands, b->king_sq, b->turn);
            nnue_refresh_perspective(acc_opp, b->pieces, b->hands, b->king_sq, b->turn ^ 1);
            res = nnue_forward_acc(acc_own, acc_opp);
        }
        int mat_pct = (g_nnue_mat_pct_override >= 0) ? g_nnue_mat_pct_override : ((g_nnue.version >= 2) ? 50 : 100);
        int mat = (mat_pct > 0) ? (int)(((int64_t)evaluate_material_only(b) * mat_pct) / 100) : 0;
        int clamp = (g_nnue_clamp_override >= 0) ? g_nnue_clamp_override : ((g_nnue.version < 2) ? 500 : 0);
        if (clamp > 0) {
            if (res > clamp) res = clamp;
            else if (res < -clamp) res = -clamp;
        }
        int total = mat + res;
        if (g_nnue_scale_pct != 100) {
            total = (int)(((int64_t)total * g_nnue_scale_pct) / 100);
        }
        if (total > MATE_THRESHOLD - 100) total = MATE_THRESHOLD - 100;
        else if (total < -(MATE_THRESHOLD - 100)) total = -(MATE_THRESHOLD - 100);
        return total;
    }
    int mg = 0, eg = 0;
    int phase = 0; /* max 24 */
    const int8_t *pieces = b->pieces;

    int b_ksq = b->king_sq[BLACK];
    int w_ksq = b->king_sq[WHITE];
    const int *dist_to_k[2] = {
        (w_ksq >= 0) ? DIST_CHEBY[w_ksq] : NULL, /* for BLACK attacker -> WHITE king */
        (b_ksq >= 0) ? DIST_CHEBY[b_ksq] : NULL  /* for WHITE attacker -> BLACK king */
    };

    uint8_t atk_cnt[2][NUM_SQ];
    uint8_t atk_min[2][NUM_SQ];
    memset(atk_cnt, 0, sizeof(atk_cnt));
    memset(atk_min, 255, sizeof(atk_min));

    uint8_t pawn_file[2][9] = {{0}};
    int8_t pawn_best_r[2][9];
    for (int f = 0; f < 9; f++) {
        pawn_best_r[BLACK][f] = 9;
        pawn_best_r[WHITE][f] = -1;
    }

    int occ_sq[44];
    int occ_cnt = 0;
    int rsq[2][4];
    int rcnt[2] = {0, 0};
    int def_sq[2][12];
    int def_cnt[2] = {0, 0};

    int b_atk_weight = 0, b_atk_cnt = 0;
    int w_atk_weight = 0, w_atk_cnt = 0;

    for (int sq = 0; sq < NUM_SQ; sq++) {
        int p = pieces[sq];
        if (!p) continue;
        mg += BOARD_SCORE_MG[p][sq];
        eg += BOARD_SCORE_EG[p][sq];

        int pt = p & PIECE_TYPE_MASK;
        int color = p >> 4;
        if (pt != KING && occ_cnt < 44) occ_sq[occ_cnt++] = sq;

        const int *dk_opp = dist_to_k[color];
        const int *dk_my = dist_to_k[color ^ 1];
        uint8_t tier = PIECE_TIER[pt];
        uint8_t *ac = atk_cnt[color];
        uint8_t *am = atk_min[color];
        int f = sq % 9;
        int r = sq / 9;

        /* Phase accumulation */
        if (pt == ROOK || pt == DRAGON || pt == BISHOP || pt == HORSE) phase += 3;
        else if (pt == GOLD || pt == SILVER || pt == PRO_PAWN || pt == PRO_LANCE || pt == PRO_KNIGHT || pt == PRO_SILVER) phase += 1;

        /* Pawn file stats */
        if (pt == PAWN) {
            pawn_file[color][f]++;
            if (color == BLACK && r < pawn_best_r[BLACK][f]) pawn_best_r[BLACK][f] = (int8_t)r;
            else if (color == WHITE && r > pawn_best_r[WHITE][f]) pawn_best_r[WHITE][f] = (int8_t)r;
        }

        /* Record golds/silvers near own king for connectivity */
        if (dk_my != NULL && (pt == GOLD || pt == SILVER || pt == PRO_PAWN || pt == PRO_LANCE || pt == PRO_KNIGHT || pt == PRO_SILVER)) {
            if (dk_my[sq] <= 2 && def_cnt[color] < 12) {
                def_sq[color][def_cnt[color]++] = sq;
            }
        }

        /* Attack map + mobility + slider rays into enemy king zone */
        int ray_kz_hit = 0;
        const StepList *sl = NULL;
        switch (pt) {
            case PAWN: sl = &PAWN_STEPS[color][sq]; break;
            case KNIGHT: sl = &KNIGHT_STEPS[color][sq]; break;
            case SILVER: sl = &SILVER_STEPS[color][sq]; break;
            case GOLD:
            case PRO_PAWN:
            case PRO_LANCE:
            case PRO_KNIGHT:
            case PRO_SILVER:
                sl = &GOLD_STEPS[color][sq]; break;
            case KING: sl = &KING_STEPS[color][sq]; break;
            default: break;
        }

        if (sl != NULL) {
            for (int i = 0; i < sl->count; i++) {
                mark_atk(ac, am, sl->sq[i], tier);
            }
        } else if (pt == LANCE) {
            const Ray *ray = &LANCE_RAYS[color][sq];
            for (int i = 0; i < ray->count; i++) {
                int ts = ray->sq[i];
                mark_atk(ac, am, ts, tier);
                if (dk_opp && dk_opp[ts] <= 1) ray_kz_hit = 1;
                if (pieces[ts]) break;
            }
        } else if (pt == BISHOP || pt == HORSE) {
            int mob = 0;
            const RayList *rl = &BISHOP_RAYS[sq];
            for (int ri = 0; ri < rl->count; ri++) {
                const Ray *ray = &rl->ray[ri];
                for (int i = 0; i < ray->count; i++) {
                    int ts = ray->sq[i];
                    mob++;
                    mark_atk(ac, am, ts, tier);
                    if (dk_opp && dk_opp[ts] <= 1) ray_kz_hit = 1;
                    if (pieces[ts]) break;
                }
            }
            if (pt == HORSE) {
                const StepList *os = &ORTHO_STEPS[color][sq];
                for (int i = 0; i < os->count; i++) {
                    mark_atk(ac, am, os->sq[i], tier);
                }
            }
            int bonus = mob * 3;
            if (color == BLACK) { mg += bonus; eg += bonus; }
            else { mg -= bonus; eg -= bonus; }
        } else if (pt == ROOK || pt == DRAGON) {
            if (rcnt[color] < 4) rsq[color][rcnt[color]++] = sq;
            int mob = 0;
            const RayList *rl = &ROOK_RAYS[sq];
            for (int ri = 0; ri < rl->count; ri++) {
                const Ray *ray = &rl->ray[ri];
                for (int i = 0; i < ray->count; i++) {
                    int ts = ray->sq[i];
                    mob++;
                    mark_atk(ac, am, ts, tier);
                    if (dk_opp && dk_opp[ts] <= 1) ray_kz_hit = 1;
                    if (pieces[ts]) break;
                }
            }
            if (pt == DRAGON) {
                const StepList *ds = &DIAG_STEPS[color][sq];
                for (int i = 0; i < ds->count; i++) {
                    mark_atk(ac, am, ds->sq[i], tier);
                }
            }
            int bonus = mob * 3;
            if (color == BLACK) { mg += bonus; eg += bonus; }
            else { mg -= bonus; eg -= bonus; }
        }

        /* Attack proximity & ray threat to enemy king */
        if (dk_opp != NULL && pt != KING) {
            int dist = dk_opp[sq];
            int w = 0;
            if (pt == DRAGON) w = 15;
            else if (pt == HORSE) w = 13;
            else if (pt == ROOK || pt == BISHOP) w = 9;
            else if (is_gold_like_pt(pt)) w = 7;
            else if (pt == SILVER) w = 6;
            else if (pt == KNIGHT) w = 5;
            else if (pt == PAWN || pt == LANCE) w = 2;

            int prox = 0;
            if (dist <= 3) {
                prox = (4 - dist) * w;
                if (dist <= 2 && w >= 5) {
                    if (color == BLACK) b_atk_cnt++;
                    else w_atk_cnt++;
                }
            }
            if (ray_kz_hit && w >= 2) {
                prox += (pt == DRAGON || pt == HORSE) ? 20 : ((pt == ROOK || pt == BISHOP) ? 14 : 6);
                if (dist > 2 && (pt == ROOK || pt == BISHOP || pt == DRAGON || pt == HORSE)) {
                    if (color == BLACK) b_atk_cnt++;
                    else w_atk_cnt++;
                }
            }
            if (prox) {
                if (color == BLACK) b_atk_weight += prox;
                else w_atk_weight += prox;
            }
        }
    }

    /* Second pass over occupied non-king squares only: hanging pieces, threats, passed pawns */
    for (int oi = 0; oi < occ_cnt; oi++) {
        int sq = occ_sq[oi];
        int p = pieces[sq];
        int pt = p & PIECE_TYPE_MASK;
        int color = p >> 4;
        int opp = color ^ 1;
        int f = sq % 9;
        int r = sq / 9;
        int adv = (color == BLACK) ? (8 - r) : r;

        int d_cnt = atk_cnt[color][sq];
        int a_cnt = atk_cnt[opp][sq];
        int pen_mg = 0, pen_eg = 0;

        /* Hanging (undefended) piece penalty */
        if (d_cnt == 0 && (pt != PAWN || adv >= 4)) {
            int hp = HANGING_PEN[pt];
            pen_mg += hp;
            pen_eg += hp * 3 / 4;
            if (a_cnt > 0) {
                /* Attacked and completely undefended! */
                int ap = THREAT_PEN[pt] / 2 + 8;
                pen_mg += ap;
                pen_eg += ap;
            }
        } else if (a_cnt > 0 && atk_min[opp][sq] < PIECE_TIER[pt]) {
            /* Threatened by a strictly cheaper piece */
            int tp = THREAT_PEN[pt] / 2;
            pen_mg += tp;
            pen_eg += tp;
        }

        if (pen_mg || pen_eg) {
            if (color == BLACK) { mg -= pen_mg; eg -= pen_eg; }
            else { mg += pen_mg; eg += pen_eg; }
        }

        /* Passed/advanced pawn threat on file with no enemy pawn ahead */
        if (pt == PAWN && adv >= 4) {
            int blocked_by_pawn;
            if (color == BLACK) {
                blocked_by_pawn = (pawn_file[WHITE][f] > 0 && pawn_best_r[WHITE][f] < r);
            } else {
                blocked_by_pawn = (pawn_file[BLACK][f] > 0 && pawn_best_r[BLACK][f] > r);
            }
            if (!blocked_by_pawn) {
                int pb_mg = (adv - 3) * 6;
                int pb_eg = (adv - 3) * 14;
                if (color == BLACK) { mg += pb_mg; eg += pb_eg; }
                else { mg -= pb_mg; eg -= pb_eg; }
            }
        }
    }

    /* Rook open / semi-open file bonus & alignment with enemy king (file + rank) */
    for (int c = 0; c < 2; c++) {
        int opp = c ^ 1;
        int opp_ksq = b->king_sq[opp];
        int opp_kf = (opp_ksq >= 0) ? (opp_ksq % 9) : -1;
        int opp_kr = (opp_ksq >= 0) ? (opp_ksq / 9) : -1;
        int r_mg = 0, r_eg = 0;
        for (int i = 0; i < rcnt[c]; i++) {
            int sq = rsq[c][i];
            int f = sq % 9;
            int r = sq / 9;
            int pt = pieces[sq] & PIECE_TYPE_MASK;
            int is_drag = (pt == DRAGON);
            if (pawn_file[c][f] == 0) {
                if (pawn_file[opp][f] == 0) {
                    r_mg += is_drag ? 24 : 32;
                    r_eg += is_drag ? 18 : 22;
                } else {
                    r_mg += is_drag ? 12 : 16;
                    r_eg += is_drag ? 8 : 10;
                }
            }
            if (opp_kf >= 0) {
                int df = abs(f - opp_kf);
                if (df == 0) {
                    r_mg += (pawn_file[c][f] == 0) ? 28 : 14;
                    r_eg += (pawn_file[c][f] == 0) ? 32 : 16;
                } else if (df == 1) {
                    r_mg += (pawn_file[c][f] == 0) ? 14 : 7;
                    r_eg += (pawn_file[c][f] == 0) ? 16 : 8;
                }
                int dr_k = abs(r - opp_kr);
                if (dr_k == 0) {
                    r_mg += is_drag ? 24 : 18;
                    r_eg += is_drag ? 32 : 24;
                } else if (dr_k == 1) {
                    r_mg += is_drag ? 12 : 8;
                    r_eg += is_drag ? 16 : 12;
                }
            }
        }
        if (c == BLACK) { mg += r_mg; eg += r_eg; }
        else { mg -= r_mg; eg -= r_eg; }
    }

    /* King Zone Attack/Defense + Castle + Connectivity + Mating Net */
    int k_danger[2] = {0, 0};
    for (int c = 0; c < 2; c++) {
        int opp = c ^ 1;
        int ksq = b->king_sq[c];
        if (ksq < 0) continue;

        int kr = (c == BLACK) ? (ksq / 9) : (8 - ksq / 9);
        int kf = (c == BLACK) ? (ksq % 9) : (8 - ksq % 9);

        const StepList *ks = &KING_STEPS[c][ksq];
        int kz_atk = atk_cnt[opp][ksq] * 2;
        int kz_def = atk_cnt[c][ksq];
        int kz_weak = 0;
        int kz_over = 0;
        int escapes = 0;
        int gaps = 0;
        int adj_def_mg = 0;

        for (int i = 0; i < ks->count; i++) {
            int z = ks->sq[i];
            int a = atk_cnt[opp][z];
            int d = atk_cnt[c][z];
            kz_atk += a;
            kz_def += d;
            if (a > 0 && d <= 1) kz_weak++;
            if (a >= 2 && a >= d) kz_over++;
            int zp = pieces[z];
            if (zp == EMPTY) {
                gaps++;
                if (a == 0) escapes++;
            } else if ((zp >> 4) == c) {
                int zpt = zp & PIECE_TYPE_MASK;
                if (is_gold_like_pt(zpt)) adj_def_mg += 26;
                else if (zpt == SILVER) adj_def_mg += 22;
                else if (zpt == HORSE || zpt == DRAGON) adj_def_mg += 14;
            } else if (a == 0) {
                escapes++;
            }
        }

        /* Gold/Silver connectivity around king */
        int conn = 0;
        for (int i = 0; i < def_cnt[c]; i++) {
            int s1 = def_sq[c][i];
            for (int j = i + 1; j < def_cnt[c]; j++) {
                if (DIST_CHEBY[s1][def_sq[c][j]] == 1) conn++;
            }
        }
        if (conn > 6) conn = 6;

        /* Pawn shield in front of king */
        int pshield = 0;
        int dr = (c == BLACK) ? -1 : 1;
        int r1 = ksq / 9 + dr;
        int r2 = ksq / 9 + 2 * dr;
        int krawf = ksq % 9;
        for (int df = -1; df <= 1; df++) {
            int nf = krawf + df;
            if (nf < 0 || nf >= 9) continue;
            if (r1 >= 0 && r1 < 9 && pieces[r1 * 9 + nf] == make_piece(c, PAWN)) pshield += 12;
            else if (r2 >= 0 && r2 < 9 && kr >= 6 && pieces[r2 * 9 + nf] == make_piece(c, PAWN)) pshield += 7;
        }

        /* Explicit castle shape bonus */
        int castle = eval_castle_shape(pieces, c, ksq);

        /* Sitting-duck center king penalty (stronger when opponent has B/R in hand) */
        int sit_pen = 0;
        if (kf == 4 && kr >= 7) {
            sit_pen = 24;
            if (b->hands[opp][BISHOP] > 0) sit_pen += 22;
            if (b->hands[opp][ROOK] > 0) sit_pen += 22;
        } else if (b->hands[opp][BISHOP] > 0 || b->hands[opp][ROOK] > 0) {
            /* Drop-in gaps near king when enemy holds major pieces in hand */
            sit_pen += gaps * (b->hands[opp][ROOK] > 0 ? 5 : 4);
        }

        int def_mg = adj_def_mg + conn * 10 + pshield + castle - sit_pen;
        int def_eg = adj_def_mg / 2 + conn * 4 + castle / 3;

        int capped_def = (kz_def < 14) ? kz_def : 14;
        int pressure = kz_atk * 14 + kz_weak * 24 + kz_over * 26 - capped_def * 7;
        if (pressure < 0) pressure = 0;

        /* Endgame mating net bonus when enemy king has few escapes under attack */
        int mate_net = 0;
        if (kz_atk >= 2 && escapes <= 2) {
            mate_net = (3 - escapes) * (14 + kz_atk * 6);
        }
        k_danger[c] = kz_atk + kz_weak * 2 + (escapes <= 1 ? 3 : 0);

        int net_mg = def_mg - pressure - mate_net / 2;
        int net_eg = def_eg - pressure * 4 / 3 - mate_net;
        if (c == BLACK) { mg += net_mg; eg += net_eg; }
        else { mg -= net_mg; eg -= net_eg; }
    }

    /* Non-linear king attack bonus when multiple pieces swarm enemy king */
    if (b_atk_cnt >= 2) b_atk_weight += b_atk_cnt * 20;
    if (w_atk_cnt >= 2) w_atk_weight += w_atk_cnt * 20;
    mg += (b_atk_weight - w_atk_weight);
    eg += (b_atk_weight - w_atk_weight) * 3 / 2;

    /* Hand material + fu-gire + diminishing excess pawns + mating-in-hand scaling */
    for (int pt = PAWN; pt <= ROOK; pt++) {
        int diff = b->hands[BLACK][pt] - b->hands[WHITE][pt];
        if (diff) {
            int hv = diff * HAND_VALUE[pt];
            mg += hv;
            eg += hv;
        }
    }
    for (int c = 0; c < 2; c++) {
        int opp_d = k_danger[c ^ 1];
        if (opp_d > 10) opp_d = 10;
        int h_mg = 0, h_eg = 0;

        int np = b->hands[c][PAWN];
        if (np > 0) {
            h_mg += 24;
            h_eg += 16;
            if (np > 3) {
                h_mg -= (np - 3) * 8;
                h_eg -= (np - 3) * 6;
            }
        }
        /* Mating material in hand scales with opponent king danger */
        int ng = b->hands[c][GOLD];
        int ns = b->hands[c][SILVER];
        int nn = b->hands[c][KNIGHT];
        int nb = b->hands[c][BISHOP];
        int nr = b->hands[c][ROOK];
        if (opp_d > 0) {
            h_eg += ng * (6 + opp_d * 3) + ns * (4 + opp_d * 2) + nn * (3 + opp_d) + (nb + nr) * (4 + opp_d * 2);
            h_mg += (ng * 2 + ns * 2 + nb * 3 + nr * 3) * opp_d / 2;
        }
        if (c == BLACK) { mg += h_mg; eg += h_eg; }
        else { mg -= h_mg; eg -= h_eg; }
    }

    if (phase > 24) phase = 24;
    int score = (mg * phase + eg * (24 - phase)) / 24;
    if (b->turn == WHITE) score = -score;
    return score + 14; /* Tempo bonus */
}

/* ============================================================
 * Static Exchange Evaluation (Exact Shogi Material Swing)
 * ============================================================ */
static int find_lva(const int8_t *occ, int sq, int side, int *out_sq) {
    int flag = (side == WHITE) ? WHITE_FLAG : 0;
    int best_val = INF;
    int best_sq = -1;
    int best_pt = 0;

    /* Pawn (cheapest) - immediate return */
    int p_pawn = flag | PAWN;
    const StepList *sl = &ATT_PAWN_FROM[side][sq];
    for (int i = 0; i < sl->count; i++) {
        int s = sl->sq[i];
        if (occ[s] == p_pawn) {
            *out_sq = s;
            return PAWN;
        }
    }

    /* Gold-like pieces (includes cheap PRO_PAWN) */
    sl = &ATT_GOLD_FROM[side][sq];
    for (int i = 0; i < sl->count; i++) {
        int s = sl->sq[i];
        int p = occ[s];
        if (p && (p & WHITE_FLAG) == flag) {
            int pt = p & PIECE_TYPE_MASK;
            if (pt == PRO_PAWN || pt == PRO_LANCE || pt == PRO_KNIGHT || pt == PRO_SILVER || pt == GOLD) {
                int v = CAPTURE_VALUE[pt];
                if (v < best_val) { best_val = v; best_sq = s; best_pt = pt; }
            }
        }
    }
    if (best_pt == PRO_PAWN) {
        *out_sq = best_sq;
        return PRO_PAWN;
    }

    /* Lance */
    int p_lance = flag | LANCE;
    const Ray *lray = &LANCE_RAYS[side ^ 1][sq];
    for (int i = 0; i < lray->count; i++) {
        int s = lray->sq[i];
        int p = occ[s];
        if (p) {
            if (p == p_lance && CAPTURE_VALUE[LANCE] < best_val) {
                best_val = CAPTURE_VALUE[LANCE];
                best_sq = s;
                best_pt = LANCE;
            }
            break;
        }
    }

    /* Knight */
    int p_knight = flag | KNIGHT;
    sl = &ATT_KNIGHT_FROM[side][sq];
    for (int i = 0; i < sl->count; i++) {
        int s = sl->sq[i];
        if (occ[s] == p_knight && CAPTURE_VALUE[KNIGHT] < best_val) {
            best_val = CAPTURE_VALUE[KNIGHT];
            best_sq = s;
            best_pt = KNIGHT;
        }
    }

    /* Silver */
    if (best_val > CAPTURE_VALUE[SILVER]) {
        int p_silver = flag | SILVER;
        sl = &ATT_SILVER_FROM[side][sq];
        for (int i = 0; i < sl->count; i++) {
            int s = sl->sq[i];
            if (occ[s] == p_silver) {
                best_val = CAPTURE_VALUE[SILVER];
                best_sq = s;
                best_pt = SILVER;
                break;
            }
        }
    }

    /* Horse / Dragon / King step attackers */
    if (best_val > CAPTURE_VALUE[HORSE]) {
        int p_horse = flag | HORSE;
        int p_dragon = flag | DRAGON;
        int p_king = flag | KING;
        sl = &KING_STEPS[side][sq];
        for (int i = 0; i < sl->count; i++) {
            int s = sl->sq[i];
            int p = occ[s];
            if (p == p_horse && CAPTURE_VALUE[HORSE] < best_val) {
                best_val = CAPTURE_VALUE[HORSE]; best_sq = s; best_pt = HORSE;
            } else if (p == p_dragon && CAPTURE_VALUE[DRAGON] < best_val) {
                best_val = CAPTURE_VALUE[DRAGON]; best_sq = s; best_pt = DRAGON;
            } else if (p == p_king && CAPTURE_VALUE[KING] < best_val) {
                best_val = CAPTURE_VALUE[KING]; best_sq = s; best_pt = KING;
            }
        }
    }

    /* Bishop / Horse sliders */
    if (best_val > CAPTURE_VALUE[BISHOP]) {
        int p_bishop = flag | BISHOP;
        int p_horse = flag | HORSE;
        const RayList *rl = &BISHOP_RAYS[sq];
        for (int r = 0; r < rl->count; r++) {
            const Ray *ray = &rl->ray[r];
            for (int i = 0; i < ray->count; i++) {
                int s = ray->sq[i];
                int p = occ[s];
                if (p) {
                    if (p == p_bishop && CAPTURE_VALUE[BISHOP] < best_val) {
                        best_val = CAPTURE_VALUE[BISHOP]; best_sq = s; best_pt = BISHOP;
                    } else if (p == p_horse && CAPTURE_VALUE[HORSE] < best_val) {
                        best_val = CAPTURE_VALUE[HORSE]; best_sq = s; best_pt = HORSE;
                    }
                    break;
                }
            }
        }
    }

    /* Rook / Dragon sliders */
    if (best_val > CAPTURE_VALUE[ROOK]) {
        int p_rook = flag | ROOK;
        int p_dragon = flag | DRAGON;
        const RayList *rl = &ROOK_RAYS[sq];
        for (int r = 0; r < rl->count; r++) {
            const Ray *ray = &rl->ray[r];
            for (int i = 0; i < ray->count; i++) {
                int s = ray->sq[i];
                int p = occ[s];
                if (p) {
                    if (p == p_rook && CAPTURE_VALUE[ROOK] < best_val) {
                        best_val = CAPTURE_VALUE[ROOK]; best_sq = s; best_pt = ROOK;
                    } else if (p == p_dragon && CAPTURE_VALUE[DRAGON] < best_val) {
                        best_val = CAPTURE_VALUE[DRAGON]; best_sq = s; best_pt = DRAGON;
                    }
                    break;
                }
            }
        }
    }

    *out_sq = best_sq;
    return best_pt;
}

static int see_move(const Board *b, uint32_t m) {
    int8_t occ[NUM_SQ];
    memcpy(occ, b->pieces, NUM_SQ);

    int to_sq = move_to_sq(m);
    int from_sq = move_from_sq(m);
    int p = move_piece(m);
    int pt = p & PIECE_TYPE_MASK;
    int color = p >> 4;
    int cap = move_captured(m);
    int promo = move_is_promote(m);

    int gain[24];
    int d = 0;

    if (from_sq >= 81) {
        gain[0] = 0;
        occ[to_sq] = (int8_t)p;
    } else {
        gain[0] = cap ? CAPTURE_VALUE[cap & PIECE_TYPE_MASK] : 0;
        if (promo) {
            gain[0] += PROMO_GAIN[pt];
            pt = PROMOTE_MAP[pt];
        }
        occ[from_sq] = EMPTY;
        occ[to_sq] = (int8_t)make_piece(color, pt);
    }

    int cur_pt = pt;
    int side = color ^ 1;
    int to_r = to_sq / 9;

    while (d < 23) {
        int att_sq = -1;
        int att_pt = find_lva(occ, to_sq, side, &att_sq);
        if (att_pt == 0) break;

        d++;
        int next_pt = att_pt;
        int pbonus = 0;
        if (CAN_PROMOTE[att_pt] && (IN_PROMO_ZONE[side][to_r] || IN_PROMO_ZONE[side][att_sq / 9])) {
            pbonus = PROMO_GAIN[att_pt];
            next_pt = PROMOTE_MAP[att_pt];
        }

        gain[d] = CAPTURE_VALUE[cur_pt] + pbonus - gain[d - 1];
        if (cur_pt == KING) {
            /* Previous king capture was illegal; keep this branch favorable to prevent it */
            gain[d] = CAPTURE_VALUE[KING];
            break;
        }
        occ[att_sq] = EMPTY;
        occ[to_sq] = (int8_t)make_piece(side, next_pt);
        cur_pt = next_pt;
        side ^= 1;
    }

    while (d > 0) {
        if (-gain[d] < gain[d - 1]) gain[d - 1] = -gain[d];
        d--;
    }
    return gain[0];
}

/* ============================================================
 * Lockless 4-Way Set-Associative Shared Transposition Table
 * ============================================================ */
typedef struct {
    uint64_t key;
    uint64_t data;
} TTEntry;

typedef struct {
    TTEntry entries[4];
} TTBucket;

static TTBucket *g_tt = NULL;
static size_t g_tt_bucket_mask = 0;
static size_t g_tt_num_buckets = 0;
static uint8_t g_tt_gen = 0;

static inline uint64_t pack_tt_data(int depth, int score, int flag, uint8_t gen, uint32_t move) {
    uint64_t s = (uint64_t)((uint16_t)(int16_t)score);
    uint64_t d = (uint64_t)(uint8_t)depth;
    uint64_t fg = (uint64_t)(((gen & 0x3Fu) << 2) | ((uint8_t)flag & 0x3u));
    uint64_t m = (uint64_t)move;
    return (m << 32) | (s << 16) | (d << 8) | fg;
}

static inline void unpack_tt_data(uint64_t data, int *depth, int *score, int *flag, uint8_t *gen, uint32_t *move) {
    *flag = (int)(data & 0x3u);
    *gen = (uint8_t)((data >> 2) & 0x3Fu);
    *depth = (int)((data >> 8) & 0xFFu);
    *score = (int)(int16_t)((data >> 16) & 0xFFFFu);
    *move = (uint32_t)(data >> 32);
}

static inline int tt_probe(uint64_t h, int *depth, int *score, int *flag, uint32_t *move) {
    TTBucket *bucket = &g_tt[h & g_tt_bucket_mask];
    for (int i = 0; i < 4; i++) {
        TTEntry e = bucket->entries[i];
        if (e.data != 0ULL && (e.key ^ e.data) == h) {
            uint8_t gen;
            unpack_tt_data(e.data, depth, score, flag, &gen, move);
            return 1;
        }
    }
    return 0;
}

static inline void tt_store_internal(uint64_t h, int depth, int score, int flag, uint32_t move) {
    TTBucket *bucket = &g_tt[h & g_tt_bucket_mask];
    uint8_t cur_gen = g_tt_gen;
    int replace_i = 0;
    int replace_val = 1000000;

    for (int i = 0; i < 4; i++) {
        TTEntry cur = bucket->entries[i];
        if (cur.data == 0ULL) {
            replace_i = i;
            break;
        }
        if ((cur.key ^ cur.data) == h) {
            int cd, cs, cf;
            uint8_t cg;
            uint32_t cm;
            unpack_tt_data(cur.data, &cd, &cs, &cf, &cg, &cm);
            if (cg == cur_gen && depth < cd && flag != TT_EXACT) return;
            replace_i = i;
            break;
        }
        int cd, cs, cf;
        uint8_t cg;
        uint32_t cm;
        unpack_tt_data(cur.data, &cd, &cs, &cf, &cg, &cm);
        int val = (cg == cur_gen ? 256 : 0) + cd;
        if (val < replace_val) {
            replace_val = val;
            replace_i = i;
        }
    }

    uint64_t data = pack_tt_data(depth, score, flag, cur_gen, move);
    bucket->entries[replace_i].key = h ^ data;
    bucket->entries[replace_i].data = data;
}

static inline void tt_store(uint64_t h, int depth, int score, int flag, uint32_t move) {
    tt_store_internal(h, depth, score, flag, move);
}

static inline void tt_store_q(uint64_t h, int score, int flag, uint32_t move) {
    TTBucket *bucket = &g_tt[h & g_tt_bucket_mask];
    for (int i = 0; i < 4; i++) {
        TTEntry cur = bucket->entries[i];
        if (cur.data != 0ULL && (cur.key ^ cur.data) == h) {
            int cd, cs, cf;
            uint8_t cg;
            uint32_t cm;
            unpack_tt_data(cur.data, &cd, &cs, &cf, &cg, &cm);
            if (cd > 0) return;
            break;
        }
    }
    tt_store_internal(h, 0, score, flag, move);
}

static inline int score_to_tt(int score, int ply) {
    if (score >= MATE_THRESHOLD) return score + ply;
    if (score <= -MATE_THRESHOLD) return score - ply;
    return score;
}
static inline int score_from_tt(int score, int ply) {
    if (score >= MATE_THRESHOLD) return score - ply;
    if (score <= -MATE_THRESHOLD) return score + ply;
    return score;
}

/* ============================================================
 * Search Engine (PVS + Aspiration + NMP + RFP + LMR + Lazy SMP)
 * ============================================================ */
static atomic_int g_stop_flag;
static int g_initialized = 0;

static inline double now_ms(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
}

#define EVAL_CACHE_SIZE 4096
#define EVAL_CACHE_MASK (EVAL_CACHE_SIZE - 1)
#define CONT_HIST_STRIDE (16 * NUM_SQ)
#define CONT_HIST_SIZE (CONT_HIST_STRIDE * CONT_HIST_STRIDE)
#define CORR_HIST_SIZE 16384
#define CORR_HIST_MASK (CORR_HIST_SIZE - 1)

typedef struct {
    int thread_id;
    Board board;
    int max_depth;
    uint64_t nodes_limit;
    double start_ms;
    double deadline_ms;
    int time_limit_ms;
    int has_deadline;

    uint64_t nodes;
    int aborted;
    int iter_depth;

    uint32_t killers[MAX_PLY][2];
    uint32_t countermove[32][NUM_SQ];
    int history[32][NUM_SQ];
    int cap_hist[32][NUM_SQ][16];
    int16_t corr_hist[2][CORR_HIST_SIZE];
    int16_t *cont_hist;
    int eval_stack[MAX_PLY];

    uint64_t eval_key[EVAL_CACHE_SIZE];
    int16_t eval_val[EVAL_CACHE_SIZE];

    uint32_t best_move;
    int best_score;
    int completed_depth;
    uint32_t pv[32];
    int pv_len;
    NNUEState nnue_state;
} SearchWorker;

static SearchWorker *g_workers = NULL;

static inline int eval_cached(SearchWorker *w, const Board *b) {
    uint64_t h = b->hash;
    uint32_t idx = (uint32_t)(h & EVAL_CACHE_MASK);
    if (w->eval_key[idx] == h && h != 0ULL) {
        return (int)w->eval_val[idx];
    }
    int sc = evaluate(b);
    w->eval_key[idx] = h;
    w->eval_val[idx] = (int16_t)sc;
    return sc;
}

#define HISTORY_MAX 32768
#define CONT_HIST_MAX 16384

static inline void update_history(int *slot, int bonus) {
    int clamped = bonus;
    if (clamped > 2400) clamped = 2400;
    else if (clamped < -2400) clamped = -2400;
    int cur = *slot;
    int next = cur + clamped - (cur * abs(clamped)) / HISTORY_MAX;
    if (next > HISTORY_MAX) next = HISTORY_MAX;
    else if (next < -HISTORY_MAX) next = -HISTORY_MAX;
    *slot = next;
}

static inline void update_cont_history(SearchWorker *w, uint32_t prev_move, uint32_t m, int bonus) {
    if (!w->cont_hist || prev_move == MOVE_NONE) return;
    int prev_idx = (move_piece(prev_move) & 15) * NUM_SQ + move_to_sq(prev_move);
    int cur_idx = (move_piece(m) & 15) * NUM_SQ + move_to_sq(m);
    int16_t *slot = &w->cont_hist[prev_idx * CONT_HIST_STRIDE + cur_idx];
    int clamped = bonus;
    if (clamped > 1600) clamped = 1600;
    else if (clamped < -1600) clamped = -1600;
    int cur = (int)(*slot);
    int next = cur + clamped - (cur * abs(clamped)) / CONT_HIST_MAX;
    if (next > CONT_HIST_MAX) next = CONT_HIST_MAX;
    else if (next < -CONT_HIST_MAX) next = -CONT_HIST_MAX;
    *slot = (int16_t)next;
}

static inline int get_cont_history(const SearchWorker *w, uint32_t prev_move, uint32_t m) {
    if (!w->cont_hist || prev_move == MOVE_NONE) return 0;
    int prev_idx = (move_piece(prev_move) & 15) * NUM_SQ + move_to_sq(prev_move);
    int cur_idx = (move_piece(m) & 15) * NUM_SQ + move_to_sq(m);
    return (int)w->cont_hist[prev_idx * CONT_HIST_STRIDE + cur_idx];
}

static inline uint32_t corr_hash_idx(const Board *b) {
    uint64_t x = (uint64_t)(b->king_sq[0] + 1) * 0x9E3779B97F4A7C15ULL;
    x ^= (uint64_t)(b->king_sq[1] + 1) * 0xBF58476D1CE4E5B9ULL;
    x ^= (uint64_t)(b->turn) * 0x94D049BB133111EBULL;
    for (int pt = 1; pt <= 7; pt++) {
        x ^= (uint64_t)(b->hands[0][pt] * 17 + b->hands[1][pt]) * (0x100000001B3ULL * (uint64_t)pt);
    }
    x ^= (x >> 30);
    x *= 0xBF58476D1CE4E5B9ULL;
    return (uint32_t)(x & CORR_HIST_MASK);
}

static inline void update_corr_history(SearchWorker *w, const Board *b, int depth, int diff) {
    uint32_t idx = corr_hash_idx(b);
    int weight = depth * depth + 1;
    if (weight > 64) weight = 64;
    int target = diff * 64;
    if (target > 12800) target = 12800;
    else if (target < -12800) target = -12800;
    int cur = (int)w->corr_hist[b->turn][idx];
    int next = (cur * (256 - weight) + target * weight) / 256;
    if (next > 12800) next = 12800;
    else if (next < -12800) next = -12800;
    w->corr_hist[b->turn][idx] = (int16_t)next;
}

static inline int mvv_lva(uint32_t m) {
    int cap = move_captured(m);
    int score = 0;
    if (cap) {
        score = CAPTURE_VALUE[cap & PIECE_TYPE_MASK] * 16 - CAPTURE_VALUE[move_piece(m) & PIECE_TYPE_MASK];
    }
    if (move_is_promote(m)) {
        int pt = move_piece(m) & PIECE_TYPE_MASK;
        score += PROMO_GAIN[pt] * 4;
    }
    return score;
}

static void score_moves(
    const SearchWorker *w, const Board *b, const uint32_t *moves, int *scores, int *sees,
    int n, uint32_t tt_move, int ply, uint32_t prev_move
) {
    uint32_t k0 = (ply < MAX_PLY) ? w->killers[ply][0] : MOVE_NONE;
    uint32_t k1 = (ply < MAX_PLY) ? w->killers[ply][1] : MOVE_NONE;
    uint32_t cm = (prev_move != MOVE_NONE) ? w->countermove[move_piece(prev_move)][move_to_sq(prev_move)] : MOVE_NONE;

    for (int i = 0; i < n; i++) {
        uint32_t m = moves[i];
        sees[i] = 0;
        if (m == tt_move) {
            scores[i] = 10000000;
        } else if (move_captured(m) || move_is_promote(m)) {
            int cap = move_captured(m);
            int att_pt = move_piece(m) & PIECE_TYPE_MASK;
            int s;
            if (cap && att_pt != KING && CAPTURE_VALUE[cap & PIECE_TYPE_MASK] >= CAPTURE_VALUE[att_pt]) {
                s = CAPTURE_VALUE[cap & PIECE_TYPE_MASK] - CAPTURE_VALUE[att_pt];
            } else {
                s = see_move(b, m);
            }
            sees[i] = s;
            int ch = cap ? (w->cap_hist[move_piece(m)][move_to_sq(m)][cap & PIECE_TYPE_MASK] / 8) : 0;
            if (s >= 0) {
                scores[i] = 2000000 + mvv_lva(m) + ch;
            } else {
                scores[i] = -1000000 + s + ch;
            }
        } else if (m == k0) {
            scores[i] = 1500000;
        } else if (m == k1) {
            scores[i] = 1499000;
        } else if (m == cm) {
            scores[i] = 1490000;
        } else {
            scores[i] = w->history[move_piece(m)][move_to_sq(m)] + get_cont_history(w, prev_move, m);
        }
    }
}

static inline uint32_t pick_best_move_ex(uint32_t *moves, int *scores, int *sees, int start, int n, int *out_see) {
    int best_i = start;
    int best_s = scores[start];
    for (int i = start + 1; i < n; i++) {
        if (scores[i] > best_s) {
            best_s = scores[i];
            best_i = i;
        }
    }
    if (best_i != start) {
        uint32_t tm = moves[start]; moves[start] = moves[best_i]; moves[best_i] = tm;
        int ts = scores[start]; scores[start] = scores[best_i]; scores[best_i] = ts;
        if (sees) {
            int tv = sees[start]; sees[start] = sees[best_i]; sees[best_i] = tv;
        }
    }
    if (out_see && sees) *out_see = sees[start];
    return moves[start];
}

static inline uint32_t pick_best_move(uint32_t *moves, int *scores, int start, int n) {
    return pick_best_move_ex(moves, scores, NULL, start, n, NULL);
}

static inline int check_stop(SearchWorker *w) {
    if (atomic_load_explicit(&g_stop_flag, memory_order_relaxed)) {
        w->aborted = 1;
        return 1;
    }
    if (w->nodes_limit > 0 && w->nodes >= w->nodes_limit) {
        w->aborted = 1;
        return 1;
    }
    if (w->has_deadline && (w->nodes & 1023u) == 0u) {
        if (now_ms() >= w->deadline_ms) {
            atomic_store_explicit(&g_stop_flag, 1, memory_order_relaxed);
            w->aborted = 1;
            return 1;
        }
    }
    return 0;
}

static int quiescence(SearchWorker *w, int alpha, int beta, int ply, int qply) {
    w->nodes++;
    if (check_stop(w)) return 0;

    Board *b = &w->board;
    if (ply >= MAX_PLY - 2 || qply >= 10) {
        return eval_cached(w, b);
    }

    int is_pv = (beta - alpha) > 1;
    int orig_alpha = alpha;
    uint64_t h = b->hash;
    int tt_depth = 0, tt_score = 0, tt_flag = 0;
    uint32_t tt_move = MOVE_NONE;
    if (tt_probe(h, &tt_depth, &tt_score, &tt_flag, &tt_move)) {
        if (!is_pv) {
            int adj = score_from_tt(tt_score, ply);
            if (tt_flag == TT_EXACT) return adj;
            if (tt_flag == TT_LOWER && adj >= beta) return adj;
            if (tt_flag == TT_UPPER && adj <= alpha) return adj;
        }
    }

    int in_chk = b->check_hist[b->hist_len];
    int stand_pat = -INF;
    int best_score = -INF;
    uint32_t best_move = MOVE_NONE;
    uint32_t moves[MAX_MOVES];
    int scores[MAX_MOVES];
    int n;

    if (!in_chk) {
        stand_pat = eval_cached(w, b);
        if (stand_pat >= beta) {
            tt_store_q(h, score_to_tt(stand_pat, ply), TT_LOWER, MOVE_NONE);
            return stand_pat;
        }
        best_score = stand_pat;
        if (stand_pat > alpha) alpha = stand_pat;
        /* Shogi max single capture + promo swing is ~2300+ (Dragon + promo) */
        if (stand_pat + 2600 < alpha) return alpha;
        n = gen_legal_moves(b, moves, 1);
    } else {
        n = gen_legal_moves(b, moves, 0);
        if (n == 0) return -MATE_SCORE + ply;
    }

    for (int i = 0; i < n; i++) {
        uint32_t m = moves[i];
        scores[i] = (m == tt_move) ? 10000000 : mvv_lva(m);
    }

    for (int i = 0; i < n; i++) {
        uint32_t m = pick_best_move(moves, scores, i, n);
        if (!in_chk) {
            int cap = move_captured(m);
            int gain = cap ? CAPTURE_VALUE[cap & PIECE_TYPE_MASK] : 0;
            if (move_is_promote(m)) {
                gain += PROMO_GAIN[move_piece(m) & PIECE_TYPE_MASK];
            }
            /* Exact Shogi delta pruning */
            if (stand_pat + gain + 260 < alpha) continue;
            /* SEE pruning with exact fast-path: skip losing captures/promotions in quiescence */
            int att_pt = move_piece(m) & PIECE_TYPE_MASK;
            if (!(cap && att_pt != KING && CAPTURE_VALUE[cap & PIECE_TYPE_MASK] >= CAPTURE_VALUE[att_pt])) {
                if (see_move(b, m) < 0) continue;
            }
        }
        make_move(b, m);
        int score = -quiescence(w, -beta, -alpha, ply + 1, qply + 1);
        unmake_move(b);
        if (w->aborted) return 0;
        if (score > best_score) {
            best_score = score;
            best_move = m;
        }
        if (score >= beta) {
            tt_store_q(h, score_to_tt(score, ply), TT_LOWER, m);
            return score;
        }
        if (score > alpha) alpha = score;
    }

    int flag = (best_score <= orig_alpha) ? TT_UPPER : TT_EXACT;
    tt_store_q(h, score_to_tt(best_score, ply), flag, best_move);
    return best_score;
}

static int collect_checking_drops(const Board *b, uint32_t *cands, int max_cands) {
    int me = b->turn;
    int opp = me ^ 1;
    int opp_ksq = b->king_sq[opp];
    if (opp_ksq < 0) return 0;
    const int8_t *hand = b->hands[me];
    if (hand[GOLD] == 0 && hand[SILVER] == 0 && hand[ROOK] == 0 &&
        hand[BISHOP] == 0 && hand[KNIGHT] == 0 && hand[LANCE] == 0) {
        return 0;
    }

    int kr = opp_ksq / 9;
    int kf = opp_ksq % 9;
    int nc = 0;

    if (hand[GOLD] > 0) {
        const StepList *sl = &ATT_GOLD_FROM[opp][opp_ksq];
        for (int i = 0; i < sl->count; i++) {
            int sq = sl->sq[i];
            if (b->pieces[sq] == EMPTY && nc < max_cands) {
                cands[nc++] = encode_move(DROP_OFFSET + GOLD, sq, 0, make_piece(me, GOLD), 0);
            }
        }
    }
    if (hand[SILVER] > 0) {
        const StepList *sl = &ATT_SILVER_FROM[opp][opp_ksq];
        for (int i = 0; i < sl->count; i++) {
            int sq = sl->sq[i];
            if (b->pieces[sq] == EMPTY && nc < max_cands) {
                cands[nc++] = encode_move(DROP_OFFSET + SILVER, sq, 0, make_piece(me, SILVER), 0);
            }
        }
    }
    if (hand[ROOK] > 0) {
        const StepList *sl = &ORTHO_STEPS[opp][opp_ksq];
        for (int i = 0; i < sl->count; i++) {
            int sq = sl->sq[i];
            if (b->pieces[sq] == EMPTY && nc < max_cands) {
                cands[nc++] = encode_move(DROP_OFFSET + ROOK, sq, 0, make_piece(me, ROOK), 0);
            }
        }
    }
    if (hand[BISHOP] > 0) {
        const StepList *sl = &DIAG_STEPS[opp][opp_ksq];
        for (int i = 0; i < sl->count; i++) {
            int sq = sl->sq[i];
            if (b->pieces[sq] == EMPTY && nc < max_cands) {
                cands[nc++] = encode_move(DROP_OFFSET + BISHOP, sq, 0, make_piece(me, BISHOP), 0);
            }
        }
    }
    if (hand[KNIGHT] > 0) {
        const StepList *sl = &ATT_KNIGHT_FROM[opp][opp_ksq];
        for (int i = 0; i < sl->count; i++) {
            int sq = sl->sq[i];
            int r = sq / 9;
            if ((me == BLACK && r < 2) || (me == WHITE && r > 6)) continue;
            if (b->pieces[sq] == EMPTY && nc < max_cands) {
                cands[nc++] = encode_move(DROP_OFFSET + KNIGHT, sq, 0, make_piece(me, KNIGHT), 0);
            }
        }
    }
    if (hand[LANCE] > 0) {
        int lr = (me == BLACK) ? (kr + 1) : (kr - 1);
        if (lr >= 0 && lr < 9) {
            int lsq = lr * 9 + kf;
            if (!((me == BLACK && lr == 0) || (me == WHITE && lr == 8)) && b->pieces[lsq] == EMPTY && nc < max_cands) {
                cands[nc++] = encode_move(DROP_OFFSET + LANCE, lsq, 0, make_piece(me, LANCE), 0);
            }
        }
    }
    return nc;
}

static uint32_t find_mate1_drop(Board *b) {
    uint32_t cands[24];
    int nc = collect_checking_drops(b, cands, 24);
    for (int i = 0; i < nc; i++) {
        uint32_t m = cands[i];
        make_move(b, m);
        int mated = !has_legal_move(b);
        unmake_move(b);
        if (mated) return m;
    }
    return MOVE_NONE;
}

static uint32_t find_mate3_drop(Board *b, int *out_plies) {
    int me = b->turn;
    const int8_t *hand = b->hands[me];
    int non_pawn_hand = hand[LANCE] + hand[KNIGHT] + hand[SILVER] + hand[GOLD] + hand[BISHOP] + hand[ROOK];
    if (non_pawn_hand < 2) return MOVE_NONE;

    uint32_t cands[24];
    int nc = collect_checking_drops(b, cands, 24);
    uint32_t evasions[MAX_MOVES];

    for (int i = 0; i < nc; i++) {
        uint32_t m = cands[i];
        make_move(b, m);
        int nev = gen_legal_moves(b, evasions, 0);
        if (nev == 0) {
            unmake_move(b);
            *out_plies = 1;
            return m;
        }
        if (nev <= 6) {
            int all_mated = 1;
            for (int e = 0; e < nev; e++) {
                make_move(b, evasions[e]);
                uint32_t m1 = find_mate1_drop(b);
                unmake_move(b);
                if (m1 == MOVE_NONE) {
                    all_mated = 0;
                    break;
                }
            }
            if (all_mated) {
                unmake_move(b);
                *out_plies = 3;
                return m;
            }
        }
        unmake_move(b);
    }
    return MOVE_NONE;
}

static int pvs(SearchWorker *w, int depth, int alpha, int beta, int ply, int allow_null, uint32_t prev_move, uint32_t excluded_move) {
    w->nodes++;
    if (check_stop(w)) return 0;

    Board *b = &w->board;
    if (ply >= MAX_PLY - 2) return eval_cached(w, b);

    if (ply > 0) {
        int rep = is_sennichite(b);
        if (rep == 1) return 0;
        if (rep == 2) return -MATE_SCORE + ply;
        if (rep == 3) return MATE_SCORE - ply;
    }

    int is_pv = (beta - alpha) > 1;
    int in_chk = b->check_hist[b->hist_len];
    if (in_chk && ply < w->iter_depth * 2 && ply < 40) depth++;

    if (depth <= 0) {
        return quiescence(w, alpha, beta, ply, 0);
    }

    uint64_t h = b->hash;
    int tt_depth = 0, tt_score = 0, tt_flag = 0, tt_hit = 0;
    uint32_t tt_move = MOVE_NONE;
    if (excluded_move == MOVE_NONE && tt_probe(h, &tt_depth, &tt_score, &tt_flag, &tt_move)) {
        tt_hit = 1;
        if (!is_pv && tt_depth >= depth) {
            int adj = score_from_tt(tt_score, ply);
            if (tt_flag == TT_EXACT) return adj;
            if (tt_flag == TT_LOWER && adj >= beta) return adj;
            if (tt_flag == TT_UPPER && adj <= alpha) return adj;
        }
    }

    /* Internal Iterative Reduction (IIR) */
    if (excluded_move == MOVE_NONE && depth >= 4 && tt_move == MOVE_NONE && !in_chk) {
        depth--;
    }

    /* Fast 1-ply / 3-ply non-pawn drop mate check */
    if (excluded_move == MOVE_NONE && !in_chk && depth <= 3 && abs(beta) < MATE_THRESHOLD) {
        if (depth <= 2) {
            uint32_t mate_m = find_mate1_drop(b);
            if (mate_m != MOVE_NONE) {
                int mscore = MATE_SCORE - (ply + 1);
                tt_store(h, depth, score_to_tt(mscore, ply), TT_EXACT, mate_m);
                return mscore;
            }
        } else {
            int mate_plies = 0;
            uint32_t mate_m = find_mate3_drop(b, &mate_plies);
            if (mate_m != MOVE_NONE) {
                int mscore = MATE_SCORE - (ply + mate_plies);
                tt_store(h, depth, score_to_tt(mscore, ply), TT_EXACT, mate_m);
                return mscore;
            }
        }
    }

    int raw_eval = in_chk ? -INF : eval_cached(w, b);
    int static_eval = raw_eval;
    if (!in_chk) {
        int corr = (int)w->corr_hist[b->turn][corr_hash_idx(b)] / 64;
        if (corr > 200) corr = 200;
        else if (corr < -200) corr = -200;
        static_eval += corr;
    }
    if (ply < MAX_PLY) w->eval_stack[ply] = static_eval;
    int improving = 0;
    if (!in_chk && ply >= 2 && ply < MAX_PLY && w->eval_stack[ply - 2] > -INF + 100) {
        improving = (static_eval > w->eval_stack[ply - 2]);
    }

    /* Reverse Futility Pruning (RFP) */
    if (excluded_move == MOVE_NONE && !is_pv && !in_chk && depth <= 4 && abs(beta) < MATE_THRESHOLD) {
        int rfp_margin = 105 * depth - (improving ? 35 : 0);
        if (static_eval - rfp_margin >= beta) return static_eval;
    }

    /* Razoring */
    if (excluded_move == MOVE_NONE && !is_pv && !in_chk && depth <= 2 && abs(alpha) < MATE_THRESHOLD) {
        if (static_eval + 260 + 180 * (depth - 1) <= alpha) {
            int q = quiescence(w, alpha, alpha + 1, ply, 0);
            if (w->aborted) return 0;
            if (q <= alpha) return q;
        }
    }

    /* Null Move Pruning (NMP) */
    if (excluded_move == MOVE_NONE && allow_null && !is_pv && !in_chk && depth >= 3 && abs(beta) < MATE_THRESHOLD && static_eval >= beta) {
        int r = 2 + depth / 5 + ((static_eval - beta > 250) ? 1 : 0);
        make_null_move(b);
        int score = -pvs(w, depth - 1 - r, -beta, -beta + 1, ply + 1, 0, MOVE_NONE, MOVE_NONE);
        unmake_null_move(b);
        if (w->aborted) return 0;
        if (score >= beta) return (score >= MATE_THRESHOLD) ? beta : score;
    }

    /* ProbCut */
    if (excluded_move == MOVE_NONE && !is_pv && !in_chk && depth >= 5 && abs(beta) < MATE_THRESHOLD) {
        int pc_beta = beta + 220;
        if (pc_beta < MATE_THRESHOLD && static_eval + 2600 >= pc_beta) {
            int need = pc_beta - static_eval;
            uint32_t pc_moves[MAX_MOVES];
            int pc_scores[MAX_MOVES];
            int pn = gen_legal_moves(b, pc_moves, 1);
            for (int i = 0; i < pn; i++) pc_scores[i] = mvv_lva(pc_moves[i]);
            int tried = 0;
            for (int i = 0; i < pn && tried < 6; i++) {
                uint32_t m = pick_best_move(pc_moves, pc_scores, i, pn);
                int cap = move_captured(m);
                int max_gain = cap ? CAPTURE_VALUE[cap & PIECE_TYPE_MASK] : 0;
                if (move_is_promote(m)) max_gain += PROMO_GAIN[move_piece(m) & PIECE_TYPE_MASK];
                if (max_gain < need) continue;
                int s = see_move(b, m);
                if (s < 0 || s < need) continue;
                tried++;
                make_move(b, m);
                int q = -quiescence(w, -pc_beta, -pc_beta + 1, ply + 1, 0);
                if (!w->aborted && q >= pc_beta) {
                    int ps = -pvs(w, depth - 4, -pc_beta, -pc_beta + 1, ply + 1, 1, m, MOVE_NONE);
                    unmake_move(b);
                    if (w->aborted) return 0;
                    if (ps >= pc_beta) {
                        tt_store(h, depth - 3, score_to_tt(ps, ply), TT_LOWER, m);
                        return ps;
                    }
                } else {
                    unmake_move(b);
                    if (w->aborted) return 0;
                }
            }
        }
    }

    uint32_t moves[MAX_MOVES];
    int scores[MAX_MOVES];
    int sees[MAX_MOVES];
    int n = gen_legal_moves(b, moves, 0);
    if (n == 0) return -MATE_SCORE + ply;

    score_moves(w, b, moves, scores, sees, n, tt_move, ply, prev_move);

    uint32_t k0 = (ply < MAX_PLY) ? w->killers[ply][0] : MOVE_NONE;
    uint32_t k1 = (ply < MAX_PLY) ? w->killers[ply][1] : MOVE_NONE;
    uint32_t cm = (prev_move != MOVE_NONE) ? w->countermove[move_piece(prev_move)][move_to_sq(prev_move)] : MOVE_NONE;

    uint32_t quiet_tried[MAX_MOVES];
    int quiet_cnt = 0;
    uint32_t cap_tried[MAX_MOVES];
    int cap_cnt = 0;

    int orig_alpha = alpha;
    int best_score = -INF;
    uint32_t best_move = MOVE_NONE;
    int searched_cnt = 0;

    for (int i = 0; i < n; i++) {
        int move_see = 0;
        uint32_t m = pick_best_move_ex(moves, scores, sees, i, n, &move_see);
        if (m == excluded_move) continue;
        int is_cap = (move_captured(m) != 0);
        int is_tactical = is_cap || move_is_promote(m);
        int is_special_quiet = (m == k0 || m == k1 || m == cm);

        /* Shallow futility pruning & zero-overhead LMP on late quiet moves/drops */
        if (!is_pv && !in_chk && !is_tactical && !is_special_quiet && depth <= 3 &&
            abs(alpha) < MATE_THRESHOLD) {
            if (depth <= 2 && searched_cnt >= (improving ? 5 : 3) &&
                static_eval + 150 * depth + (improving ? 60 : 0) <= alpha) {
                continue;
            }
            if (searched_cnt >= ((improving ? 6 : 3) + depth * depth * 3)) {
                continue;
            }
        }

        /* Conservative SEE pruning on clearly losing captures at shallow depth */
        if (!is_pv && !in_chk && is_tactical && depth <= 2 && searched_cnt >= 1 &&
            abs(alpha) < MATE_THRESHOLD && move_see < -120 * depth * depth) {
            continue;
        }

        /* Singular Extension for TT move */
        int ext = 0;
        if (m == tt_move && excluded_move == MOVE_NONE && tt_hit &&
            depth >= 7 && tt_depth >= depth - 3 && tt_flag != TT_UPPER &&
            abs(tt_score) < MATE_THRESHOLD && ply < w->iter_depth * 2) {
            int s_beta = score_from_tt(tt_score, ply) - 2 * depth;
            if (s_beta > -MATE_THRESHOLD) {
                int s_val = pvs(w, (depth - 1) / 2, s_beta - 1, s_beta, ply, allow_null, prev_move, m);
                if (w->aborted) return 0;
                if (s_val < s_beta) ext = 1;
            }
        }

        int drop_bad = 0;
        if (!is_pv && depth >= 3 && searched_cnt >= 3 && !in_chk && !is_tactical && move_is_drop(m)) {
            int to_sq = move_to_sq(m);
            if (is_square_attacked(b, to_sq, b->turn ^ 1)) {
                drop_bad = (see_move(b, m) < 0);
            }
        }

        int new_depth = depth - 1 + ext;
        make_move(b, m);
        int gives_chk = b->check_hist[b->hist_len];
        int score;
        if (searched_cnt == 0) {
            score = -pvs(w, new_depth, -beta, -alpha, ply + 1, 1, m, MOVE_NONE);
        } else {
            int red = 0;
            if (depth >= 3 && searched_cnt >= 3 && !in_chk && !is_tactical && !gives_chk) {
                int ld = (depth < 63) ? depth : 63;
                int lm = (searched_cnt < 63) ? searched_cnt : 63;
                red = LMR_TABLE[ld][lm];
                if (is_pv) red--;
                if (!improving) red++;
                if (is_special_quiet) red--;
                red -= (w->history[move_piece(m)][move_to_sq(m)] + get_cont_history(w, prev_move, m)) / 10000;
                if (drop_bad) red++;
                if (red < 0) red = 0;
                if (red >= new_depth) red = new_depth - 1;
            }
            score = -pvs(w, new_depth - red, -alpha - 1, -alpha, ply + 1, 1, m, MOVE_NONE);
            if (!w->aborted && score > alpha && red > 0) {
                score = -pvs(w, new_depth, -alpha - 1, -alpha, ply + 1, 1, m, MOVE_NONE);
            }
            if (!w->aborted && score > alpha && score < beta) {
                score = -pvs(w, new_depth, -beta, -alpha, ply + 1, 1, m, MOVE_NONE);
            }
        }
        unmake_move(b);
        if (w->aborted) return 0;

        searched_cnt++;
        if (best_move == MOVE_NONE || score > best_score) {
            best_score = score;
            best_move = m;
        }
        if (score > alpha) alpha = score;
        if (alpha >= beta) {
            int bonus = depth * depth * 32;
            if (!is_tactical) {
                if (ply < MAX_PLY && w->killers[ply][0] != m) {
                    w->killers[ply][1] = w->killers[ply][0];
                    w->killers[ply][0] = m;
                }
                if (prev_move != MOVE_NONE) {
                    w->countermove[move_piece(prev_move)][move_to_sq(prev_move)] = m;
                }
                update_history(&w->history[move_piece(m)][move_to_sq(m)], bonus);
                update_cont_history(w, prev_move, m, bonus);
                for (int q = 0; q < quiet_cnt; q++) {
                    uint32_t qm = quiet_tried[q];
                    update_history(&w->history[move_piece(qm)][move_to_sq(qm)], -bonus);
                    update_cont_history(w, prev_move, qm, -bonus);
                }
            } else if (is_cap) {
                int cpt = move_captured(m) & PIECE_TYPE_MASK;
                update_history(&w->cap_hist[move_piece(m)][move_to_sq(m)][cpt], bonus);
                for (int c = 0; c < cap_cnt; c++) {
                    uint32_t cmv = cap_tried[c];
                    int ccpt = move_captured(cmv) & PIECE_TYPE_MASK;
                    update_history(&w->cap_hist[move_piece(cmv)][move_to_sq(cmv)][ccpt], -bonus);
                }
            }
            break;
        }
        if (!is_tactical && quiet_cnt < MAX_MOVES) {
            quiet_tried[quiet_cnt++] = m;
        } else if (is_cap && cap_cnt < MAX_MOVES) {
            cap_tried[cap_cnt++] = m;
        }
    }

    if (best_move == MOVE_NONE) {
        return alpha;
    }

    int flag = (best_score <= orig_alpha) ? TT_UPPER : ((best_score >= beta) ? TT_LOWER : TT_EXACT);
    if (excluded_move == MOVE_NONE) {
        tt_store(h, depth, score_to_tt(best_score, ply), flag, best_move);
        if (!in_chk && abs(best_score) < MATE_THRESHOLD && move_captured(best_move) == 0 && !move_is_promote(best_move)) {
            if (flag == TT_EXACT || (flag == TT_LOWER && best_score > raw_eval) || (flag == TT_UPPER && best_score < raw_eval)) {
                update_corr_history(w, b, depth, best_score - raw_eval);
            }
        }
    }
    return best_score;
}

static void extract_pv(const Board *root, uint32_t first_move, uint32_t *out_pv, int *out_len) {
    Board tmp = *root;
    int len = 0;
    uint64_t seen[32];
    if (first_move != MOVE_NONE) {
        out_pv[len++] = first_move;
        seen[0] = tmp.hash;
        make_move(&tmp, first_move);
    }
    while (len < 24) {
        int dup = 0;
        for (int i = 0; i < len; i++) {
            if (seen[i] == tmp.hash) { dup = 1; break; }
        }
        if (dup) break;
        seen[len] = tmp.hash;

        int td, ts, tf;
        uint32_t tm = MOVE_NONE;
        if (!tt_probe(tmp.hash, &td, &ts, &tf, &tm) || tm == MOVE_NONE) break;

        uint32_t legal[MAX_MOVES];
        int nl = gen_legal_moves(&tmp, legal, 0);
        int ok = 0;
        for (int i = 0; i < nl; i++) {
            if (legal[i] == tm) { ok = 1; break; }
        }
        if (!ok) break;
        out_pv[len++] = tm;
        make_move(&tmp, tm);
    }
    *out_len = len;
}

static void *worker_entry(void *arg) {
    SearchWorker *w = (SearchWorker *)arg;
    Board *b = &w->board;

    uint32_t legal[MAX_MOVES];
    int n = gen_legal_moves(b, legal, 0);
    if (n == 0) {
        w->best_move = MOVE_NONE;
        w->best_score = -MATE_SCORE;
        w->completed_depth = 0;
        w->pv_len = 0;
        return NULL;
    }

    w->best_move = legal[0];
    w->best_score = 0;
    w->completed_depth = 0;
    w->pv[0] = legal[0];
    w->pv_len = 1;

    if (n == 1) {
        w->nodes = 1;
        w->completed_depth = 1;
        return NULL;
    }

    int start_depth = 1 + (w->thread_id & 1);
    if (start_depth > w->max_depth) start_depth = 1;

    uint32_t prev_best = MOVE_NONE;
    int prev_score = 0;
    int stable_iters = 0;

    for (int depth = start_depth; depth <= w->max_depth; depth++) {
        w->iter_depth = depth;
        int window = (depth >= 4 && abs(w->best_score) < MATE_THRESHOLD) ? 50 : INF;
        int alpha = (window < INF) ? (w->best_score - window) : -INF;
        int beta = (window < INF) ? (w->best_score + window) : INF;

        uint32_t cur_best = w->best_move;
        int cur_score = -INF;

        for (;;) {
            int td, ts, tf;
            uint32_t tt_move = MOVE_NONE;
            tt_probe(b->hash, &td, &ts, &tf, &tt_move);

            int scores[MAX_MOVES];
            int sees[MAX_MOVES];
            score_moves(w, b, legal, scores, sees, n, (w->completed_depth > 0) ? w->best_move : tt_move, 0, MOVE_NONE);

            int a = alpha;
            cur_score = -INF;
            cur_best = w->best_move;

            for (int i = 0; i < n; i++) {
                uint32_t m = pick_best_move_ex(legal, scores, sees, i, n, NULL);
                int is_tactical = (move_captured(m) != 0) || move_is_promote(m);
                int root_in_chk = b->check_hist[b->hist_len];
                make_move(b, m);
                int gives_chk = b->check_hist[b->hist_len];
                int score;
                if (i == 0) {
                    score = -pvs(w, depth - 1, -beta, -a, 1, 1, m, MOVE_NONE);
                } else {
                    int red = 0;
                    if (depth >= 4 && i >= 6 && !root_in_chk && !is_tactical && !gives_chk) {
                        red = (i >= 16 && depth >= 6) ? 2 : 1;
                        if (red >= depth) red = depth - 1;
                    }
                    score = -pvs(w, depth - 1 - red, -a - 1, -a, 1, 1, m, MOVE_NONE);
                    if (!w->aborted && score > a && red > 0) {
                        score = -pvs(w, depth - 1, -a - 1, -a, 1, 1, m, MOVE_NONE);
                    }
                    if (!w->aborted && score > a && score < beta) {
                        score = -pvs(w, depth - 1, -beta, -a, 1, 1, m, MOVE_NONE);
                    }
                }
                unmake_move(b);
                if (w->aborted) break;

                if (score > cur_score) {
                    cur_score = score;
                    cur_best = m;
                }
                if (score > a) a = score;
                if (a >= beta) break;
            }
            if (w->aborted) break;

            if (window < INF && (cur_score <= alpha || cur_score >= beta)) {
                window *= 2;
                if (window >= 600) {
                    alpha = -INF; beta = INF; window = INF;
                } else {
                    alpha = w->best_score - window;
                    beta = w->best_score + window;
                    if (alpha < -INF) alpha = -INF;
                    if (beta > INF) beta = INF;
                }
                continue;
            }
            break;
        }

        if (w->aborted) break;
        w->best_move = cur_best;
        w->best_score = cur_score;
        w->completed_depth = depth;
        tt_store(b->hash, depth, score_to_tt(cur_score, 0), TT_EXACT, cur_best);
        extract_pv(b, cur_best, w->pv, &w->pv_len);

        if (abs(cur_score) >= MATE_THRESHOLD) {
            if (w->thread_id == 0) {
                atomic_store_explicit(&g_stop_flag, 1, memory_order_relaxed);
            }
            break;
        }

        if (w->thread_id == 0 && w->has_deadline && depth >= 7) {
            if (cur_best == prev_best && abs(cur_score - prev_score) <= 35) {
                stable_iters++;
            } else {
                stable_iters = 0;
            }
            if (stable_iters >= 4 && (now_ms() - w->start_ms) >= (double)w->time_limit_ms * 0.60) {
                atomic_store_explicit(&g_stop_flag, 1, memory_order_relaxed);
                break;
            }
        }
        prev_best = cur_best;
        prev_score = cur_score;
    }
    return NULL;
}

/* ============================================================
 * Exported C API (for Python ctypes)
 * ============================================================ */
void core_init(int tt_mb) {
    if (!g_initialized) {
        init_tables();
        const char *env_clamp = getenv("SHOGIAI_NNUE_CLAMP");
        if (env_clamp && env_clamp[0] != '\0') {
            int v = atoi(env_clamp);
            g_nnue_clamp_override = (v > 0) ? v : 0;
        }
        const char *env_mat = getenv("SHOGIAI_NNUE_MAT_PCT");
        if (env_mat && env_mat[0] != '\0') {
            int v = atoi(env_mat);
            g_nnue_mat_pct_override = (v >= 0) ? v : -1;
        }
        const char *env_scale = getenv("SHOGIAI_NNUE_SCALE_PCT");
        if (env_scale && env_scale[0] != '\0') {
            int v = atoi(env_scale);
            g_nnue_scale_pct = (v > 0) ? v : 100;
        }
        g_initialized = 1;
    }
    if (tt_mb < 4) tt_mb = 4;
    if (tt_mb > 512) tt_mb = 512;
    size_t target_buckets = ((size_t)tt_mb * 1024ULL * 1024ULL) / sizeof(TTBucket);
    size_t cap = 256;
    while (cap * 2 <= target_buckets) cap *= 2;
    if (g_tt == NULL || g_tt_num_buckets != cap) {
        if (g_tt) free(g_tt);
        g_tt = (TTBucket *)calloc(cap, sizeof(TTBucket));
        g_tt_num_buckets = cap;
        g_tt_bucket_mask = cap - 1;
    }
    if (g_workers == NULL) {
        g_workers = (SearchWorker *)calloc(MAX_THREADS, sizeof(SearchWorker));
    }
}

void core_clear_tt(void) {
    if (g_tt && g_tt_num_buckets > 0) {
        memset(g_tt, 0, g_tt_num_buckets * sizeof(TTBucket));
    }
    g_tt_gen = 0;
    if (g_workers) {
        for (int t = 0; t < MAX_THREADS; t++) {
            memset(g_workers[t].eval_key, 0, sizeof(g_workers[t].eval_key));
            memset(g_workers[t].corr_hist, 0, sizeof(g_workers[t].corr_hist));
            if (g_workers[t].cont_hist) {
                memset(g_workers[t].cont_hist, 0, CONT_HIST_SIZE * sizeof(int16_t));
            }
        }
    }
}

void core_request_stop(void) {
    atomic_store_explicit(&g_stop_flag, 1, memory_order_relaxed);
}

static void load_board(Board *b, const int8_t *pieces, const int8_t *hands_flat, int turn, int ply) {
    memset(b, 0, sizeof(Board));
    b->king_sq[0] = -1;
    b->king_sq[1] = -1;
    int mat = 0;
    for (int sq = 0; sq < NUM_SQ; sq++) {
        int p = pieces[sq];
        b->pieces[sq] = (int8_t)p;
        if (!p) continue;
        bb_set(b, p >> 4, sq);
        int pt = p & PIECE_TYPE_MASK;
        if (pt == KING) {
            b->king_sq[p >> 4] = sq;
        } else {
            mat += ((p >> 4) == BLACK) ? PIECE_VALUE[pt] : -PIECE_VALUE[pt];
        }
    }
    for (int c = 0; c < 2; c++) {
        for (int pt = 0; pt < 8; pt++) {
            int cnt = hands_flat[c * 8 + pt];
            b->hands[c][pt] = (int8_t)cnt;
            if (pt >= 1 && pt <= 7) {
                mat += (c == BLACK) ? (cnt * HAND_VALUE[pt]) : -(cnt * HAND_VALUE[pt]);
            }
        }
    }
    b->material = mat;
    b->turn = turn;
    b->ply = ply;
    b->hash = compute_full_hash(b);
    b->hist_len = 0;
    b->hash_hist[0] = b->hash;
    b->check_hist[0] = (int8_t)is_in_check(b, turn);
}

int core_generate_legal_moves(const int8_t *pieces, const int8_t *hands_flat, int turn, uint32_t *out_moves) {
    if (!g_initialized) core_init(32);
    Board b;
    load_board(&b, pieces, hands_flat, turn, 1);
    return gen_legal_moves(&b, out_moves, 0);
}

int core_load_nnue(const char *path) {
    if (!g_initialized) core_init(64);
    int ok = nnue_load_file(path);
    core_clear_tt();
    return ok;
}

void core_unload_nnue(void) {
    nnue_unload();
    core_clear_tt();
}

int core_is_nnue_loaded(void) {
    return g_nnue_loaded;
}

void core_set_nnue_clamp(int clamp) {
    g_nnue_clamp_override = (clamp > 0) ? clamp : 0;
    core_clear_tt();
}

int core_get_nnue_clamp(void) {
    return (g_nnue_clamp_override >= 0) ? g_nnue_clamp_override : ((g_nnue.version < 2) ? 500 : 0);
}

void core_set_nnue_mat_pct(int pct) {
    g_nnue_mat_pct_override = (pct >= 0) ? pct : -1;
    core_clear_tt();
}

int core_get_nnue_mat_pct(void) {
    return (g_nnue_mat_pct_override >= 0) ? g_nnue_mat_pct_override : ((g_nnue.version >= 2) ? 50 : 100);
}

void core_set_nnue_scale_pct(int pct) {
    g_nnue_scale_pct = (pct > 0) ? pct : 100;
    core_clear_tt();
}

int core_get_nnue_scale_pct(void) {
    return g_nnue_scale_pct;
}

int core_verify_nnue_incremental(
    const int8_t *pieces,
    const int8_t *hands_flat,
    int turn,
    const uint32_t *moves,
    int n_moves
) {
    if (!g_initialized) core_init(32);
    if (!g_nnue_loaded) return 0;

    Board b;
    load_board(&b, pieces, hands_flat, turn, 1);
    NNUEState *st = (NNUEState *)calloc(1, sizeof(NNUEState));
    if (!st) return -9999;
    b.nnue = st;
    nnue_refresh_state(st, b.pieces, b.hands, b.king_sq);

    int ok = 1;
    for (int i = 0; i < n_moves; i++) {
        int inc_val = nnue_evaluate_state(st, b.pieces, b.hands, b.king_sq, b.turn);
        int16_t acc_own[HALFKP_MAX_L1] __attribute__((aligned(16)));
        int16_t acc_opp[HALFKP_MAX_L1] __attribute__((aligned(16)));
        nnue_refresh_perspective(acc_own, b.pieces, b.hands, b.king_sq, b.turn);
        nnue_refresh_perspective(acc_opp, b.pieces, b.hands, b.king_sq, b.turn ^ 1);
        int full_val = nnue_forward_acc(acc_own, acc_opp);
        if (inc_val != full_val) {
            ok = -(i + 1);
            break;
        }
        make_move(&b, moves[i]);
    }
    if (ok == 1) {
        int inc_val = nnue_evaluate_state(st, b.pieces, b.hands, b.king_sq, b.turn);
        int16_t acc_own[HALFKP_MAX_L1] __attribute__((aligned(16)));
        int16_t acc_opp[HALFKP_MAX_L1] __attribute__((aligned(16)));
        nnue_refresh_perspective(acc_own, b.pieces, b.hands, b.king_sq, b.turn);
        nnue_refresh_perspective(acc_opp, b.pieces, b.hands, b.king_sq, b.turn ^ 1);
        int full_val = nnue_forward_acc(acc_own, acc_opp);
        if (inc_val != full_val) ok = -(n_moves + 1);
    }

    free(st);
    return ok;
}

int core_evaluate(const int8_t *pieces, const int8_t *hands_flat, int turn) {
    if (!g_initialized) core_init(32);
    Board b;
    load_board(&b, pieces, hands_flat, turn, 1);
    return evaluate(&b);
}

void core_search(
    const int8_t *pieces,
    const int8_t *hands_flat,
    int turn,
    int ply,
    const uint64_t *hash_hist,
    const int8_t *check_hist,
    int hist_count,
    int time_limit_ms,
    int max_depth,
    uint64_t nodes_limit,
    int num_threads,
    uint32_t *out_best_move,
    int *out_score,
    int *out_depth,
    uint64_t *out_nodes,
    uint32_t *out_pv,
    int *out_pv_len
) {
    if (!g_initialized) core_init(64);
    if (num_threads < 1) num_threads = 1;
    if (num_threads > MAX_THREADS) num_threads = MAX_THREADS;
    if (max_depth < 1) max_depth = 1;
    if (max_depth > 60) max_depth = 60;

    Board root;
    load_board(&root, pieces, hands_flat, turn, ply);
    if (hist_count > 0) {
        int copy_n = (hist_count < MAX_HIST - 64) ? hist_count : (MAX_HIST - 64);
        int start = hist_count - copy_n;
        for (int i = 0; i < copy_n; i++) {
            root.hash_hist[i] = hash_hist[start + i];
            root.check_hist[i] = check_hist ? check_hist[start + i] : 0;
        }
        root.hist_len = copy_n - 1;
        root.hash = root.hash_hist[root.hist_len];
        root.check_hist[root.hist_len] = (int8_t)is_in_check(&root, root.turn);
    }

    g_tt_gen = (uint8_t)((g_tt_gen + 1u) & 0x3Fu);
    atomic_store_explicit(&g_stop_flag, 0, memory_order_relaxed);
    double start_t = now_ms();
    double deadline = (time_limit_ms > 0) ? (start_t + (double)time_limit_ms) : 0.0;
    int has_deadline = (time_limit_ms > 0);

    if (g_workers == NULL) {
        g_workers = (SearchWorker *)calloc(MAX_THREADS, sizeof(SearchWorker));
    }
    SearchWorker *workers = g_workers;
    pthread_t threads[MAX_THREADS];

    for (int t = 0; t < num_threads; t++) {
        SearchWorker *w = &workers[t];
        if (w->cont_hist == NULL) {
            w->cont_hist = (int16_t *)calloc(CONT_HIST_SIZE, sizeof(int16_t));
        }
        w->thread_id = t;
        w->board = root;
        if (g_nnue_loaded) {
            w->board.nnue = &w->nnue_state;
            nnue_refresh_state(&w->nnue_state, w->board.pieces, w->board.hands, w->board.king_sq);
        } else {
            w->board.nnue = NULL;
        }
        w->max_depth = max_depth;
        w->nodes_limit = (t == 0) ? nodes_limit : 0;
        w->start_ms = start_t;
        w->deadline_ms = deadline;
        w->time_limit_ms = time_limit_ms;
        w->has_deadline = has_deadline;
        w->nodes = 0;
        w->aborted = 0;
        w->iter_depth = 0;
        w->best_move = MOVE_NONE;
        w->best_score = 0;
        w->completed_depth = 0;
        w->pv_len = 0;
        memset(w->killers, 0, sizeof(w->killers));
        memset(w->countermove, 0, sizeof(w->countermove));
        memset(w->history, 0, sizeof(w->history));
        memset(w->cap_hist, 0, sizeof(w->cap_hist));
        memset(w->eval_stack, 0, sizeof(w->eval_stack));
    }

    pthread_attr_t attr;
    int has_attr = (pthread_attr_init(&attr) == 0);
    if (has_attr) {
        pthread_attr_setstacksize(&attr, 8 * 1024 * 1024);
    }
    for (int t = 1; t < num_threads; t++) {
        pthread_create(&threads[t], has_attr ? &attr : NULL, worker_entry, &workers[t]);
    }
    if (has_attr) {
        pthread_attr_destroy(&attr);
    }
    worker_entry(&workers[0]);
    atomic_store_explicit(&g_stop_flag, 1, memory_order_relaxed);
    for (int t = 1; t < num_threads; t++) {
        pthread_join(threads[t], NULL);
    }

    uint64_t total_nodes = 0;
    int best_w = 0;
    for (int t = 0; t < num_threads; t++) {
        total_nodes += workers[t].nodes;
        if (workers[t].best_move != MOVE_NONE && workers[t].completed_depth > workers[best_w].completed_depth) {
            best_w = t;
        }
    }

    *out_best_move = workers[best_w].best_move;
    *out_score = workers[best_w].best_score;
    *out_depth = workers[best_w].completed_depth;
    *out_nodes = total_nodes;
    *out_pv_len = workers[best_w].pv_len;
    for (int i = 0; i < workers[best_w].pv_len && i < 32; i++) {
        out_pv[i] = workers[best_w].pv[i];
    }
}
