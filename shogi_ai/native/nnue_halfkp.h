#ifndef SHOGIAI_NNUE_HALFKP_H
#define SHOGIAI_NNUE_HALFKP_H

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

/* ============================================================
 * HalfKP NNUE Constants & Binary Format
 * ============================================================
 * Binary format (little-endian):
 *   16 bytes: magic "SHOGIAI_HALFKP1\0"
 *   uint32_t header[8]:
 *     [0] version = 1
 *     [1] fe_end  = 2182
 *     [2] l1      = 256
 *     [3] l2      = 32
 *     [4] l3      = 32
 *     [5] qa      = 127
 *     [6] qb      = 64
 *     [7] eval_scale = 600
 *   int16_t ft_bias[256]
 *   int16_t ft_weight[176742 * 256]   (~90.5 MB)
 *   int32_t l1_bias[32]
 *   int8_t  l1_weight[32 * 512]
 *   int32_t l2_bias[32]
 *   int8_t  l2_weight[32 * 32]
 *   int32_t out_bias[1]
 *   int8_t  out_weight[32]
 */

#define HALFKP_MAGIC "SHOGIAI_HALFKP1"
#define HALFKP_VERSION 1u
#define HALFKP_KING_SQ 81
#define HALFKP_BOARD_PT_TYPES 13 /* PAWN..ROOK (7) + PRO_PAWN..DRAGON (6), excluding KING */
#define HALFKP_BOARD_FE_DIM (2 * HALFKP_BOARD_PT_TYPES * 81) /* 2106 */
#define HALFKP_HAND_SIDE_DIM 38 /* 18+4+4+4+4+2+2 */
#define HALFKP_FE_END (HALFKP_BOARD_FE_DIM + 2 * HALFKP_HAND_SIDE_DIM) /* 2182 */
#define HALFKP_DIMS (HALFKP_KING_SQ * HALFKP_FE_END) /* 176742 */

#define HALFKP_L1 256
#define HALFKP_L2 32
#define HALFKP_L3 32
#define HALFKP_QA 127
#define HALFKP_QB 64
#define HALFKP_EVAL_SCALE 600

#define HALFKP_MAX_STACK 144

typedef struct {
    int16_t *ft_bias;   /* [HALFKP_L1] */
    int16_t *ft_weight; /* [HALFKP_DIMS * HALFKP_L1] */
    int32_t l1_bias[HALFKP_L2];
    int8_t  l1_weight[HALFKP_L2 * (HALFKP_L1 * 2)];
    int32_t l2_bias[HALFKP_L3];
    int8_t  l2_weight[HALFKP_L3 * HALFKP_L2];
    int32_t out_bias;
    int8_t  out_weight[HALFKP_L3];
    int32_t eval_scale;
} HalfKPWeights;

typedef struct {
    int16_t acc[HALFKP_MAX_STACK][2][HALFKP_L1] __attribute__((aligned(16)));
    int ply;
} NNUEState;

static HalfKPWeights g_nnue;
static int g_nnue_loaded = 0;

/* Maps piece_type (1..14) -> 0..12, KING(8) -> -1 */
static const int HALFKP_PT_IDX[16] = {
    -1, /* 0 EMPTY */
     0, /* 1 PAWN */
     1, /* 2 LANCE */
     2, /* 3 KNIGHT */
     3, /* 4 SILVER */
     4, /* 5 GOLD */
     5, /* 6 BISHOP */
     6, /* 7 ROOK */
    -1, /* 8 KING */
     7, /* 9 PRO_PAWN */
     8, /* 10 PRO_LANCE */
     9, /* 11 PRO_KNIGHT */
    10, /* 12 PRO_SILVER */
    11, /* 13 HORSE */
    12, /* 14 DRAGON */
    -1
};

static const int HALFKP_HAND_MAX[8] = { 0, 18, 4, 4, 4, 4, 2, 2 };
static const int HALFKP_HAND_OFF[8] = { 0, 0, 18, 22, 26, 30, 34, 36 };

static inline int halfkp_board_index(int persp, int ksq_raw, int piece, int sq) {
    int pt = piece & 15;
    int pt_idx = HALFKP_PT_IDX[pt];
    if (pt_idx < 0) return -1;
    int p_color = piece >> 4;
    int rel_color = (p_color == persp) ? 0 : 1;
    int rel_ksq = (persp == 0) ? ksq_raw : (80 - ksq_raw);
    int rel_sq = (persp == 0) ? sq : (80 - sq);
    int fe = (rel_color * HALFKP_BOARD_PT_TYPES + pt_idx) * 81 + rel_sq;
    return rel_ksq * HALFKP_FE_END + fe;
}

static inline int halfkp_hand_index(int persp, int ksq_raw, int owner, int pt, int rank_1based) {
    if (pt < 1 || pt > 7) return -1;
    int max_c = HALFKP_HAND_MAX[pt];
    if (rank_1based < 1 || rank_1based > max_c) return -1;
    int rel_color = (owner == persp) ? 0 : 1;
    int rel_ksq = (persp == 0) ? ksq_raw : (80 - ksq_raw);
    int fe = HALFKP_BOARD_FE_DIM + rel_color * HALFKP_HAND_SIDE_DIM + HALFKP_HAND_OFF[pt] + (rank_1based - 1);
    return rel_ksq * HALFKP_FE_END + fe;
}

static inline void ft_add_feature(int16_t *dst, int feat_idx) {
    if (feat_idx < 0) return;
    const int16_t *w = &g_nnue.ft_weight[(size_t)feat_idx * HALFKP_L1];
#ifdef __ARM_NEON
    for (int i = 0; i < HALFKP_L1; i += 8) {
        int16x8_t a = vld1q_s16(&dst[i]);
        int16x8_t b = vld1q_s16(&w[i]);
        vst1q_s16(&dst[i], vaddq_s16(a, b));
    }
#else
    for (int i = 0; i < HALFKP_L1; i++) {
        dst[i] = (int16_t)(dst[i] + w[i]);
    }
#endif
}

static inline void ft_sub_feature(int16_t *dst, int feat_idx) {
    if (feat_idx < 0) return;
    const int16_t *w = &g_nnue.ft_weight[(size_t)feat_idx * HALFKP_L1];
#ifdef __ARM_NEON
    for (int i = 0; i < HALFKP_L1; i += 8) {
        int16x8_t a = vld1q_s16(&dst[i]);
        int16x8_t b = vld1q_s16(&w[i]);
        vst1q_s16(&dst[i], vsubq_s16(a, b));
    }
#else
    for (int i = 0; i < HALFKP_L1; i++) {
        dst[i] = (int16_t)(dst[i] - w[i]);
    }
#endif
}

static void nnue_refresh_perspective(
    int16_t *dst,
    const int8_t *pieces,
    const int8_t hands[2][8],
    const int king_sq[2],
    int persp
) {
    memcpy(dst, g_nnue.ft_bias, HALFKP_L1 * sizeof(int16_t));
    int ksq = king_sq[persp];
    if (ksq < 0) return;

    for (int sq = 0; sq < 81; sq++) {
        int p = pieces[sq];
        if (!p || (p & 15) == 8) continue;
        int idx = halfkp_board_index(persp, ksq, p, sq);
        ft_add_feature(dst, idx);
    }
    for (int owner = 0; owner < 2; owner++) {
        for (int pt = 1; pt <= 7; pt++) {
            int cnt = hands[owner][pt];
            if (cnt > HALFKP_HAND_MAX[pt]) cnt = HALFKP_HAND_MAX[pt];
            for (int r = 1; r <= cnt; r++) {
                int idx = halfkp_hand_index(persp, ksq, owner, pt, r);
                ft_add_feature(dst, idx);
            }
        }
    }
}

static void nnue_refresh_state(
    NNUEState *st,
    const int8_t *pieces,
    const int8_t hands[2][8],
    const int king_sq[2]
) {
    st->ply = 0;
    nnue_refresh_perspective(st->acc[0][0], pieces, hands, king_sq, 0);
    nnue_refresh_perspective(st->acc[0][1], pieces, hands, king_sq, 1);
}

static void nnue_push_move(
    NNUEState *st,
    const int8_t *pieces_after,
    const int8_t hands_after[2][8],
    const int king_sq_after[2],
    int mover_color,
    int is_drop,
    int from_sq,
    int to_sq,
    int moved_piece,
    int placed_piece,
    int captured_piece,
    int cap_hand_pt,
    int old_cap_cnt,
    int old_drop_cnt
) {
    int prev_ply = st->ply;
    int cur_ply = prev_ply + 1;
    if (cur_ply >= HALFKP_MAX_STACK) {
        st->ply = cur_ply;
        return;
    }
    st->ply = cur_ply;

    int moved_is_king = (!is_drop) && ((moved_piece & 15) == 8);

    for (int persp = 0; persp < 2; persp++) {
        int16_t *dst = st->acc[cur_ply][persp];
        if (moved_is_king && persp == mover_color) {
            nnue_refresh_perspective(dst, pieces_after, hands_after, king_sq_after, persp);
            continue;
        }
        memcpy(dst, st->acc[prev_ply][persp], HALFKP_L1 * sizeof(int16_t));
        int ksq = king_sq_after[persp];
        if (ksq < 0) continue;

        if (is_drop) {
            int drop_pt = from_sq - 80;
            ft_sub_feature(dst, halfkp_hand_index(persp, ksq, mover_color, drop_pt, old_drop_cnt));
            ft_add_feature(dst, halfkp_board_index(persp, ksq, placed_piece, to_sq));
        } else {
            if (!moved_is_king) {
                ft_sub_feature(dst, halfkp_board_index(persp, ksq, moved_piece, from_sq));
                ft_add_feature(dst, halfkp_board_index(persp, ksq, placed_piece, to_sq));
            }
            if (captured_piece) {
                ft_sub_feature(dst, halfkp_board_index(persp, ksq, captured_piece, to_sq));
                ft_add_feature(dst, halfkp_hand_index(persp, ksq, mover_color, cap_hand_pt, old_cap_cnt + 1));
            }
        }
    }
}

static inline void nnue_pop_move(NNUEState *st) {
    if (st->ply > 0) st->ply--;
}

static inline int16_t nnue_clamp_i16(int v, int lo, int hi) {
    return (v < lo) ? (int16_t)lo : ((v > hi) ? (int16_t)hi : (int16_t)v);
}

static int nnue_forward_acc(const int16_t *acc_own, const int16_t *acc_opp) {
    uint8_t x1[HALFKP_L1 * 2] __attribute__((aligned(16)));
    for (int i = 0; i < HALFKP_L1; i++) {
        x1[i] = (uint8_t)nnue_clamp_i16(acc_own[i], 0, HALFKP_QA);
        x1[HALFKP_L1 + i] = (uint8_t)nnue_clamp_i16(acc_opp[i], 0, HALFKP_QA);
    }

    uint8_t x2[HALFKP_L2] __attribute__((aligned(16)));
    for (int o = 0; o < HALFKP_L2; o++) {
        int32_t sum = g_nnue.l1_bias[o];
        const int8_t *w = &g_nnue.l1_weight[o * (HALFKP_L1 * 2)];
#ifdef __ARM_NEON
        int32x4_t vacc = vdupq_n_s32(0);
        for (int i = 0; i < HALFKP_L1 * 2; i += 8) {
            int16x8_t vx = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(&x1[i])));
            int16x8_t vw = vmovl_s8(vld1_s8(&w[i]));
            vacc = vmlal_s16(vacc, vget_low_s16(vx), vget_low_s16(vw));
            vacc = vmlal_s16(vacc, vget_high_s16(vx), vget_high_s16(vw));
        }
        sum += vaddvq_s32(vacc);
#else
        for (int i = 0; i < HALFKP_L1 * 2; i++) {
            sum += (int32_t)x1[i] * (int32_t)w[i];
        }
#endif
        int32_t act = sum / HALFKP_QB;
        x2[o] = (uint8_t)((act < 0) ? 0 : ((act > 127) ? 127 : act));
    }

    uint8_t x3[HALFKP_L3] __attribute__((aligned(16)));
    for (int o = 0; o < HALFKP_L3; o++) {
        int32_t sum = g_nnue.l2_bias[o];
        const int8_t *w = &g_nnue.l2_weight[o * HALFKP_L2];
        for (int i = 0; i < HALFKP_L2; i++) {
            sum += (int32_t)x2[i] * (int32_t)w[i];
        }
        int32_t act = sum / HALFKP_QB;
        x3[o] = (uint8_t)((act < 0) ? 0 : ((act > 127) ? 127 : act));
    }

    int32_t out = g_nnue.out_bias;
    for (int i = 0; i < HALFKP_L3; i++) {
        out += (int32_t)x3[i] * (int32_t)g_nnue.out_weight[i];
    }
    return (int)(((int64_t)out * g_nnue.eval_scale) / (HALFKP_QA * HALFKP_QB));
}

static inline int nnue_evaluate_state(const NNUEState *st, int turn) {
    int p = (st->ply < HALFKP_MAX_STACK) ? st->ply : (HALFKP_MAX_STACK - 1);
    if (turn == 0) {
        return nnue_forward_acc(st->acc[p][0], st->acc[p][1]);
    }
    return nnue_forward_acc(st->acc[p][1], st->acc[p][0]);
}

static void nnue_unload(void) {
    if (g_nnue.ft_bias) { free(g_nnue.ft_bias); g_nnue.ft_bias = NULL; }
    if (g_nnue.ft_weight) { free(g_nnue.ft_weight); g_nnue.ft_weight = NULL; }
    g_nnue_loaded = 0;
}

static int nnue_load_file(const char *path) {
    FILE *fp = fopen(path, "rb");
    if (!fp) return 0;

    char magic[16];
    if (fread(magic, 1, 16, fp) != 16 || memcmp(magic, HALFKP_MAGIC, 15) != 0) {
        fclose(fp);
        return 0;
    }

    uint32_t hdr[8];
    if (fread(hdr, sizeof(uint32_t), 8, fp) != 8) {
        fclose(fp);
        return 0;
    }
    if (hdr[0] != HALFKP_VERSION || hdr[1] != HALFKP_FE_END ||
        hdr[2] != HALFKP_L1 || hdr[3] != HALFKP_L2 || hdr[4] != HALFKP_L3) {
        fclose(fp);
        return 0;
    }

    nnue_unload();
    g_nnue.eval_scale = (int32_t)(hdr[7] > 0 ? hdr[7] : HALFKP_EVAL_SCALE);

    size_t ft_w_count = (size_t)HALFKP_DIMS * HALFKP_L1;
    g_nnue.ft_bias = (int16_t *)malloc(HALFKP_L1 * sizeof(int16_t));
    g_nnue.ft_weight = (int16_t *)malloc(ft_w_count * sizeof(int16_t));
    if (!g_nnue.ft_bias || !g_nnue.ft_weight) {
        nnue_unload();
        fclose(fp);
        return 0;
    }

    int ok = 1;
    ok = ok && (fread(g_nnue.ft_bias, sizeof(int16_t), HALFKP_L1, fp) == HALFKP_L1);
    ok = ok && (fread(g_nnue.ft_weight, sizeof(int16_t), ft_w_count, fp) == ft_w_count);
    ok = ok && (fread(g_nnue.l1_bias, sizeof(int32_t), HALFKP_L2, fp) == HALFKP_L2);
    ok = ok && (fread(g_nnue.l1_weight, sizeof(int8_t), HALFKP_L2 * (HALFKP_L1 * 2), fp) == HALFKP_L2 * (HALFKP_L1 * 2));
    ok = ok && (fread(g_nnue.l2_bias, sizeof(int32_t), HALFKP_L3, fp) == HALFKP_L3);
    ok = ok && (fread(g_nnue.l2_weight, sizeof(int8_t), HALFKP_L3 * HALFKP_L2, fp) == HALFKP_L3 * HALFKP_L2);
    ok = ok && (fread(&g_nnue.out_bias, sizeof(int32_t), 1, fp) == 1);
    ok = ok && (fread(g_nnue.out_weight, sizeof(int8_t), HALFKP_L3, fp) == HALFKP_L3);

    fclose(fp);
    if (!ok) {
        nnue_unload();
        return 0;
    }
    g_nnue_loaded = 1;
    return 1;
}

#endif /* SHOGIAI_NNUE_HALFKP_H */
