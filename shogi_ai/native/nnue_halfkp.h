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
#define HALFKP_MAGIC_V2 "SHOGIAI_HALFKP2"
#define HALFKP_VERSION 1u
#define HALFKP_VERSION_V2 2u
#define HALFKP_KING_SQ 81
#define HALFKP_BOARD_PT_TYPES 13 /* PAWN..ROOK (7) + PRO_PAWN..DRAGON (6), excluding KING */
#define HALFKP_BOARD_FE_DIM (2 * HALFKP_BOARD_PT_TYPES * 81) /* 2106 */
#define HALFKP_HAND_SIDE_DIM 38 /* 18+4+4+4+4+2+2 */
#define HALFKP_FE_END (HALFKP_BOARD_FE_DIM + 2 * HALFKP_HAND_SIDE_DIM) /* 2182 */
#define HALFKP_DIMS (HALFKP_KING_SQ * HALFKP_FE_END) /* 176742 */

#define HALFKP_L1 256
#define HALFKP_MAX_L1 512
#define HALFKP_L2 32
#define HALFKP_L3 32
#define HALFKP_QA 127
#define HALFKP_QB 64
#define HALFKP_EVAL_SCALE 600

#define HALFKP_ACT_CRELU  0
#define HALFKP_ACT_SCRELU 1

#define HALFKP_MAX_STACK 144

typedef struct {
    int16_t *ft_bias;   /* [l1] */
    int16_t *ft_weight; /* [HALFKP_DIMS * l1] */
    int32_t l1_bias[HALFKP_L2];
    int8_t  l1_weight[HALFKP_L2 * (HALFKP_MAX_L1 * 2)];
    int32_t l2_bias[HALFKP_L3];
    int8_t  l2_weight[HALFKP_L3 * HALFKP_L2];
    int32_t out_bias;
    int8_t  out_weight[HALFKP_L3];
    int32_t eval_scale;
    int32_t version;
    int32_t l1;
    int32_t act_type;
    int32_t qa;
    int32_t qb;
    int32_t out_qa;
} HalfKPWeights;

typedef struct {
    int8_t mover_color;
    int8_t is_drop;
    int8_t from_sq;
    int8_t to_sq;
    int8_t moved_piece;
    int8_t placed_piece;
    int8_t captured_piece;
    int8_t cap_hand_pt;
    int8_t old_cap_cnt;
    int8_t old_drop_cnt;
    int8_t king_sq_after[2];
} NNUEDirty;

typedef struct {
    int16_t acc[HALFKP_MAX_L1] __attribute__((aligned(16)));
    int8_t  pieces[81];
    int8_t  hands[2][8];
    uint8_t valid;
} FinnyEntry;

typedef struct {
    int16_t acc[HALFKP_MAX_STACK][2][HALFKP_MAX_L1] __attribute__((aligned(16)));
    NNUEDirty dirty[HALFKP_MAX_STACK];
    uint8_t computed[HALFKP_MAX_STACK][2];
    FinnyEntry finny[2][HALFKP_KING_SQ];
    uint32_t finny_gen;
    int ply;
} NNUEState;

static HalfKPWeights g_nnue;
static int g_nnue_loaded = 0;
static uint32_t g_nnue_gen = 1;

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
    const int l1 = g_nnue.l1;
    const int16_t *w = &g_nnue.ft_weight[(size_t)feat_idx * (size_t)l1];
#ifdef __ARM_NEON
    for (int i = 0; i < l1; i += 8) {
        int16x8_t a = vld1q_s16(&dst[i]);
        int16x8_t b = vld1q_s16(&w[i]);
        vst1q_s16(&dst[i], vaddq_s16(a, b));
    }
#else
    for (int i = 0; i < l1; i++) {
        dst[i] = (int16_t)(dst[i] + w[i]);
    }
#endif
}

static inline void ft_sub_feature(int16_t *dst, int feat_idx) {
    if (feat_idx < 0) return;
    const int l1 = g_nnue.l1;
    const int16_t *w = &g_nnue.ft_weight[(size_t)feat_idx * (size_t)l1];
#ifdef __ARM_NEON
    for (int i = 0; i < l1; i += 8) {
        int16x8_t a = vld1q_s16(&dst[i]);
        int16x8_t b = vld1q_s16(&w[i]);
        vst1q_s16(&dst[i], vsubq_s16(a, b));
    }
#else
    for (int i = 0; i < l1; i++) {
        dst[i] = (int16_t)(dst[i] - w[i]);
    }
#endif
}

static inline void ft_copy_sub_add(
    int16_t *dst,
    const int16_t *src,
    int sub_idx,
    int add_idx
) {
    const int l1 = g_nnue.l1;
    if (sub_idx < 0 || add_idx < 0) {
        memcpy(dst, src, (size_t)l1 * sizeof(int16_t));
        if (sub_idx >= 0) ft_sub_feature(dst, sub_idx);
        if (add_idx >= 0) ft_add_feature(dst, add_idx);
        return;
    }
    const int16_t *ws = &g_nnue.ft_weight[(size_t)sub_idx * (size_t)l1];
    const int16_t *wa = &g_nnue.ft_weight[(size_t)add_idx * (size_t)l1];
#ifdef __ARM_NEON
    for (int i = 0; i < l1; i += 8) {
        int16x8_t v = vld1q_s16(&src[i]);
        v = vsubq_s16(v, vld1q_s16(&ws[i]));
        v = vaddq_s16(v, vld1q_s16(&wa[i]));
        vst1q_s16(&dst[i], v);
    }
#else
    for (int i = 0; i < l1; i++) {
        dst[i] = (int16_t)(src[i] - ws[i] + wa[i]);
    }
#endif
}

static inline void ft_copy_sub2_add2(
    int16_t *dst,
    const int16_t *src,
    int s1,
    int a1,
    int s2,
    int a2
) {
    const int l1 = g_nnue.l1;
    if (s1 < 0 || a1 < 0 || s2 < 0 || a2 < 0) {
        memcpy(dst, src, (size_t)l1 * sizeof(int16_t));
        if (s1 >= 0) ft_sub_feature(dst, s1);
        if (a1 >= 0) ft_add_feature(dst, a1);
        if (s2 >= 0) ft_sub_feature(dst, s2);
        if (a2 >= 0) ft_add_feature(dst, a2);
        return;
    }
    const int16_t *ws1 = &g_nnue.ft_weight[(size_t)s1 * (size_t)l1];
    const int16_t *wa1 = &g_nnue.ft_weight[(size_t)a1 * (size_t)l1];
    const int16_t *ws2 = &g_nnue.ft_weight[(size_t)s2 * (size_t)l1];
    const int16_t *wa2 = &g_nnue.ft_weight[(size_t)a2 * (size_t)l1];
#ifdef __ARM_NEON
    for (int i = 0; i < l1; i += 8) {
        int16x8_t v = vld1q_s16(&src[i]);
        v = vsubq_s16(v, vld1q_s16(&ws1[i]));
        v = vaddq_s16(v, vld1q_s16(&wa1[i]));
        v = vsubq_s16(v, vld1q_s16(&ws2[i]));
        v = vaddq_s16(v, vld1q_s16(&wa2[i]));
        vst1q_s16(&dst[i], v);
    }
#else
    for (int i = 0; i < l1; i++) {
        dst[i] = (int16_t)(src[i] - ws1[i] + wa1[i] - ws2[i] + wa2[i]);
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
    memcpy(dst, g_nnue.ft_bias, (size_t)g_nnue.l1 * sizeof(int16_t));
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

static void nnue_refresh_perspective_cached(
    NNUEState *st,
    int16_t *dst,
    const int8_t *pieces,
    const int8_t hands[2][8],
    const int king_sq[2],
    int persp
) {
    int ksq = king_sq[persp];
    const size_t acc_bytes = (size_t)g_nnue.l1 * sizeof(int16_t);
    if (ksq < 0) {
        memcpy(dst, g_nnue.ft_bias, acc_bytes);
        return;
    }
    if (st->finny_gen != g_nnue_gen) {
        memset(st->finny, 0, sizeof(st->finny));
        st->finny_gen = g_nnue_gen;
    }
    int rel_ksq = (persp == 0) ? ksq : (80 - ksq);
    FinnyEntry *e = &st->finny[persp][rel_ksq];
    if (!e->valid) {
        nnue_refresh_perspective(e->acc, pieces, hands, king_sq, persp);
        memcpy(e->pieces, pieces, 81);
        memcpy(e->hands, hands, sizeof(e->hands));
        e->valid = 1;
        memcpy(dst, e->acc, acc_bytes);
        return;
    }

    for (int sq = 0; sq < 81; sq++) {
        int old_p = e->pieces[sq];
        int new_p = pieces[sq];
        if (old_p == new_p) continue;
        e->pieces[sq] = (int8_t)new_p;
        if (old_p && (old_p & 15) != 8) {
            ft_sub_feature(e->acc, halfkp_board_index(persp, ksq, old_p, sq));
        }
        if (new_p && (new_p & 15) != 8) {
            ft_add_feature(e->acc, halfkp_board_index(persp, ksq, new_p, sq));
        }
    }
    for (int owner = 0; owner < 2; owner++) {
        for (int pt = 1; pt <= 7; pt++) {
            int max_c = HALFKP_HAND_MAX[pt];
            int old_c = e->hands[owner][pt];
            int new_c = hands[owner][pt];
            if (old_c > max_c) old_c = max_c;
            if (new_c > max_c) new_c = max_c;
            if (old_c == new_c) continue;
            e->hands[owner][pt] = (int8_t)new_c;
            if (new_c > old_c) {
                for (int r = old_c + 1; r <= new_c; r++) {
                    ft_add_feature(e->acc, halfkp_hand_index(persp, ksq, owner, pt, r));
                }
            } else {
                for (int r = new_c + 1; r <= old_c; r++) {
                    ft_sub_feature(e->acc, halfkp_hand_index(persp, ksq, owner, pt, r));
                }
            }
        }
    }
    memcpy(dst, e->acc, acc_bytes);
}

static void nnue_refresh_state(
    NNUEState *st,
    const int8_t *pieces,
    const int8_t hands[2][8],
    const int king_sq[2]
) {
    st->ply = 0;
    nnue_refresh_perspective_cached(st, st->acc[0][0], pieces, hands, king_sq, 0);
    nnue_refresh_perspective_cached(st, st->acc[0][1], pieces, hands, king_sq, 1);
    st->computed[0][0] = 1;
    st->computed[0][1] = 1;
}

static inline void nnue_push_move(
    NNUEState *st,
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
    int cur_ply = st->ply + 1;
    st->ply = cur_ply;
    if (cur_ply >= HALFKP_MAX_STACK) return;

    NNUEDirty *d = &st->dirty[cur_ply];
    d->mover_color = (int8_t)mover_color;
    d->is_drop = (int8_t)is_drop;
    d->from_sq = (int8_t)from_sq;
    d->to_sq = (int8_t)to_sq;
    d->moved_piece = (int8_t)moved_piece;
    d->placed_piece = (int8_t)placed_piece;
    d->captured_piece = (int8_t)captured_piece;
    d->cap_hand_pt = (int8_t)cap_hand_pt;
    d->old_cap_cnt = (int8_t)old_cap_cnt;
    d->old_drop_cnt = (int8_t)old_drop_cnt;
    d->king_sq_after[0] = (int8_t)king_sq_after[0];
    d->king_sq_after[1] = (int8_t)king_sq_after[1];
    st->computed[cur_ply][0] = 0;
    st->computed[cur_ply][1] = 0;
}

static inline void nnue_pop_move(NNUEState *st) {
    if (st->ply > 0) st->ply--;
}

static void nnue_ensure_computed(
    NNUEState *st,
    const int8_t *pieces,
    const int8_t hands[2][8],
    const int king_sq[2],
    int persp
) {
    int cur = st->ply;
    if (cur >= HALFKP_MAX_STACK) {
        nnue_refresh_perspective_cached(st, st->acc[HALFKP_MAX_STACK - 1][persp], pieces, hands, king_sq, persp);
        return;
    }
    if (st->computed[cur][persp]) return;

    int p = cur;
    int need_refresh = 0;
    while (p > 0 && !st->computed[p][persp]) {
        const NNUEDirty *d = &st->dirty[p];
        int moved_is_king = (!d->is_drop) && ((d->moved_piece & 15) == 8);
        if (moved_is_king && d->mover_color == persp) {
            need_refresh = 1;
            break;
        }
        if (cur - p >= 4) {
            need_refresh = 1;
            break;
        }
        p--;
    }

    if (need_refresh || !st->computed[p][persp]) {
        nnue_refresh_perspective_cached(st, st->acc[cur][persp], pieces, hands, king_sq, persp);
        st->computed[cur][persp] = 1;
        return;
    }

    for (int k = p + 1; k <= cur; k++) {
        const NNUEDirty *d = &st->dirty[k];
        int16_t *dst = st->acc[k][persp];
        const int16_t *src = st->acc[k - 1][persp];
        int ksq = d->king_sq_after[persp];
        if (ksq < 0) {
            memcpy(dst, src, (size_t)g_nnue.l1 * sizeof(int16_t));
        } else if (d->is_drop) {
            int drop_pt = d->from_sq - 80;
            int s1 = halfkp_hand_index(persp, ksq, d->mover_color, drop_pt, d->old_drop_cnt);
            int a1 = halfkp_board_index(persp, ksq, d->placed_piece, d->to_sq);
            ft_copy_sub_add(dst, src, s1, a1);
        } else {
            int moved_is_king = ((d->moved_piece & 15) == 8);
            if (!moved_is_king && d->captured_piece) {
                int s1 = halfkp_board_index(persp, ksq, d->moved_piece, d->from_sq);
                int a1 = halfkp_board_index(persp, ksq, d->placed_piece, d->to_sq);
                int s2 = halfkp_board_index(persp, ksq, d->captured_piece, d->to_sq);
                int a2 = halfkp_hand_index(persp, ksq, d->mover_color, d->cap_hand_pt, d->old_cap_cnt + 1);
                ft_copy_sub2_add2(dst, src, s1, a1, s2, a2);
            } else if (!moved_is_king) {
                int s1 = halfkp_board_index(persp, ksq, d->moved_piece, d->from_sq);
                int a1 = halfkp_board_index(persp, ksq, d->placed_piece, d->to_sq);
                ft_copy_sub_add(dst, src, s1, a1);
            } else if (d->captured_piece) {
                int s1 = halfkp_board_index(persp, ksq, d->captured_piece, d->to_sq);
                int a1 = halfkp_hand_index(persp, ksq, d->mover_color, d->cap_hand_pt, d->old_cap_cnt + 1);
                ft_copy_sub_add(dst, src, s1, a1);
            } else {
                memcpy(dst, src, (size_t)g_nnue.l1 * sizeof(int16_t));
            }
        }
        st->computed[k][persp] = 1;
    }
}

static inline int16_t nnue_clamp_i16(int v, int lo, int hi) {
    return (v < lo) ? (int16_t)lo : ((v > hi) ? (int16_t)hi : (int16_t)v);
}

static int nnue_forward_acc(const int16_t *acc_own, const int16_t *acc_opp) {
    const int l1 = g_nnue.l1;
    const int l1x2 = l1 * 2;
    const int qb = g_nnue.qb;
    uint8_t x1[HALFKP_MAX_L1 * 2] __attribute__((aligned(16)));
    if (g_nnue.act_type == HALFKP_ACT_SCRELU) {
#ifdef __ARM_NEON
        const int16x8_t vzero = vdupq_n_s16(0);
        const int16x8_t vqa = vdupq_n_s16(255);
        for (int i = 0; i < l1; i += 8) {
            uint8x8_t a = vqmovun_s16(vminq_s16(vmaxq_s16(vld1q_s16(&acc_own[i]), vzero), vqa));
            uint8x8_t b = vqmovun_s16(vminq_s16(vmaxq_s16(vld1q_s16(&acc_opp[i]), vzero), vqa));
            uint16x8_t a2 = vmull_u8(a, a);
            uint16x8_t b2 = vmull_u8(b, b);
            vst1_u8(&x1[i], vmovn_u16(vshrq_n_u16(a2, 9)));
            vst1_u8(&x1[l1 + i], vmovn_u16(vshrq_n_u16(b2, 9)));
        }
#else
        for (int i = 0; i < l1; i++) {
            uint32_t a = (uint32_t)nnue_clamp_i16(acc_own[i], 0, 255);
            uint32_t b = (uint32_t)nnue_clamp_i16(acc_opp[i], 0, 255);
            x1[i] = (uint8_t)((a * a) >> 9);
            x1[l1 + i] = (uint8_t)((b * b) >> 9);
        }
#endif
    } else {
#ifdef __ARM_NEON
        const int16x8_t vzero = vdupq_n_s16(0);
        const int16x8_t vqa = vdupq_n_s16(HALFKP_QA);
        for (int i = 0; i < l1; i += 8) {
            int16x8_t a = vminq_s16(vmaxq_s16(vld1q_s16(&acc_own[i]), vzero), vqa);
            int16x8_t b = vminq_s16(vmaxq_s16(vld1q_s16(&acc_opp[i]), vzero), vqa);
            vst1_u8(&x1[i], vqmovun_s16(a));
            vst1_u8(&x1[l1 + i], vqmovun_s16(b));
        }
#else
        for (int i = 0; i < l1; i++) {
            x1[i] = (uint8_t)nnue_clamp_i16(acc_own[i], 0, HALFKP_QA);
            x1[l1 + i] = (uint8_t)nnue_clamp_i16(acc_opp[i], 0, HALFKP_QA);
        }
#endif
    }

    uint8_t x2[HALFKP_L2] __attribute__((aligned(16)));
#if defined(__ARM_FEATURE_DOTPROD)
    for (int o = 0; o < HALFKP_L2; o += 4) {
        const int8_t *w0 = &g_nnue.l1_weight[(o + 0) * l1x2];
        const int8_t *w1 = &g_nnue.l1_weight[(o + 1) * l1x2];
        const int8_t *w2 = &g_nnue.l1_weight[(o + 2) * l1x2];
        const int8_t *w3 = &g_nnue.l1_weight[(o + 3) * l1x2];
        int32x4_t a0 = vdupq_n_s32(0);
        int32x4_t a1 = vdupq_n_s32(0);
        int32x4_t a2 = vdupq_n_s32(0);
        int32x4_t a3 = vdupq_n_s32(0);
        for (int i = 0; i < l1x2; i += 16) {
            int8x16_t sx = vreinterpretq_s8_u8(vld1q_u8(&x1[i]));
            a0 = vdotq_s32(a0, sx, vld1q_s8(&w0[i]));
            a1 = vdotq_s32(a1, sx, vld1q_s8(&w1[i]));
            a2 = vdotq_s32(a2, sx, vld1q_s8(&w2[i]));
            a3 = vdotq_s32(a3, sx, vld1q_s8(&w3[i]));
        }
        int32_t s0 = (g_nnue.l1_bias[o + 0] + vaddvq_s32(a0)) / qb;
        int32_t s1 = (g_nnue.l1_bias[o + 1] + vaddvq_s32(a1)) / qb;
        int32_t s2 = (g_nnue.l1_bias[o + 2] + vaddvq_s32(a2)) / qb;
        int32_t s3 = (g_nnue.l1_bias[o + 3] + vaddvq_s32(a3)) / qb;
        x2[o + 0] = (uint8_t)((s0 < 0) ? 0 : ((s0 > 127) ? 127 : s0));
        x2[o + 1] = (uint8_t)((s1 < 0) ? 0 : ((s1 > 127) ? 127 : s1));
        x2[o + 2] = (uint8_t)((s2 < 0) ? 0 : ((s2 > 127) ? 127 : s2));
        x2[o + 3] = (uint8_t)((s3 < 0) ? 0 : ((s3 > 127) ? 127 : s3));
    }
#else
    for (int o = 0; o < HALFKP_L2; o++) {
        int32_t sum = g_nnue.l1_bias[o];
        const int8_t *w = &g_nnue.l1_weight[o * l1x2];
#if defined(__ARM_NEON)
        int32x4_t vacc0 = vdupq_n_s32(0);
        int32x4_t vacc1 = vdupq_n_s32(0);
        for (int i = 0; i < l1x2; i += 16) {
            uint8x16_t ux = vld1q_u8(&x1[i]);
            int8x16_t sw = vld1q_s8(&w[i]);
            int16x8_t xl = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ux)));
            int16x8_t xh = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(ux)));
            int16x8_t wl = vmovl_s8(vget_low_s8(sw));
            int16x8_t wh = vmovl_s8(vget_high_s8(sw));
            vacc0 = vmlal_s16(vacc0, vget_low_s16(xl), vget_low_s16(wl));
            vacc1 = vmlal_s16(vacc1, vget_high_s16(xl), vget_high_s16(wl));
            vacc0 = vmlal_s16(vacc0, vget_low_s16(xh), vget_low_s16(wh));
            vacc1 = vmlal_s16(vacc1, vget_high_s16(xh), vget_high_s16(wh));
        }
        sum += vaddvq_s32(vaddq_s32(vacc0, vacc1));
#else
        for (int i = 0; i < l1x2; i++) {
            sum += (int32_t)x1[i] * (int32_t)w[i];
        }
#endif
        int32_t act = sum / qb;
        x2[o] = (uint8_t)((act < 0) ? 0 : ((act > 127) ? 127 : act));
    }
#endif

    uint8_t x3[HALFKP_L3] __attribute__((aligned(16)));
    for (int o = 0; o < HALFKP_L3; o++) {
        int32_t sum = g_nnue.l2_bias[o];
        const int8_t *w = &g_nnue.l2_weight[o * HALFKP_L2];
#if defined(__ARM_FEATURE_DOTPROD)
        int32x4_t vacc0 = vdupq_n_s32(0);
        int32x4_t vacc1 = vdupq_n_s32(0);
        for (int i = 0; i < HALFKP_L2; i += 32) {
            int8x16_t sx0 = vreinterpretq_s8_u8(vld1q_u8(&x2[i]));
            int8x16_t sw0 = vld1q_s8(&w[i]);
            int8x16_t sx1 = vreinterpretq_s8_u8(vld1q_u8(&x2[i + 16]));
            int8x16_t sw1 = vld1q_s8(&w[i + 16]);
            vacc0 = vdotq_s32(vacc0, sx0, sw0);
            vacc1 = vdotq_s32(vacc1, sx1, sw1);
        }
        sum += vaddvq_s32(vaddq_s32(vacc0, vacc1));
#elif defined(__ARM_NEON)
        int32x4_t vacc0 = vdupq_n_s32(0);
        int32x4_t vacc1 = vdupq_n_s32(0);
        for (int i = 0; i < HALFKP_L2; i += 16) {
            uint8x16_t ux = vld1q_u8(&x2[i]);
            int8x16_t sw = vld1q_s8(&w[i]);
            int16x8_t xl = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ux)));
            int16x8_t xh = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(ux)));
            int16x8_t wl = vmovl_s8(vget_low_s8(sw));
            int16x8_t wh = vmovl_s8(vget_high_s8(sw));
            vacc0 = vmlal_s16(vacc0, vget_low_s16(xl), vget_low_s16(wl));
            vacc1 = vmlal_s16(vacc1, vget_high_s16(xl), vget_high_s16(wl));
            vacc0 = vmlal_s16(vacc0, vget_low_s16(xh), vget_low_s16(wh));
            vacc1 = vmlal_s16(vacc1, vget_high_s16(xh), vget_high_s16(wh));
        }
        sum += vaddvq_s32(vaddq_s32(vacc0, vacc1));
#else
        for (int i = 0; i < HALFKP_L2; i++) {
            sum += (int32_t)x2[i] * (int32_t)w[i];
        }
#endif
        int32_t act = sum / qb;
        x3[o] = (uint8_t)((act < 0) ? 0 : ((act > 127) ? 127 : act));
    }

    int32_t out = g_nnue.out_bias;
#if defined(__ARM_FEATURE_DOTPROD)
    {
        int32x4_t vacc0 = vdupq_n_s32(0);
        int32x4_t vacc1 = vdupq_n_s32(0);
        for (int i = 0; i < HALFKP_L3; i += 32) {
            int8x16_t sx0 = vreinterpretq_s8_u8(vld1q_u8(&x3[i]));
            int8x16_t sw0 = vld1q_s8(&g_nnue.out_weight[i]);
            int8x16_t sx1 = vreinterpretq_s8_u8(vld1q_u8(&x3[i + 16]));
            int8x16_t sw1 = vld1q_s8(&g_nnue.out_weight[i + 16]);
            vacc0 = vdotq_s32(vacc0, sx0, sw0);
            vacc1 = vdotq_s32(vacc1, sx1, sw1);
        }
        out += vaddvq_s32(vaddq_s32(vacc0, vacc1));
    }
#elif defined(__ARM_NEON)
    {
        int32x4_t vacc0 = vdupq_n_s32(0);
        int32x4_t vacc1 = vdupq_n_s32(0);
        for (int i = 0; i < HALFKP_L3; i += 16) {
            uint8x16_t ux = vld1q_u8(&x3[i]);
            int8x16_t sw = vld1q_s8(&g_nnue.out_weight[i]);
            int16x8_t xl = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(ux)));
            int16x8_t xh = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(ux)));
            int16x8_t wl = vmovl_s8(vget_low_s8(sw));
            int16x8_t wh = vmovl_s8(vget_high_s8(sw));
            vacc0 = vmlal_s16(vacc0, vget_low_s16(xl), vget_low_s16(wl));
            vacc1 = vmlal_s16(vacc1, vget_high_s16(xl), vget_high_s16(wl));
            vacc0 = vmlal_s16(vacc0, vget_low_s16(xh), vget_low_s16(wh));
            vacc1 = vmlal_s16(vacc1, vget_high_s16(xh), vget_high_s16(wh));
        }
        out += vaddvq_s32(vaddq_s32(vacc0, vacc1));
    }
#else
    for (int i = 0; i < HALFKP_L3; i++) {
        out += (int32_t)x3[i] * (int32_t)g_nnue.out_weight[i];
    }
#endif
    return (int)(((int64_t)out * g_nnue.eval_scale) / ((int64_t)g_nnue.out_qa * qb));
}

static inline int nnue_evaluate_state(
    NNUEState *st,
    const int8_t *pieces,
    const int8_t hands[2][8],
    const int king_sq[2],
    int turn
) {
    nnue_ensure_computed(st, pieces, hands, king_sq, 0);
    nnue_ensure_computed(st, pieces, hands, king_sq, 1);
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
    if (fread(magic, 1, 16, fp) != 16) {
        fclose(fp);
        return 0;
    }

    int is_v1 = (memcmp(magic, HALFKP_MAGIC, 15) == 0);
    int is_v2 = (memcmp(magic, HALFKP_MAGIC_V2, 15) == 0);
    if (!is_v1 && !is_v2) {
        fclose(fp);
        return 0;
    }

    uint32_t hdr[8];
    if (fread(hdr, sizeof(uint32_t), 8, fp) != 8) {
        fclose(fp);
        return 0;
    }
    int expected_ver = is_v2 ? (int)HALFKP_VERSION_V2 : (int)HALFKP_VERSION;
    int l1 = (int)hdr[2];
    if ((int)hdr[0] != expected_ver || hdr[1] != HALFKP_FE_END ||
        (l1 != 256 && l1 != 512) || (l1 & 15) != 0 ||
        hdr[3] != HALFKP_L2 || hdr[4] != HALFKP_L3) {
        fclose(fp);
        return 0;
    }

    nnue_unload();
    g_nnue.version = expected_ver;
    g_nnue.l1 = l1;
    g_nnue.act_type = is_v2 ? HALFKP_ACT_SCRELU : HALFKP_ACT_CRELU;
    g_nnue.qa = (int32_t)(hdr[5] > 0 ? hdr[5] : (is_v2 ? 255 : HALFKP_QA));
    g_nnue.qb = (int32_t)(hdr[6] > 0 ? hdr[6] : HALFKP_QB);
    g_nnue.out_qa = HALFKP_QA; /* post-CReLU (v1) and post-SCReLU (v2) are both [0..127] */
    g_nnue.eval_scale = (int32_t)(hdr[7] > 0 ? hdr[7] : HALFKP_EVAL_SCALE);

    size_t ft_w_count = (size_t)HALFKP_DIMS * (size_t)l1;
    size_t l1_w_count = (size_t)HALFKP_L2 * (size_t)(l1 * 2);
    g_nnue.ft_bias = (int16_t *)malloc((size_t)l1 * sizeof(int16_t));
    g_nnue.ft_weight = (int16_t *)malloc(ft_w_count * sizeof(int16_t));
    if (!g_nnue.ft_bias || !g_nnue.ft_weight) {
        nnue_unload();
        fclose(fp);
        return 0;
    }

    int ok = 1;
    ok = ok && (fread(g_nnue.ft_bias, sizeof(int16_t), (size_t)l1, fp) == (size_t)l1);
    ok = ok && (fread(g_nnue.ft_weight, sizeof(int16_t), ft_w_count, fp) == ft_w_count);
    ok = ok && (fread(g_nnue.l1_bias, sizeof(int32_t), HALFKP_L2, fp) == HALFKP_L2);
    ok = ok && (fread(g_nnue.l1_weight, sizeof(int8_t), l1_w_count, fp) == l1_w_count);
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
    g_nnue_gen++;
    if (g_nnue_gen == 0) g_nnue_gen = 1;
    return 1;
}

#endif /* SHOGIAI_NNUE_HALFKP_H */
