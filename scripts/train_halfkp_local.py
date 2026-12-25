#!/usr/bin/env python3
"""Local Apple M1 / CPU HalfKP NNUE trainer (100% compatible with SHOGIAI_HALFKP1).

Uses compact flat CSR numpy arrays so 1,000,000+ positions fit comfortably in < 400 MB RAM
on an 8 GB Apple M1 Mac, with 3-level virtual feature factorization, Material Base +
HalfKP Residual target, QAT (Straight-Through Estimator), and Gate 0 val_corr validation.
"""

from __future__ import annotations

import argparse
import copy
import glob
import gzip
import json
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shogi_ai.nnue_halfkp import (
    HALFKP_BOARD_FE_DIM,
    HALFKP_BOARD_PT_TYPES,
    HALFKP_DIMS,
    HALFKP_FE_END,
    HALFKP_HAND_MAX,
    HALFKP_HAND_OFF,
    HALFKP_HAND_SIDE_DIM,
    HALFKP_KING_SQ,
    HALFKP_L1,
    HALFKP_L2,
    HALFKP_L3,
    HALFKP_QA,
    HALFKP_QB,
    halfkp_board_index,
    halfkp_hand_index,
    save_halfkp_nnue,
)

CHAR_TO_PT = {"P": 1, "L": 2, "N": 3, "S": 4, "G": 5, "B": 6, "R": 7, "K": 8}
PROMO_OFFSET = 8

# Exact material tables matching shogi_ai/native/shogi_core.c
PIECE_VALUE = [0, 90, 320, 400, 520, 600, 850, 980, 0, 540, 540, 550, 560, 1100, 1250, 0]
HAND_VALUE = [0, 108, 350, 435, 555, 630, 910, 1040]

HALFKP_PIECE_GROUPS = 2 * HALFKP_BOARD_PT_TYPES + 2 * 7  # 40


def _build_fe_to_piece_group() -> list[int]:
    lut = [0] * HALFKP_FE_END
    for rel_color in (0, 1):
        for pt_idx in range(HALFKP_BOARD_PT_TYPES):
            pg = rel_color * HALFKP_BOARD_PT_TYPES + pt_idx
            base = pg * 81
            for sq in range(81):
                lut[base + sq] = pg
        for pt in range(1, 8):
            pg = 2 * HALFKP_BOARD_PT_TYPES + rel_color * 7 + (pt - 1)
            base = HALFKP_BOARD_FE_DIM + rel_color * HALFKP_HAND_SIDE_DIM + HALFKP_HAND_OFF[pt]
            for r in range(HALFKP_HAND_MAX[pt]):
                lut[base + r] = pg
    return lut


FE_TO_PIECE_GROUP = _build_fe_to_piece_group()

SANITY_POSITIONS = [
    ("startpos", "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"),
    ("B_took_W_rook", "lnsgkgsnl/7b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b R 1"),
    ("W_took_B_rook", "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B7/LNSGKGSNL b r 1"),
    ("B_took_W_gold", "lns1kgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b G 1"),
    ("W_took_B_gold", "lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNS1KGSNL b g 1"),
    ("B_took_W_rook_w", "lnsgkgsnl/7b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL w R 1"),
]


def sfen_to_halfkp(sfen: str) -> tuple[list[int], list[int], float] | None:
    parts = sfen.strip().split()
    board_str = parts[0]
    turn = 0 if (len(parts) < 2 or parts[1] == "b") else 1
    hand_str = parts[2] if len(parts) >= 3 else "-"

    ksq = [-1, -1]
    mat_black = 0
    board_pieces: list[tuple[int, int]] = []
    for r, rank_str in enumerate(board_str.split("/")):
        f = 0
        i = 0
        n = len(rank_str)
        while i < n:
            ch = rank_str[i]
            if ch.isdigit():
                f += int(ch)
                i += 1
                continue
            promo = False
            if ch == "+":
                promo = True
                i += 1
                ch = rank_str[i]
            color = 0 if ch.isupper() else 1
            pt = CHAR_TO_PT[ch.upper()]
            if promo:
                pt += PROMO_OFFSET
            sq = r * 9 + f
            if pt == 8:
                ksq[color] = sq
            else:
                piece = (color << 4) | pt
                board_pieces.append((piece, sq))
                v = PIECE_VALUE[pt]
                mat_black += v if color == 0 else -v
            f += 1
            i += 1
    if ksq[0] < 0 or ksq[1] < 0:
        return None

    hands = [[0] * 8, [0] * 8]
    if hand_str != "-":
        num = 0
        for ch in hand_str:
            if ch.isdigit():
                num = num * 10 + int(ch)
            else:
                cnt = num if num > 0 else 1
                num = 0
                owner = 0 if ch.isupper() else 1
                pt = CHAR_TO_PT.get(ch.upper(), 0)
                if 1 <= pt <= 7:
                    hands[owner][pt] = min(hands[owner][pt] + cnt, HALFKP_HAND_MAX[pt])
    for pt in range(1, 8):
        mat_black += (hands[0][pt] - hands[1][pt]) * HAND_VALUE[pt]
    mat_stm = float(mat_black if turn == 0 else -mat_black)

    def build_persp(persp: int) -> list[int]:
        feats: list[int] = []
        k = ksq[persp]
        for piece, sq in board_pieces:
            idx = halfkp_board_index(persp, k, piece, sq)
            if idx >= 0:
                feats.append(idx)
        for owner in (0, 1):
            for pt in (1, 2, 3, 4, 5, 6, 7):
                c = hands[owner][pt]
                for rank_1 in range(1, c + 1):
                    feats.append(halfkp_hand_index(persp, k, owner, pt, rank_1))
        return feats

    return build_persp(turn), build_persp(1 - turn), mat_stm


@dataclass
class CSRDataset:
    own_idx: np.ndarray  # int32 flat
    own_ptr: np.ndarray  # int64 (n + 1,)
    opp_idx: np.ndarray  # int32 flat
    opp_ptr: np.ndarray  # int64 (n + 1,)
    mat_cp: np.ndarray  # float32 (n,)
    wdl: np.ndarray  # float32 (n,)
    eval_cp: np.ndarray  # float32 (n,)
    has_eval: np.ndarray  # float32 (n,)

    def __len__(self) -> int:
        return int(self.mat_cp.shape[0])

    def approx_mb(self) -> float:
        total = (
            self.own_idx.nbytes
            + self.own_ptr.nbytes
            + self.opp_idx.nbytes
            + self.opp_ptr.nbytes
            + self.mat_cp.nbytes
            + self.wdl.nbytes
            + self.eval_cp.nbytes
            + self.has_eval.nbytes
        )
        return total / (1024.0 * 1024.0)


def _open_maybe_gz(path: str):
    if path.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, "r", encoding="utf-8")


def load_samples_csr(patterns: list[str], max_samples: int = 0) -> CSRDataset:
    files: list[str] = []
    for pat in patterns:
        files.extend(sorted(glob.glob(pat.strip())))
    if not files:
        raise FileNotFoundError(f"No JSONL files matched {patterns!r}")

    own_chunks: list[np.ndarray] = []
    opp_chunks: list[np.ndarray] = []
    own_lens: list[int] = []
    opp_lens: list[int] = []
    mats: list[float] = []
    wdls: list[float] = []
    evals: list[float] = []
    has_evals: list[float] = []

    own_buf: list[int] = []
    opp_buf: list[int] = []
    count = 0
    skipped = 0

    for fp in files:
        with _open_maybe_gz(fp) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                feats = sfen_to_halfkp(row["sfen"])
                if feats is None:
                    skipped += 1
                    continue
                f_own, f_opp, mat_cp = feats
                own_buf.extend(f_own)
                opp_buf.extend(f_opp)
                own_lens.append(len(f_own))
                opp_lens.append(len(f_opp))
                mats.append(mat_cp)
                wdls.append(float(row["wdl"]))
                ev = row.get("eval_cp", None)
                if ev is not None:
                    evals.append(float(ev))
                    has_evals.append(1.0)
                else:
                    evals.append(0.0)
                    has_evals.append(0.0)
                count += 1
                if len(own_buf) >= 2_000_000:
                    own_chunks.append(np.asarray(own_buf, dtype=np.int32))
                    opp_chunks.append(np.asarray(opp_buf, dtype=np.int32))
                    own_buf.clear()
                    opp_buf.clear()
                if max_samples > 0 and count >= max_samples:
                    break
        if max_samples > 0 and count >= max_samples:
            break

    if own_buf:
        own_chunks.append(np.asarray(own_buf, dtype=np.int32))
        opp_chunks.append(np.asarray(opp_buf, dtype=np.int32))

    own_idx = np.concatenate(own_chunks) if own_chunks else np.empty((0,), dtype=np.int32)
    opp_idx = np.concatenate(opp_chunks) if opp_chunks else np.empty((0,), dtype=np.int32)
    own_ptr = np.zeros((count + 1,), dtype=np.int64)
    opp_ptr = np.zeros((count + 1,), dtype=np.int64)
    if count > 0:
        own_ptr[1:] = np.cumsum(own_lens, dtype=np.int64)
        opp_ptr[1:] = np.cumsum(opp_lens, dtype=np.int64)

    ds = CSRDataset(
        own_idx=own_idx,
        own_ptr=own_ptr,
        opp_idx=opp_idx,
        opp_ptr=opp_ptr,
        mat_cp=np.asarray(mats, dtype=np.float32),
        wdl=np.asarray(wdls, dtype=np.float32),
        eval_cp=np.asarray(evals, dtype=np.float32),
        has_eval=np.asarray(has_evals, dtype=np.float32),
    )
    print(f"Loaded {count:,} samples from {len(files)} file(s) (skipped={skipped}, CSR={ds.approx_mb():.1f} MB)", flush=True)
    return ds


def _gather_batch(ds: CSRDataset, ids: np.ndarray, device):
    import torch

    own_starts = ds.own_ptr[ids]
    own_ends = ds.own_ptr[ids + 1]
    own_lens = own_ends - own_starts
    opp_starts = ds.opp_ptr[ids]
    opp_ends = ds.opp_ptr[ids + 1]
    opp_lens = opp_ends - opp_starts

    own_off = np.zeros((len(ids),), dtype=np.int64)
    opp_off = np.zeros((len(ids),), dtype=np.int64)
    if len(ids) > 1:
        own_off[1:] = np.cumsum(own_lens[:-1])
        opp_off[1:] = np.cumsum(opp_lens[:-1])

    own_flat = np.concatenate([ds.own_idx[s:e] for s, e in zip(own_starts, own_ends)])
    opp_flat = np.concatenate([ds.opp_idx[s:e] for s, e in zip(opp_starts, opp_ends)])

    return (
        torch.from_numpy(own_flat).to(device=device, dtype=torch.long),
        torch.from_numpy(own_off).to(device=device, dtype=torch.long),
        torch.from_numpy(opp_flat).to(device=device, dtype=torch.long),
        torch.from_numpy(opp_off).to(device=device, dtype=torch.long),
        torch.from_numpy(ds.mat_cp[ids]).to(device=device, dtype=torch.float32),
        torch.from_numpy(ds.wdl[ids]).to(device=device, dtype=torch.float32),
        torch.from_numpy(ds.eval_cp[ids]).to(device=device, dtype=torch.float32),
        torch.from_numpy(ds.has_eval[ids]).to(device=device, dtype=torch.float32),
    )


def main() -> None:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    parser = argparse.ArgumentParser(description="Train HalfKP NNUE locally (CSR) and export SHOGIAI_HALFKP1 .nnue")
    parser.add_argument("--data", required=True, help="JSONL/JSONL.GZ path or glob (comma-separated allowed)")
    parser.add_argument("--out", default="weights/halfkp_v7.nnue", help="Output .nnue path")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--eval-lambda", type=float, default=0.85)
    parser.add_argument("--eval-temp", type=float, default=400.0)
    parser.add_argument("--eval-scale", type=int, default=600)
    parser.add_argument("--min-val-corr", type=float, default=0.70, help="Gate 0 fast-fail if val corr < this (0 disables)")
    parser.add_argument("--no-qat", action="store_true", help="Disable Quantization-Aware Training (STE)")
    parser.add_argument("--max-samples", type=int, default=0)
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    def ste_quant(x: torch.Tensor, scale: float, qmin: float, qmax: float) -> torch.Tensor:
        q = torch.clamp(torch.round(x * scale), qmin, qmax) / scale
        return x + (q - x).detach()

    use_qat = not args.no_qat

    class HalfKPNNUE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.ft = nn.EmbeddingBag(HALFKP_DIMS, HALFKP_L1, mode="sum", sparse=False)
            self.ft_shared = nn.EmbeddingBag(HALFKP_FE_END, HALFKP_L1, mode="sum", sparse=False)
            self.ft_piece = nn.EmbeddingBag(HALFKP_PIECE_GROUPS, HALFKP_L1, mode="sum", sparse=False)
            self.register_buffer("fe_to_pg", torch.tensor(FE_TO_PIECE_GROUP, dtype=torch.long))
            self.ft_bias = nn.Parameter(torch.zeros(HALFKP_L1))
            self.l1 = nn.Linear(HALFKP_L1 * 2, HALFKP_L2)
            self.l2 = nn.Linear(HALFKP_L2, HALFKP_L3)
            self.out = nn.Linear(HALFKP_L3, 1)

            nn.init.normal_(self.ft.weight, mean=0.0, std=0.002)
            nn.init.normal_(self.ft_shared.weight, mean=0.0, std=0.01)
            nn.init.normal_(self.ft_piece.weight, mean=0.0, std=0.02)
            nn.init.kaiming_uniform_(self.l1.weight, a=1.0)
            nn.init.kaiming_uniform_(self.l2.weight, a=1.0)
            nn.init.kaiming_uniform_(self.out.weight, a=1.0)
            nn.init.constant_(self.ft_bias, 0.25)
            nn.init.constant_(self.l1.bias, 0.1)
            nn.init.constant_(self.l2.bias, 0.1)
            nn.init.zeros_(self.out.bias)

        def forward(self, own_idx, own_off, opp_idx, opp_off):
            own_fe = own_idx % HALFKP_FE_END
            opp_fe = opp_idx % HALFKP_FE_END
            own_pg = self.fe_to_pg[own_fe]
            opp_pg = self.fe_to_pg[opp_fe]
            b_ft = self.ft_bias
            h_own = self.ft(own_idx, own_off) + self.ft_shared(own_fe, own_off) + self.ft_piece(own_pg, own_off) + b_ft
            h_opp = self.ft(opp_idx, opp_off) + self.ft_shared(opp_fe, opp_off) + self.ft_piece(opp_pg, opp_off) + b_ft
            if use_qat:
                h_own = ste_quant(torch.clamp(h_own, 0.0, 1.0), float(HALFKP_QA), 0.0, float(HALFKP_QA))
                h_opp = ste_quant(torch.clamp(h_opp, 0.0, 1.0), float(HALFKP_QA), 0.0, float(HALFKP_QA))
                x = torch.cat([h_own, h_opp], dim=1)
                w1 = ste_quant(self.l1.weight, float(HALFKP_QB), -127.0, 127.0)
                w2 = ste_quant(self.l2.weight, float(HALFKP_QB), -127.0, 127.0)
                wo = ste_quant(self.out.weight, float(HALFKP_QB), -127.0, 127.0)
                x = ste_quant(torch.clamp(F.linear(x, w1, self.l1.bias), 0.0, 1.0), float(HALFKP_QA), 0.0, float(HALFKP_QA))
                x = ste_quant(torch.clamp(F.linear(x, w2, self.l2.bias), 0.0, 1.0), float(HALFKP_QA), 0.0, float(HALFKP_QA))
                return F.linear(x, wo, self.out.bias).squeeze(-1)

            h_own = torch.clamp(h_own, 0.0, 1.0)
            h_opp = torch.clamp(h_opp, 0.0, 1.0)
            x = torch.cat([h_own, h_opp], dim=1)
            x = torch.clamp(self.l1(x), 0.0, 1.0)
            x = torch.clamp(self.l2(x), 0.0, 1.0)
            return self.out(x).squeeze(-1)

        def merged_ft_weight(self) -> torch.Tensor:
            shared = self.ft_shared.weight + self.ft_piece.weight[self.fe_to_pg]
            merged = self.ft.weight.view(HALFKP_KING_SQ, HALFKP_FE_END, HALFKP_L1) + shared.unsqueeze(0)
            return merged.reshape(HALFKP_DIMS, HALFKP_L1)

    def hybrid_loss(pred, mat_cp, target_wdl, target_eval, has_eval):
        pred_total_cp = mat_cp + pred * float(args.eval_scale)
        loss_wdl = F.binary_cross_entropy_with_logits(pred_total_cp / args.eval_temp, target_wdl, reduction="none")
        target_res_norm = torch.clamp((target_eval - mat_cp) / float(args.eval_scale), -2.5, 2.5)
        loss_huber = F.smooth_l1_loss(pred, target_res_norm, beta=0.25, reduction="none")
        blended = args.eval_lambda * loss_huber + (1.0 - args.eval_lambda) * loss_wdl
        return torch.where(has_eval > 0.5, blended, loss_wdl).mean()

    def pick_device() -> torch.device:
        if args.device == "cpu":
            return torch.device("cpu")
        if args.device == "cuda":
            return torch.device("cuda")
        if args.device == "auto" and torch.cuda.is_available():
            return torch.device("cuda")
        if args.device in ("auto", "mps") and torch.backends.mps.is_available():
            try:
                dev = torch.device("mps")
                m = HalfKPNNUE().to(dev)
                idx = torch.tensor([0, 1, 2], dtype=torch.long, device=dev)
                off = torch.tensor([0], dtype=torch.long, device=dev)
                loss = m(idx, off, idx, off).sum()
                loss.backward()
                del m
                return dev
            except Exception as exc:
                print(f"[device] MPS EmbeddingBag unsupported/unstable ({exc}); falling back to CPU")
        return torch.device("cpu")

    device = pick_device()
    print(f"Using device: {device}", flush=True)

    t0 = time.monotonic()
    ds = load_samples_csr(args.data.split(","), max_samples=args.max_samples)
    n_total = len(ds)
    perm = np.random.default_rng(args.seed).permutation(n_total)
    val_size = max(1, int(n_total * 0.1))
    val_ids = perm[:val_size]
    train_ids = perm[val_size:]
    print(f"Split: train={len(train_ids):,}, val={len(val_ids):,} (loaded in {time.monotonic()-t0:.1f}s)", flush=True)

    model = HalfKPNNUE().to(device)
    optimizer = torch.optim.AdamW(
        [
            {"params": [model.ft.weight], "weight_decay": 1e-3},
            {
                "params": [
                    model.ft_shared.weight,
                    model.ft_piece.weight,
                    model.ft_bias,
                    model.l1.weight,
                    model.l1.bias,
                    model.l2.weight,
                    model.l2.bias,
                    model.out.weight,
                    model.out.bias,
                ],
                "weight_decay": 1e-5,
            },
        ],
        lr=args.lr,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs))

    bsz = max(1, args.batch_size)
    rng_np = np.random.default_rng(args.seed)
    best_val = float("inf")
    best_state = None

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.monotonic()
        rng_np.shuffle(train_ids)
        model.train()
        tr_sum = 0.0
        tr_n = 0
        for s in range(0, len(train_ids), bsz):
            batch_ids = train_ids[s : s + bsz]
            own_idx, own_off, opp_idx, opp_off, mat_cp, wdl, ev, has_ev = _gather_batch(ds, batch_ids, device)

            optimizer.zero_grad()
            pred = model(own_idx, own_off, opp_idx, opp_off)
            loss = hybrid_loss(pred, mat_cp, wdl, ev, has_ev)
            loss.backward()
            optimizer.step()

            with torch.no_grad():
                model.l1.weight.clamp_(-1.98, 1.98)
                model.l2.weight.clamp_(-1.98, 1.98)
                model.out.weight.clamp_(-1.98, 1.98)

            n_b = len(batch_ids)
            tr_sum += float(loss.item()) * n_b
            tr_n += n_b
        scheduler.step()

        model.eval()
        va_sum = 0.0
        va_n = 0
        with torch.no_grad():
            for s in range(0, len(val_ids), bsz):
                batch_ids = val_ids[s : s + bsz]
                own_idx, own_off, opp_idx, opp_off, mat_cp, wdl, ev, has_ev = _gather_batch(ds, batch_ids, device)
                pred = model(own_idx, own_off, opp_idx, opp_off)
                loss = hybrid_loss(pred, mat_cp, wdl, ev, has_ev)
                n_b = len(batch_ids)
                va_sum += float(loss.item()) * n_b
                va_n += n_b

        tr_loss = tr_sum / max(1, tr_n)
        va_loss = va_sum / max(1, va_n)
        mark = ""
        if va_loss < best_val:
            best_val = va_loss
            best_state = copy.deepcopy(model.state_dict())
            mark = " *best*"
        print(
            f"Epoch {ep:2d}/{args.epochs} - train: {tr_loss:.5f}  val: {va_loss:.5f} "
            f"({time.monotonic()-ep_t0:.1f}s){mark}",
            flush=True,
        )

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Restored best model (val_loss={best_val:.5f})")

    model.eval()
    val_preds: list[float] = []
    val_targets: list[float] = []
    with torch.no_grad():
        for s in range(0, len(val_ids), bsz):
            batch_ids = val_ids[s : s + bsz]
            own_idx, own_off, opp_idx, opp_off, mat_cp, _wdl, ev, has_ev = _gather_batch(ds, batch_ids, device)
            pred_cp = (mat_cp + model(own_idx, own_off, opp_idx, opp_off) * float(args.eval_scale)).cpu().numpy()
            ev_np = ev.cpu().numpy()
            mask = has_ev.cpu().numpy() > 0.5
            if mask.any():
                val_preds.extend(pred_cp[mask].tolist())
                val_targets.extend(ev_np[mask].tolist())

    val_corr = 0.0
    val_mae = 0.0
    if len(val_preds) >= 2:
        vp = np.asarray(val_preds, dtype=np.float64)
        vt = np.asarray(val_targets, dtype=np.float64)
        val_mae = float(np.mean(np.abs(vp - vt)))
        if np.std(vp) > 1e-6 and np.std(vt) > 1e-6:
            val_corr = float(np.corrcoef(vp, vt)[0, 1])
    print(f"--- Validation Metrics (PyTorch, n={len(val_preds):,}) ---")
    print(f"  val_mae_cp : {val_mae:.1f} cp")
    print(f"  val_corr   : {val_corr:.4f}")

    pt_scores: dict[str, float] = {}
    with torch.no_grad():
        print(f"--- Legal 40-Piece Sanity Check (PyTorch, qat={use_qat}) ---")
        for name, sfen in SANITY_POSITIONS:
            feats = sfen_to_halfkp(sfen)
            assert feats is not None
            f_own, f_opp, mat_cp = feats
            oi = torch.tensor(f_own, dtype=torch.long, device=device)
            oo = torch.tensor([0], dtype=torch.long, device=device)
            pi = torch.tensor(f_opp, dtype=torch.long, device=device)
            po = torch.tensor([0], dtype=torch.long, device=device)
            cp = mat_cp + float(model(oi, oo, pi, po).item()) * float(args.eval_scale)
            pt_scores[name] = cp
            print(f"  {name:18s}: {cp:+7.1f} cp")

        ft_bias = np.clip(np.round(model.ft_bias.cpu().numpy() * HALFKP_QA), -32767, 32767).astype(np.int16)
        ft_weight = np.clip(np.round(model.merged_ft_weight().cpu().numpy() * HALFKP_QA), -32767, 32767).astype(np.int16)
        l1_bias = np.round(model.l1.bias.cpu().numpy() * (HALFKP_QA * HALFKP_QB)).astype(np.int32)
        l1_weight = np.clip(np.round(model.l1.weight.cpu().numpy() * HALFKP_QB), -127, 127).astype(np.int8)
        l2_bias = np.round(model.l2.bias.cpu().numpy() * (HALFKP_QA * HALFKP_QB)).astype(np.int32)
        l2_weight = np.clip(np.round(model.l2.weight.cpu().numpy() * HALFKP_QB), -127, 127).astype(np.int8)
        out_bias = np.round(model.out.bias.cpu().numpy() * (HALFKP_QA * HALFKP_QB)).astype(np.int32)
        out_weight = np.clip(np.round(model.out.weight.cpu().numpy() * HALFKP_QB), -127, 127).astype(np.int8)

    out_path = save_halfkp_nnue(
        args.out,
        ft_bias,
        ft_weight,
        l1_bias,
        l1_weight,
        l2_bias,
        l2_weight,
        out_bias,
        out_weight,
        eval_scale=int(args.eval_scale),
    )
    print(f"Exported {out_path} ({out_path.stat().st_size / (1024*1024):.2f} MB, eval_scale={args.eval_scale})")

    try:
        from shogi_ai.board import Board
        from shogi_ai.fast_engine import FastSearchEngine, _pack_board

        eng = FastSearchEngine(num_threads=1, tt_mb=16, use_book=False, nnue_path=out_path)
        print("--- Legal 40-Piece Sanity Check (Quantized C Engine static eval) ---")
        max_err = 0.0
        for name, sfen in SANITY_POSITIONS:
            b = Board(sfen)
            pieces, hands = _pack_board(b)
            cev = int(eng.core.lib.core_evaluate(pieces, hands, int(b.turn)))
            diff = abs(cev - pt_scores.get(name, cev))
            if diff > max_err:
                max_err = diff
            print(f"  {name:18s}: {cev:+6d} cp  (delta vs PyTorch: {cev - pt_scores.get(name, cev):+6.1f} cp)")
        print(f"  max_quant_err_cp  : {max_err:.1f} cp")
    except Exception as exc:
        print(f"[warn] C engine sanity check skipped: {exc}")

    if args.min_val_corr > 0.0 and len(val_preds) >= 2:
        print(f"[Gate 0] val_corr={val_corr:.4f}, val_mae_cp={val_mae:.1f} cp (min_val_corr={args.min_val_corr:.2f})")
        if val_corr < args.min_val_corr:
            print("[Gate 0] FAIL: skipping expensive SPRT/Ladder benchmarks.")
            sys.exit(2)
        print("[Gate 0] PASS")


if __name__ == "__main__":
    main()
