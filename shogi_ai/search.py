"""Alpha-Beta / PVS search engine with TT, Quiescence, NMP, LMR, and time management."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Callable, Optional

from .board import Board
from .book import OpeningBook
from .constants import (
    BLACK,
    MOVE_NONE,
    PIECE_TYPE_MASK,
    PIECE_VALUE,
    PROMOTE_MAP,
    move_captured,
    move_is_drop,
    move_is_promote,
    move_piece,
    move_to_sq,
)
from .eval import ClassicalEvaluator

INF = 32000
MATE_SCORE = 30000
MATE_THRESHOLD = 29000

TT_EXACT = 0
TT_LOWER = 1
TT_UPPER = 2


class _SearchTimeout(Exception):
    pass


@dataclass
class SearchResult:
    best_move: int
    score: int
    depth: int
    nodes: int
    elapsed_ms: int
    pv: list[int]
    from_book: bool = False


class TranspositionTable:
    """Fixed-capacity transposition table storing (hash, depth, score, flag, best_move)."""

    def __init__(self, size: int = 131072) -> None:
        # Round size down to power of 2
        cap = 1
        while cap * 2 <= max(size, 1024):
            cap *= 2
        self.size = cap
        self.mask = cap - 1
        self._table: list[Optional[tuple[int, int, int, int, int]]] = [None] * cap

    def clear(self) -> None:
        self._table = [None] * self.size

    def probe(self, h: int) -> Optional[tuple[int, int, int, int, int]]:
        entry = self._table[h & self.mask]
        if entry is not None and entry[0] == h:
            return entry
        return None

    def store(self, h: int, depth: int, score: int, flag: int, best_move: int) -> None:
        idx = h & self.mask
        existing = self._table[idx]
        if existing is None or existing[0] != h or depth >= existing[1] or flag == TT_EXACT:
            self._table[idx] = (h, depth, score, flag, best_move)


def _score_to_tt(score: int, ply: int) -> int:
    if score >= MATE_THRESHOLD:
        return score + ply
    if score <= -MATE_THRESHOLD:
        return score - ply
    return score


def _score_from_tt(score: int, ply: int) -> int:
    if score >= MATE_THRESHOLD:
        return score - ply
    if score <= -MATE_THRESHOLD:
        return score + ply
    return score


def allocate_time_ms(
    remaining_ms: int,
    inc_ms: int = 0,
    byoyomi_ms: int = 0,
    ply: int = 1,
    delay_ms: int = 1500,
) -> int:
    """Compute a safe per-move search time limit in milliseconds."""
    safe_margin = max(200, delay_ms)

    if byoyomi_ms > 0 and remaining_ms <= 0:
        return max(100, byoyomi_ms - safe_margin)

    # Estimate remaining moves in the game for our side (peak investment in middlegame/endgame)
    moves_left = max(18, 56 - (ply // 2))
    base = remaining_ms / moves_left

    if inc_ms > 0:
        if ply <= 28:
            # Conserve clock slightly in the early opening right after book
            budget = base * 0.65 + inc_ms * 0.75
        elif ply <= 84:
            # Invest more heavily during the tactical middlegame / early endgame
            budget = base * 1.15 + inc_ms * 0.84
        else:
            budget = base * 0.95 + inc_ms * 0.82
        # Extra caution when reserve clock gets low (keep reserve safely positive even in long games)
        if remaining_ms < 50_000:
            budget = min(budget, remaining_ms * 0.18 + inc_ms * 0.68)
    elif byoyomi_ms > 0:
        budget = base + max(0, byoyomi_ms - safe_margin) * 0.85
    else:
        budget = base

    # Never exceed safe remaining time + byoyomi safety cap
    hard_cap = max(100, remaining_ms + byoyomi_ms - safe_margin)
    if inc_ms > 0:
        hard_cap = min(hard_cap, int(remaining_ms * 0.25 + inc_ms * 0.9))
        # Fischer increment arrives AFTER move, so never risk exceeding current remaining_ms
        hard_cap = min(hard_cap, max(100, remaining_ms - safe_margin))

    target = int(min(budget, hard_cap))
    return max(100, target)


def _mvv_lva(move: int) -> int:
    cap = move_captured(move)
    score = 0
    if cap:
        vic_pt = cap & PIECE_TYPE_MASK
        att_pt = move_piece(move) & PIECE_TYPE_MASK
        score = PIECE_VALUE[vic_pt] * 16 - PIECE_VALUE[att_pt]
    if move_is_promote(move):
        pt = move_piece(move) & PIECE_TYPE_MASK
        promo_pt = PROMOTE_MAP.get(pt, pt)
        score += (PIECE_VALUE[promo_pt] - PIECE_VALUE[pt]) * 4
    return score


class SearchEngine:
    """Iterative-deepening PVS Shogi engine."""

    def __init__(
        self,
        evaluator=None,
        book: Optional[OpeningBook] = None,
        use_book: bool = True,
        tt_size: int = 131072,
    ) -> None:
        self.evaluator = evaluator if evaluator is not None else ClassicalEvaluator()
        self.book = book if book is not None else OpeningBook()
        self.use_book = use_book
        self.tt = TranspositionTable(size=tt_size)

        self.nodes = 0
        self.stop_flag = False
        self._deadline: Optional[float] = None
        self._nodes_limit: Optional[int] = None

        self._killers: list[list[int]] = [[MOVE_NONE, MOVE_NONE] for _ in range(128)]
        self._history: list[list[int]] = [[0] * 81 for _ in range(32)]

    def new_game(self) -> None:
        self.tt.clear()
        self._killers = [[MOVE_NONE, MOVE_NONE] for _ in range(128)]
        self._history = [[0] * 81 for _ in range(32)]

    def request_stop(self) -> None:
        self.stop_flag = True

    def _check_limits(self) -> None:
        if self.stop_flag:
            raise _SearchTimeout()
        if self._nodes_limit is not None and self.nodes >= self._nodes_limit:
            raise _SearchTimeout()
        if self._deadline is not None and (self.nodes & 255) == 0:
            if time.monotonic() >= self._deadline:
                raise _SearchTimeout()

    def _order_moves(self, moves: list[int], tt_move: int, ply: int) -> list[int]:
        k0, k1 = self._killers[ply] if ply < 128 else (MOVE_NONE, MOVE_NONE)
        hist = self._history

        def key(m: int) -> int:
            if m == tt_move:
                return 10_000_000
            cap = move_captured(m)
            promo = move_is_promote(m)
            if cap or promo:
                return 1_000_000 + _mvv_lva(m)
            if m == k0:
                return 900_000
            if m == k1:
                return 899_000
            return hist[move_piece(m)][move_to_sq(m)]

        moves.sort(key=key, reverse=True)
        return moves

    def _record_killer_and_history(self, move: int, ply: int, depth: int) -> None:
        if move_captured(move) or move_is_promote(move):
            return
        if ply < 128:
            k0, k1 = self._killers[ply]
            if k0 != move:
                self._killers[ply][1] = k0
                self._killers[ply][0] = move
        p = move_piece(move)
        to_sq = move_to_sq(move)
        self._history[p][to_sq] = min(500_000, self._history[p][to_sq] + depth * depth)

    def _evaluate(self, board: Board) -> int:
        return self.evaluator.evaluate(board)

    def _quiescence(self, board: Board, alpha: int, beta: int, ply: int, qply: int = 0) -> int:
        self.nodes += 1
        self._check_limits()

        if ply >= 100 or qply >= 8:
            return self._evaluate(board)

        in_check = board.is_in_check()
        if not in_check:
            stand_pat = self._evaluate(board)
            if stand_pat >= beta:
                return stand_pat
            if stand_pat > alpha:
                alpha = stand_pat
            # Delta pruning
            if stand_pat + 1350 < alpha:
                return alpha

            moves = board.generate_legal_moves(captures_only=True)
        else:
            moves = board.generate_legal_moves(captures_only=False)
            if not moves:
                return -MATE_SCORE + ply

        moves.sort(key=_mvv_lva, reverse=True)

        for m in moves:
            if not in_check:
                # Skip clearly losing promotions with no capture only when far below alpha
                cap = move_captured(m)
                if cap == 0 and not move_is_promote(m):
                    continue
                gain = PIECE_VALUE[cap & PIECE_TYPE_MASK] if cap else 0
                if move_is_promote(m):
                    pt = move_piece(m) & PIECE_TYPE_MASK
                    gain += PIECE_VALUE[PROMOTE_MAP.get(pt, pt)] - PIECE_VALUE[pt]
                if alpha - (stand_pat + gain + 220) > 0:
                    continue

            board.make_move(m)
            score = -self._quiescence(board, -beta, -alpha, ply + 1, qply + 1)
            board.unmake_move()

            if score >= beta:
                return score
            if score > alpha:
                alpha = score

        return alpha

    def _pvs(
        self,
        board: Board,
        depth: int,
        alpha: int,
        beta: int,
        ply: int,
        allow_null: bool = True,
    ) -> int:
        self.nodes += 1
        self._check_limits()

        if ply >= 100:
            return self._evaluate(board)

        # Repetition check (outside root)
        if ply > 0:
            rep = board.is_sennichite()
            if rep == 1:
                return 0
            if rep == 2:
                return -MATE_SCORE + ply
            if rep == 3:
                return MATE_SCORE - ply

        is_pv = (beta - alpha) > 1
        in_check = board.is_in_check()

        # Check extension
        if in_check and depth >= 0 and ply < 40:
            depth += 1

        if depth <= 0:
            return self._quiescence(board, alpha, beta, ply)

        # Transposition table lookup
        h = board.zobrist_hash
        tt_entry = self.tt.probe(h)
        tt_move = MOVE_NONE
        if tt_entry is not None:
            _, tt_depth, tt_score, tt_flag, tt_move = tt_entry
            if not is_pv and tt_depth >= depth:
                adj_score = _score_from_tt(tt_score, ply)
                if tt_flag == TT_EXACT:
                    return adj_score
                if tt_flag == TT_LOWER and adj_score >= beta:
                    return adj_score
                if tt_flag == TT_UPPER and adj_score <= alpha:
                    return adj_score

        static_eval = self._evaluate(board) if not in_check else -INF

        # Reverse Futility Pruning (RFP)
        if not is_pv and not in_check and depth <= 3 and abs(beta) < MATE_THRESHOLD:
            if static_eval - 120 * depth >= beta:
                return static_eval

        # Null Move Pruning (NMP)
        if (
            allow_null
            and not is_pv
            and not in_check
            and depth >= 3
            and abs(beta) < MATE_THRESHOLD
            and static_eval >= beta
        ):
            r = 2 + (1 if depth >= 6 else 0)
            board.make_null_move()
            score = -self._pvs(board, depth - 1 - r, -beta, -beta + 1, ply + 1, allow_null=False)
            board.unmake_null_move()
            if score >= beta and score < MATE_THRESHOLD:
                return beta

        moves = board.generate_legal_moves(captures_only=False)
        if not moves:
            return -MATE_SCORE + ply

        self._order_moves(moves, tt_move, ply)

        best_score = -INF
        best_move = moves[0]
        orig_alpha = alpha

        for idx, m in enumerate(moves):
            is_tactical = move_captured(m) != 0 or move_is_promote(m)
            board.make_move(m)

            if idx == 0:
                score = -self._pvs(board, depth - 1, -beta, -alpha, ply + 1, allow_null=True)
            else:
                # Late Move Reductions (LMR)
                reduction = 0
                if depth >= 3 and idx >= 3 and not in_check and not is_tactical and not board.is_in_check():
                    reduction = 1
                    if idx >= 8 and depth >= 5:
                        reduction = 2
                    elif not is_pv and idx >= 6:
                        reduction = 2

                score = -self._pvs(board, depth - 1 - reduction, -alpha - 1, -alpha, ply + 1, allow_null=True)
                if score > alpha and reduction > 0:
                    score = -self._pvs(board, depth - 1, -alpha - 1, -alpha, ply + 1, allow_null=True)
                if score > alpha and score < beta:
                    score = -self._pvs(board, depth - 1, -beta, -alpha, ply + 1, allow_null=True)

            board.unmake_move()

            if score > best_score:
                best_score = score
                best_move = m
            if score > alpha:
                alpha = score
            if alpha >= beta:
                self._record_killer_and_history(m, ply, depth)
                break

        if best_score <= orig_alpha:
            flag = TT_UPPER
        elif best_score >= beta:
            flag = TT_LOWER
        else:
            flag = TT_EXACT
        self.tt.store(h, depth, _score_to_tt(best_score, ply), flag, best_move)

        return best_score

    def _extract_pv(self, board: Board, max_len: int = 16) -> list[int]:
        pv: list[int] = []
        seen: set[int] = set()
        tmp = board.copy()
        for _ in range(max_len):
            h = tmp.zobrist_hash
            if h in seen:
                break
            seen.add(h)
            entry = self.tt.probe(h)
            if entry is None:
                break
            m = entry[4]
            if m == MOVE_NONE or not tmp.is_move_legal(m):
                break
            pv.append(m)
            tmp.make_move(m)
        return pv

    def search(
        self,
        board: Board,
        time_limit_ms: Optional[int] = None,
        max_depth: int = 32,
        nodes_limit: Optional[int] = None,
        info_callback: Optional[Callable[[str], None]] = None,
        use_book: Optional[bool] = None,
    ) -> SearchResult:
        """Run iterative deepening PVS search and return the best move found."""
        start_time = time.monotonic()
        self.nodes = 0
        self.stop_flag = False
        self._deadline = (start_time + time_limit_ms / 1000.0) if time_limit_ms is not None else None
        self._nodes_limit = nodes_limit

        legal_moves = board.generate_legal_moves()
        if not legal_moves:
            return SearchResult(MOVE_NONE, -MATE_SCORE, 0, 0, 0, [])

        # Opening book probe
        allow_book = self.use_book if use_book is None else use_book
        if allow_book and self.book is not None and board.ply <= 24:
            bm = self.book.probe(board)
            if bm is not None:
                elapsed = int((time.monotonic() - start_time) * 1000)
                if info_callback:
                    info_callback(f"info depth 0 score cp 0 nodes 0 time {elapsed} pv {board.move_to_usi(bm)}")
                return SearchResult(bm, 0, 0, 0, elapsed, [bm], from_book=True)

        if len(legal_moves) == 1:
            bm = legal_moves[0]
            elapsed = int((time.monotonic() - start_time) * 1000)
            return SearchResult(bm, 0, 1, 1, elapsed, [bm])

        # Ensure evaluator is synced to the root position
        work_board = board.copy()
        work_board.attach_evaluator(self.evaluator)

        best_move = legal_moves[0]
        best_score = 0
        completed_depth = 0
        best_pv: list[int] = [best_move]

        try:
            for depth in range(1, max_depth + 1):
                if depth >= 4 and abs(best_score) < MATE_THRESHOLD:
                    window = 50
                    alpha = best_score - window
                    beta = best_score + window
                else:
                    window = INF
                    alpha = -INF
                    beta = INF

                while True:
                    cur_best_move = best_move
                    cur_best_score = -INF

                    # Order root moves with previous best move first
                    ordered = list(legal_moves)
                    tt_entry = self.tt.probe(work_board.zobrist_hash)
                    tt_move = tt_entry[4] if tt_entry is not None else MOVE_NONE
                    self._order_moves(ordered, best_move if completed_depth > 0 else tt_move, 0)

                    a = alpha
                    for idx, m in enumerate(ordered):
                        work_board.make_move(m)
                        if idx == 0:
                            score = -self._pvs(work_board, depth - 1, -beta, -a, 1, allow_null=True)
                        else:
                            score = -self._pvs(work_board, depth - 1, -a - 1, -a, 1, allow_null=True)
                            if score > a and score < beta:
                                score = -self._pvs(work_board, depth - 1, -beta, -a, 1, allow_null=True)
                        work_board.unmake_move()

                        if score > cur_best_score:
                            cur_best_score = score
                            cur_best_move = m
                        if score > a:
                            a = score
                        if a >= beta:
                            break

                    # Aspiration window fail-low / fail-high check
                    if window < INF and (cur_best_score <= alpha or cur_best_score >= beta):
                        window *= 2
                        if window >= 600:
                            alpha, beta = -INF, INF
                            window = INF
                        else:
                            alpha = max(-INF, best_score - window)
                            beta = min(INF, best_score + window)
                        continue
                    break

                best_move = cur_best_move
                best_score = cur_best_score
                completed_depth = depth
                self.tt.store(
                    work_board.zobrist_hash,
                    depth,
                    _score_to_tt(best_score, 0),
                    TT_EXACT,
                    best_move,
                )
                best_pv = [best_move] + self._extract_pv(work_board, 12)[1:]
                elapsed = max(1, int((time.monotonic() - start_time) * 1000))
                nps = int(self.nodes * 1000 / elapsed)

                if info_callback:
                    if abs(best_score) >= MATE_THRESHOLD:
                        mate_plies = MATE_SCORE - abs(best_score)
                        score_str = f"score mate {mate_plies if best_score > 0 else -mate_plies}"
                    else:
                        score_str = f"score cp {best_score}"
                    pv_str = " ".join(work_board.move_to_usi(pm) for pm in best_pv)
                    info_callback(
                        f"info depth {depth} {score_str} nodes {self.nodes} nps {nps} time {elapsed} pv {pv_str}"
                    )

                # Stop early if a forced mate is found
                if abs(best_score) >= MATE_THRESHOLD:
                    break
        except _SearchTimeout:
            pass

        elapsed = max(1, int((time.monotonic() - start_time) * 1000))
        return SearchResult(best_move, best_score, completed_depth, self.nodes, elapsed, best_pv)
