"""Python ctypes wrapper for the native C Lazy-SMP Shogi engine."""

from __future__ import annotations

import ctypes
import os
import time
from pathlib import Path
from typing import Callable, Optional

from .board import Board
from .book import OpeningBook
from .constants import MOVE_NONE
from .search import MATE_SCORE, MATE_THRESHOLD, SearchResult

_DEFAULT_LIB_PATH = Path(
    os.environ.get(
        "SHOGI_CORE_LIB",
        str(Path(__file__).resolve().parent / "native" / "libshogi_core.dylib"),
    )
)


class _NativeCore:
    def __init__(self, lib_path: Path = _DEFAULT_LIB_PATH, tt_mb: int = 64) -> None:
        if not lib_path.is_file():
            raise FileNotFoundError(
                f"Native library not found at {lib_path}. "
                "Compile shogi_ai/native/shogi_core.c first."
            )
        lib = ctypes.CDLL(str(lib_path))

        lib.core_init.argtypes = [ctypes.c_int]
        lib.core_init.restype = None

        lib.core_clear_tt.argtypes = []
        lib.core_clear_tt.restype = None

        lib.core_request_stop.argtypes = []
        lib.core_request_stop.restype = None

        lib.core_generate_legal_moves.argtypes = [
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.core_generate_legal_moves.restype = ctypes.c_int

        lib.core_evaluate.argtypes = [
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_int,
        ]
        lib.core_evaluate.restype = ctypes.c_int

        lib.core_search.argtypes = [
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_int,
            ctypes.c_uint64,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.core_search.restype = None

        self.lib = lib
        self.lib.core_init(tt_mb)


_SHARED_CORE: Optional[_NativeCore] = None


def _get_core(tt_mb: int = 64) -> _NativeCore:
    global _SHARED_CORE
    if _SHARED_CORE is None:
        _SHARED_CORE = _NativeCore(tt_mb=tt_mb)
    return _SHARED_CORE


def _pack_board(board: Board):
    pieces = (ctypes.c_int8 * 81)(*board.pieces)
    hands_flat = (ctypes.c_int8 * 16)(*(board.hands[0] + board.hands[1]))
    return pieces, hands_flat


def generate_legal_moves_native(board: Board) -> list[int]:
    """Generate legal moves via the C native core (used for parity verification)."""
    core = _get_core()
    pieces, hands_flat = _pack_board(board)
    out = (ctypes.c_uint32 * 600)()
    n = core.lib.core_generate_legal_moves(pieces, hands_flat, board.turn, out)
    return [int(out[i]) for i in range(n)]


def evaluate_native(board: Board) -> int:
    """Evaluate position using the C native enhanced tapered evaluator."""
    core = _get_core()
    pieces, hands_flat = _pack_board(board)
    return int(core.lib.core_evaluate(pieces, hands_flat, board.turn))


class FastSearchEngine:
    """High-speed Lazy-SMP Shogi engine backed by libshogi_core.dylib."""

    def __init__(
        self,
        num_threads: int = 4,
        tt_mb: int = 64,
        book: Optional[OpeningBook] = None,
        use_book: bool = True,
    ) -> None:
        self.core = _get_core(tt_mb=tt_mb)
        self.num_threads = max(1, min(16, int(num_threads)))
        self.book = book if book is not None else OpeningBook()
        self.use_book = use_book

    def new_game(self) -> None:
        self.core.lib.core_clear_tt()

    def request_stop(self) -> None:
        self.core.lib.core_request_stop()

    def search(
        self,
        board: Board,
        time_limit_ms: Optional[int] = None,
        max_depth: int = 32,
        nodes_limit: Optional[int] = None,
        info_callback: Optional[Callable[[str], None]] = None,
        use_book: Optional[bool] = None,
    ) -> SearchResult:
        start = time.monotonic()

        allow_book = self.use_book if use_book is None else use_book
        if allow_book and self.book is not None and board.ply <= 36:
            bm = self.book.probe(board)
            if bm is not None:
                elapsed = int((time.monotonic() - start) * 1000)
                if info_callback:
                    info_callback(f"info depth 0 score cp 0 nodes 0 time {elapsed} pv {board.move_to_usi(bm)}")
                return SearchResult(bm, 0, 0, 0, elapsed, [bm], from_book=True)

        pieces, hands_flat = _pack_board(board)

        hist_count = 0
        hash_hist = None
        check_hist = None
        if board.hash_history:
            hist_count = len(board.hash_history)
            hash_hist = (ctypes.c_uint64 * hist_count)(*board.hash_history)
            if len(board.check_history) == hist_count:
                check_hist = (ctypes.c_int8 * hist_count)(*(1 if c else 0 for c in board.check_history))

        out_best = ctypes.c_uint32(MOVE_NONE)
        out_score = ctypes.c_int(0)
        out_depth = ctypes.c_int(0)
        out_nodes = ctypes.c_uint64(0)
        out_pv = (ctypes.c_uint32 * 32)()
        out_pv_len = ctypes.c_int(0)

        self.core.lib.core_search(
            pieces,
            hands_flat,
            int(board.turn),
            int(board.ply),
            hash_hist if hash_hist is not None else ctypes.POINTER(ctypes.c_uint64)(),
            check_hist if check_hist is not None else ctypes.POINTER(ctypes.c_int8)(),
            hist_count,
            int(time_limit_ms) if time_limit_ms is not None else 0,
            int(max_depth),
            int(nodes_limit) if nodes_limit is not None else 0,
            int(self.num_threads),
            ctypes.byref(out_best),
            ctypes.byref(out_score),
            ctypes.byref(out_depth),
            ctypes.byref(out_nodes),
            out_pv,
            ctypes.byref(out_pv_len),
        )

        elapsed = max(1, int((time.monotonic() - start) * 1000))
        best_move = int(out_best.value)
        best_score = int(out_score.value)
        depth = int(out_depth.value)
        nodes = int(out_nodes.value)
        pv_len = int(out_pv_len.value)
        pv = [int(out_pv[i]) for i in range(pv_len)]

        if info_callback and best_move != MOVE_NONE:
            nps = int(nodes * 1000 / elapsed)
            if abs(best_score) >= MATE_THRESHOLD:
                mate_plies = MATE_SCORE - abs(best_score)
                score_str = f"score mate {mate_plies if best_score > 0 else -mate_plies}"
            else:
                score_str = f"score cp {best_score}"
            pv_str = " ".join(board.move_to_usi(m) for m in pv)
            info_callback(f"info depth {depth} {score_str} nodes {nodes} nps {nps} time {elapsed} pv {pv_str}")

        return SearchResult(best_move, best_score, depth, nodes, elapsed, pv)
