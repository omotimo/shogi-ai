"""Standard USI (Universal Shogi Interface) protocol server."""

from __future__ import annotations

import sys
import threading
from pathlib import Path
from typing import TextIO

from .board import Board
from .constants import BLACK, MOVE_NONE, STARTPOS_SFEN
from .eval import ClassicalEvaluator
from .nnue import NNUEEvaluator
from .search import SearchEngine, allocate_time_ms


class USIProtocol:
    """Runs the USI stdin/stdout command loop."""

    def __init__(
        self,
        name: str = "ShogiAI-Py",
        author: str = "Scratch",
        inp: TextIO = sys.stdin,
        out: TextIO = sys.stdout,
    ) -> None:
        self.name = name
        self.author = author
        self.inp = inp
        self.out = out
        self._out_lock = threading.Lock()

        self.options = {
            "EvalType": "classical",
            "NNUEFile": "",
            "UseBook": "true",
            "NetworkDelay": "1500",
            "TTSize": "131072",
            "Threads": "4",
        }

        self.board = Board(STARTPOS_SFEN)
        self.engine = SearchEngine(evaluator=ClassicalEvaluator(), use_book=True)
        self._search_thread: threading.Thread | None = None

    def _send(self, line: str) -> None:
        with self._out_lock:
            self.out.write(line + "\n")
            self.out.flush()

    def _wait_search(self) -> None:
        if self._search_thread is not None and self._search_thread.is_alive():
            self._search_thread.join(timeout=5.0)
        self._search_thread = None

    def _rebuild_engine(self) -> None:
        eval_type = self.options["EvalType"].strip().lower()
        nnue_file = self.options["NNUEFile"].strip()
        use_book = self.options["UseBook"].strip().lower() in ("true", "1", "yes")
        try:
            threads = int(self.options["Threads"])
        except ValueError:
            threads = 4
        if eval_type == "fast":
            from .fast_engine import FastSearchEngine

            nnue_path = nnue_file if (nnue_file and Path(nnue_file).is_file()) else ""
            self.engine = FastSearchEngine(num_threads=threads, use_book=use_book, nnue_path=nnue_path)
            return
        if eval_type == "nnue" and nnue_file and Path(nnue_file).is_file():
            evaluator = NNUEEvaluator.from_file(nnue_file)
        elif eval_type == "nnue":
            evaluator = NNUEEvaluator()
        else:
            evaluator = ClassicalEvaluator()
        try:
            tt_size = int(self.options["TTSize"])
        except ValueError:
            tt_size = 131072
        self.engine = SearchEngine(evaluator=evaluator, use_book=use_book, tt_size=tt_size)

    def _handle_position(self, tokens: list[str]) -> None:
        if len(tokens) < 2:
            return
        idx = 1
        if tokens[idx] == "startpos":
            self.board.set_sfen(STARTPOS_SFEN)
            idx += 1
        elif tokens[idx] == "sfen":
            sfen_parts = []
            idx += 1
            while idx < len(tokens) and tokens[idx] != "moves":
                sfen_parts.append(tokens[idx])
                idx += 1
            self.board.set_sfen(" ".join(sfen_parts))

        if idx < len(tokens) and tokens[idx] == "moves":
            idx += 1
            for usi_move in tokens[idx:]:
                try:
                    m = self.board.usi_to_move(usi_move)
                    self.board.make_move(m)
                except Exception:
                    break

    def _handle_go(self, tokens: list[str]) -> None:
        self._wait_search()

        btime = 0
        wtime = 0
        binc = 0
        winc = 0
        byoyomi = 0
        movetime: int | None = None
        max_depth = 32
        nodes_limit: int | None = None
        infinite = False

        i = 1
        while i < len(tokens):
            tok = tokens[i]
            if tok == "btime" and i + 1 < len(tokens):
                btime = int(tokens[i + 1])
                i += 2
            elif tok == "wtime" and i + 1 < len(tokens):
                wtime = int(tokens[i + 1])
                i += 2
            elif tok == "binc" and i + 1 < len(tokens):
                binc = int(tokens[i + 1])
                i += 2
            elif tok == "winc" and i + 1 < len(tokens):
                winc = int(tokens[i + 1])
                i += 2
            elif tok == "byoyomi" and i + 1 < len(tokens):
                byoyomi = int(tokens[i + 1])
                i += 2
            elif tok == "movetime" and i + 1 < len(tokens):
                movetime = int(tokens[i + 1])
                i += 2
            elif tok == "depth" and i + 1 < len(tokens):
                max_depth = int(tokens[i + 1])
                i += 2
            elif tok == "nodes" and i + 1 < len(tokens):
                nodes_limit = int(tokens[i + 1])
                i += 2
            elif tok == "infinite":
                infinite = True
                i += 1
            else:
                i += 1

        try:
            delay_ms = int(self.options["NetworkDelay"])
        except ValueError:
            delay_ms = 1500

        if infinite:
            time_limit_ms = None
        elif movetime is not None:
            time_limit_ms = max(50, movetime)
        elif btime > 0 or wtime > 0 or byoyomi > 0:
            if self.board.turn == BLACK:
                time_limit_ms = allocate_time_ms(btime, binc, byoyomi, self.board.ply, delay_ms)
            else:
                time_limit_ms = allocate_time_ms(wtime, winc, byoyomi, self.board.ply, delay_ms)
        elif nodes_limit is not None:
            time_limit_ms = None
        else:
            time_limit_ms = 1000

        board_snap = self.board.copy()

        def worker() -> None:
            if board_snap.can_declare_win():
                self._send("bestmove win")
                return
            res = self.engine.search(
                board_snap,
                time_limit_ms=time_limit_ms,
                max_depth=max_depth,
                nodes_limit=nodes_limit,
                info_callback=self._send,
            )
            if res.best_move == MOVE_NONE:
                self._send("bestmove resign")
            else:
                self._send(f"bestmove {board_snap.move_to_usi(res.best_move)}")

        try:
            threading.stack_size(8 * 1024 * 1024)
        except (ValueError, RuntimeError):
            pass
        self._search_thread = threading.Thread(target=worker, daemon=True)
        self._search_thread.start()

    def run(self) -> None:
        for raw_line in self.inp:
            line = raw_line.strip()
            if not line:
                continue
            tokens = line.split()
            cmd = tokens[0]

            if cmd == "usi":
                self._send(f"id name {self.name}")
                self._send(f"id author {self.author}")
                self._send("option name EvalType type combo default classical var classical var nnue var fast")
                self._send("option name NNUEFile type string default ")
                self._send("option name UseBook type check default true")
                self._send("option name NetworkDelay type spin default 1500 min 0 max 10000")
                self._send("option name TTSize type spin default 131072 min 1024 max 2097152")
                self._send("option name Threads type spin default 4 min 1 max 16")
                self._send("usiok")
            elif cmd == "setoption":
                if "name" in tokens:
                    ni = tokens.index("name") + 1
                    if "value" in tokens:
                        vi = tokens.index("value")
                        opt_name = " ".join(tokens[ni:vi])
                        opt_val = " ".join(tokens[vi + 1 :])
                    else:
                        opt_name = " ".join(tokens[ni:])
                        opt_val = ""
                    if opt_name in self.options:
                        self.options[opt_name] = opt_val
            elif cmd == "isready":
                self.engine.request_stop()
                self._wait_search()
                self._rebuild_engine()
                self._send("readyok")
            elif cmd == "usinewgame":
                self.engine.request_stop()
                self._wait_search()
                self.engine.new_game()
            elif cmd == "position":
                self.engine.request_stop()
                self._wait_search()
                self._handle_position(tokens)
            elif cmd == "go":
                self._handle_go(tokens)
            elif cmd == "stop":
                self.engine.request_stop()
                self._wait_search()
            elif cmd == "gameover":
                self.engine.request_stop()
                self._wait_search()
            elif cmd == "quit":
                self.engine.request_stop()
                self._wait_search()
                break
