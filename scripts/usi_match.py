#!/usr/bin/env python3
"""Match runner against any external USI engine binary (e.g., Fairy-Stockfish, YaneuraOu)."""

from __future__ import annotations

import argparse
import math
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shogi_ai.board import Board
from shogi_ai.constants import BLACK, MOVE_NONE, STARTPOS_SFEN, WHITE
from shogi_ai.eval import ClassicalEvaluator
from shogi_ai.fast_engine import FastSearchEngine


class ExternalUSIEngine:
    def __init__(self, cmd: list[str], options: Optional[dict[str, str]] = None) -> None:
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
        )
        self._send("usi")
        self._wait_for("usiok")
        if options:
            for k, v in options.items():
                self._send(f"setoption name {k} value {v}")
        self._send("isready")
        self._wait_for("readyok")

    def _send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _wait_for(self, token: str) -> str:
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError(f"External engine exited while waiting for {token}")
            s = line.strip()
            if s.startswith(token):
                return s

    def new_game(self) -> None:
        self._send("usinewgame")

    def go(self, moves_usi: list[str], movetime_ms: int) -> str:
        if moves_usi:
            self._send("position startpos moves " + " ".join(moves_usi))
        else:
            self._send("position startpos")
        self._send(f"go movetime {movetime_ms}")
        best = self._wait_for("bestmove")
        return best.split()[1]

    def quit(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Play FastSearchEngine against an external USI engine")
    parser.add_argument("--opponent", required=True, help="Path/command to external USI engine")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--nnue-path", default="")
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--movetime", type=int, default=200)
    parser.add_argument("--max-moves", type=int, default=200)
    args = parser.parse_args()

    ours = FastSearchEngine(num_threads=args.threads, tt_mb=64, use_book=False, nnue_path=args.nnue_path)
    opp = ExternalUSIEngine(args.opponent.split())
    wins = losses = draws = 0

    try:
        for g in range(1, args.games + 1):
            our_color = BLACK if (g % 2 == 1) else WHITE
            board = Board(STARTPOS_SFEN)
            moves_usi: list[str] = []
            ours.new_game()
            opp.new_game()
            outcome: Optional[float] = None

            for _ply in range(args.max_moves):
                legal = board.generate_legal_moves()
                if not legal:
                    outcome = 0.0 if board.turn == our_color else 1.0
                    break
                if board.is_sennichite() == 1:
                    outcome = 0.5
                    break

                if board.turn == our_color:
                    res = ours.search(board, time_limit_ms=args.movetime, max_depth=24, use_book=False)
                    if res.best_move == MOVE_NONE:
                        outcome = 0.0
                        break
                    usi = board.move_to_usi(res.best_move)
                    move = res.best_move
                else:
                    usi = opp.go(moves_usi, args.movetime)
                    if usi in ("resign", "win"):
                        outcome = 1.0 if usi == "resign" else 0.0
                        break
                    move = board.usi_to_move(usi)
                    if not board.is_move_legal(move):
                        outcome = 1.0
                        break

                board.make_move(move)
                moves_usi.append(usi)

            if outcome is None:
                ev = ClassicalEvaluator().evaluate(board)
                our_ev = ev if board.turn == our_color else -ev
                outcome = 1.0 if our_ev > 300 else (0.0 if our_ev < -300 else 0.5)

            if outcome == 1.0:
                wins += 1
            elif outcome == 0.0:
                losses += 1
            else:
                draws += 1

            n = wins + losses + draws
            w_adj = (wins + 0.5 * draws + 0.5) / (n + 1.0)
            elo = -400.0 * math.log10(1.0 / w_adj - 1.0)
            print(f"Game {g}/{args.games}: W={wins} L={losses} D={draws} (Elo diff vs opponent ~= {elo:+.0f})")
    finally:
        opp.quit()


if __name__ == "__main__":
    main()
