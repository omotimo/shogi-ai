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
from shogi_ai.search import SearchEngine

DEFAULT_OPENINGS_PATH = ROOT / "benchmarks" / "openings.sfen"


def load_openings(path: str | Path) -> list[str]:
    p = Path(path)
    if not p.is_file():
        return [STARTPOS_SFEN]
    sfens: list[str] = []
    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if line:
            sfens.append(line)
    return sfens or [STARTPOS_SFEN]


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

    def go(self, start_sfen: str, moves_usi: list[str], movetime_ms: int, nodes: int = 0) -> str:
        if start_sfen == STARTPOS_SFEN:
            pos_cmd = "position startpos"
        else:
            pos_cmd = f"position sfen {start_sfen}"
        if moves_usi:
            pos_cmd += " moves " + " ".join(moves_usi)
        self._send(pos_cmd)
        if nodes > 0:
            self._send(f"go nodes {nodes}")
        else:
            self._send(f"go movetime {movetime_ms}")
        best = self._wait_for("bestmove")
        return best.split()[1]

    def quit(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def play_match_against_external(
    ours,
    opponent_cmd: str,
    opp_options: Optional[dict[str, str]] = None,
    opp_nodes: int = 0,
    openings: Optional[list[str]] = None,
    games: int = 10,
    movetime_ms: int = 200,
    max_moves: int = 200,
    verbose: bool = True,
) -> tuple[int, int, int, float]:
    """Run color-reversed opening-pair match. Returns (wins, losses, draws, elo_diff)."""
    open_list = openings or [STARTPOS_SFEN]
    opp = ExternalUSIEngine(opponent_cmd.split(), options=opp_options)
    evaluator = ClassicalEvaluator()
    wins = losses = draws = 0

    try:
        for g in range(1, games + 1):
            opening_idx = ((g - 1) // 2) % len(open_list)
            start_sfen = open_list[opening_idx]
            our_color = BLACK if (g % 2 == 1) else WHITE
            board = Board(start_sfen)
            moves_usi: list[str] = []
            ours.new_game()
            opp.new_game()
            outcome: Optional[float] = None

            for _ply in range(max_moves):
                legal = board.generate_legal_moves()
                if not legal:
                    outcome = 0.0 if board.turn == our_color else 1.0
                    break
                rep = board.is_sennichite()
                if rep == 1:
                    outcome = 0.5
                    break
                if rep == 2:
                    outcome = 0.0 if board.turn == our_color else 1.0
                    break
                if rep == 3:
                    outcome = 1.0 if board.turn == our_color else 0.0
                    break

                if board.turn == our_color:
                    res = ours.search(board, time_limit_ms=movetime_ms, max_depth=24, use_book=False)
                    if res.best_move == MOVE_NONE:
                        outcome = 0.0
                        break
                    usi = board.move_to_usi(res.best_move)
                    move = res.best_move
                else:
                    usi = opp.go(start_sfen, moves_usi, movetime_ms, nodes=opp_nodes)
                    if usi in ("resign", "win"):
                        outcome = 1.0 if usi == "resign" else 0.0
                        break
                    try:
                        move = board.usi_to_move(usi)
                    except Exception:
                        outcome = 1.0
                        break
                    if not board.is_move_legal(move):
                        outcome = 1.0
                        break

                board.make_move(move)
                moves_usi.append(usi)

            if outcome is None:
                ev = evaluator.evaluate(board)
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
            if verbose:
                print(
                    f"Game {g}/{games} [open={opening_idx}]: W={wins} L={losses} D={draws} "
                    f"(Elo diff vs opponent ~= {elo:+.0f})"
                )
    finally:
        opp.quit()

    n = wins + losses + draws
    w_adj = (wins + 0.5 * draws + 0.5) / (n + 1.0)
    elo_diff = -400.0 * math.log10(1.0 / w_adj - 1.0)
    return wins, losses, draws, elo_diff


def main() -> None:
    parser = argparse.ArgumentParser(description="Play ShogiAI against an external USI engine")
    parser.add_argument("--opponent", required=True, help="Path/command to external USI engine")
    parser.add_argument("--our-eval", choices=["fast", "classical"], default="fast")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--nnue-path", default="")
    parser.add_argument("--openings", default=str(DEFAULT_OPENINGS_PATH))
    parser.add_argument("--opp-nodes", type=int, default=0, help="If >0, opponent uses go nodes N")
    parser.add_argument(
        "--opp-skill",
        type=int,
        default=-999,
        help="If >= -20, send setoption name Skill_Level value N (Fairy-Stockfish)",
    )
    parser.add_argument(
        "--opp-option",
        action="append",
        default=[],
        help="Extra opponent USI option in Key=Value format (repeatable)",
    )
    parser.add_argument("--games", type=int, default=10)
    parser.add_argument("--movetime", type=int, default=200)
    parser.add_argument("--max-moves", type=int, default=200)
    args = parser.parse_args()

    if args.our_eval == "fast":
        ours = FastSearchEngine(num_threads=args.threads, tt_mb=64, use_book=False, nnue_path=args.nnue_path)
    else:
        ours = SearchEngine(evaluator=ClassicalEvaluator(), use_book=False)

    opp_options: dict[str, str] = {}
    if args.opp_skill >= -20:
        opp_options["Skill_Level"] = str(args.opp_skill)
    for item in args.opp_option:
        if "=" in item:
            k, v = item.split("=", 1)
            opp_options[k.strip()] = v.strip()

    openings = load_openings(args.openings)
    wins, losses, draws, elo = play_match_against_external(
        ours=ours,
        opponent_cmd=args.opponent,
        opp_options=opp_options,
        opp_nodes=args.opp_nodes,
        openings=openings,
        games=args.games,
        movetime_ms=args.movetime,
        max_moves=args.max_moves,
        verbose=True,
    )
    print(f"Final: W={wins} L={losses} D={draws} (Elo diff ~= {elo:+.0f})")


if __name__ == "__main__":
    main()
