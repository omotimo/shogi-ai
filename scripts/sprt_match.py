#!/usr/bin/env python3
"""SPRT (Sequential Probability Ratio Test) match runner with isolated USI subprocesses.

Running each side in its own subprocess guarantees zero shared global C state
(g_nnue, g_tt) when comparing different NNUE weights or engine configurations.
"""

from __future__ import annotations

import argparse
import math
import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shogi_ai.board import Board
from shogi_ai.constants import BLACK, STARTPOS_SFEN, WHITE
from shogi_ai.eval import ClassicalEvaluator

DEFAULT_OPENINGS_PATH = ROOT / "benchmarks" / "openings.sfen"


def elo_from_score(score: float) -> float:
    s = max(1e-4, min(1.0 - 1e-4, score))
    return -400.0 * math.log10(1.0 / s - 1.0)


def sprt_llr(wins: int, losses: int, draws: int, elo0: float = 0.0, elo1: float = 10.0) -> float:
    """Simplified Gaussian-approx LLR for SPRT(elo0, elo1)."""
    n = wins + losses + draws
    if n < 2:
        return 0.0
    p_w = wins / n
    p_d = draws / n
    p_l = losses / n
    score = p_w + 0.5 * p_d
    var = p_w * (1.0 - score) ** 2 + p_d * (0.5 - score) ** 2 + p_l * (0.0 - score) ** 2
    if var <= 1e-9:
        return 0.0
    s0 = 1.0 / (1.0 + 10.0 ** (-elo0 / 400.0))
    s1 = 1.0 / (1.0 + 10.0 ** (-elo1 / 400.0))
    return n * ((s1 - s0) * (2.0 * score - s0 - s1)) / (2.0 * var)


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


def _parse_env_pairs(pairs: list[str]) -> dict[str, str]:
    env: dict[str, str] = {}
    for item in pairs:
        if "=" not in item:
            raise ValueError(f"Invalid env spec '{item}' (expected KEY=VALUE)")
        k, v = item.split("=", 1)
        env[k.strip()] = v
    return env


class IsolatedUSIEngine:
    """Wraps run_usi.py in an isolated subprocess so C globals never collide."""

    def __init__(
        self,
        eval_type: str,
        nnue_path: str,
        threads: int,
        tt_size: int = 131072,
        lib_path: str = "",
        cwd: str | Path = ROOT,
        extra_env: Optional[dict[str, str]] = None,
    ) -> None:
        work_dir = Path(cwd).resolve()
        cmd = [sys.executable, "-u", str(work_dir / "run_usi.py")]
        env = os.environ.copy()
        if extra_env:
            env.update(extra_env)
        if lib_path:
            resolved_lib = Path(lib_path).resolve()
            if not resolved_lib.is_file():
                raise FileNotFoundError(f"Native library not found: {resolved_lib}")
            env["SHOGI_CORE_LIB"] = str(resolved_lib)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            cwd=str(work_dir),
            env=env,
        )
        self._send("usi")
        self._wait_for("usiok")
        self._send(f"setoption name EvalType value {eval_type}")
        if nnue_path:
            self._send(f"setoption name NNUEFile value {str(Path(nnue_path).resolve())}")
        self._send(f"setoption name Threads value {threads}")
        self._send(f"setoption name TTSize value {tt_size}")
        self._send("setoption name UseBook value false")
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
                raise RuntimeError(f"Isolated USI engine exited while waiting for {token}")
            s = line.strip()
            if s.startswith(token):
                return s

    def new_game(self) -> None:
        self._send("usinewgame")

    def go(
        self,
        start_sfen: str,
        moves_usi: list[str],
        movetime_ms: int,
        nodes: int = 0,
    ) -> tuple[str, Optional[int]]:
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

        last_score: Optional[int] = None
        assert self.proc.stdout is not None
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Isolated USI engine exited during search")
            s = line.strip()
            if s.startswith("info ") and " score cp " in s:
                parts = s.split()
                try:
                    si = parts.index("cp")
                    last_score = int(parts[si + 1])
                except (ValueError, IndexError):
                    pass
            elif s.startswith("bestmove "):
                return s.split()[1], last_score

    def quit(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=3)
        except Exception:
            self.proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description="Run isolated head-to-head SPRT match between two configs")
    parser.add_argument("--base", choices=["classical", "nnue", "fast"], default="classical")
    parser.add_argument("--test", choices=["classical", "nnue", "fast"], default="fast")
    parser.add_argument("--base-nnue", default="")
    parser.add_argument("--test-nnue", default="")
    parser.add_argument("--base-lib", default="", help="Path to compiled libshogi_core dylib/so for base")
    parser.add_argument("--test-lib", default="", help="Path to compiled libshogi_core dylib/so for test")
    parser.add_argument("--base-cwd", default=str(ROOT), help="Working directory / repo root for base engine")
    parser.add_argument("--test-cwd", default=str(ROOT), help="Working directory / repo root for test engine")
    parser.add_argument("--base-env", action="append", default=[], help="Extra KEY=VAL env var for base (repeatable)")
    parser.add_argument("--test-env", action="append", default=[], help="Extra KEY=VAL env var for test (repeatable)")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--base-threads", type=int, default=0, help="Override threads for base (0 = --threads)")
    parser.add_argument("--test-threads", type=int, default=0, help="Override threads for test (0 = --threads)")
    parser.add_argument("--openings", default=str(DEFAULT_OPENINGS_PATH))
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--movetime", type=int, default=100)
    parser.add_argument("--nodes", type=int, default=0, help="Fixed node limit per move (0 = use --movetime; immune to CPU contention)")
    parser.add_argument("--max-moves", type=int, default=160)
    parser.add_argument("--elo0", type=float, default=0.0)
    parser.add_argument("--elo1", type=float, default=10.0)
    args = parser.parse_args()

    openings = load_openings(args.openings)
    base_threads = args.base_threads if args.base_threads > 0 else args.threads
    test_threads = args.test_threads if args.test_threads > 0 else args.threads

    alpha = 0.05
    beta = 0.05
    lower_bound = math.log(beta / (1.0 - alpha))
    upper_bound = math.log((1.0 - beta) / alpha)

    base_eng = IsolatedUSIEngine(
        args.base,
        args.base_nnue,
        base_threads,
        lib_path=args.base_lib,
        cwd=args.base_cwd,
        extra_env=_parse_env_pairs(args.base_env),
    )
    test_eng = IsolatedUSIEngine(
        args.test,
        args.test_nnue,
        test_threads,
        lib_path=args.test_lib,
        cwd=args.test_cwd,
        extra_env=_parse_env_pairs(args.test_env),
    )
    evaluator = ClassicalEvaluator()

    wins = losses = draws = 0
    try:
        for g in range(1, args.games + 1):
            opening_idx = ((g - 1) // 2) % len(openings)
            start_sfen = openings[opening_idx]
            test_color = BLACK if (g % 2 == 1) else WHITE
            board = Board(start_sfen)
            moves_usi: list[str] = []
            base_eng.new_game()
            test_eng.new_game()
            outcome: Optional[float] = None

            for ply in range(args.max_moves):
                legal = board.generate_legal_moves()
                if not legal:
                    outcome = 0.0 if board.turn == test_color else 1.0
                    break
                rep = board.is_sennichite()
                if rep == 1:
                    outcome = 0.5
                    break
                if rep == 2:
                    outcome = 0.0 if board.turn == test_color else 1.0
                    break
                if rep == 3:
                    outcome = 1.0 if board.turn == test_color else 0.0
                    break

                is_test = board.turn == test_color
                eng = test_eng if is_test else base_eng
                usi, score = eng.go(start_sfen, moves_usi, args.movetime, nodes=args.nodes)
                if usi in ("resign", "win"):
                    if usi == "win":
                        outcome = 1.0 if is_test else 0.0
                    else:
                        outcome = 0.0 if is_test else 1.0
                    break
                try:
                    move = board.usi_to_move(usi)
                except Exception:
                    outcome = 0.0 if is_test else 1.0
                    break
                if not board.is_move_legal(move):
                    outcome = 0.0 if is_test else 1.0
                    break
                if score is not None and abs(score) >= 2800 and ply >= 20:
                    outcome = (1.0 if score > 0 else 0.0) if is_test else (0.0 if score > 0 else 1.0)
                    break

                board.make_move(move)
                moves_usi.append(usi)

            if outcome is None:
                ev = evaluator.evaluate(board)
                test_ev = ev if board.turn == test_color else -ev
                outcome = 1.0 if test_ev > 250 else (0.0 if test_ev < -250 else 0.5)

            if outcome == 1.0:
                wins += 1
            elif outcome == 0.0:
                losses += 1
            else:
                draws += 1

            n = wins + losses + draws
            score_rate = (wins + 0.5 * draws) / n
            elo = elo_from_score((wins + 0.5 * draws + 0.5) / (n + 1.0))
            llr = sprt_llr(wins, losses, draws, args.elo0, args.elo1)
            print(
                f"Game {g:3d}/{args.games} [open={opening_idx}]: W={wins} L={losses} D={draws} "
                f"score={score_rate*100:.1f}% Elo~={elo:+.0f} LLR={llr:+.2f} [{lower_bound:.2f}, {upper_bound:.2f}]"
            )
            if llr >= upper_bound:
                print("SPRT PASSED (H1 accepted: test is stronger)")
                break
            if llr <= lower_bound:
                print("SPRT FAILED (H0 accepted: test is not stronger)")
                break
    finally:
        base_eng.quit()
        test_eng.quit()


if __name__ == "__main__":
    main()
