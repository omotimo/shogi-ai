import random
import subprocess
import sys
import unittest
from pathlib import Path

from shogi_ai.board import Board
from shogi_ai.constants import STARTPOS_SFEN
from shogi_ai.eval import ClassicalEvaluator
from shogi_ai.nnue import NNUEEvaluator
from shogi_ai.search import MATE_THRESHOLD, SearchEngine


class TestSearchAndEval(unittest.TestCase):
    def test_mate_in_one(self):
        # White king on 5a, Black Gold in hand, Black pawn on 5c defending 5b?
        # Even simpler: White king on 5a, Black gold on 5c, Black drops G*5b -> mate in 1!
        # Cover escape squares: White king at 5a surrounded by Black golds on 4b, 6b; wait 4a, 6a!
        board = Board("4k4/9/4G4/9/9/9/9/9/4K4 b G 1")
        # Wait: let's make it an unmistakable mate in 1:
        # 5a=k, 4b=G, 6b=G, 5c=R (no wait rook checks). Use:
        # row 1: 3rkr3 (blocked on both sides by own rooks), row 2: 9, row 3: 4G4, hand: G
        # G*5b is checkmate (king cannot go to 4a,6a blocked by rooks; 4b,6b,5b covered by G on 5c & 5b)
        board = Board("3rkr3/9/4G4/9/9/9/9/9/4K4 b G 1")
        engine = SearchEngine(evaluator=ClassicalEvaluator(), use_book=False)
        res = engine.search(board, max_depth=2, time_limit_ms=2000)
        self.assertEqual(board.move_to_usi(res.best_move), "G*5b")
        self.assertGreaterEqual(res.score, MATE_THRESHOLD)

    def test_captures_free_rook(self):
        # Black silver on 5e can capture an undefended White rook on 5d
        board = Board("4k4/9/9/4r4/4S4/9/9/9/4K4 b - 1")
        engine = SearchEngine(evaluator=ClassicalEvaluator(), use_book=False)
        res = engine.search(board, max_depth=2, time_limit_ms=1000)
        self.assertEqual(board.move_to_usi(res.best_move), "5e5d")

    def test_nnue_incremental_matches_full_recompute(self):
        board = Board(STARTPOS_SFEN)
        nnue = NNUEEvaluator()
        board.attach_evaluator(nnue)
        rng = random.Random(2026)

        for step in range(60):
            inc_val = nnue.evaluate_float(board)
            full_val = nnue.evaluate_full_float(board)
            self.assertAlmostEqual(
                inc_val,
                full_val,
                places=3,
                msg=f"Incremental/full mismatch at step {step}: inc={inc_val} full={full_val}",
            )
            moves = board.generate_legal_moves()
            if not moves:
                break
            board.make_move(rng.choice(moves))

        # Unwind all moves and verify again at root
        for _ in range(step + 1):
            if not board._history:
                break
            board.unmake_move()
        self.assertAlmostEqual(nnue.evaluate_float(board), nnue.evaluate_full_float(board), places=3)

    def test_usi_protocol_subprocess(self):
        repo_root = Path(__file__).resolve().parent.parent
        run_usi = repo_root / "run_usi.py"
        cmds = "usi\nisready\nposition startpos\ngo movetime 250\nquit\n"
        proc = subprocess.run(
            [sys.executable, str(run_usi)],
            input=cmds,
            text=True,
            capture_output=True,
            timeout=10,
            cwd=str(repo_root),
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        out = proc.stdout
        self.assertIn("id name ShogiAI-Py", out)
        self.assertIn("usiok", out)
        self.assertIn("readyok", out)
        self.assertIn("bestmove ", out)


if __name__ == "__main__":
    unittest.main()
