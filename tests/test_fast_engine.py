import random
import unittest

from shogi_ai.board import Board
from shogi_ai.constants import BLACK, MOVE_NONE, STARTPOS_SFEN
from shogi_ai.eval import ClassicalEvaluator
from shogi_ai.fast_engine import FastSearchEngine, generate_legal_moves_native
from shogi_ai.search import MATE_THRESHOLD, SearchEngine


class TestFastEngine(unittest.TestCase):
    def test_legal_moves_parity_random_games(self):
        rng = random.Random(20261225)
        board = Board(STARTPOS_SFEN)
        for step in range(55):
            py_moves = set(board.generate_legal_moves())
            c_moves = set(generate_legal_moves_native(board))
            if py_moves != c_moves:
                only_py = {board.move_to_usi(m) for m in (py_moves - c_moves)}
                only_c = {board.move_to_usi(m) for m in (c_moves - py_moves)}
                self.fail(
                    f"Legal move mismatch at step {step} ({board.to_sfen()}): "
                    f"only_py={sorted(only_py)} only_c={sorted(only_c)}"
                )
            if not py_moves:
                break
            board.make_move(rng.choice(sorted(py_moves)))

    def test_legal_moves_parity_special_rules(self):
        special_sfens = [
            # Nifu
            "4k4/9/9/9/9/9/2P6/9/4K4 b P 1",
            # Uchifuzume
            "3rkr3/9/4G4/9/9/9/9/9/4K4 b P 1",
            # Tsukifuzume
            "3rkr3/9/4P4/4G4/9/9/9/9/4K4 b - 1",
            # Dead drops & forced promo (pawn on 5b, not 5a which would capture White king)
            "4k4/9/4P4/9/9/9/9/9/4K4 b PLN 1",
            # In check from rook
            "4r4/9/9/9/9/9/9/9/4K4 b - 1",
        ]
        for sfen in special_sfens:
            b = Board(sfen)
            py_moves = set(b.generate_legal_moves())
            c_moves = set(generate_legal_moves_native(b))
            self.assertEqual(py_moves, c_moves, f"Mismatch for {sfen}")

    def test_fast_engine_mate_in_one_and_capture(self):
        engine = FastSearchEngine(num_threads=2, tt_mb=16, use_book=False)

        b_mate = Board("3rkr3/9/4G4/9/9/9/9/9/4K4 b G 1")
        res = engine.search(b_mate, max_depth=3, time_limit_ms=1000)
        self.assertEqual(b_mate.move_to_usi(res.best_move), "G*5b")
        self.assertGreaterEqual(res.score, MATE_THRESHOLD)

        b_cap = Board("4k4/9/9/4r4/4S4/9/9/9/4K4 b - 1")
        res2 = engine.search(b_cap, max_depth=3, time_limit_ms=1000)
        self.assertEqual(b_cap.move_to_usi(res2.best_move), "5e5d")

    def test_fast_engine_benchmark_4threads(self):
        engine = FastSearchEngine(num_threads=4, tt_mb=64, use_book=False)
        engine.new_game()
        board = Board(STARTPOS_SFEN)
        res = engine.search(board, time_limit_ms=1000, max_depth=32)
        nps = int(res.nodes * 1000 / max(1, res.elapsed_ms))
        print(
            f"\n[BENCHMARK] FastSearchEngine (4T): depth={res.depth} "
            f"nodes={res.nodes:,} time={res.elapsed_ms}ms nps={nps:,} "
            f"best={board.move_to_usi(res.best_move)} score={res.score}"
        )
        self.assertNotEqual(res.best_move, MOVE_NONE)
        self.assertTrue(board.is_move_legal(res.best_move))
        self.assertGreaterEqual(res.depth, 7)

    def test_fast_vs_classical_short_game(self):
        fast = FastSearchEngine(num_threads=2, tt_mb=32, use_book=False)
        slow = SearchEngine(evaluator=ClassicalEvaluator(), use_book=False)
        board = Board(STARTPOS_SFEN)
        fast.new_game()
        slow.new_game()

        for ply in range(20):
            if board.turn == BLACK:
                res = fast.search(board, time_limit_ms=150, max_depth=16)
            else:
                res = slow.search(board, time_limit_ms=150, max_depth=16)
            self.assertNotEqual(res.best_move, MOVE_NONE)
            self.assertTrue(board.is_move_legal(res.best_move))
            board.make_move(res.best_move)

        self.assertEqual(board.ply, 21)


if __name__ == "__main__":
    unittest.main()
