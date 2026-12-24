import tempfile
import unittest
from pathlib import Path

from shogi_ai.benchmark import (
    TACTICAL_SUITE,
    append_history,
    format_history_table,
    load_history,
    run_full_benchmark,
)
from shogi_ai.board import Board
from shogi_ai.eval import ClassicalEvaluator
from shogi_ai.search import SearchEngine


class TestBenchmark(unittest.TestCase):
    def test_tactical_suite_moves_are_legal(self):
        for name, sfen, accepted in TACTICAL_SUITE:
            board = Board(sfen)
            legal_usi = {board.move_to_usi(m) for m in board.generate_legal_moves()}
            for move_usi in accepted:
                self.assertIn(move_usi, legal_usi, f"{name}: {move_usi} not legal in {sfen}")

    def test_run_save_and_format_history(self):
        engine = SearchEngine(evaluator=ClassicalEvaluator(), use_book=False, tt_size=8192)
        rec = run_full_benchmark(
            engine,
            label="unit_test_run",
            engine_type="classical",
            threads=1,
            speed_movetime_ms=60,
            tactical_movetime_ms=60,
            match_games=1,
            match_movetime_ms=40,
        )
        self.assertGreater(rec.nps, 0)
        self.assertGreaterEqual(rec.tactical_total, 5)
        self.assertGreater(rec.static_elo, 400)

        with tempfile.TemporaryDirectory() as tmpdir:
            hp = Path(tmpdir) / "history.jsonl"
            append_history(rec, hp)
            loaded = load_history(hp)
            self.assertEqual(len(loaded), 1)
            table = format_history_table(hp)
            self.assertIn("unit_test_run", table)
            self.assertIn(str(rec.static_elo), table)


if __name__ == "__main__":
    unittest.main()
