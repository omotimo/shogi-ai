import json
import random
import tempfile
import unittest
from pathlib import Path

from shogi_ai.board import Board
from shogi_ai.constants import MOVE_NONE, STARTPOS_SFEN
from shogi_ai.fast_engine import (
    FastSearchEngine,
    is_nnue_loaded_native,
    load_nnue_native,
    unload_nnue_native,
    verify_nnue_incremental_native,
)
from shogi_ai.nnue_halfkp import create_random_halfkp_nnue


class TestHalfKPNNUE(unittest.TestCase):
    def tearDown(self) -> None:
        unload_nnue_native()

    def test_incremental_matches_full_recompute_exact(self):
        rng = random.Random(20261225)
        board = Board(STARTPOS_SFEN)
        moves = []
        for _ in range(55):
            legal = board.generate_legal_moves()
            if not legal:
                break
            m = rng.choice(legal)
            moves.append(m)
            board.make_move(m)

        with tempfile.TemporaryDirectory() as tmpdir:
            nnue_path = create_random_halfkp_nnue(Path(tmpdir) / "test.nnue", seed=123)
            self.assertTrue(load_nnue_native(nnue_path))
            self.assertTrue(is_nnue_loaded_native())

            res = verify_nnue_incremental_native(Board(STARTPOS_SFEN), moves)
            self.assertEqual(res, 1, f"Incremental HalfKP NNUE mismatch at code {res}")

            # Search with 4 threads using HalfKP NNUE
            engine = FastSearchEngine(num_threads=4, tt_mb=16, use_book=False)
            search_res = engine.search(Board(STARTPOS_SFEN), time_limit_ms=150, max_depth=8)
            self.assertNotEqual(search_res.best_move, MOVE_NONE)
            self.assertTrue(Board(STARTPOS_SFEN).is_move_legal(search_res.best_move))

            unload_nnue_native()
            self.assertFalse(is_nnue_loaded_native())

    def test_colab_notebook_valid_json(self):
        nb_path = Path(__file__).resolve().parent.parent / "notebooks" / "train_halfkp_nnue_colab.ipynb"
        self.assertTrue(nb_path.is_file())
        data = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(data.get("nbformat"), 4)
        joined = "\n".join("".join(c.get("source", [])) for c in data.get("cells", []))
        self.assertIn("SHOGIAI_HALFKP1", joined)
        self.assertIn("HALFKP_DIMS", joined)


if __name__ == "__main__":
    unittest.main()
