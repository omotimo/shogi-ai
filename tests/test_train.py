import tempfile
import unittest
from pathlib import Path

from shogi_ai.board import Board
from shogi_ai.constants import STARTPOS_SFEN
from shogi_ai.nnue import NNUEEvaluator
from shogi_ai.search import SearchEngine
from shogi_ai.train import generate_selfplay_data, parse_csa_kifu, train_nnue


class TestNNUETraining(unittest.TestCase):
    def test_selfplay_train_save_and_search(self):
        samples = generate_selfplay_data(num_games=2, max_moves=24, nodes_per_move=120, seed=7)
        self.assertGreater(len(samples), 10)

        weights, losses = train_nnue(samples, epochs=4, batch_size=16, lr=5e-3, seed=7)
        self.assertEqual(len(losses), 4)
        self.assertLess(losses[-1], losses[0], f"Expected training loss to decrease: {losses}")

        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "nnue_test.npz"
            weights.save(out_path)
            self.assertTrue(out_path.is_file())

            loaded_eval = NNUEEvaluator.from_file(out_path)
            engine = SearchEngine(evaluator=loaded_eval, use_book=False)
            res = engine.search(Board(STARTPOS_SFEN), nodes_limit=150, max_depth=2)
            self.assertNotEqual(res.best_move, 0)

    def test_parse_csa_kifu(self):
        csa_text = "\n".join(
            [
                "V2.2",
                "N+botA",
                "N-botB",
                "P1-KY-KE-GI-KI-OU-KI-GI-KE-KY",
                "P2 * -HI *  *  *  *  * -KA * ",
                "P3-FU-FU-FU-FU-FU-FU-FU-FU-FU",
                "P4 *  *  *  *  *  *  *  *  * ",
                "P5 *  *  *  *  *  *  *  *  * ",
                "P6 *  *  *  *  *  *  *  *  * ",
                "P7+FU+FU+FU+FU+FU+FU+FU+FU+FU",
                "P8 * +KA *  *  *  *  * +HI * ",
                "P9+KY+KE+GI+KI+OU+KI+GI+KE+KY",
                "+",
                "+7776FU,T1",
                "-3334FU,T1",
                "+2726FU,T1",
                "-8384FU,T1",
                "+2625FU,T1",
                "-8485FU,T1",
                "+7675FU,T1",
                "%TORYO",
            ]
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "sample.csa"
            p.write_text(csa_text, encoding="utf-8")
            samples = parse_csa_kifu(p)
            self.assertGreater(len(samples), 0)


if __name__ == "__main__":
    unittest.main()
