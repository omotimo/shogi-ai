import tempfile
import unittest
from pathlib import Path

from scripts.build_book import build_book_from_csa
from scripts.generate_dataset import parse_csa_game
from scripts.generate_fs_dataset import generate_fs_dataset
from scripts.label_with_usi import label_positions
from scripts.report_progress import build_dashboard_html
from scripts.usi_match import load_openings
from shogi_ai.benchmark import (
    TACTICAL_SUITE,
    append_history,
    format_history_table,
    load_history,
    run_full_benchmark,
)
from shogi_ai.board import Board
from shogi_ai.book import OpeningBook
from shogi_ai.csa_client import CSAClient
from shogi_ai.eval import ClassicalEvaluator
from shogi_ai.search import SearchEngine


class TestBenchmark(unittest.TestCase):
    def test_tactical_suite_moves_are_legal(self):
        self.assertGreaterEqual(len(TACTICAL_SUITE), 18)
        for name, sfen, accepted in TACTICAL_SUITE:
            board = Board(sfen)
            legal_usi = {board.move_to_usi(m) for m in board.generate_legal_moves()}
            for move_usi in accepted:
                self.assertIn(move_usi, legal_usi, f"{name}: {move_usi} not legal in {sfen}")

    def test_openings_suite_valid(self):
        openings = load_openings(Path("benchmarks/openings.sfen"))
        self.assertGreaterEqual(len(openings), 20)
        for sfen in openings:
            b = Board(sfen)
            self.assertGreater(len(b.generate_legal_moves()), 0, f"No legal moves in {sfen}")

    def test_csa_dataset_parser(self):
        sample_csa = (
            "V2.2\n"
            "N+sisaku1\n"
            "N-opponent\n"
            "+\n"
            "+7776FU,T0\n-3334FU,T0\n+2726FU,T0\n-8384FU,T0\n"
            "#WIN\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "sample.csa"
            p.write_text(sample_csa, encoding="utf-8")
            rows = parse_csa_game(p, min_ply=1, our_user="sisaku1")
            self.assertEqual(len(rows), 3)
            # ply 1 (White to move): sisaku1 (Black) won -> stm_wdl = 0.0
            self.assertEqual(rows[0]["wdl"], 0.0)
            # ply 2 (Black to move): sisaku1 (Black) won -> stm_wdl = 1.0
            self.assertEqual(rows[1]["wdl"], 1.0)
            self.assertIsNone(rows[0]["eval_cp"])

    def test_csa_client_graceful_stop_flag(self):
        engine = SearchEngine(evaluator=ClassicalEvaluator(), use_book=False, tt_size=1024)
        client = CSAClient(engine=engine)
        self.assertFalse(client._stop_requested)
        client.stop()
        self.assertTrue(client._stop_requested)

    def test_build_book_and_load_json(self):
        import json

        sample_csa = (
            "V2.2\n"
            "N+sisaku1\n"
            "N-opponent\n"
            "+\n"
            "+7776FU,T0\n-3334FU,T0\n+2726FU,T0\n-8384FU,T0\n"
            "#WIN\n"
        )
        with tempfile.TemporaryDirectory() as tmpdir:
            p = Path(tmpdir) / "g1.csa"
            p.write_text(sample_csa, encoding="utf-8")
            book_dict = build_book_from_csa(tmpdir, max_ply=6, min_count=1, min_winrate=0.5, our_user="sisaku1")
            self.assertGreaterEqual(len(book_dict), 2)
            bp = Path(tmpdir) / "book.json"
            bp.write_text(json.dumps(book_dict), encoding="utf-8")
            ob = OpeningBook(lines=[], external_path=bp)
            mv = ob.probe(Board(), weighted=False)
            self.assertIsNotNone(mv)

    def test_report_dashboard_html_generation(self):
        html_out = build_dashboard_html(
            history_rows=[
                {
                    "timestamp": "2026-12-25 00:00:00",
                    "label": "test_v1",
                    "engine_type": "fast",
                    "threads": 4,
                    "nps": 3000000,
                    "avg_depth": 11.0,
                    "tactical_solved": 14,
                    "tactical_total": 18,
                    "match_wins": 3,
                    "match_losses": 0,
                    "match_draws": 1,
                    "static_elo": 1241,
                }
            ],
            ladder_rows=[
                {
                    "timestamp": "2026-12-25 00:00:00",
                    "label": "test_v1",
                    "nnue_path": "",
                    "tiers": [
                        {"name": "FS_L10_t100", "wins": 1, "losses": 1, "draws": 0, "elo_diff": 0.0}
                    ],
                }
            ],
            games=[
                {
                    "time": "2026/12/25 02:00:00",
                    "color": "先手",
                    "opponent": "sinden3",
                    "moves": 92,
                    "result": "LOSE",
                }
            ],
        )
        self.assertIn("ShogiAI 強さ・学習進捗ダッシュボード", html_out)
        self.assertIn("<svg", html_out)
        self.assertIn("test_v1", html_out)
        self.assertIn("sinden3", html_out)

    def test_label_with_usi_smoke(self):
        import shutil

        if shutil.which("fairy-stockfish") is None:
            self.skipTest("fairy-stockfish not installed")
        sample = [
            ("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1", 0.5),
            ("lnsgkgsnl/7b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b R 1", 1.0),
            ("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B7/LNSGKGSNL b r 1", 0.0),
        ]
        out = label_positions(sample, engine_cmd="fairy-stockfish", nodes=400, skill=20, workers=1)
        self.assertEqual(len(out), 3)
        self.assertGreater(out[1]["eval_cp"], out[2]["eval_cp"])

    def test_generate_fs_dataset_smoke(self):
        import gzip
        import json
        import shutil

        if shutil.which("fairy-stockfish") is None:
            self.skipTest("fairy-stockfish not installed")
        with tempfile.TemporaryDirectory() as tmpdir:
            cnt = generate_fs_dataset(
                target_samples=20,
                out_dir=tmpdir,
                engine_cmd="fairy-stockfish",
                nodes=300,
                skill=20,
                random_plies=8,
                min_ply=8,
                max_moves=40,
                shard_size=100,
                workers=1,
                seed=7,
            )
            self.assertGreater(cnt, 0)
            shards = list(Path(tmpdir).glob("*.jsonl.gz"))
            self.assertEqual(len(shards), 1)
            with gzip.open(shards[0], "rt", encoding="utf-8") as f:
                first = json.loads(f.readline())
            self.assertIn("sfen", first)
            self.assertIn("eval_cp", first)
            self.assertIn("wdl", first)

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
