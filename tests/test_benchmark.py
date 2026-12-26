import tempfile
import unittest
from pathlib import Path

from scripts.benchmark_ladder import (
    DEFAULT_TIERS,
    TIER_PRESETS,
    build_opponent_options,
    format_ladder_table,
    parse_tier_spec,
)
from scripts.build_book import build_book_from_csa, write_book_atomic
from scripts.generate_dataset import parse_csa_game
from scripts.generate_fs_dataset import generate_fs_dataset
from scripts.label_with_usi import label_positions
from scripts.parse_floodgate_kifu import _sfen_dedup_key, iter_csa_texts, parse_floodgate_csa_text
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

    def test_parse_floodgate_kifu_eval_and_filters(self):
        import io
        import tarfile

        good_csa = (
            "V2.2\n"
            "N+sinden3\n"
            "N-suisho5\n"
            "+\n"
            "+7776FU,T1\n'* 30 -3334FU\n"
            "-3334FU,T1\n'* -15 +2726FU\n"
            "+2726FU,T1\n'* 40 -8384FU\n"
            "-8384FU,T1\n'* 20\n"
            "%TORYO\n"
            "#RESIGN\n"
        )
        rows = parse_floodgate_csa_text(
            good_csa, min_ply=0, min_moves=2, quiet_only=True, require_eval=True
        )
        self.assertEqual(len(rows), 4)
        # Black to move at ply 0: eval_cp=+30
        self.assertEqual(rows[0]["eval_cp"], 30)
        # White to move at ply 1: black_ev=-15 -> stm_ev=+15
        self.assertEqual(rows[1]["eval_cp"], 15)
        # Last mover was White -> Black lost (0.0), so ply 0 (Black) wdl=0.0, ply 1 (White) wdl=1.0
        self.assertEqual(rows[0]["wdl"], 0.0)
        self.assertEqual(rows[1]["wdl"], 1.0)

        # Abnormal game (#TIME_UP) must be rejected
        bad_csa = good_csa.replace("%TORYO\n#RESIGN", "#TIME_UP")
        self.assertEqual(
            parse_floodgate_csa_text(bad_csa, min_ply=0, min_moves=2, quiet_only=True, require_eval=True),
            [],
        )

        # Official Floodgate format ('** <score>, 'black_rate:/'white_rate:, 'summary:toryo:)
        official_csa = (
            "V2\n"
            "N+AKATSUKI_Hyohga\n"
            "N-suisho11b_raspi4_nobook\n"
            "+\n"
            "'black_rate:AKATSUKI_Hyohga+cfee39:4200\n"
            "'white_rate:suisho11b_raspi4_nobook+707d4f:4100\n"
            "+2726FU\nT0\n'** 120 +2726FU -8384FU\n"
            "-8384FU\nT0\n'** 140 +2625FU -8485FU\n"
            "+2625FU\nT0\n'** 160 -8485FU\n"
            "-8485FU\nT1\n'** 180 +7776FU\n"
            "'summary:toryo:AKATSUKI_Hyohga win:suisho11b_raspi4_nobook lose\n"
        )
        fg_rows = parse_floodgate_csa_text(
            official_csa, min_ply=0, min_moves=2, quiet_only=True, require_eval=True, min_elo=4000
        )
        self.assertEqual(len(fg_rows), 4)
        self.assertEqual(fg_rows[0]["eval_cp"], 120)
        self.assertEqual(fg_rows[0]["wdl"], 1.0)
        self.assertEqual(fg_rows[1]["eval_cp"], -140)
        self.assertEqual(fg_rows[1]["wdl"], 0.0)
        # Filtered out when min_elo exceeds min(black_elo, white_elo)
        self.assertEqual(
            parse_floodgate_csa_text(
                official_csa, min_ply=0, min_moves=2, quiet_only=True, require_eval=True, min_elo=4150
            ),
            [],
        )
        # Abnormal summary line rejected
        abn_csa = official_csa.replace(
            "'summary:toryo:AKATSUKI_Hyohga win:suisho11b_raspi4_nobook lose",
            "'summary:time up:AKATSUKI_Hyohga win:suisho11b_raspi4_nobook lose",
        )
        self.assertEqual(
            parse_floodgate_csa_text(
                abn_csa, min_ply=0, min_moves=2, quiet_only=True, require_eval=True, min_elo=4000
            ),
            [],
        )

        # Archive reading (.tar.gz)
        with tempfile.TemporaryDirectory() as tmpdir:
            tp = Path(tmpdir) / "fg.tar.gz"
            data = good_csa.encode("utf-8")
            with tarfile.open(tp, "w:gz") as tf:
                ti = tarfile.TarInfo("game1.csa")
                ti.size = len(data)
                tf.addfile(ti, io.BytesIO(data))
            extracted = list(iter_csa_texts([str(tp)]))
            self.assertEqual(len(extracted), 1)
            self.assertEqual(extracted[0][0], "game1.csa")

    def test_public_safety_scanner(self):
        from scripts.check_public_safety import scan_text

        bad = "\n".join([
            "path=/" + "Users" + "/alice/shogi-ai",
            "email=alice@" + "gmail.com",
            "pw=" + "floodgate-300-10F," + "RealSecret123",
        ])
        found = scan_text(bad, label="sample.txt", local_user="alice")
        self.assertGreaterEqual(len(found), 3)

        good = "\n".join([
            "email=241403648+omotimo@users.noreply.github.com",
            "pw=floodgate-300-10F,YOUR_SECRET_TRIP",
            "doc=/Users/.../example",
        ])
        self.assertEqual(scan_text(good, label="sample.txt", local_user="alice"), [])

    def test_public_safety_cli_json(self):
        import json
        import subprocess
        import sys

        proc = subprocess.run(
            [sys.executable, "scripts/check_public_safety.py", "--all-tracked", "--json"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=f"stderr={proc.stderr!r} stdout={proc.stdout!r}")
        payload = json.loads(proc.stdout)
        self.assertTrue(payload["ok"])
        self.assertEqual(payload["mode"], "all-tracked")
        self.assertEqual(payload["violations"], [])

    def test_champion_config_valid(self):
        import json

        cfg = json.loads(Path("deploy/champion.json").read_text(encoding="utf-8"))
        for key in ("label", "eval", "threads", "tt_mb"):
            self.assertIn(key, cfg)
        self.assertIn(cfg["eval"], ("fast", "nnue", "classical"))

    def test_benchmark_ladder_presets_and_uci_elo(self):
        self.assertEqual([t["name"] for t in DEFAULT_TIERS], [
            "FS_L6_n8000",
            "FS_L10_t100",
            "FS_L14_t100",
            "FS_L18_t100",
            "FS_L20_t150",
        ])
        self.assertIn("nodes", TIER_PRESETS)
        self.assertIn("elo", TIER_PRESETS)
        self.assertIn("extended", TIER_PRESETS)

        t4 = parse_tier_spec("FS_L20_n100k:20:100000:0")
        self.assertEqual(t4["uci_elo"], 0)
        opts4 = build_opponent_options(t4, opp_threads=1)
        self.assertNotIn("UCI_LimitStrength", opts4)

        t5 = parse_tier_spec("FS_E2400_t150:20:0:150:2400")
        self.assertEqual(t5["uci_elo"], 2400)
        opts5 = build_opponent_options(t5, opp_threads=1)
        self.assertEqual(opts5["UCI_LimitStrength"], "true")
        self.assertEqual(opts5["UCI_Elo"], "2400")

        md = format_ladder_table(
            {
                "label": "test_ext",
                "timestamp": "2026-12-25 14:00:00",
                "git_commit": "abc1234",
                "nnue_path": "",
                "tiers": [
                    {
                        "name": "FS_E2400_t150",
                        "skill": 20,
                        "nodes": 0,
                        "movetime": 150,
                        "uci_elo": 2400,
                        "wins": 1,
                        "losses": 1,
                        "draws": 0,
                        "elo_diff": 0.0,
                    }
                ],
            }
        )
        self.assertIn("Elo=2400", md)

    def test_build_book_floodgate_filter_and_atomic_write(self):
        import json

        csa_hi = (
            "V2\nN+EngineA\nN-EngineB\n+\n"
            "'black_rate:EngineA+1:4200\n'white_rate:EngineB+2:4050\n"
            "+7776FU\nT0\n-3334FU\nT0\n+2726FU\nT0\n-8384FU\nT0\n"
            "%TORYO\n'summary:toryo:EngineA win:EngineB lose\n"
        )
        csa_lo = csa_hi.replace(":4050", ":3200")
        with tempfile.TemporaryDirectory() as tmpdir:
            (Path(tmpdir) / "hi.csa").write_text(csa_hi, encoding="utf-8")
            (Path(tmpdir) / "lo.csa").write_text(csa_lo, encoding="utf-8")
            stats: dict = {}
            book = build_book_from_csa(
                tmpdir, max_ply=6, min_count=1, min_winrate=0.5, min_elo=4000, top_k=2, stats_out=stats
            )
            self.assertEqual(stats["games_used"], 1)
            self.assertGreaterEqual(len(book), 2)
            out_path = Path(tmpdir) / "book.json"
            out_path.write_text('{"old": {"7g7f": 1}}', encoding="utf-8")
            write_book_atomic(book, out_path, backup=True)
            self.assertTrue(out_path.with_suffix(".json.bak").exists())
            reloaded = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(reloaded, book)

    def test_sfen_dedup_key(self):
        self.assertEqual(
            _sfen_dedup_key("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1"),
            _sfen_dedup_key("lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 5"),
        )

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
