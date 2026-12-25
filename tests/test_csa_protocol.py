import socket
import tempfile
import threading
import unittest
from pathlib import Path

from shogi_ai.constants import BLACK, WHITE
from shogi_ai.csa_client import CSAClient, _format_csa_move_with_comment
from shogi_ai.eval import ClassicalEvaluator
from shogi_ai.search import SearchEngine


class _MockCSAServer:
    """Minimal loopback CSA v1.2.1 server for testing CSAClient end-to-end."""

    def __init__(self) -> None:
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.sock.listen(1)
        self.received_lines: list[str] = []
        self._thread = threading.Thread(target=self._serve, daemon=True)

    def start(self) -> None:
        self._thread.start()

    def join(self) -> None:
        self._thread.join(timeout=5.0)
        self.sock.close()

    def _send(self, conn: socket.socket, text: str) -> None:
        conn.sendall((text + "\n").encode("utf-8"))

    def _serve(self) -> None:
        conn, _ = self.sock.accept()
        with conn:
            rfile = conn.makefile("r", encoding="utf-8", newline="\n")
            login_line = rfile.readline().strip()
            self.received_lines.append(login_line)
            user = login_line.split()[1]
            self._send(conn, f"LOGIN:{user} OK")

            summary = "\n".join(
                [
                    "BEGIN Game_Summary",
                    "Protocol_Version:1.2.1",
                    "Protocol_Mode:Server",
                    "Format:Shogi 1.0",
                    "Game_ID:mock_game_001",
                    f"Name+:{user}",
                    "Name-:mock_opponent",
                    "Your_Turn:+",
                    "To_Move:+",
                    "BEGIN Time",
                    "Time_Unit:1sec",
                    "Total_Time:60",
                    "Byoyomi:0",
                    "Increment:5",
                    "END Time",
                    "BEGIN Position",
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
                    "END Position",
                    "END Game_Summary",
                ]
            )
            self._send(conn, summary)

            agree_line = rfile.readline().strip()
            self.received_lines.append(agree_line)
            self._send(conn, "START:mock_game_001")

            # Turn 1: client (Black) sends a move (possibly with ,'* <score> comment)
            move1 = rfile.readline().strip()
            self.received_lines.append(move1)
            move1_only = move1.split(",", 1)[0]
            self._send(conn, f"{move1_only},T1")

            # Turn 2: server (White) plays -3334FU
            self._send(conn, "-3334FU,T1")

            # Turn 3: client (Black) sends a move
            move3 = rfile.readline().strip()
            self.received_lines.append(move3)
            move3_only = move3.split(",", 1)[0]
            self._send(conn, f"{move3_only},T1")

            # End game
            self._send(conn, "#RESIGN")
            self._send(conn, "#WIN")

            logout_line = rfile.readline().strip()
            self.received_lines.append(logout_line)


class TestCSAClient(unittest.TestCase):
    def test_full_mock_game_lifecycle(self):
        server = _MockCSAServer()
        server.start()

        with tempfile.TemporaryDirectory() as tmpdir:
            engine = SearchEngine(evaluator=ClassicalEvaluator(), use_book=True)
            client = CSAClient(
                engine=engine,
                host="127.0.0.1",
                port=server.port,
                username="test_bot",
                password="floodgate-300-10F,secret",
                delay_ms=100,
                log_dir=tmpdir,
            )
            result = client.play_one_game()
            server.join()

            self.assertIsNotNone(result)
            self.assertIn("#WIN", result)
            self.assertTrue(server.received_lines[0].startswith("LOGIN test_bot "))
            self.assertTrue(server.received_lines[1].startswith("AGREE mock_game_001"))
            self.assertTrue(server.received_lines[2].startswith("+"))
            self.assertIn(",'* ", server.received_lines[2])
            self.assertTrue(server.received_lines[3].startswith("+"))
            self.assertIn(",'* ", server.received_lines[3])
            self.assertEqual(server.received_lines[4], "LOGOUT")

            saved = list(Path(tmpdir).glob("*.csa"))
            self.assertEqual(len(saved), 1)
            content = saved[0].read_text(encoding="utf-8")
            self.assertIn("N+test_bot", content)
            self.assertIn("-3334FU,T1", content)
            self.assertIn("#WIN", content)

    def test_ponder_starts_and_stops_cleanly(self):
        from shogi_ai.board import Board

        b = Board()
        m0 = b.usi_to_move("7g7f")
        b2 = b.copy()
        b2.make_move(m0)
        m1 = b2.usi_to_move("3c3d")
        engine = SearchEngine(evaluator=ClassicalEvaluator(), use_book=False)
        client = CSAClient(engine=engine, enable_ponder=True)
        client._start_ponder(b, [m0, m1])
        self.assertIsNotNone(client._ponder_thread)
        client._stop_ponder()
        self.assertIsNone(client._ponder_thread)

    def test_format_csa_eval_comment_black_and_white(self):
        from shogi_ai.board import Board

        b = Board()
        m0 = b.usi_to_move("7g7f")
        b2 = b.copy()
        b2.make_move(m0)
        m1 = b2.usi_to_move("3c3d")
        s_black = _format_csa_move_with_comment(b, m0, 120, [m0, m1], BLACK)
        self.assertEqual(s_black, "+7776FU,'* 120 -3334FU")
        s_white = _format_csa_move_with_comment(b2, m1, 150, [m1], WHITE)
        self.assertEqual(s_white, "-3334FU,'* -150")


if __name__ == "__main__":
    unittest.main()
