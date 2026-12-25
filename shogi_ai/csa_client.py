"""Floodgate-compatible CSA TCP/IP v1.2.1 client."""

from __future__ import annotations

import logging
import socket
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from .board import Board
from .constants import BLACK, MOVE_NONE, STARTPOS_SFEN, WHITE
from .search import MATE_SCORE, SearchEngine, allocate_time_ms

logger = logging.getLogger(__name__)

DEFAULT_FLOODGATE_HOST = "wdoor.c.u-tokyo.ac.jp"
DEFAULT_FLOODGATE_PORT = 4081

TERMINAL_MARKERS = (
    "#WIN",
    "#LOSE",
    "#DRAW",
    "#SENNICHITE",
    "#OUTE_SENNICHITE",
    "#TIME_UP",
    "#ILLEGAL_MOVE",
    "#MAX_MOVES",
    "#CENSORED",
    "#CHUDAN",
    "#JISHOGI",
    "#RESIGN",
)


@dataclass
class GameSummary:
    game_id: str = ""
    name_black: str = ""
    name_white: str = ""
    my_turn: int = BLACK
    to_move: int = BLACK
    time_unit_ms: int = 1000
    total_time_ms: int = 300_000
    byoyomi_ms: int = 0
    increment_ms: int = 10_000
    position_lines: list[str] = field(default_factory=list)


def _parse_time_unit_ms(unit_str: str) -> int:
    u = unit_str.strip().lower()
    if u.endswith("msec") or u.endswith("ms"):
        digits = "".join(ch for ch in u if ch.isdigit())
        return int(digits) if digits else 1
    if u.endswith("min"):
        digits = "".join(ch for ch in u if ch.isdigit())
        return (int(digits) if digits else 1) * 60_000
    digits = "".join(ch for ch in u if ch.isdigit())
    return (int(digits) if digits else 1) * 1000


def parse_game_summary(lines: list[str]) -> GameSummary:
    summary = GameSummary()
    section = ""
    unit_ms = 1000
    raw_total = 0
    raw_byoyomi = 0
    raw_inc = 0

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        if line == "BEGIN Time":
            section = "time"
            continue
        if line == "END Time":
            section = ""
            continue
        if line == "BEGIN Position":
            section = "position"
            continue
        if line == "END Position":
            section = ""
            continue

        if section == "position":
            summary.position_lines.append(line)
        elif section == "time":
            if ":" in line:
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip()
                if k == "Time_Unit":
                    unit_ms = _parse_time_unit_ms(v)
                elif k == "Total_Time":
                    raw_total = int(v)
                elif k == "Byoyomi":
                    raw_byoyomi = int(v)
                elif k == "Increment":
                    raw_inc = int(v)
        else:
            if ":" in line:
                k, v = line.split(":", 1)
                k = k.strip()
                v = v.strip()
                if k == "Game_ID":
                    summary.game_id = v
                elif k == "Name+":
                    summary.name_black = v
                elif k == "Name-":
                    summary.name_white = v
                elif k == "Your_Turn":
                    summary.my_turn = BLACK if v == "+" else WHITE
                elif k == "To_Move":
                    summary.to_move = BLACK if v == "+" else WHITE

    summary.time_unit_ms = unit_ms
    summary.total_time_ms = raw_total * unit_ms
    summary.byoyomi_ms = raw_byoyomi * unit_ms
    summary.increment_ms = raw_inc * unit_ms
    return summary


def _format_csa_move_with_comment(
    board: Board,
    move: int,
    score_stm: int,
    pv: list[int],
    my_turn: int,
    max_pv: int = 6,
) -> str:
    """Format a CSA move with Floodgate evaluation/PV comment (Black's perspective)."""
    csa_move = board.move_to_csa(move)
    fg_score = score_stm if my_turn == BLACK else -score_stm
    fg_score = max(-30000, min(30000, int(fg_score)))

    pv_csa: list[str] = []
    if len(pv) >= 2:
        sim = board.copy()
        try:
            if sim.is_move_legal(pv[0]):
                sim.make_move(pv[0])
                for pm in pv[1 : 1 + max_pv]:
                    if not sim.is_move_legal(pm):
                        break
                    pv_csa.append(sim.move_to_csa(pm))
                    sim.make_move(pm)
        except Exception:
            pv_csa = []

    if pv_csa:
        return f"{csa_move},'* {fg_score} {' '.join(pv_csa)}"
    return f"{csa_move},'* {fg_score}"


class CSAClient:
    """Connects a SearchEngine directly to a CSA protocol server (e.g., Floodgate)."""

    def __init__(
        self,
        engine: SearchEngine,
        host: str = DEFAULT_FLOODGATE_HOST,
        port: int = DEFAULT_FLOODGATE_PORT,
        username: str = "shogi_ai_py",
        password: str = "floodgate-300-10F,mysecret",
        delay_ms: int = 1500,
        max_moves: int = 512,
        log_dir: str | Path = "games",
        socket_timeout: float = 30.0,
        enable_ponder: bool = True,
    ) -> None:
        self.engine = engine
        self.host = host
        self.port = port
        self.username = username
        self.password = password
        self.delay_ms = delay_ms
        self.max_moves = max_moves
        self.log_dir = Path(log_dir)
        self.socket_timeout = socket_timeout
        self.enable_ponder = enable_ponder

        self._sock: Optional[socket.socket] = None
        self._rfile = None
        self._stop_requested = False
        self._ponder_thread: Optional[threading.Thread] = None

    def stop(self) -> None:
        self._stop_requested = True
        self._stop_ponder()

    def _stop_ponder(self) -> None:
        t = self._ponder_thread
        if t is not None and t.is_alive():
            try:
                self.engine.request_stop()
            except Exception:
                pass
            t.join(timeout=5.0)
        self._ponder_thread = None

    def _start_ponder(self, board: Board, pv: list[int]) -> None:
        if not self.enable_ponder or self._stop_requested or len(pv) < 2:
            return
        self._stop_ponder()
        ponder_board = board.copy()
        try:
            m0, m1 = pv[0], pv[1]
            if not ponder_board.is_move_legal(m0):
                return
            ponder_board.make_move(m0)
            if not ponder_board.is_move_legal(m1):
                return
            ponder_board.make_move(m1)
        except Exception:
            return

        def _worker() -> None:
            try:
                self.engine.search(ponder_board, time_limit_ms=60_000, max_depth=32, use_book=False)
            except Exception:
                pass

        try:
            threading.stack_size(8 * 1024 * 1024)
        except (ValueError, RuntimeError):
            pass
        self._ponder_thread = threading.Thread(target=_worker, daemon=True)
        self._ponder_thread.start()

    def _connect(self) -> None:
        sock = socket.create_connection((self.host, self.port), timeout=self.socket_timeout)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
        sock.settimeout(None)  # Wait indefinitely during game waiting / opponent think
        self._sock = sock
        self._rfile = sock.makefile("r", encoding="utf-8", errors="replace", newline="\n")

    def _close(self) -> None:
        if self._rfile is not None:
            try:
                self._rfile.close()
            except Exception:
                pass
            self._rfile = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None

    def _send(self, line: str) -> None:
        assert self._sock is not None
        logger.debug(">> %s", line)
        self._sock.sendall((line + "\n").encode("utf-8"))

    def _recv_line(self) -> Optional[str]:
        if self._rfile is None:
            return None
        line = self._rfile.readline()
        if not line:
            return None
        s = line.rstrip("\r\n")
        logger.debug("<< %s", s)
        return s

    def _save_kifu(
        self,
        summary: GameSummary,
        moves: list[str],
        result_lines: list[str],
    ) -> Path:
        self.log_dir.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_id = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in (summary.game_id or ts))
        path = self.log_dir / f"{ts}_{safe_id}.csa"
        lines = [
            "V2.2",
            f"N+{summary.name_black}",
            f"N-{summary.name_white}",
            f"$EVENT:{summary.game_id}",
            f"$START_TIME:{datetime.now().strftime('%Y/%m/%d %H:%M:%S')}",
        ]
        if summary.position_lines:
            lines.extend(summary.position_lines)
        else:
            lines.extend(
                [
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
                ]
            )
        lines.extend(moves)
        lines.extend(result_lines)
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        logger.info("Saved kifu to %s", path)
        return path

    def play_one_game(self) -> Optional[list[str]]:
        """Connect, login, play a single game, save kifu, and logout.

        Returns the list of terminal marker lines (e.g. ['#WIN', ...]), or None on failure.
        """
        self._connect()
        result_lines: list[str] = []
        recorded_moves: list[str] = []
        summary: Optional[GameSummary] = None

        try:
            self._send(f"LOGIN {self.username} {self.password}")
            login_resp = self._recv_line()
            if login_resp is None or not login_resp.startswith("LOGIN:") or "OK" not in login_resp:
                raise RuntimeError(f"CSA login failed: {login_resp!r}")
            logger.info("Logged in as %s on %s:%d", self.username, self.host, self.port)

            # Wait for Game_Summary and START
            while not self._stop_requested:
                line = self._recv_line()
                if line is None:
                    raise RuntimeError("Disconnected while waiting for Game_Summary")
                if line == "BEGIN Game_Summary":
                    buf: list[str] = []
                    while True:
                        sub = self._recv_line()
                        if sub is None:
                            raise RuntimeError("Disconnected inside Game_Summary")
                        if sub == "END Game_Summary":
                            break
                        buf.append(sub)
                    summary = parse_game_summary(buf)
                    logger.info(
                        "Game proposed: %s (+%s vs -%s, my_turn=%s)",
                        summary.game_id,
                        summary.name_black,
                        summary.name_white,
                        "+" if summary.my_turn == BLACK else "-",
                    )
                    self._send(f"AGREE {summary.game_id}".strip())
                elif line.startswith("START:"):
                    logger.info("Game started: %s", line)
                    break
                elif line.startswith("REJECT:"):
                    logger.info("Game rejected: %s", line)
                    summary = None

            if summary is None or self._stop_requested:
                return None

            # Initialize board and clocks
            board = Board(STARTPOS_SFEN)
            if summary.position_lines:
                board.set_csa_position(summary.position_lines)
            board.turn = summary.to_move
            self.engine.new_game()

            remaining_ms = [summary.total_time_ms, summary.total_time_ms]
            sent_move_pending = False
            last_pv: list[int] = []
            last_board_snap: Optional[Board] = None

            # Game loop
            while not self._stop_requested:
                if board.turn == summary.my_turn and not sent_move_pending:
                    if board.can_declare_win():
                        logger.info("Declaring nyugyoku win (%%KACHI)")
                        self._send("%KACHI")
                        sent_move_pending = True
                    else:
                        budget_ms = allocate_time_ms(
                            remaining_ms[summary.my_turn],
                            inc_ms=summary.increment_ms,
                            byoyomi_ms=summary.byoyomi_ms,
                            ply=board.ply,
                            delay_ms=self.delay_ms,
                        )
                        res = self.engine.search(board, time_limit_ms=budget_ms)
                        if res.best_move == MOVE_NONE:
                            logger.info("Resigning (no legal moves)")
                            self._send("%TORYO")
                        else:
                            csa_move = board.move_to_csa(res.best_move)
                            csa_payload = _format_csa_move_with_comment(
                                board, res.best_move, res.score, res.pv, summary.my_turn
                            )
                            logger.info(
                                "Move %s (depth=%d, score=%d, nodes=%d, budget=%dms)",
                                csa_move,
                                res.depth,
                                res.score,
                                res.nodes,
                                budget_ms,
                            )
                            self._send(csa_payload)
                            last_board_snap = board.copy()
                            last_pv = list(res.pv) if res.pv else []
                        sent_move_pending = True

                line = self._recv_line()
                self._stop_ponder()
                if line is None:
                    logger.warning("Server closed connection during game")
                    break
                if not line:
                    continue

                if any(line.startswith(m) for m in TERMINAL_MARKERS):
                    result_lines.append(line)
                    logger.info("Game result: %s", line)
                    if line.startswith("#WIN") or line.startswith("#LOSE") or line.startswith("#DRAW"):
                        break
                    # Some servers send #SENNICHITE/#RESIGN followed by #WIN/#LOSE/#DRAW
                    continue

                if line.startswith("+") or line.startswith("-"):
                    parts = line.split(",")
                    move_part = parts[0].strip()
                    elapsed_ms = 0
                    if len(parts) > 1 and parts[1].strip().startswith("T"):
                        try:
                            elapsed_ms = int(parts[1].strip()[1:]) * summary.time_unit_ms
                        except ValueError:
                            elapsed_ms = 0

                    mover_color = BLACK if move_part[0] == "+" else WHITE
                    remaining_ms[mover_color] = max(0, remaining_ms[mover_color] - elapsed_ms)
                    if summary.increment_ms > 0:
                        remaining_ms[mover_color] += summary.increment_ms

                    m = board.csa_to_move(move_part)
                    board.make_move(m)
                    recorded_moves.append(line)
                    if mover_color == summary.my_turn:
                        sent_move_pending = False
                        # Our move was echoed by the server: now it's opponent's turn -> start Ponder!
                        if self.enable_ponder and last_board_snap is not None and len(last_pv) >= 2:
                            self._start_ponder(last_board_snap, last_pv)
                        last_board_snap = None
                        last_pv = []

            try:
                self._send("LOGOUT")
            except Exception:
                pass

            self._save_kifu(summary, recorded_moves, result_lines)
            return result_lines
        finally:
            self._stop_ponder()
            self._close()

    def run_forever(self, max_games: int = 0) -> None:
        """Continuously play games on the server (max_games=0 means unlimited)."""
        played = 0
        backoff = 5
        while not self._stop_requested and (max_games <= 0 or played < max_games):
            try:
                res = self.play_one_game()
                if res is not None:
                    played += 1
                    backoff = 5
                    logger.info("Completed game %d%s", played, f"/{max_games}" if max_games > 0 else "")
                if max_games <= 0 or played < max_games:
                    time.sleep(2)
            except Exception as exc:
                logger.exception("Error during CSA session: %s (retrying in %ds)", exc, backoff)
                time.sleep(backoff)
                backoff = min(backoff * 2, 60)
