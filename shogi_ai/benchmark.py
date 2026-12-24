"""Static rating, tactical suite, speed benchmark, and Floodgate record summary."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional

from .board import Board
from .constants import BLACK, MOVE_NONE, STARTPOS_SFEN, WHITE
from .eval import ClassicalEvaluator
from .search import SearchEngine

ANCHOR_ELO = 1000
ANCHOR_NODES_LIMIT = 800
DEFAULT_HISTORY_PATH = Path("benchmarks/history.jsonl")

# Fixed tactical / mate / capture suite (18 verified legal positions)
TACTICAL_SUITE: list[tuple[str, str, set[str]]] = [
    ("mate1_gold_drop", "3rkr3/9/4G4/9/9/9/9/9/4K4 b G 1", {"G*5b"}),
    ("mate1_head_gold", "4k4/9/4G4/9/9/9/9/9/4K4 b R 1", {"R*5b", "R*1a", "R*2a", "R*3a", "R*4a", "R*6a", "R*7a", "R*8a", "R*9a"}),
    ("free_rook_capture", "4k4/9/9/4r4/4S4/9/9/9/4K4 b - 1", {"5e5d"}),
    ("free_bishop_capture", "4k4/9/9/4b4/4G4/9/9/9/4K4 b - 1", {"5e5d"}),
    ("pawn_forced_promo", "4k4/9/4P4/4G4/9/9/9/9/4K4 b - 1", {"5c5b+", "5c5b"}),
    ("silver_promo_capture", "4k4/9/4g4/4S4/9/9/9/9/4K4 b - 1", {"5d5c+"}),
    ("escape_rook_check", "4r4/9/9/9/9/9/9/9/4K4 b - 1", {"5i4i", "5i6i", "5i4h", "5i6h"}),
    ("fork_or_capture_rook", "4k4/9/9/2r6/9/4B4/9/9/4K4 b - 1", {"5f7d"}),
    ("block_rook_check", "4k4/9/3g1g3/9/9/9/9/4R4/4K4 w g 1", {"G*5b", "6c5c", "4c5c", "6c5d", "4c5d"}),
    ("mate1_silver_head", "3rkr3/9/4G4/9/9/9/9/9/4K4 b S 1", {"S*5b"}),
    ("mate1_gold_corner", "7kl/9/7P1/9/9/9/9/9/4K4 b G 1", {"G*2b"}),
    ("mate1_rook_drop", "8k/6pp1/7G1/9/9/9/9/9/4K4 b R 1", {"R*1b", "R*2a", "R*3a", "R*4a", "R*5a", "R*6a", "R*7a", "R*8a", "R*9a"}),
    ("bishop_promo_corner", "7kl/7pp/6B2/9/9/9/9/9/4K4 b - 1", {"3c2b+"}),
    ("knight_fork_rook_king", "4k4/9/2r6/9/9/9/9/9/4K4 b N 1", {"N*6c"}),
    ("capture_free_dragon", "4k4/9/9/4+r4/4G4/9/9/9/4K4 b - 1", {"5e5d"}),
    ("capture_free_horse", "4k4/9/9/4+b4/4S4/9/9/9/4K4 b - 1", {"5e5d"}),
    ("lance_capture_rook", "4k4/4r4/9/9/9/9/4L4/9/4K4 b - 1", {"5g5b", "5g5b+"}),
    ("gold_defend_check", "4k4/9/9/9/9/9/9/4r4/4K4 b G 1", {"5i5h"}),
]

# Fixed 3 positions for speed/depth benchmark (opening, middlegame, endgame-ish)
SPEED_POSITIONS: list[tuple[str, str]] = [
    ("opening", STARTPOS_SFEN),
    (
        "middlegame",
        "ln1gkgsnl/1r5b1/pppppp1pp/6p2/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2",
    ),
    (
        "tactical",
        "l2gk2nl/1r1s1g1b1/p1npp1ppp/2p3p2/9/2PP2P2/PPB1PP1PP/2S3SR1/LN1GKG1NL b - 1",
    ),
]


@dataclass
class BenchmarkRecord:
    timestamp: str
    label: str
    engine_type: str
    threads: int
    nps: int
    avg_depth: float
    tactical_solved: int
    tactical_total: int
    tactical_avg_ms: int
    match_wins: int
    match_losses: int
    match_draws: int
    static_elo: int
    git_commit: str = ""
    nnue_name: str = ""


def run_tactical_suite(engine, movetime_ms: int = 250) -> tuple[int, int, int]:
    """Run fixed tactical suite. Returns (solved, total, avg_ms)."""
    solved = 0
    total_ms = 0
    for _name, sfen, accepted in TACTICAL_SUITE:
        board = Board(sfen)
        engine.new_game()
        t0 = time.monotonic()
        res = engine.search(board, time_limit_ms=movetime_ms, max_depth=16, use_book=False)
        elapsed_ms = int((time.monotonic() - t0) * 1000)
        total_ms += elapsed_ms
        if res.best_move != MOVE_NONE and board.move_to_usi(res.best_move) in accepted:
            solved += 1
    avg_ms = int(total_ms / max(1, len(TACTICAL_SUITE)))
    return solved, len(TACTICAL_SUITE), avg_ms


def measure_speed(engine, movetime_ms: int = 500) -> tuple[int, float]:
    """Measure average NPS and average depth across opening/midgame/tactical positions."""
    total_nodes = 0
    total_elapsed = 0
    total_depth = 0
    for _name, sfen in SPEED_POSITIONS:
        board = Board(sfen)
        engine.new_game()
        res = engine.search(board, time_limit_ms=movetime_ms, max_depth=32, use_book=False)
        total_nodes += res.nodes
        total_elapsed += max(1, res.elapsed_ms)
        total_depth += res.depth
    nps = int(total_nodes * 1000 / max(1, total_elapsed))
    avg_depth = round(total_depth / max(1, len(SPEED_POSITIONS)), 2)
    return nps, avg_depth


def play_anchor_match(
    candidate_engine,
    num_games: int = 4,
    movetime_ms: int = 100,
    max_moves: int = 120,
    anchor_nodes: int = ANCHOR_NODES_LIMIT,
) -> tuple[int, int, int, int]:
    """Play candidate engine against fixed anchor (Classical nodes=800, Elo=1000).

    Returns (wins, losses, draws, static_elo).
    """
    anchor = SearchEngine(evaluator=ClassicalEvaluator(), use_book=False, tt_size=16384)
    wins = 0
    losses = 0
    draws = 0

    for g in range(num_games):
        cand_color = BLACK if (g % 2 == 0) else WHITE
        board = Board(STARTPOS_SFEN)
        candidate_engine.new_game()
        anchor.new_game()
        result_for_cand: Optional[float] = None  # 1.0 win, 0.5 draw, 0.0 loss

        for ply in range(max_moves):
            legal = board.generate_legal_moves()
            if not legal:
                result_for_cand = 0.0 if board.turn == cand_color else 1.0
                break
            rep = board.is_sennichite()
            if rep == 1:
                result_for_cand = 0.5
                break
            if rep == 2:
                result_for_cand = 0.0 if board.turn == cand_color else 1.0
                break
            if rep == 3:
                result_for_cand = 1.0 if board.turn == cand_color else 0.0
                break

            is_cand = board.turn == cand_color
            if is_cand:
                res = candidate_engine.search(
                    board, time_limit_ms=movetime_ms, max_depth=16, use_book=False
                )
            else:
                res = anchor.search(
                    board, nodes_limit=anchor_nodes, max_depth=4, use_book=False
                )

            if res.best_move == MOVE_NONE or not board.is_move_legal(res.best_move):
                result_for_cand = 0.0 if is_cand else 1.0
                break

            if abs(res.score) >= 2500 and ply >= 16:
                if res.score > 0:
                    result_for_cand = 1.0 if is_cand else 0.0
                else:
                    result_for_cand = 0.0 if is_cand else 1.0
                break

            board.make_move(res.best_move)

        if result_for_cand is None:
            # Adjudicate using anchor classical evaluator
            ev = ClassicalEvaluator().evaluate(board)
            cand_ev = ev if board.turn == cand_color else -ev
            if cand_ev > 250:
                result_for_cand = 1.0
            elif cand_ev < -250:
                result_for_cand = 0.0
            else:
                result_for_cand = 0.5

        if result_for_cand == 1.0:
            wins += 1
        elif result_for_cand == 0.0:
            losses += 1
        else:
            draws += 1

    # Smoothed Elo estimate relative to anchor (avoids +/-inf on 100% or 0%)
    score_sum = wins + 0.5 * draws
    w_adj = (score_sum + 0.5) / (num_games + 1.0)
    delta = -400.0 * math.log10((1.0 / w_adj) - 1.0)
    static_elo = int(round(ANCHOR_ELO + delta))
    return wins, losses, draws, static_elo


def run_full_benchmark(
    engine,
    label: str,
    engine_type: str,
    threads: int = 1,
    speed_movetime_ms: int = 400,
    tactical_movetime_ms: int = 200,
    match_games: int = 4,
    match_movetime_ms: int = 80,
    git_commit: str = "",
    nnue_name: str = "",
) -> BenchmarkRecord:
    nps, avg_depth = measure_speed(engine, movetime_ms=speed_movetime_ms)
    solved, total, tac_avg_ms = run_tactical_suite(engine, movetime_ms=tactical_movetime_ms)
    wins, losses, draws, static_elo = play_anchor_match(
        engine, num_games=match_games, movetime_ms=match_movetime_ms
    )
    return BenchmarkRecord(
        timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        label=label,
        engine_type=engine_type,
        threads=threads,
        nps=nps,
        avg_depth=avg_depth,
        tactical_solved=solved,
        tactical_total=total,
        tactical_avg_ms=tac_avg_ms,
        match_wins=wins,
        match_losses=losses,
        match_draws=draws,
        static_elo=static_elo,
        git_commit=git_commit,
        nnue_name=nnue_name,
    )


def append_history(record: BenchmarkRecord, path: Path = DEFAULT_HISTORY_PATH) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def load_history(path: Path = DEFAULT_HISTORY_PATH) -> list[BenchmarkRecord]:
    if not path.is_file():
        return []
    records: list[BenchmarkRecord] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        records.append(BenchmarkRecord(**json.loads(line)))
    return records


def format_history_table(path: Path = DEFAULT_HISTORY_PATH) -> str:
    records = load_history(path)
    if not records:
        return "まだベンチマーク履歴がありません。"

    lines = [
        "| 時刻 | ラベル | エンジン | スレッド | NPS | 平均深さ | 戦術 | 対基準戦績 (W-L-D) | 静的Elo | 推移バー |",
        "| --- | --- | --- | ---: | ---: | ---: | :---: | :---: | ---: | --- |",
    ]
    for r in records:
        bar_len = max(1, min(20, int((r.static_elo - 700) / 30)))
        bar = "█" * bar_len
        rec_str = f"{r.match_wins}-{r.match_losses}-{r.match_draws}"
        lines.append(
            f"| {r.timestamp} | {r.label} | {r.engine_type} | {r.threads} | "
            f"{r.nps:,} | {r.avg_depth:.1f} | {r.tactical_solved}/{r.tactical_total} | "
            f"{rec_str} | **{r.static_elo}** | `{bar}` |"
        )
    return "\n".join(lines)


def summarize_floodgate_games(
    games_dir: str | Path | list[str | Path] = "games", username: str = "sisaku1"
) -> dict:
    dirs = games_dir if isinstance(games_dir, list) else [games_dir]
    seen_files: set[Path] = set()
    wins = 0
    losses = 0
    draws = 0
    for d in dirs:
        p = Path(d)
        if not p.is_dir():
            continue
        for f in sorted(p.glob("*.csa")):
            rp = f.resolve()
            if rp in seen_files:
                continue
            seen_files.add(rp)
            text = f.read_text(encoding="utf-8", errors="replace")
            is_black = f"N+{username}" in text
            is_white = f"N-{username}" in text
            if not is_black and not is_white:
                continue
            if "#WIN" in text:
                wins += 1
            elif "#LOSE" in text:
                losses += 1
            elif "#DRAW" in text or "#SENNICHITE" in text:
                draws += 1

    total = wins + losses + draws
    wr = (wins + 0.5 * draws) / total * 100.0 if total > 0 else 0.0
    return {"games": total, "wins": wins, "losses": losses, "draws": draws, "win_rate": round(wr, 1)}
