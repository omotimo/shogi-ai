#!/usr/bin/env python3
"""Multi-tier objective benchmark ladder against Fairy-Stockfish anchors."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.usi_match import DEFAULT_OPENINGS_PATH, load_openings, play_match_against_external
from shogi_ai.fast_engine import FastSearchEngine

DEFAULT_LADDER_HISTORY = ROOT / "benchmarks" / "ladder_history.jsonl"

DEFAULT_TIERS = [
    {"name": "FS_L6_n8000", "skill": 6, "nodes": 8000, "movetime": 0, "uci_elo": 0},
    {"name": "FS_L10_t100", "skill": 10, "nodes": 0, "movetime": 100, "uci_elo": 0},
    {"name": "FS_L14_t100", "skill": 14, "nodes": 0, "movetime": 100, "uci_elo": 0},
    {"name": "FS_L18_t100", "skill": 18, "nodes": 0, "movetime": 100, "uci_elo": 0},
    {"name": "FS_L20_t150", "skill": 20, "nodes": 0, "movetime": 150, "uci_elo": 0},
]

# Deterministic node-limited tiers are much less sensitive to CPU contention
# from concurrent processes (e.g., live Floodgate daemon).
NODE_TIERS = [
    {"name": "FS_L6_n8000", "skill": 6, "nodes": 8000, "movetime": 0, "uci_elo": 0},
    {"name": "FS_L10_n20000", "skill": 10, "nodes": 20000, "movetime": 0, "uci_elo": 0},
    {"name": "FS_L14_n40000", "skill": 14, "nodes": 40000, "movetime": 0, "uci_elo": 0},
    {"name": "FS_L18_n80000", "skill": 18, "nodes": 80000, "movetime": 0, "uci_elo": 0},
    {"name": "FS_L20_n150000", "skill": 20, "nodes": 150000, "movetime": 0, "uci_elo": 0},
    {"name": "FS_L20_n400000", "skill": 20, "nodes": 400000, "movetime": 0, "uci_elo": 0},
]

# Calibrated Fairy-Stockfish UCI_Elo tiers (max supported by FS 14.0.1 is 2850).
ELO_TIERS = [
    {"name": "FS_E1500_t150", "skill": 20, "nodes": 0, "movetime": 150, "uci_elo": 1500},
    {"name": "FS_E1900_t150", "skill": 20, "nodes": 0, "movetime": 150, "uci_elo": 1900},
    {"name": "FS_E2300_t150", "skill": 20, "nodes": 0, "movetime": 150, "uci_elo": 2300},
    {"name": "FS_E2600_t150", "skill": 20, "nodes": 0, "movetime": 150, "uci_elo": 2600},
    {"name": "FS_E2850_t150", "skill": 20, "nodes": 0, "movetime": 150, "uci_elo": 2850},
]

EXTENDED_TIERS = DEFAULT_TIERS + [
    {"name": "FS_E2300_t150", "skill": 20, "nodes": 0, "movetime": 150, "uci_elo": 2300},
    {"name": "FS_E2850_t150", "skill": 20, "nodes": 0, "movetime": 150, "uci_elo": 2850},
    {"name": "FS_L20_n150000", "skill": 20, "nodes": 150000, "movetime": 0, "uci_elo": 0},
    {"name": "FS_L20_n400000", "skill": 20, "nodes": 400000, "movetime": 0, "uci_elo": 0},
]

TIER_PRESETS = {
    "default": DEFAULT_TIERS,
    "nodes": NODE_TIERS,
    "elo": ELO_TIERS,
    "extended": EXTENDED_TIERS,
}


def get_git_commit() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), text=True, stderr=subprocess.DEVNULL
        )
        return out.strip()
    except Exception:
        return ""


def parse_tier_spec(spec: str) -> dict:
    # Format: name:skill:nodes:movetime[:uci_elo]
    parts = spec.split(":")
    if len(parts) not in (4, 5):
        raise ValueError(
            f"Invalid tier spec '{spec}' (expected name:skill:nodes:movetime[:uci_elo])"
        )
    return {
        "name": parts[0],
        "skill": int(parts[1]),
        "nodes": int(parts[2]),
        "movetime": int(parts[3]),
        "uci_elo": int(parts[4]) if len(parts) == 5 else 0,
    }


def build_opponent_options(tier: dict, opp_threads: int = 1) -> dict[str, str]:
    opts = {"Skill_Level": str(tier["skill"]), "Threads": str(opp_threads)}
    uci_elo = int(tier.get("uci_elo", 0))
    if uci_elo > 0:
        opts["UCI_LimitStrength"] = "true"
        opts["UCI_Elo"] = str(uci_elo)
    return opts


def format_ladder_table(record: dict) -> str:
    lines = [
        f"### Ladder: `{record['label']}` ({record['timestamp']}, commit=`{record['git_commit']}`, nnue=`{record['nnue_path'] or 'handcrafted'}`)",
        "| Tier | Skill / Elo | Limit | W-L-D | Score% | Elo diff |",
        "| --- | ---: | --- | :---: | ---: | ---: |",
    ]
    for t in record["tiers"]:
        limit_str = f"nodes={t['nodes']}" if t["nodes"] > 0 else f"movetime={t['movetime']}ms"
        uci_elo = int(t.get("uci_elo", 0))
        level_str = f"Elo={uci_elo}" if uci_elo > 0 else f"L{t['skill']}"
        total = t["wins"] + t["losses"] + t["draws"]
        score_pct = ((t["wins"] + 0.5 * t["draws"]) / max(1, total)) * 100.0
        lines.append(
            f"| {t['name']} | {level_str} | {limit_str} | "
            f"{t['wins']}-{t['losses']}-{t['draws']} | {score_pct:.1f}% | {t['elo_diff']:+.0f} |"
        )
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark ShogiAI against tiered Fairy-Stockfish anchors")
    parser.add_argument("--label", required=True, help="Label for this ladder run")
    parser.add_argument("--opponent", default="fairy-stockfish", help="External USI engine command")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--opp-threads", type=int, default=1)
    parser.add_argument("--tt-mb", type=int, default=64)
    parser.add_argument("--nnue-path", default="")
    parser.add_argument("--openings", default=str(DEFAULT_OPENINGS_PATH))
    parser.add_argument("--games-per-tier", type=int, default=4)
    parser.add_argument("--movetime", type=int, default=100, help="Our movetime (ms) per move")
    parser.add_argument("--max-moves", type=int, default=180)
    parser.add_argument(
        "--preset",
        choices=sorted(TIER_PRESETS.keys()),
        default="default",
        help="Anchor tier preset (default preserves exact legacy tiers)",
    )
    parser.add_argument(
        "--tiers",
        action="append",
        default=[],
        help="Optional custom tier spec name:skill:nodes:movetime[:uci_elo] (repeatable)",
    )
    parser.add_argument("--history", default=str(DEFAULT_LADDER_HISTORY))
    args = parser.parse_args()

    tiers = [parse_tier_spec(s) for s in args.tiers] if args.tiers else TIER_PRESETS[args.preset]
    openings = load_openings(args.openings)
    ours = FastSearchEngine(
        num_threads=args.threads, tt_mb=args.tt_mb, use_book=False, nnue_path=args.nnue_path
    )

    tier_results = []
    for tier in tiers:
        uci_elo = int(tier.get("uci_elo", 0))
        elo_note = f", UCI_Elo={uci_elo}" if uci_elo > 0 else ""
        print(
            f"\n--- Tier {tier['name']} (Skill_Level={tier['skill']}{elo_note}, "
            f"nodes={tier['nodes']}, opp_movetime={tier['movetime']}ms) ---"
        )
        opp_opts = build_opponent_options(tier, opp_threads=args.opp_threads)
        wins, losses, draws, elo_diff = play_match_against_external(
            ours=ours,
            opponent_cmd=args.opponent,
            opp_options=opp_opts,
            opp_nodes=tier["nodes"],
            openings=openings,
            games=args.games_per_tier,
            movetime_ms=args.movetime,
            max_moves=args.max_moves,
            verbose=True,
        )
        entry = {
            "name": tier["name"],
            "skill": tier["skill"],
            "nodes": tier["nodes"],
            "movetime": tier["movetime"],
            "wins": wins,
            "losses": losses,
            "draws": draws,
            "elo_diff": round(elo_diff, 1),
        }
        if uci_elo > 0:
            entry["uci_elo"] = uci_elo
        tier_results.append(entry)

    record = {
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "label": args.label,
        "git_commit": get_git_commit(),
        "nnue_path": args.nnue_path,
        "threads": args.threads,
        "movetime_ms": args.movetime,
        "games_per_tier": args.games_per_tier,
        "tiers": tier_results,
    }

    hist_path = Path(args.history)
    hist_path.parent.mkdir(parents=True, exist_ok=True)
    with hist_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")

    print("\n" + format_ladder_table(record))
    print(f"\nSaved ladder result to {hist_path}")


if __name__ == "__main__":
    main()
