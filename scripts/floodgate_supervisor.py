#!/usr/bin/env python3
"""Between-game hot-reload supervisor for live Floodgate participation.

Runs `run_floodgate.py --games 1` in a loop, reloading `deploy/champion.json`,
`data/book.json`, and `shogi_ai/native/libshogi_core.dylib` before every game
so newly promoted engines are deployed automatically without interrupting an
active rated match.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CHAMPION = {
    "label": "fallback_fast",
    "eval": "fast",
    "nnue_path": "",
    "threads": 4,
    "tt_mb": 128,
    "delay_ms": 1500,
}


def load_champion_config(path: Path) -> dict:
    cfg = dict(DEFAULT_CHAMPION)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            cfg.update(raw)
    except Exception as exc:
        logging.warning("[supervisor] Failed to read %s (%s); using fallback config", path, exc)

    nnue_path = str(cfg.get("nnue_path") or "").strip()
    if nnue_path:
        p = Path(nnue_path)
        if not p.is_absolute():
            p = ROOT / p
        if p.is_file():
            cfg["nnue_path"] = str(p)
        else:
            logging.warning("[supervisor] NNUE file not found (%s); falling back to handcrafted eval", p)
            cfg["nnue_path"] = ""
    else:
        cfg["nnue_path"] = ""
    return cfg


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Auto-reloading Floodgate supervisor")
    parser.add_argument("--user", required=True)
    parser.add_argument("--password", required=True)
    parser.add_argument("--champion-file", default=str(ROOT / "deploy" / "champion.json"))
    parser.add_argument("--wait-pid", type=int, default=0, help="Wait for existing run_floodgate PID to exit cleanly first")
    parser.add_argument("--log-dir", default="games")
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )

    stop_requested = False
    active_child: subprocess.Popen | None = None

    def _handle_signal(signum, _frame) -> None:
        nonlocal stop_requested
        sig_name = signal.Signals(signum).name
        if not stop_requested:
            stop_requested = True
            logging.info("[supervisor] Received %s: stopping cleanly after current game", sig_name)
            if active_child is not None and active_child.poll() is None:
                try:
                    active_child.send_signal(signal.SIGTERM)
                except ProcessLookupError:
                    pass
        else:
            logging.warning("[supervisor] Received second %s: forcing exit", sig_name)
            if active_child is not None and active_child.poll() is None:
                active_child.kill()
            sys.exit(1)

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    if args.wait_pid > 0 and _pid_alive(args.wait_pid):
        logging.info("[supervisor] Waiting for live Floodgate PID %d to finish current game cleanly...", args.wait_pid)
        while _pid_alive(args.wait_pid) and not stop_requested:
            time.sleep(5)
        if stop_requested:
            logging.info("[supervisor] Stop requested while waiting; exiting.")
            return
        logging.info("[supervisor] Previous PID %d exited cleanly; taking over.", args.wait_pid)

    champion_path = Path(args.champion_file)
    game_num = 0
    while not stop_requested:
        game_num += 1
        cfg = load_champion_config(champion_path)
        book_present = (ROOT / "data" / "book.json").is_file()
        logging.info(
            "[supervisor] Launching game #%d | champion=%s eval=%s nnue=%s threads=%s tt_mb=%s book=%s",
            game_num,
            cfg.get("label"),
            cfg.get("eval"),
            cfg.get("nnue_path") or "(handcrafted)",
            cfg.get("threads"),
            cfg.get("tt_mb"),
            "yes" if book_present else "no",
        )

        cmd = [
            sys.executable,
            "-u",
            str(ROOT / "run_floodgate.py"),
            "--user",
            args.user,
            "--password",
            args.password,
            "--eval",
            str(cfg.get("eval", "fast")),
            "--threads",
            str(int(cfg.get("threads", 4))),
            "--tt-mb",
            str(int(cfg.get("tt_mb", 128))),
            "--games",
            "1",
            "--delay-ms",
            str(int(cfg.get("delay_ms", 1500))),
            "--log-dir",
            args.log_dir,
        ]
        if cfg.get("nnue_path"):
            cmd.extend(["--nnue-path", str(cfg["nnue_path"])])
        if args.verbose:
            cmd.append("--verbose")

        active_child = subprocess.Popen(cmd, cwd=str(ROOT))
        rc = active_child.wait()
        active_child = None

        if stop_requested:
            break
        if rc == 0:
            logging.info("[supervisor] Game #%d finished cleanly (rc=0); reloading champion in 3s", game_num)
            time.sleep(3)
        else:
            logging.warning("[supervisor] Game #%d exited with rc=%d; retrying in 15s", game_num, rc)
            time.sleep(15)

    logging.info("[supervisor] Exited cleanly.")


if __name__ == "__main__":
    main()
