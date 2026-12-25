#!/usr/bin/env python3
"""Politely download official Floodgate .csa kifu from wdoor.c.u-tokyo.ac.jp.

Filters to `floodgate-300-10F` games and optionally only top-tier 4000+ engines
(Sinden, Suisho, tanuki, Gokaku, AobaZero, nshogi, gikou, YaneuraOu, dlshogi, etc.).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import re
import subprocess
import time
from datetime import date, timedelta
from pathlib import Path

BASE_URL = "https://wdoor.c.u-tokyo.ac.jp/shogi/x"
HREF_CSA_RE = re.compile(r'href="([^"]+\.csa)"')
TOP_ENGINES_RE = re.compile(
    r"(sinden|Shinden|Suisho|tanuki|Gokaku|AobaZero|nshogi|gikou|YaneuraOu|dlshogi|Makinasp|Himawari|Sora_Ginko)",
    re.IGNORECASE,
)


def fetch_text(url: str, timeout: float = 20.0, retries: int = 3) -> str:
    last_err = ""
    for attempt in range(retries):
        res = subprocess.run(
            ["curl", "-fsSL", "--max-time", str(int(timeout)), "-A", "shogi-ai-research-bot/1.0", url],
            capture_output=True,
            text=True,
            errors="replace",
        )
        if res.returncode == 0:
            return res.stdout
        last_err = f"curl exit {res.returncode}"
        if attempt + 1 < retries:
            time.sleep(0.5 * (attempt + 1))
    raise RuntimeError(last_err)


def download_file(url: str, dest: Path, timeout: float = 20.0, retries: int = 3) -> bool:
    for attempt in range(retries):
        res = subprocess.run(
            ["curl", "-fsSL", "--max-time", str(int(timeout)), "-A", "shogi-ai-research-bot/1.0", url],
            capture_output=True,
        )
        if res.returncode == 0 and res.stdout:
            data = res.stdout
            dest.parent.mkdir(parents=True, exist_ok=True)
            tmp = dest.with_suffix(f".csa.{attempt}.part")
            tmp.write_bytes(data)
            tmp.replace(dest)
            return True
        if attempt + 1 < retries:
            time.sleep(0.4 * (attempt + 1))
    return False


def main() -> None:
    parser = argparse.ArgumentParser(description="Download recent Floodgate .csa games politely")
    parser.add_argument(
        "--start-date",
        default=date.today().isoformat(),
        help="YYYY-MM-DD to start walking backwards from (default: today)",
    )
    parser.add_argument("--days", type=int, default=30, help="Maximum number of days to scan backwards")
    parser.add_argument("--max-games", type=int, default=1200, help="Stop after downloading N new games")
    parser.add_argument(
        "--max-total",
        type=int,
        default=0,
        help="If >0, stop once out-dir contains at least this many .csa files (resumable target)",
    )
    parser.add_argument("--event", default="floodgate-300-10F", help="Event filter substring")
    parser.add_argument("--top-only", action="store_true", help="Keep only games with strong known engines")
    parser.add_argument("--workers", type=int, default=3, help="Polite concurrent downloads (default: 3)")
    parser.add_argument("--retries", type=int, default=3, help="HTTP retry count per file")
    parser.add_argument("--delay", type=float, default=0.05, help="Seconds to sleep per worker between requests")
    parser.add_argument("--out-dir", default="data/floodgate_raw")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y, m, d = (int(x) for x in args.start_date.split("-"))
    cur = date(y, m, d)

    existing = sum(1 for p in out_dir.glob("*.csa") if p.stat().st_size > 100)
    downloaded = 0
    skipped = 0
    failed = 0
    scanned_days = 0
    t0 = time.monotonic()

    def _should_stop() -> bool:
        if args.max_games > 0 and downloaded >= args.max_games:
            return True
        if args.max_total > 0 and (existing + downloaded) >= args.max_total:
            return True
        return False

    def _fetch_one(url: str, dest: Path) -> bool:
        ok = download_file(url, dest, retries=args.retries)
        if args.delay > 0:
            time.sleep(args.delay)
        return ok

    workers = max(1, min(8, args.workers))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while scanned_days < args.days and not _should_stop():
            day_url = f"{BASE_URL}/{cur.year}/{cur.month:02d}/{cur.day:02d}/"
            scanned_days += 1
            cur -= timedelta(days=1)

            try:
                index_html = fetch_text(day_url, retries=args.retries)
            except Exception as e:
                print(f"[fg-dl] {day_url} -> {e} (skip)", flush=True)
                continue

            links = HREF_CSA_RE.findall(index_html)
            pending: list[tuple[str, Path]] = []
            for fname in links:
                if args.event and args.event not in fname:
                    continue
                if args.top_only and not TOP_ENGINES_RE.search(fname):
                    continue
                safe_name = fname.replace("/", "_")
                dest = out_dir / safe_name
                if dest.exists() and dest.stat().st_size > 100:
                    skipped += 1
                    continue
                pending.append((day_url + fname, dest))

            remaining = len(pending)
            if args.max_games > 0:
                remaining = min(remaining, max(0, args.max_games - downloaded))
            if args.max_total > 0:
                remaining = min(remaining, max(0, args.max_total - (existing + downloaded)))
            pending = pending[:remaining]

            day_dl = 0
            futures = [pool.submit(_fetch_one, u, dest) for u, dest in pending]
            for fut in as_completed(futures):
                try:
                    if fut.result():
                        downloaded += 1
                        day_dl += 1
                    else:
                        failed += 1
                except Exception:
                    failed += 1
                if downloaded > 0 and downloaded % 250 == 0:
                    dt = max(0.1, time.monotonic() - t0)
                    print(
                        f"[fg-dl] new={downloaded:,} total={existing + downloaded:,} "
                        f"skipped={skipped:,} failed={failed:,} ({downloaded / dt:.1f} games/s)",
                        flush=True,
                    )
            print(
                f"[fg-dl] {day_url} -> +{day_dl} games "
                f"(new={downloaded:,}, total={existing + downloaded:,}, skipped={skipped:,}, failed={failed:,})",
                flush=True,
            )

    dt = max(0.1, time.monotonic() - t0)
    print(
        f"Done: downloaded {downloaded:,} new games (total={existing + downloaded:,}, "
        f"skipped={skipped:,}, failed={failed:,}) to {out_dir}/ in {dt:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
