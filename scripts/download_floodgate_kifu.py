#!/usr/bin/env python3
"""Politely download official Floodgate .csa kifu from wdoor.c.u-tokyo.ac.jp.

Filters to `floodgate-300-10F` games and optionally only top-tier 4000+ engines
(Sinden, Suisho, tanuki, Gokaku, AobaZero, nshogi, gikou, YaneuraOu, dlshogi, etc.).
"""

from __future__ import annotations

import argparse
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


def fetch_text(url: str, timeout: float = 20.0) -> str:
    res = subprocess.run(
        ["curl", "-fsSL", "--max-time", str(int(timeout)), "-A", "shogi-ai-research-bot/1.0", url],
        capture_output=True,
        text=True,
        errors="replace",
    )
    if res.returncode != 0:
        raise RuntimeError(f"curl exit {res.returncode}")
    return res.stdout


def download_file(url: str, dest: Path, timeout: float = 20.0) -> bool:
    res = subprocess.run(
        ["curl", "-fsSL", "--max-time", str(int(timeout)), "-A", "shogi-ai-research-bot/1.0", url],
        capture_output=True,
    )
    if res.returncode != 0 or not res.stdout:
        return False
    data = res.stdout
    if not data:
        return False
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".csa.part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return True


def main() -> None:
    parser = argparse.ArgumentParser(description="Download recent Floodgate .csa games politely")
    parser.add_argument("--start-date", default="2026-12-24", help="YYYY-MM-DD to start walking backwards from")
    parser.add_argument("--days", type=int, default=14, help="Maximum number of days to scan backwards")
    parser.add_argument("--max-games", type=int, default=1200, help="Stop after downloading N games")
    parser.add_argument("--event", default="floodgate-300-10F", help="Event filter substring")
    parser.add_argument("--top-only", action="store_true", help="Keep only games with strong known engines")
    parser.add_argument("--delay", type=float, default=0.05, help="Seconds to sleep between requests")
    parser.add_argument("--out-dir", default="data/floodgate_raw")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    y, m, d = (int(x) for x in args.start_date.split("-"))
    cur = date(y, m, d)

    downloaded = 0
    skipped = 0
    scanned_days = 0
    t0 = time.monotonic()

    while scanned_days < args.days and downloaded < args.max_games:
        day_url = f"{BASE_URL}/{cur.year}/{cur.month:02d}/{cur.day:02d}/"
        scanned_days += 1
        cur -= timedelta(days=1)

        try:
            index_html = fetch_text(day_url)
        except Exception as e:
            print(f"[fg-dl] {day_url} -> {e} (skip)", flush=True)
            continue

        links = HREF_CSA_RE.findall(index_html)
        day_dl = 0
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
            try:
                ok = download_file(day_url + fname, dest)
                if ok:
                    downloaded += 1
                    day_dl += 1
            except Exception as e:
                print(f"[fg-dl] failed {fname}: {e}", flush=True)
            if args.delay > 0:
                time.sleep(args.delay)
            if downloaded % 100 == 0 and downloaded > 0:
                dt = max(0.1, time.monotonic() - t0)
                print(
                    f"[fg-dl] downloaded={downloaded:,}/{args.max_games:,} skipped={skipped:,} ({downloaded/dt:.1f} games/s)",
                    flush=True,
                )
            if downloaded >= args.max_games:
                break
        print(f"[fg-dl] {day_url} -> +{day_dl} games (total={downloaded:,}, skipped={skipped:,})", flush=True)

    dt = max(0.1, time.monotonic() - t0)
    print(f"Done: downloaded {downloaded:,} games (skipped {skipped:,}) to {out_dir}/ in {dt:.1f}s", flush=True)


if __name__ == "__main__":
    main()
