#!/usr/bin/env python3
"""Parse official Floodgate .csa kifu (files, directories, globs, .tar.xz/.tgz/.tar.bz2/.zip)
into clean, quiet-filtered HalfKP NNUE training shards (`data/sisaku2_fg/*.jsonl.gz`).

Extracts real 4000+ engine evaluation comments (`'* <black_cp> ...` or inline `,'* <black_cp>`)
and converts them to side-to-move `eval_cp` paired with the true game outcome `wdl`.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import gzip
import json
import re
import sys
import tarfile
import zipfile
from pathlib import Path
from typing import Iterator, Optional

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from shogi_ai.board import Board
from shogi_ai.constants import BLACK, STARTPOS_SFEN, WHITE, move_captured, move_is_promote

EVAL_COMMENT_RE = re.compile(r"'\*+\s*([+-]?\d+)")
ABNORMAL_MARKERS = ("#TIME_UP", "#ILLEGAL_MOVE", "#OUTE_SENNICHITE", "#CHUDAN", "#CENSORED")
ABNORMAL_SUMMARY_TERMS = ("abnormal", "illegal move", "time up", "oute_sennichite", "oute_kaihimore")


def iter_csa_texts(specs: list[str]) -> Iterator[tuple[str, str]]:
    """Yield (source_name, text) from .csa files, directories, globs, or tar/zip archives."""
    paths: list[Path] = []
    for spec in specs:
        p = Path(spec)
        if p.is_dir():
            paths.extend(sorted(p.rglob("*.csa")))
            for ext in ("*.tar.xz", "*.tar.gz", "*.tgz", "*.tar.bz2", "*.zip"):
                paths.extend(sorted(p.rglob(ext)))
        elif p.is_file():
            paths.append(p)
        else:
            paths.extend(Path(x) for x in sorted(glob.glob(spec)))

    seen: set[Path] = set()
    for p in paths:
        rp = p.resolve()
        if rp in seen:
            continue
        seen.add(rp)
        name_low = p.name.lower()
        if name_low.endswith(".csa"):
            yield p.name, p.read_text(encoding="utf-8", errors="replace")
        elif name_low.endswith((".tar.xz", ".tar.gz", ".tgz", ".tar.bz2", ".tar")):
            with tarfile.open(p, mode="r:*") as tf:
                for member in tf.getmembers():
                    if not member.isfile() or not member.name.lower().endswith(".csa"):
                        continue
                    fp = tf.extractfile(member)
                    if fp is None:
                        continue
                    yield member.name, fp.read().decode("utf-8", errors="replace")
        elif name_low.endswith(".zip"):
            with zipfile.ZipFile(p, mode="r") as zf:
                for zname in zf.namelist():
                    if not zname.lower().endswith(".csa"):
                        continue
                    with zf.open(zname) as fp:
                        yield zname, fp.read().decode("utf-8", errors="replace")


def _parse_rate_elo(line: str) -> Optional[int]:
    parts = line.rsplit(":", 1)
    if len(parts) != 2:
        return None
    try:
        return int(parts[1].strip())
    except ValueError:
        return None


def parse_floodgate_csa_text(
    text: str,
    min_ply: int = 12,
    max_ply: int = 220,
    min_moves: int = 30,
    quiet_only: bool = True,
    require_eval: bool = True,
    our_user: str = "",
    min_elo: int = 0,
) -> list[dict]:
    """Parse a single Floodgate .csa game into side-to-move quiet JSONL samples.

    Returns [] if the game ended abnormally (#TIME_UP, #ILLEGAL_MOVE, etc.) or is too short.
    """
    name_b = ""
    name_w = ""
    black_elo: Optional[int] = None
    white_elo: Optional[int] = None
    summary_line = ""
    moves_and_evals: list[tuple[str, Optional[int]]] = []
    markers: list[str] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("N+"):
            name_b = line[2:].strip()
        elif line.startswith("N-"):
            name_w = line[2:].strip()
        elif line.startswith("'black_rate:"):
            black_elo = _parse_rate_elo(line)
        elif line.startswith("'white_rate:"):
            white_elo = _parse_rate_elo(line)
        elif line.startswith("'summary:"):
            summary_line = line
        elif line.startswith("'*"):
            # Standard Floodgate next-line comment attached to the previous move
            if moves_and_evals and moves_and_evals[-1][1] is None:
                m = EVAL_COMMENT_RE.search(line)
                if m:
                    ev = max(-3000, min(3000, int(m.group(1))))
                    moves_and_evals[-1] = (moves_and_evals[-1][0], ev)
        elif (line.startswith("+") or line.startswith("-")) and len(line) >= 7:
            mv = line.split(",", 1)[0].strip()
            inline_ev: Optional[int] = None
            m = EVAL_COMMENT_RE.search(line)
            if m:
                inline_ev = max(-3000, min(3000, int(m.group(1))))
            moves_and_evals.append((mv, inline_ev))
        elif line.startswith("#") or line.startswith("%"):
            markers.append(line)

    if min_elo > 0 and (black_elo is None or white_elo is None or min(black_elo, white_elo) < min_elo):
        return []
    if len(moves_and_evals) < min_moves:
        return []
    if any(any(mk.startswith(ab) for ab in ABNORMAL_MARKERS) for mk in markers):
        return []
    if summary_line and any(term in summary_line for term in ABNORMAL_SUMMARY_TERMS):
        return []

    # Determine outcome from BLACK's perspective: 1.0=Black win, 0.0=White win, 0.5=draw
    black_wdl: Optional[float] = None
    if summary_line:
        if summary_line.startswith("'summary:sennichite"):
            black_wdl = 0.5
        elif summary_line.startswith("'summary:toryo:") or summary_line.startswith("'summary:kachi:"):
            if name_b and f":{name_b} win" in summary_line:
                black_wdl = 1.0
            elif name_w and f":{name_w} win" in summary_line:
                black_wdl = 0.0

    if black_wdl is None and any(m.startswith("#DRAW") or m.startswith("#SENNICHITE") or m.startswith("#MAX_MOVES") for m in markers):
        black_wdl = 0.5
    elif black_wdl is None and our_user and (name_b == our_user or name_w == our_user):
        our_is_black = name_b == our_user
        if any(m.startswith("#WIN") for m in markers):
            black_wdl = 1.0 if our_is_black else 0.0
        elif any(m.startswith("#LOSE") for m in markers):
            black_wdl = 0.0 if our_is_black else 1.0

    if black_wdl is None and any(m.startswith("#RESIGN") or m.startswith("%TORYO") for m in markers):
        last_mover = BLACK if moves_and_evals[-1][0][0] == "+" else WHITE
        black_wdl = 1.0 if last_mover == BLACK else 0.0

    if black_wdl is None:
        return []

    board = Board(STARTPOS_SFEN)
    samples: list[dict] = []
    for ply, (csa_mv, black_ev) in enumerate(moves_and_evals):
        if ply >= max_ply:
            break
        try:
            m = board.csa_to_move(csa_mv)
            if not board.is_move_legal(m):
                break
        except Exception:
            break

        keep = ply >= min_ply
        if keep and require_eval and black_ev is None:
            keep = False
        if keep and quiet_only:
            if board.is_in_check(board.turn) or move_captured(m) != 0 or move_is_promote(m):
                keep = False

        if keep:
            stm_wdl = black_wdl if board.turn == BLACK else (1.0 - black_wdl)
            stm_ev = None
            if black_ev is not None:
                stm_ev = black_ev if board.turn == BLACK else -black_ev
            samples.append({"sfen": board.to_sfen(), "eval_cp": stm_ev, "wdl": stm_wdl})

        board.make_move(m)

    return samples


def _write_shard(out_dir: Path, shard_idx: int, rows: list[dict]) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"train_fg_shard_{shard_idx:04d}.jsonl.gz"
    tmp = path.with_suffix(".gz.tmp")
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return path


def _sfen_dedup_key(sfen: str) -> str:
    # Strip move number so transpositions collapse to the same key.
    parts = sfen.split()
    return " ".join(parts[:3]) if len(parts) >= 3 else sfen


def _parse_csa_file_worker(
    job: tuple[str, int, int, int, bool, bool, str, int, int, bool],
) -> list[dict]:
    (
        path_str,
        min_ply,
        max_ply,
        min_moves,
        quiet_only,
        require_eval,
        our_user,
        min_elo,
        max_abs_eval,
        drop_zero_eval,
    ) = job
    text = Path(path_str).read_text(encoding="utf-8", errors="replace")
    rows = parse_floodgate_csa_text(
        text,
        min_ply=min_ply,
        max_ply=max_ply,
        min_moves=min_moves,
        quiet_only=quiet_only,
        require_eval=require_eval,
        our_user=our_user,
        min_elo=min_elo,
    )
    if rows and (max_abs_eval > 0 or drop_zero_eval):
        out: list[dict] = []
        for r in rows:
            ev = r["eval_cp"]
            if ev is not None:
                if max_abs_eval > 0 and abs(ev) >= max_abs_eval:
                    continue
                if drop_zero_eval and ev == 0:
                    continue
            out.append(r)
        return out
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse Floodgate .csa archives into clean quiet .jsonl.gz shards")
    parser.add_argument("--in", dest="inputs", nargs="+", required=True, help="Directories, globs, .csa, or .tar.xz/.tgz/.zip")
    parser.add_argument("--out-dir", default="data/sisaku2_fg")
    parser.add_argument("--min-ply", type=int, default=12)
    parser.add_argument("--max-ply", type=int, default=220)
    parser.add_argument("--min-moves", type=int, default=30)
    parser.add_argument("--include-tactical", action="store_true", help="Disable quiet-position filter")
    parser.add_argument("--allow-no-eval", action="store_true", help="Also keep positions without '* <score> comments")
    parser.add_argument("--our-user", default="", help="Optional username for #WIN/#LOSE mapping")
    parser.add_argument("--min-elo", type=int, default=0, help="Require both players to have rate >= min_elo")
    parser.add_argument(
        "--max-abs-eval",
        type=int,
        default=0,
        help="If >0, drop positions with abs(eval_cp) >= max_abs_eval (e.g. 3000 to drop mate/resign caps)",
    )
    parser.add_argument("--drop-zero-eval", action="store_true", help="Drop positions with eval_cp == 0")
    parser.add_argument("--dedup", action="store_true", help="Deduplicate positions by SFEN board+turn+hands key")
    parser.add_argument("--workers", type=int, default=1, help="Worker processes for directory .csa parsing")
    parser.add_argument("--shard-size", type=int, default=50000)
    parser.add_argument("--max-games", type=int, default=0, help="Stop after parsing N games (0 = all)")
    parser.add_argument("--clean", action="store_true", help="Write shards to a temp dir and atomically swap into --out-dir")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    write_dir = out_dir.parent / f".{out_dir.name}.tmp" if args.clean else out_dir
    if args.clean and write_dir.exists():
        import shutil
        shutil.rmtree(write_dir)
    write_dir.mkdir(parents=True, exist_ok=True)

    buf: list[dict] = []
    shard_idx = 0
    total_games = 0
    kept_games = 0
    raw_samples = 0
    eval_filtered = 0
    dedup_skipped = 0
    total_samples = 0
    seen_keys: set[str] = set() if args.dedup else set()

    def _consume_rows(rows: list[dict], already_eval_filtered: bool = False) -> None:
        nonlocal kept_games, raw_samples, eval_filtered, dedup_skipped, total_samples, buf, shard_idx
        if not rows:
            return
        kept_games += 1
        raw_samples += len(rows)
        if not already_eval_filtered and (args.max_abs_eval > 0 or args.drop_zero_eval):
            kept_rows: list[dict] = []
            for r in rows:
                ev = r["eval_cp"]
                if ev is not None:
                    if args.max_abs_eval > 0 and abs(ev) >= args.max_abs_eval:
                        eval_filtered += 1
                        continue
                    if args.drop_zero_eval and ev == 0:
                        eval_filtered += 1
                        continue
                kept_rows.append(r)
            rows = kept_rows
        if args.dedup:
            uniq: list[dict] = []
            for r in rows:
                key = _sfen_dedup_key(r["sfen"])
                if key in seen_keys:
                    dedup_skipped += 1
                    continue
                seen_keys.add(key)
                uniq.append(r)
            rows = uniq
        buf.extend(rows)
        total_samples += len(rows)
        while len(buf) >= args.shard_size:
            chunk = buf[: args.shard_size]
            buf = buf[args.shard_size :]
            sp = _write_shard(write_dir, shard_idx, chunk)
            print(
                f"[sisaku2-fg] saved {sp.name} ({len(chunk):,} samples) | "
                f"games={kept_games:,}/{total_games:,} total={total_samples:,} dedup_skip={dedup_skipped:,}",
                flush=True,
            )
            shard_idx += 1

    # Fast parallel path when inputs are plain directories of .csa files and --workers > 1.
    csa_files: list[Path] = []
    use_parallel = args.workers > 1 and all(Path(s).is_dir() for s in args.inputs)
    if use_parallel:
        seen_p: set[Path] = set()
        for s in args.inputs:
            for p in sorted(Path(s).rglob("*.csa")):
                rp = p.resolve()
                if rp not in seen_p:
                    seen_p.add(rp)
                    csa_files.append(p)
        if args.max_games > 0:
            csa_files = csa_files[: args.max_games]
        jobs = (
            (
                str(p),
                args.min_ply,
                args.max_ply,
                args.min_moves,
                not args.include_tactical,
                not args.allow_no_eval,
                args.our_user,
                args.min_elo,
                args.max_abs_eval,
                args.drop_zero_eval,
            )
            for p in csa_files
        )
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            for rows in pool.map(_parse_csa_file_worker, jobs, chunksize=32):
                total_games += 1
                _consume_rows(rows, already_eval_filtered=True)
    else:
        for _name, text in iter_csa_texts(args.inputs):
            total_games += 1
            rows = parse_floodgate_csa_text(
                text,
                min_ply=args.min_ply,
                max_ply=args.max_ply,
                min_moves=args.min_moves,
                quiet_only=not args.include_tactical,
                require_eval=not args.allow_no_eval,
                our_user=args.our_user,
                min_elo=args.min_elo,
            )
            _consume_rows(rows, already_eval_filtered=False)
            if args.max_games > 0 and total_games >= args.max_games:
                break

    if buf:
        sp = _write_shard(write_dir, shard_idx, buf)
        print(f"[sisaku2-fg] saved {sp.name} ({len(buf):,} samples)", flush=True)
        shard_idx += 1

    if args.clean:
        import shutil
        bak_dir = out_dir.parent / f".{out_dir.name}.bak"
        if bak_dir.exists():
            shutil.rmtree(bak_dir)
        if out_dir.exists():
            out_dir.rename(bak_dir)
        write_dir.rename(out_dir)

    total_bytes = sum(p.stat().st_size for p in out_dir.glob("*.jsonl.gz"))
    print(
        f"Done: kept {kept_games:,}/{total_games:,} games -> {total_samples:,} quiet samples "
        f"(raw={raw_samples:,}, eval_filtered={eval_filtered:,}, dedup_skipped={dedup_skipped:,}, "
        f"shards={shard_idx}, size={total_bytes / (1024 * 1024):.1f} MB) in {out_dir}/",
        flush=True,
    )


if __name__ == "__main__":
    main()
