#!/usr/bin/env python3
"""Generic public-repository safety scanner for pre-commit and CI.

Contains ZERO hardcoded personal info or secrets; checks forbidden paths,
git user.email noreply enforcement, dynamic OS username leaks, local home paths,
personal/academic emails, non-placeholder Floodgate tripcodes, and private keys.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

FORBIDDEN_PATH_RE = re.compile(
    r"(^|/)\.env$|^(weights/.*\.(nnue|npz|pt|bin)|games/.*\.csa|data/|logs/)"
)
LOCAL_HOME_RE = re.compile(r"/Users/([A-Za-z0-9._-]+)")
PERSONAL_EMAIL_RE = re.compile(
    r"[A-Za-z0-9._%+-]+@(gmail\.com|yahoo\.co\.jp|icloud\.com|outlook\.com|hotmail\.com|[A-Za-z0-9.-]+\.ac\.jp)",
    re.IGNORECASE,
)
FLOODGATE_TRIP_RE = re.compile(r"floodgate-300-10F,([A-Za-z0-9_-]+)")
PRIVATE_KEY_RE = re.compile(r"BEGIN [A-Z ]*PRIVATE KEY")

ALLOWED_TRIP_PLACEHOLDERS = {
    "YOUR_SECRET_TRIP",
    "your_trip_secret",
    "change_me",
    "mysecret",
    "secret",
}
GENERIC_USERNAMES = {"runner", "root", "ubuntu", "user", "admin", "nobody", "actions"}
ALLOWED_HOME_PLACEHOLDERS = {"...", "<user>", "USERNAME", "USER", "example"}


def _get_local_username() -> str:
    try:
        name = Path.home().name.strip()
        if len(name) >= 4 and name.lower() not in GENERIC_USERNAMES:
            return name
    except Exception:
        pass
    return ""


def scan_text(text: str, label: str = "<input>", local_user: str = "") -> list[str]:
    """Scan text content line-by-line and return human-readable violation strings."""
    violations: list[str] = []
    for lineno, line in enumerate(text.splitlines(), start=1):
        for m in LOCAL_HOME_RE.finditer(line):
            user_seg = m.group(1)
            if user_seg not in ALLOWED_HOME_PLACEHOLDERS:
                violations.append(f"{label}:{lineno}: local home path detected (/Users/...)")
        if local_user and local_user in line:
            violations.append(f"{label}:{lineno}: local OS username detected")
        for m in PERSONAL_EMAIL_RE.finditer(line):
            addr = m.group(0).lower()
            if "users.noreply.github.com" not in addr:
                violations.append(f"{label}:{lineno}: personal/academic email domain detected (@{m.group(1)})")
        for m in FLOODGATE_TRIP_RE.finditer(line):
            trip = m.group(1)
            if trip not in ALLOWED_TRIP_PLACEHOLDERS:
                violations.append(f"{label}:{lineno}: non-placeholder Floodgate tripcode detected")
        if PRIVATE_KEY_RE.search(line):
            violations.append(f"{label}:{lineno}: private key header detected")
    return violations


def _git_lines(*args: str) -> list[str]:
    out = subprocess.check_output(["git", *args], text=True, errors="replace")
    return [ln for ln in out.splitlines() if ln.strip()]


def check_forbidden_paths(paths: list[str]) -> list[str]:
    return [f"{p}: forbidden file path for public repository" for p in paths if FORBIDDEN_PATH_RE.search(p)]


def check_git_email() -> list[str]:
    try:
        email = subprocess.check_output(["git", "config", "user.email"], text=True).strip()
    except subprocess.CalledProcessError:
        return ["git config user.email is not set (expected @users.noreply.github.com)"]
    if not email.endswith("@users.noreply.github.com"):
        return [f"git config user.email must end with @users.noreply.github.com (got {email})"]
    return []


def check_staged() -> list[str]:
    violations: list[str] = []
    violations.extend(check_git_email())
    paths = _git_lines("diff", "--cached", "--name-only", "--diff-filter=ACMR")
    violations.extend(check_forbidden_paths(paths))

    local_user = _get_local_username()
    diff = subprocess.check_output(
        ["git", "diff", "--cached", "-U0", "--diff-filter=ACMR"],
        text=True,
        errors="replace",
    )
    cur_file = "<staged>"
    added_lines: list[str] = []
    for raw in diff.splitlines():
        if raw.startswith("+++ b/"):
            if added_lines:
                violations.extend(scan_text("\n".join(added_lines), cur_file, local_user=local_user))
                added_lines.clear()
            cur_file = raw[6:]
        elif raw.startswith("+") and not raw.startswith("+++"):
            added_lines.append(raw[1:])
    if added_lines:
        violations.extend(scan_text("\n".join(added_lines), cur_file, local_user=local_user))
    return violations


def check_all_tracked() -> list[str]:
    violations: list[str] = []
    paths = _git_lines("ls-files")
    violations.extend(check_forbidden_paths(paths))

    local_user = _get_local_username()
    for rel in paths:
        p = Path(rel)
        if not p.is_file():
            continue
        try:
            content = p.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        violations.extend(scan_text(content, rel, local_user=local_user))
    return violations


def main() -> int:
    parser = argparse.ArgumentParser(description="Scan staged or tracked files for public-repo safety")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--staged", action="store_true", help="Scan staged changes (default)")
    group.add_argument("--all-tracked", action="store_true", help="Scan all git-tracked files")
    parser.add_argument("--json", action="store_true", help="Output structured JSON summary to stdout")
    args = parser.parse_args()

    mode = "all-tracked" if args.all_tracked else "staged"
    violations = check_all_tracked() if args.all_tracked else check_staged()
    if args.json:
        print(json.dumps({"ok": not violations, "mode": mode, "violations": violations}))
        return 1 if violations else 0
    if violations:
        print("[public-safety] BLOCKED — violations found:", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("[public-safety] OK (clean)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
