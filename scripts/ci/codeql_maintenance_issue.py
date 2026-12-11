#!/usr/bin/env python3
"""Open an issue when a scheduled CodeQL run needs attention.

The weekly scan and the weekly canary run have no pull request to turn red, so a failure
there is seen by nobody unless something says so. Each failure opens a fresh issue that
mentions the owning team, so every report notifies the team and is closed on its own. To keep
one bad day from opening several, a failure within ``--window-hours`` (24) of an issue that is
still open is added to that issue as a comment. A new issue lists earlier ones still open.

    python scripts/ci/codeql_maintenance_issue.py --reason "Canary check failed" \
        --run-url https://github.com/OWNER/REPO/actions/runs/1 [--details report.md] [--dry-run]

The team to mention comes from ``--team`` or ``CODEQL_NOTIFY_TEAM`` (``org/team-slug``); with
neither, the issue is opened without a mention. Uses ``gh`` (``GH_TOKEN`` with
``issues: write``). ``--dry-run`` prints what would be sent and writes nothing.

Exit codes: 0 = issue opened or commented (or dry run), 2 = the GitHub call failed.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

TITLE = "CodeQL scan needs attention"
_MAX_DETAILS = 20_000


def _gh(*args: str, body: dict | None = None) -> Any:
    command = [os.environ.get("CODEQL_DRIFT_GH", "gh"), "api", *args]
    if body is not None:
        command += ["--input", "-"]
    proc = subprocess.run(command, input=json.dumps(body).encode() if body is not None else None,
                          capture_output=True, timeout=120, check=False)
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace").strip()[:300])
    return json.loads(proc.stdout) if proc.stdout.strip() else None


def build_body(reason: str, run_url: str, details: str, team: str, *, first: bool,
               earlier: list[int] | None = None) -> str:
    parts = [f"**{reason}**", "", f"Run: {run_url} (the run summary has the details)"]
    if details.strip():
        if len(details) > _MAX_DETAILS:
            details = details[:_MAX_DETAILS] + "\n\n(truncated; the full report is in the run summary)"
        parts += ["", details.strip()]
    if first:
        if earlier:
            parts += ["", "Earlier reports still open: " + ", ".join(f"#{number}" for number in earlier)]
        parts += [
            "",
            "---",
            "What this means and what to do: `.github/codeql/README.md`. Another failure within a "
            "day is added here as a comment; a later one opens a new issue. Close this issue when "
            "the cause is fixed.",
        ]
        if team:
            parts += ["", f"cc @{team.lstrip('@')}"]
    return "\n".join(parts) + "\n"


def choose_target(issues: list[dict], now: dt.datetime, window_hours: float) -> tuple[int | None, list[int]]:
    """(open report recent enough to comment on, or None; older open reports to link)."""
    reports = sorted(
        (issue for issue in issues if issue.get("title", "").startswith(TITLE) and "pull_request" not in issue),
        key=lambda issue: issue["created_at"], reverse=True,
    )
    recent: int | None = None
    earlier: list[int] = []
    for issue in reports:
        created = dt.datetime.fromisoformat(issue["created_at"])
        if recent is None and now - created <= dt.timedelta(hours=window_hours):
            recent = issue["number"]
        else:
            earlier.append(issue["number"])
    return recent, ([] if recent is not None else earlier)


def open_reports(repo: str) -> list[dict]:
    return _gh(f"repos/{repo}/issues?state=open&creator=github-actions%5Bbot%5D&per_page=100") or []


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--reason", required=True)
    parser.add_argument("--run-url", required=True)
    parser.add_argument("--details", type=Path, help="Markdown file to include, if it exists")
    parser.add_argument("--team", default=os.environ.get("CODEQL_NOTIFY_TEAM", ""))
    parser.add_argument("--window-hours", type=float, default=24.0,
                        help="comment on an open report this recent instead of opening another")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.repo:
        parser.error("need --repo or GITHUB_REPOSITORY")

    details = ""
    if args.details and args.details.is_file():
        details = args.details.read_text(encoding="utf-8-sig")
    now = dt.datetime.now(dt.UTC)
    title = f"{TITLE} ({now:%Y-%m-%d})"
    try:
        number, earlier = choose_target(open_reports(args.repo), now, args.window_hours)
        body = build_body(args.reason, args.run_url, details, args.team, first=number is None, earlier=earlier)
        if args.dry_run:
            target = f"comment on #{number}" if number else f"new issue titled {title!r}"
            print(f"[dry run] would post a {target}:\n\n{body}")
            return 0
        if number is None:
            created = _gh(f"repos/{args.repo}/issues", "-X", "POST", body={"title": title, "body": body})
            print(f"Opened issue #{created['number']}: {created['html_url']}")
        else:
            _gh(f"repos/{args.repo}/issues/{number}/comments", "-X", "POST", body={"body": body})
            print(f"Commented on issue #{number}")
    except (RuntimeError, KeyError, TypeError, ValueError) as exc:
        print(f"::error::CodeQL maintenance issue: {exc}")
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
