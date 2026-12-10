#!/usr/bin/env python3
"""Repository guard: validate ``scripts/ci/quarantined_tests.json`` and enforce its SLA.

Run by the ``Validate test quarantine manifest and SLA`` step of
``.github/workflows/repo-guards.yml`` (and locally via ``just check-quarantine``).

Checks:
  1. Strict JSON schema (required fields, valid suite/owner/issue/date formats,
     no duplicate entries, TTL bounded to ``MAX_TTL_DAYS`` = 14 days).
  2. Every referenced test file exists in the checkout (no stale entries for
     deleted or renamed tests).
  3. No quarantined test is past its ``expires_at`` SLA deadline (UTC date).

Exit codes: 0 = manifest valid and within SLA, 1 = schema/stale/SLA violation.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import UTC, date, datetime
from pathlib import Path

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ci.review_status import action_required, publish
from scripts.ci.test_quarantine import (
    DEFAULT_MANIFEST,
    MAX_TTL_DAYS,
    format_validation_errors,
    validate_manifest,
)

REVIEW_ARTIFACT = "quarantine-manifest"
HOW_TO_FIX = f"""\
Update `scripts/ci/quarantined_tests.json`:
- Fix any schema errors or entries referencing deleted/renamed test files.
- For expired entries (past the {MAX_TTL_DAYS}-day SLA): fix the underlying flake and remove the entry,
  or renew `quarantined_at` / `expires_at` (<= {MAX_TTL_DAYS} days) with an updated tracking issue and
  maintainer review.
"""


def _publish_status(status: list[dict]) -> None:
    has_output = os.environ.get("GITHUB_OUTPUT", "") != ""
    has_temp = os.environ.get("RUNNER_TEMP", "") != ""
    if not (has_output or has_temp):
        return
    publish(status, REVIEW_ARTIFACT if has_temp else None, output=has_output)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Validate the CI test quarantine manifest and SLA.")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--today", default=None, help="Override UTC date (YYYY-MM-DD) for SLA checks.")
    parser.add_argument(
        "--allow-expired",
        action="store_true",
        help="Report expired entries as warnings instead of failing.",
    )
    args = parser.parse_args(argv)

    repo_root = args.root.resolve()
    manifest = (
        (args.manifest if args.manifest.is_absolute() else repo_root / args.manifest)
        if args.manifest is not None
        else repo_root / DEFAULT_MANIFEST
    )
    today = date.fromisoformat(args.today) if args.today else datetime.now(UTC).date()
    report = validate_manifest(manifest, repo_root=repo_root, today=today)

    if report.ok(fail_on_expired=not args.allow_expired):
        if report.expired_entries:
            for entry in report.expired_entries:
                overdue = (today - entry.expires_at).days
                print(
                    f"::warning::Quarantined test {entry.test_id} ({entry.suite}) expired on "
                    f"{entry.expires_at.isoformat()} ({overdue}d overdue; owner {entry.owner}, {entry.issue})"
                )
        count = len(report.entries)
        print(
            f"::notice::Test quarantine manifest valid ({count} active "
            f"entr{'y' if count == 1 else 'ies'}, SLA <= {MAX_TTL_DAYS}d)."
        )
        _publish_status([])
        return 0

    problems = format_validation_errors(report, today=today)
    for line in problems:
        print(f"::error::{line}")
    detail = "\n".join(problems)
    _publish_status(
        action_required(
            "test quarantine",
            "Test quarantine manifest validation or SLA failure",
            f"{len(problems)} quarantine manifest issue(s) found.",
            HOW_TO_FIX,
            detail,
        )
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
