"""CLI wiring for the CI flake telemetry watchdog."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import UTC, date, datetime
from pathlib import Path

from scripts.ci.flake_watchdog.github_api import collect_github_observations, sync_rolling_issue
from scripts.ci.flake_watchdog.models import (
    DEFAULT_ALLOWED_AUTHORS,
    DEFAULT_DAYS,
    DEFAULT_MAX_RUNS,
    DEFAULT_MIN_RUNS,
    DEFAULT_THRESHOLD,
    DEFAULT_WORKFLOWS,
    TestObservation,
)
from scripts.ci.flake_watchdog.parsers import load_reports_from_paths
from scripts.ci.flake_watchdog.render import render_markdown, report_to_dict
from scripts.ci.flake_watchdog.stats import aggregate_observations
from scripts.ci.test_quarantine import DEFAULT_MANIFEST, load_entries


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Aggregate CI test reports, compute flake rates, and sync the rolling watchdog issue."
    )
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--reports-dir", type=Path, default=None, help="Directory of Playwright JSON / JUnit XML reports")
    parser.add_argument("--playwright-json", type=Path, action="append", default=[], help="Playwright JSON report file")
    parser.add_argument("--junit-xml", type=Path, action="append", default=[], help="pytest JUnit XML report file")
    parser.add_argument("--from-github", action="store_true", help="Collect flake-report-* artifacts from GitHub Actions")
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--workflows", default=",".join(DEFAULT_WORKFLOWS), help="Comma-separated workflow files")
    parser.add_argument("--branch", default="main", help="Branch filter for GitHub runs (default: main)")
    parser.add_argument("--days", type=int, default=DEFAULT_DAYS, help="Lookback window in days (default: 14)")
    parser.add_argument("--max-runs", type=int, default=DEFAULT_MAX_RUNS, help="Max runs per workflow (default: 30)")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD, help="Flake rate threshold (default: 0.02)")
    parser.add_argument("--min-runs", type=int, default=DEFAULT_MIN_RUNS, help="Min runs before flagging across-run flakes")
    parser.add_argument(
        "--allowed-authors",
        default=os.environ.get("FLAKE_WATCHDOG_AUTHORS", ",".join(sorted(DEFAULT_ALLOWED_AUTHORS))),
        help="Comma-separated GitHub logins trusted to own the rolling issue",
    )
    parser.add_argument("--today", default=None, help="Override UTC date (YYYY-MM-DD)")
    parser.add_argument("--run-url", default="", help="Optional watchdog workflow run URL")
    parser.add_argument("--summary-out", type=Path, default=None, help="Append Markdown report here")
    parser.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report here")
    parser.add_argument("--update-issue", action="store_true", help="Create/update/close the rolling GitHub issue")
    parser.add_argument("--dry-run", action="store_true", help="Print planned report/issue action without writing to GitHub")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    repo_root = args.root.resolve()
    manifest_path = (
        (args.manifest if args.manifest.is_absolute() else repo_root / args.manifest)
        if args.manifest is not None
        else repo_root / DEFAULT_MANIFEST
    )
    entries = load_entries(manifest_path, repo_root=repo_root, strict=False) if manifest_path.is_file() else []

    now = datetime.now(UTC)
    today = date.fromisoformat(args.today) if args.today else now.date()
    local_res = load_reports_from_paths(
        reports_dir=args.reports_dir,
        playwright_files=args.playwright_json,
        junit_files=args.junit_xml,
    )
    observations: list[TestObservation] = list(local_res.observations)
    reports_parsed = local_res.reports_parsed
    collection_failures = local_res.failures

    if args.from_github:
        if not args.repo:
            parser.error("--from-github requires --repo or GITHUB_REPOSITORY")
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
        if not token:
            print("::error::flake_watchdog: GH_TOKEN or GITHUB_TOKEN is required for --from-github", file=sys.stderr)
            return 2
        workflows = [w.strip() for w in args.workflows.split(",") if w.strip()]
        try:
            gh_res = collect_github_observations(
                repo=args.repo,
                token=token,
                workflows=workflows,
                branch=args.branch,
                days=args.days,
                max_runs_per_workflow=args.max_runs,
                now=now,
            )
        except RuntimeError as exc:
            print(f"::error::flake_watchdog: {exc}", file=sys.stderr)
            return 2
        observations.extend(gh_res.observations)
        reports_parsed += gh_res.reports_parsed
        collection_failures += gh_res.failures

    collection_complete = collection_failures == 0 and reports_parsed > 0 and bool(observations)
    report = aggregate_observations(
        observations,
        quarantined_entries=entries,
        today=today,
        threshold=args.threshold,
        min_runs=args.min_runs,
        generated_at=now,
        collection_complete=collection_complete,
        collection_failures=collection_failures,
    )
    markdown = render_markdown(report, repo=args.repo, run_url=args.run_url)

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.summary_out, "a", encoding="utf-8") as fh:
            fh.write(markdown)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(report_to_dict(report), indent=2) + "\n", encoding="utf-8")

    if args.update_issue:
        if not args.repo:
            parser.error("--update-issue requires --repo or GITHUB_REPOSITORY")
        allowed_authors = [a.strip() for a in args.allowed_authors.split(",") if a.strip()]
        try:
            action, number = sync_rolling_issue(
                repo=args.repo,
                report=report,
                body=markdown,
                dry_run=args.dry_run,
                allowed_authors=allowed_authors,
            )
        except (RuntimeError, KeyError, TypeError, ValueError) as exc:
            print(f"::error::flake_watchdog issue sync failed: {exc}", file=sys.stderr)
            return 2
        prefix = "[dry run] " if args.dry_run else ""
        target = f" #{number}" if number is not None else ""
        print(f"{prefix}rolling issue action: {action}{target}")
        if args.dry_run:
            print()
            print(markdown)
    else:
        print(markdown)

    return 0
