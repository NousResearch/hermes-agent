#!/usr/bin/env python3
"""Report CodeQL alert counts that moved more than code changes explain.

A scan that quietly loses coverage looks like good news: fewer alerts. A query that stops
running, a path exclusion that swallows more than intended, or an extractor that stops
resolving imports all show up as a count that drops (or jumps) between two scans of nearly
the same code. This script compares two scans query by query and flags the large moves.

Two ways to pick the scans:

    # The two newest uploaded analyses of each category on a ref (the weekly scan).
    python scripts/ci/codeql_alert_drift.py --ref refs/heads/main

    # A SARIF file from this run against the newest uploaded analysis of a ref (a pull
    # request that changes the CodeQL setup; canary results are left out of the count).
    python scripts/ci/codeql_alert_drift.py --sarif DIR --category /language:python \
        --baseline-ref refs/heads/main

A move is flagged when a query that ran before did not run now, when one query's count
changes by at least ``--rule-min`` alerts and ``--rule-percent`` percent, or when a
category's total does the same against ``--total-min`` / ``--total-percent``.

Reads the code scanning API through ``gh`` (``GH_TOKEN`` with ``security-events: read``).
Writes a Markdown report to stdout, to ``--report`` and to the job summary.

Exit codes: 0 = nothing flagged, or flagged without ``--fail-on-drift``; 1 = flagged with
``--fail-on-drift``; 2 = the comparison could not be made.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any

CANARY_DIR = ".github/codeql/canaries/"
CANARY_WORKFLOW_PREFIX = ".github/workflows/codeql-canary-"


@dataclass
class Scan:
    label: str
    counts: Counter
    queries: set[str]


class DriftError(RuntimeError):
    pass


def gh_api(path: str, *, sarif: bool = False) -> Any:
    command = [os.environ.get("CODEQL_DRIFT_GH", "gh"), "api", path]
    if sarif:
        command += ["-H", "Accept: application/sarif+json"]
    proc = subprocess.run(command, capture_output=True, stdin=subprocess.DEVNULL, timeout=300, check=False)  # NOSONAR -- list-form argv (no shell); path is a script-internal GitHub API path
    if proc.returncode != 0:
        raise DriftError(f"gh api {path}: {proc.stderr.decode('utf-8', errors='replace').strip()[:300]}")
    return json.loads(proc.stdout)


def _uri(node: dict) -> str:
    return node.get("physicalLocation", {}).get("artifactLocation", {}).get("uri", "")


def _is_canary(result: dict) -> bool:
    """True for a result in a canary file, or one whose every path starts in a canary file."""
    def canary(uri: str) -> bool:
        return uri.startswith((CANARY_DIR, CANARY_WORKFLOW_PREFIX))

    if canary(_uri((result.get("locations") or [{}])[0])):
        return True
    starts = [
        _uri(thread["locations"][0].get("location", {}))
        for flow in result.get("codeFlows", [])
        for thread in flow.get("threadFlows", [])
        if thread.get("locations")
    ]
    return bool(starts) and all(canary(uri) for uri in starts)


def scan_from_sarif(document: dict, label: str, *, drop_canaries: bool = False) -> Scan:
    counts: Counter = Counter()
    queries: set[str] = set()
    for run in document.get("runs", []):
        tool = run.get("tool", {})
        for component in [tool.get("driver", {}), *tool.get("extensions", [])]:
            queries.update(rule["id"] for rule in component.get("rules", []) if "id" in rule)
        for result in run.get("results", []):
            if drop_canaries and _is_canary(result):
                continue
            counts[result.get("ruleId", "?")] += 1
    return Scan(label, counts, queries)


def uploaded_analyses(repo: str, ref: str) -> dict[str, list[dict]]:
    """CodeQL analyses on ``ref`` by category, newest first."""
    listing = gh_api(f"repos/{repo}/code-scanning/analyses?ref={ref}&tool_name=CodeQL&per_page=100")
    by_category: dict[str, list[dict]] = {}
    for analysis in sorted(listing, key=lambda item: item["created_at"], reverse=True):
        by_category.setdefault(analysis.get("category") or "", []).append(analysis)
    return by_category


def uploaded_scan(repo: str, analysis: dict) -> Scan:
    document = gh_api(f"repos/{repo}/code-scanning/analyses/{analysis['id']}", sarif=True)
    label = f"{analysis['commit_sha'][:8]} ({analysis['created_at'][:10]})"
    return scan_from_sarif(document, label)


def _big(before: int, after: int, minimum: int, percent: float) -> bool:
    delta = abs(after - before)
    return delta >= minimum and delta * 100 >= percent * max(before, 1)


def compare(before: Scan, after: Scan, args: argparse.Namespace) -> tuple[list[str], list[tuple]]:
    """(reasons this comparison is flagged, rows of query / before / after for the report)."""
    reasons: list[str] = []
    rows: list[tuple] = []
    stopped = sorted(before.queries - after.queries)
    # Summary and diagnostic queries come and go with the tool version; only alert queries count.
    stopped = [query for query in stopped if before.counts.get(query) or "/summary/" not in query
               and "/diagnostics/" not in query and "/telemetry/" not in query]
    for query in stopped:
        reasons.append(f"`{query}` ran before and did not run now")
    for query in sorted(set(before.counts) | set(after.counts)):
        was, now = before.counts.get(query, 0), after.counts.get(query, 0)
        if was == now:
            continue
        flagged = _big(was, now, args.rule_min, args.rule_percent)
        rows.append((query, was, now, flagged))
        if flagged:
            reasons.append(f"`{query}` went from {was} to {now}")
    total_before, total_after = sum(before.counts.values()), sum(after.counts.values())
    if _big(total_before, total_after, args.total_min, args.total_percent):
        reasons.append(f"total went from {total_before} to {total_after}")
    return reasons, rows


def render(category: str, before: Scan, after: Scan, reasons: list[str], rows: list[tuple]) -> str:
    total_before, total_after = sum(before.counts.values()), sum(after.counts.values())
    lines = [f"### `{category}`", "",
             f"{before.label} → {after.label}: {total_before} → {total_after} alerts, "
             f"{len(before.queries)} → {len(after.queries)} queries.", ""]
    if reasons:
        lines += ["**Flagged:**", *[f"- {reason}" for reason in reasons], ""]
    if rows:
        lines += ["| Query | Before | After | Change |", "|---|---|---|---|"]
        lines += [f"| `{query}` | {was} | {now} | {now - was:+d}{' ⚠' if flagged else ''} |"
                  for query, was, now, flagged in rows]
        lines.append("")
    elif not reasons:
        lines += ["No query's count changed.", ""]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--repo", default=os.environ.get("GITHUB_REPOSITORY", ""))
    parser.add_argument("--ref", help="compare the two newest analyses of each category on this ref")
    parser.add_argument("--sarif", type=Path, help="SARIF file or directory from this run")
    parser.add_argument("--category", help="category of --sarif, e.g. /language:python")
    parser.add_argument("--baseline-ref", help="ref whose newest analysis --sarif is compared with")
    parser.add_argument("--rule-min", type=int, default=5)
    parser.add_argument("--rule-percent", type=float, default=25.0)
    parser.add_argument("--total-min", type=int, default=10)
    parser.add_argument("--total-percent", type=float, default=15.0)
    parser.add_argument("--fail-on-drift", action="store_true")
    parser.add_argument("--report", type=Path, help="also write the Markdown report here")
    args = parser.parse_args(argv)
    if not args.repo or bool(args.ref) == bool(args.sarif) or (args.sarif and not (args.category and args.baseline_ref)):
        parser.error("need --repo and either --ref, or --sarif with --category and --baseline-ref")

    sections: list[str] = []
    flagged = False
    try:
        if args.ref:
            analyses = uploaded_analyses(args.repo, args.ref)
            if not analyses:
                raise DriftError(f"no CodeQL analyses on {args.ref}")
            newest = max((history[0] for history in analyses.values()), key=lambda item: item["created_at"])
            for category in sorted(analyses):
                history = analyses[category]
                if history[0]["commit_sha"] != newest["commit_sha"]:
                    # A category the newest scan did not upload, such as one left by an earlier
                    # setup. A lane that fails is reported by its own job, not here.
                    sections.append(f"### `{category}`\n\nNot part of the newest scan "
                                    f"({newest['commit_sha'][:8]}); skipped.\n")
                    continue
                if len(history) < 2:
                    sections.append(f"### `{category}`\n\nOnly one analysis on this ref; nothing to compare.\n")
                    continue
                before, after = uploaded_scan(args.repo, history[1]), uploaded_scan(args.repo, history[0])
                reasons, rows = compare(before, after, args)
                flagged |= bool(reasons)
                sections.append(render(category, before, after, reasons, rows))
        else:
            files = sorted(args.sarif.rglob("*.sarif")) if args.sarif.is_dir() else [args.sarif]
            if not files:
                raise DriftError(f"no .sarif file under {args.sarif}")
            after = Scan("this run", Counter(), set())
            for file in files:
                part = scan_from_sarif(json.loads(file.read_text(encoding="utf-8-sig")), "", drop_canaries=True)
                after.counts.update(part.counts)
                after.queries.update(part.queries)
            history = uploaded_analyses(args.repo, args.baseline_ref).get(args.category, [])
            if not history:
                raise DriftError(f"no CodeQL analysis of {args.category} on {args.baseline_ref}")
            before = uploaded_scan(args.repo, history[0])
            before.label = f"{args.baseline_ref.removeprefix('refs/heads/')} at {before.label}"
            reasons, rows = compare(before, after, args)
            flagged |= bool(reasons)
            sections.append(render(args.category, before, after, reasons, rows))
    except (DriftError, OSError, ValueError, KeyError) as exc:
        print(f"::warning::CodeQL alert drift: comparison not made: {exc}")
        return 2

    report = "## CodeQL alert drift\n\n" + "\n".join(sections)
    if flagged:
        report += ("\nA flagged move is not always a fault: a large refactor or a deliberate change "
                   "to the CodeQL setup also moves counts. Check that the cause is one of those.\n")
    print(report)
    for target in filter(None, [args.report, os.environ.get("GITHUB_STEP_SUMMARY")]):
        with open(target, "a", encoding="utf-8") as handle:
            handle.write(report + "\n")
    if flagged:
        print("::warning::CodeQL alert counts moved more than expected; see the job summary.")
    return 1 if flagged and args.fail_on_drift else 0


if __name__ == "__main__":
    sys.exit(main())
