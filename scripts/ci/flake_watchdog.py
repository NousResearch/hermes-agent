#!/usr/bin/env python3
"""Aggregate CI test reports, compute per-test flake rates, and update the rolling watchdog issue.

Collects Playwright JSON reports (``desktop-core-e2e``) and pytest JUnit XML reports
(``python``) either from local paths/directories or from recent GitHub Actions runs
(``main``, canary, and release runs), computes per-test flake rates, checks
``scripts/ci/quarantined_tests.json`` for expired SLAs or healthy quarantined tests ready
to graduate, and manages one rolling GitHub maintenance issue.

Usage:
    # Local / dry-run against downloaded or synthetic report files:
    python3 scripts/ci/flake_watchdog.py --reports-dir ./reports --dry-run

    # Scheduled CI mode (collects recent GitHub Actions flake-report-* artifacts):
    python3 scripts/ci/flake_watchdog.py --from-github --repo NousResearch/hermes-agent [--dry-run]

Uses stdlib only; GitHub API credentials stay in ``GH_TOKEN`` / ``GITHUB_TOKEN`` (never argv).
Exit codes: 0 = completed (including dry run), 2 = GitHub API / CLI call failed.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any, Literal

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from scripts.ci.test_quarantine import (
    DEFAULT_MANIFEST,
    DESKTOP_CORE_PREFIX,
    MAX_TTL_DAYS,
    QuarantineEntry,
    load_entries,
    match_python_nodeid,
    playwright_entry_pattern,
)

API_BASE = "https://api.github.com"
ARTIFACT_PREFIX = "flake-report-"
ISSUE_TITLE_PREFIX = "[flake-watchdog]"
ISSUE_TITLE = f"{ISSUE_TITLE_PREFIX} CI test flake & quarantine SLA report"
DEFAULT_WORKFLOWS = ("ci.yaml", "stable-release.yml")
DEFAULT_THRESHOLD = 0.02
DEFAULT_MIN_RUNS = 5
DEFAULT_DAYS = 14
DEFAULT_MAX_RUNS = 30

_RETRY_STATUSES = {403, 429, 500, 502, 503, 504}
_MAX_ATTEMPTS = 4
_MAX_RETRY_WAIT_S = 60.0
_MAX_ARTIFACT_BYTES = 25 * 1024 * 1024
_MAX_MEMBER_BYTES = 15 * 1024 * 1024
_MAX_BODY_CHARS = 55_000
_GH_TIMEOUT_S = 120

Outcome = Literal["passed", "failed", "flaky"]


@dataclass(frozen=True)
class TestObservation:
    """One test execution outcome observed within a single CI run."""

    suite: str
    test_id: str
    run_id: str
    outcome: Outcome
    timestamp: str = ""
    head_sha: str = ""


@dataclass(frozen=True)
class TestFlakeStats:
    """Aggregated pass/fail/flake statistics for one test across runs."""

    suite: str
    test_id: str
    runs: int
    passed: int
    flaky: int
    failed: int
    flake_events: int
    flake_rate: float
    trailing_regression: bool
    quarantined: bool


@dataclass(frozen=True)
class FlakeReport:
    """Complete flake telemetry and quarantine SLA evaluation."""

    generated_at: datetime
    as_of: date
    threshold: float
    min_runs: int
    runs_analyzed: int
    observations_count: int
    newly_flaky: tuple[TestFlakeStats, ...]
    persistent_failures: tuple[TestFlakeStats, ...]
    expired_quarantines: tuple[tuple[QuarantineEntry, TestFlakeStats | None], ...]
    healthy_quarantines: tuple[tuple[QuarantineEntry, TestFlakeStats], ...]
    active_quarantines: tuple[tuple[QuarantineEntry, TestFlakeStats | None], ...]

    @property
    def needs_attention(self) -> bool:
        return bool(self.newly_flaky or self.expired_quarantines or self.healthy_quarantines)


# ── Report parsers ──────────────────────────────────────────────────────────


def _normalize_desktop_file(raw_file: str) -> str:
    clean = raw_file.replace("\\", "/").lstrip("./")
    if clean.startswith(DESKTOP_CORE_PREFIX):
        return clean
    if clean.startswith("e2e/core/"):
        return f"apps/desktop/{clean}"
    return f"{DESKTOP_CORE_PREFIX}{clean}"


def _classify_playwright_test(test_obj: dict[str, Any]) -> Outcome | None:
    expected = str(test_obj.get("expectedStatus") or "")
    status = str(test_obj.get("status") or "")
    if expected == "skipped" or status == "skipped":
        return None
    if status == "flaky":
        return "flaky"
    if status == "expected":
        return "passed"
    if status == "unexpected":
        return "failed"

    # Fallback when only per-attempt ``results`` are present.
    results = [r for r in (test_obj.get("results") or []) if isinstance(r, dict)]
    statuses = [str(r.get("status") or "") for r in results]
    non_skipped = [s for s in statuses if s and s != "skipped"]
    if not non_skipped:
        return None
    has_pass = any(s == "passed" for s in non_skipped)
    has_fail = any(s in ("failed", "timedOut", "interrupted") for s in non_skipped)
    if has_pass and has_fail:
        return "flaky"
    return "passed" if has_pass else "failed"


def _walk_playwright_suite(
    suite_obj: dict[str, Any],
    *,
    ancestors: tuple[str, ...],
    inherited_file: str,
    run_id: str,
    suite_name: str,
    timestamp: str,
    head_sha: str,
    out: list[TestObservation],
) -> None:
    file_attr = str(suite_obj.get("file") or inherited_file or "")
    title = str(suite_obj.get("title") or "").strip()
    is_file_title = bool(title) and (
        title == file_attr or title == Path(file_attr).name or title.endswith(".spec.ts")
    )
    next_ancestors = ancestors if (not title or is_file_title) else (*ancestors, title)

    for spec in suite_obj.get("specs") or []:
        if not isinstance(spec, dict):
            continue
        spec_file = str(spec.get("file") or file_attr)
        spec_title = str(spec.get("title") or "").strip()
        if not spec_file or not spec_title:
            continue
        full_title = " › ".join((*next_ancestors, spec_title))
        test_id = f"{_normalize_desktop_file(spec_file)}::{full_title}"
        for test_obj in spec.get("tests") or []:
            if not isinstance(test_obj, dict):
                continue
            outcome = _classify_playwright_test(test_obj)
            if outcome is not None:
                out.append(
                    TestObservation(
                        suite=suite_name,
                        test_id=test_id,
                        run_id=run_id,
                        outcome=outcome,
                        timestamp=timestamp,
                        head_sha=head_sha,
                    )
                )

    for child in suite_obj.get("suites") or []:
        if isinstance(child, dict):
            _walk_playwright_suite(
                child,
                ancestors=next_ancestors,
                inherited_file=file_attr,
                run_id=run_id,
                suite_name=suite_name,
                timestamp=timestamp,
                head_sha=head_sha,
                out=out,
            )


def parse_playwright_json(
    data: object,
    *,
    run_id: str,
    suite: str = "desktop-core-e2e",
    timestamp: str = "",
    head_sha: str = "",
) -> list[TestObservation]:
    """Extract per-test outcomes from a Playwright JSON reporter payload."""
    if not isinstance(data, dict) or not isinstance(data.get("suites"), list):
        return []
    out: list[TestObservation] = []
    for root_suite in data["suites"]:
        if isinstance(root_suite, dict):
            _walk_playwright_suite(
                root_suite,
                ancestors=(),
                inherited_file="",
                run_id=run_id,
                suite_name=suite,
                timestamp=timestamp,
                head_sha=head_sha,
                out=out,
            )
    return out


def _junit_properties(elem: ET.Element) -> dict[str, str]:
    props: dict[str, str] = {}
    container = elem.find("properties")
    if container is None:
        return props
    for prop in container.findall("property"):
        name = prop.attrib.get("name", "").strip()
        if name:
            props[name] = prop.attrib.get("value", "")
    return props


def _junit_testcase_nodeid(elem: ET.Element, props: dict[str, str]) -> str | None:
    if props.get("nodeid"):
        return props["nodeid"].replace("\\", "/").strip()
    name = (elem.attrib.get("name") or "").strip()
    if not name:
        return None
    classname = (elem.attrib.get("classname") or "").strip()
    file_attr = (elem.attrib.get("file") or "").replace("\\", "/").strip()

    if file_attr:
        mod_prefix = file_attr.removesuffix(".py").replace("/", ".")
        cls_parts: list[str] = []
        if classname and classname != mod_prefix:
            if classname.startswith(mod_prefix + "."):
                suffix = classname[len(mod_prefix) + 1 :]
                cls_parts = [part for part in suffix.split(".") if part]
            else:
                cls_parts = [part for part in classname.split(".") if part and part[0].isupper()]
        return "::".join([file_attr, *cls_parts, name])

    if not classname:
        return None
    parts = [part for part in classname.split(".") if part]
    if not parts:
        return None

    # Split module path from optional TestClass(.NestedClass) suffix.
    split_idx = len(parts)
    for idx, part in enumerate(parts):
        if part.startswith("test_") or part.endswith("_test"):
            split_idx = idx + 1
            break
    else:
        for idx, part in enumerate(parts):
            if part[0].isupper():
                split_idx = idx
                break
    mod_parts = parts[:split_idx]
    cls_parts = parts[split_idx:]
    if not mod_parts:
        return None
    file_path = "/".join(mod_parts) + ".py"
    return "::".join([file_path, *cls_parts, name])


def _classify_junit_case(elem: ET.Element, props: dict[str, str]) -> Outcome | None:
    has_failure = elem.find("failure") is not None or elem.find("error") is not None
    has_flaky = (
        elem.find("flakyFailure") is not None
        or elem.find("flakyError") is not None
        or elem.attrib.get("status", "").lower() == "flaky"
        or props.get("flaky", "").lower() in ("1", "true", "yes")
    )
    has_skipped = elem.find("skipped") is not None
    if has_skipped and not has_failure and not has_flaky:
        return None
    if has_flaky and not has_failure:
        return "flaky"
    if has_failure:
        return "failed"
    return "passed"


def parse_junit_xml(
    xml_text: str,
    *,
    run_id: str,
    suite: str = "python",
    timestamp: str = "",
    head_sha: str = "",
) -> list[TestObservation]:
    """Extract per-test outcomes from a pytest JUnit XML document."""
    if not xml_text.strip():
        return []
    upper = xml_text.upper()
    if "<!DOCTYPE" in upper or "<!ENTITY" in upper:
        return []
    try:
        root = ET.fromstring(xml_text)  # noqa: S314 -- stdlib-only CI watchdog parsing our own pytest JUnit XML (DOCTYPE/ENTITY rejected above)
    except ET.ParseError:
        return []

    out: list[TestObservation] = []
    for elem in root.iter("testcase"):
        props = _junit_properties(elem)
        outcome = _classify_junit_case(elem, props)
        if outcome is None:
            continue
        nodeid = _junit_testcase_nodeid(elem, props)
        if not nodeid:
            continue
        out.append(
            TestObservation(
                suite=suite,
                test_id=nodeid,
                run_id=run_id,
                outcome=outcome,
                timestamp=timestamp,
                head_sha=head_sha,
            )
        )
    return out


def _infer_run_id(path: Path, root: Path) -> str:
    rel = path.relative_to(root)
    if len(rel.parts) >= 2:
        return rel.parts[0]
    return path.stem


def load_reports_from_paths(
    *,
    reports_dir: Path | None = None,
    playwright_files: Sequence[Path] = (),
    junit_files: Sequence[Path] = (),
) -> list[TestObservation]:
    """Load Playwright JSON and pytest JUnit XML reports from local files/directories."""
    observations: list[TestObservation] = []
    pw_targets: list[tuple[Path, str]] = [(p, p.stem) for p in playwright_files]
    junit_targets: list[tuple[Path, str]] = [(p, p.stem) for p in junit_files]

    if reports_dir is not None and reports_dir.is_dir():
        for path in sorted(reports_dir.rglob("*")):
            if not path.is_file():
                continue
            run_id = _infer_run_id(path, reports_dir)
            if path.suffix.lower() == ".json":
                pw_targets.append((path, run_id))
            elif path.suffix.lower() == ".xml":
                junit_targets.append((path, run_id))

    for path, run_id in pw_targets:
        try:
            payload = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, json.JSONDecodeError):
            continue
        observations.extend(parse_playwright_json(payload, run_id=run_id))

    for path, run_id in junit_targets:
        try:
            text = path.read_text(encoding="utf-8-sig", errors="replace")
        except OSError:
            continue
        observations.extend(parse_junit_xml(text, run_id=run_id))

    return observations


# ── Flake-rate aggregation ──────────────────────────────────────────────────


def _playwright_grep_target(test_id: str) -> str:
    """Convert canonical ``apps/desktop/e2e/core/f.spec.ts::A › B`` into Playwright grep text."""
    file_part, _, selector = test_id.partition("::")
    rel_file = file_part.removeprefix(DESKTOP_CORE_PREFIX)
    if not selector:
        return rel_file
    title_text = re.sub(r"\s*›\s*|::", " ", selector).strip()
    return f"{rel_file} {title_text}"


def _entry_matches_test(entry: QuarantineEntry, suite: str, test_id: str) -> bool:
    if entry.suite != suite:
        return False
    if suite == "python":
        return match_python_nodeid(test_id, entry.test_id)
    if suite == "desktop-core-e2e":
        pattern = playwright_entry_pattern(entry)
        return re.search(pattern, _playwright_grep_target(test_id)) is not None
    return entry.test_id == test_id


def _collapse_run_outcomes(outcomes: list[Outcome]) -> Outcome:
    if "flaky" in outcomes or ("passed" in outcomes and "failed" in outcomes):
        return "flaky"
    return "failed" if "failed" in outcomes else "passed"


def _compute_stats_for_test(
    suite: str,
    test_id: str,
    per_run: dict[str, tuple[str, str, list[Outcome]]],
    *,
    quarantined: bool,
) -> TestFlakeStats:
    ordered = sorted(per_run.items(), key=lambda item: (item[1][0], item[0]))
    outcomes: list[Outcome] = []
    by_sha: dict[str, set[Outcome]] = {}
    for _run_id, (_ts, sha, raw_outcomes) in ordered:
        collapsed = _collapse_run_outcomes(raw_outcomes)
        outcomes.append(collapsed)
        if sha:
            by_sha.setdefault(sha, set()).add(collapsed)

    runs = len(outcomes)
    passed = sum(1 for o in outcomes if o == "passed")
    flaky = sum(1 for o in outcomes if o == "flaky")
    failed = sum(1 for o in outcomes if o == "failed")
    same_sha_mixed = any("passed" in vals and "failed" in vals for vals in by_sha.values())

    # Trailing consecutive failures with zero retry-flakes and no pass/fail on the same SHA
    # indicate a deterministic regression rather than an intermittent flake.
    trailing_regression = (
        flaky == 0
        and failed >= 2
        and not same_sha_mixed
        and all(o == "failed" for o in outcomes[-failed:])
    )
    intermittent_failures = (
        failed if (passed > 0 or flaky > 0 or same_sha_mixed) and not trailing_regression else 0
    )
    flake_events = flaky + intermittent_failures
    flake_rate = (flake_events / runs) if runs else 0.0

    return TestFlakeStats(
        suite=suite,
        test_id=test_id,
        runs=runs,
        passed=passed,
        flaky=flaky,
        failed=failed,
        flake_events=flake_events,
        flake_rate=flake_rate,
        trailing_regression=trailing_regression,
        quarantined=quarantined,
    )


def _stats_for_entry(
    entry: QuarantineEntry,
    stats_list: Sequence[TestFlakeStats],
) -> TestFlakeStats | None:
    matched = [s for s in stats_list if _entry_matches_test(entry, s.suite, s.test_id)]
    if not matched:
        return None
    if len(matched) == 1:
        return matched[0]
    runs = sum(s.runs for s in matched)
    passed = sum(s.passed for s in matched)
    flaky = sum(s.flaky for s in matched)
    failed = sum(s.failed for s in matched)
    flake_events = sum(s.flake_events for s in matched)
    return TestFlakeStats(
        suite=entry.suite,
        test_id=entry.test_id,
        runs=runs,
        passed=passed,
        flaky=flaky,
        failed=failed,
        flake_events=flake_events,
        flake_rate=(flake_events / runs) if runs else 0.0,
        trailing_regression=any(s.trailing_regression for s in matched),
        quarantined=True,
    )


def aggregate_observations(
    observations: Sequence[TestObservation],
    *,
    quarantined_entries: Sequence[QuarantineEntry],
    today: date | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    min_runs: int = DEFAULT_MIN_RUNS,
    generated_at: datetime | None = None,
) -> FlakeReport:
    """Compute per-test flake rates and cross-reference against the quarantine manifest."""
    now = generated_at if generated_at is not None else datetime.now(UTC)
    check_date = today if today is not None else now.date()

    grouped: dict[tuple[str, str], dict[str, tuple[str, str, list[Outcome]]]] = {}
    seen_runs: set[str] = set()
    for obs in observations:
        seen_runs.add(obs.run_id)
        per_run = grouped.setdefault((obs.suite, obs.test_id), {})
        if obs.run_id not in per_run:
            per_run[obs.run_id] = (obs.timestamp, obs.head_sha, [obs.outcome])
        else:
            ts, sha, items = per_run[obs.run_id]
            items.append(obs.outcome)
            per_run[obs.run_id] = (ts or obs.timestamp, sha or obs.head_sha, items)

    all_stats: list[TestFlakeStats] = []
    for (suite, test_id), per_run in sorted(grouped.items()):
        is_quarantined = any(
            _entry_matches_test(entry, suite, test_id) for entry in quarantined_entries
        )
        all_stats.append(
            _compute_stats_for_test(suite, test_id, per_run, quarantined=is_quarantined)
        )

    newly_flaky = tuple(
        sorted(
            (
                s
                for s in all_stats
                if not s.quarantined
                and s.flake_rate > threshold
                and (s.runs >= min_runs or s.flaky >= 1)
            ),
            key=lambda s: (-s.flake_rate, -s.flake_events, s.suite, s.test_id),
        )
    )
    persistent_failures = tuple(
        sorted(
            (
                s
                for s in all_stats
                if not s.quarantined
                and (s.trailing_regression or (s.passed == 0 and s.flaky == 0 and s.failed >= 2))
            ),
            key=lambda s: (-s.failed, s.suite, s.test_id),
        )
    )

    ordered_entries = sorted(
        quarantined_entries, key=lambda e: (e.expires_at, e.suite, e.test_id)
    )
    active_pairs = tuple((entry, _stats_for_entry(entry, all_stats)) for entry in ordered_entries)
    expired_pairs = tuple((entry, st) for entry, st in active_pairs if entry.is_expired(check_date))
    healthy_pairs = tuple(
        (entry, st)
        for entry, st in active_pairs
        if not entry.is_expired(check_date)
        and st is not None
        and st.runs >= min_runs
        and st.flake_events == 0
        and st.failed == 0
    )

    return FlakeReport(
        generated_at=now,
        as_of=check_date,
        threshold=threshold,
        min_runs=min_runs,
        runs_analyzed=len(seen_runs),
        observations_count=len(observations),
        newly_flaky=newly_flaky,
        persistent_failures=persistent_failures,
        expired_quarantines=expired_pairs,
        healthy_quarantines=healthy_pairs,
        active_quarantines=active_pairs,
    )


# ── Markdown report rendering ───────────────────────────────────────────────


def _fmt_pct(rate: float) -> str:
    return f"{rate * 100:.1f}%"


def _fmt_stats_cell(stats: TestFlakeStats | None) -> str:
    if stats is None:
        return "_no recent data_"
    return (
        f"{_fmt_pct(stats.flake_rate)} "
        f"({stats.passed} pass / {stats.flaky} flaky / {stats.failed} fail of {stats.runs})"
    )


def render_markdown(
    report: FlakeReport,
    *,
    repo: str = "",
    run_url: str = "",
    max_rows: int = 30,
) -> str:
    """Render the flake telemetry & quarantine SLA dashboard as GitHub-flavored Markdown."""
    stamp = report.generated_at.strftime("%Y-%m-%d %H:%M UTC")
    today = report.as_of
    lines = [
        "## CI Test Flake & Quarantine SLA Report",
        "",
        f"- **Updated:** {stamp}",
        f"- **Runs analyzed:** {report.runs_analyzed} ({report.observations_count} test observations)",
        f"- **Flake threshold:** > {_fmt_pct(report.threshold)} (min {report.min_runs} runs, or any within-run retry flake)",
        f"- **Active quarantines:** {len(report.active_quarantines)} (max SLA: {MAX_TTL_DAYS} days)",
    ]
    if repo:
        lines.append(f"- **Repository:** `{repo}`")
    if run_url:
        lines.append(f"- **Watchdog run:** {run_url}")
    lines.append("")

    if report.expired_quarantines:
        lines += [
            f"### Expired Quarantines ({len(report.expired_quarantines)}) — SLA Breached",
            "",
            "| Suite | Test | Owner | Issue | Expired | Recent telemetry |",
            "|---|---|---|---|---|---|",
        ]
        for entry, st in report.expired_quarantines[:max_rows]:
            overdue = (today - entry.expires_at).days
            lines.append(
                f"| `{entry.suite}` | `{entry.test_id}` | {entry.owner} | {entry.issue} | "
                f"{entry.expires_at.isoformat()} ({overdue}d overdue) | {_fmt_stats_cell(st)} |"
            )
        lines.append("")

    if report.newly_flaky:
        lines += [
            f"### Newly Flaky Tests Above {_fmt_pct(report.threshold)} ({len(report.newly_flaky)})",
            "",
            "| Suite | Test | Flake rate | Flaky | Failed | Passed | Runs |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for st in report.newly_flaky[:max_rows]:
            lines.append(
                f"| `{st.suite}` | `{st.test_id}` | **{_fmt_pct(st.flake_rate)}** | "
                f"{st.flaky} | {st.failed} | {st.passed} | {st.runs} |"
            )
        if len(report.newly_flaky) > max_rows:
            lines.append(f"\n_Showing top {max_rows} of {len(report.newly_flaky)} flaky tests._")
        lines.append("")

    if report.healthy_quarantines:
        lines += [
            f"### Quarantined Tests Ready to Unquarantine ({len(report.healthy_quarantines)})",
            "",
            "These quarantined tests had zero flakes/failures across recent runs and can return to blocking:",
            "",
            "| Suite | Test | Owner | Issue | Recent runs |",
            "|---|---|---|---|---|",
        ]
        for entry, st in report.healthy_quarantines[:max_rows]:
            lines.append(
                f"| `{entry.suite}` | `{entry.test_id}` | {entry.owner} | {entry.issue} | "
                f"{st.passed}/{st.runs} green |"
            )
        lines.append("")

    if report.active_quarantines:
        lines += [
            f"### Active Quarantines ({len(report.active_quarantines)})",
            "",
            "| Suite | Test | Owner | Issue | Expires | Telemetry |",
            "|---|---|---|---|---|---|",
        ]
        for entry, st in report.active_quarantines[:max_rows]:
            days_left = entry.days_remaining(today)
            exp_label = (
                f"{entry.expires_at.isoformat()} ({days_left}d left)"
                if days_left >= 0
                else f"**{entry.expires_at.isoformat()} ({-days_left}d overdue)**"
            )
            lines.append(
                f"| `{entry.suite}` | `{entry.test_id}` | {entry.owner} | {entry.issue} | "
                f"{exp_label} | {_fmt_stats_cell(st)} |"
            )
        lines.append("")

    if report.persistent_failures:
        lines += [
            f"### Persistent / Regressed Failures ({len(report.persistent_failures)})",
            "",
            "Consecutive trailing failures without recovery (likely deterministic regressions, not flakes):",
            "",
            "| Suite | Test | Failed | Passed | Runs |",
            "|---|---|---:|---:|---:|",
        ]
        for st in report.persistent_failures[:max_rows]:
            lines.append(
                f"| `{st.suite}` | `{st.test_id}` | {st.failed} | {st.passed} | {st.runs} |"
            )
        lines.append("")

    if not report.needs_attention and not report.persistent_failures:
        lines += [
            "All observed tests are below the flake threshold and no quarantine SLAs are breached.",
            "",
        ]

    lines += [
        "---",
        "Manage quarantined tests in `scripts/ci/quarantined_tests.json` (max TTL "
        f"{MAX_TTL_DAYS} days; validate locally with `just check-quarantine`). "
        "This single rolling issue is maintained automatically by `.github/workflows/flake-watchdog.yml`.",
    ]
    body = "\n".join(lines) + "\n"
    if len(body) > _MAX_BODY_CHARS:
        body = body[:_MAX_BODY_CHARS] + "\n\n_(truncated; see workflow run summary for full report)_\n"
    return body


# ── GitHub Actions artifact collection ──────────────────────────────────────


def _retry_wait_s(headers: Any, attempt: int) -> float:
    retry_after = (headers.get("Retry-After") or "").strip() if headers else ""
    if retry_after.isascii() and retry_after.isdecimal():
        return min(float(retry_after), _MAX_RETRY_WAIT_S)
    reset = (headers.get("X-RateLimit-Reset") or "").strip() if headers else ""
    remaining = (headers.get("X-RateLimit-Remaining") or "").strip() if headers else ""
    if remaining == "0" and reset.isascii() and reset.isdecimal():
        return min(max(float(reset) - time.time(), 1.0), _MAX_RETRY_WAIT_S)
    return min(2.0**attempt * 2.0, _MAX_RETRY_WAIT_S)


def _urlopen_bytes(req: urllib.request.Request, *, timeout: float = 30.0) -> bytes:
    last_err: Exception | None = None
    for attempt in range(1, _MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read(_MAX_ARTIFACT_BYTES + 1)
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code not in _RETRY_STATUSES or attempt == _MAX_ATTEMPTS:
                break
            time.sleep(_retry_wait_s(exc.headers, attempt))
        except urllib.error.URLError as exc:
            last_err = exc
            if attempt == _MAX_ATTEMPTS:
                break
            time.sleep(_retry_wait_s(None, attempt))
    raise RuntimeError(f"GitHub API request failed for {req.full_url}: {last_err}")


def _api_get_json(path: str, token: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    url = f"{API_BASE}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    req = urllib.request.Request(
        url,
        headers={
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "hermes-flake-watchdog",
        },
    )
    raw = _urlopen_bytes(req)
    parsed = json.loads(raw.decode("utf-8-sig"))
    return parsed if isinstance(parsed, dict) else {}


def _download_artifact_zip(download_url: str, token: str) -> bytes:
    req = urllib.request.Request(
        download_url,
        headers={
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "hermes-flake-watchdog",
        },
    )
    # Never leak the GitHub token across the signed blob redirect.
    req.add_unredirected_header("Authorization", f"Bearer {token}")
    blob = _urlopen_bytes(req, timeout=60.0)
    if len(blob) > _MAX_ARTIFACT_BYTES:
        raise RuntimeError(f"artifact exceeded {_MAX_ARTIFACT_BYTES} byte limit")
    return blob


def parse_artifact_zip(
    blob: bytes,
    *,
    run_id: str,
    timestamp: str = "",
    head_sha: str = "",
) -> list[TestObservation]:
    """Extract Playwright JSON and JUnit XML observations from an Actions artifact zip."""
    observations: list[TestObservation] = []
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as zf:
            for info in zf.infolist():
                if info.is_dir() or info.file_size > _MAX_MEMBER_BYTES:
                    continue
                lower = info.filename.lower()
                if lower.endswith(".json"):
                    raw = zf.read(info)
                    try:
                        payload = json.loads(raw.decode("utf-8-sig"))
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        continue
                    observations.extend(
                        parse_playwright_json(
                            payload, run_id=run_id, timestamp=timestamp, head_sha=head_sha
                        )
                    )
                elif lower.endswith(".xml"):
                    raw = zf.read(info)
                    observations.extend(
                        parse_junit_xml(
                            raw.decode("utf-8-sig", errors="replace"),
                            run_id=run_id,
                            timestamp=timestamp,
                            head_sha=head_sha,
                        )
                    )
    except zipfile.BadZipFile:
        return []
    return observations


def _run_in_scope(run: dict[str, Any], *, branch: str, cutoff_iso: str) -> bool:
    if run.get("status") != "completed":
        return False
    if run.get("conclusion") == "cancelled":
        return False
    created = str(run.get("created_at") or "")
    if created and created < cutoff_iso:
        return False
    event = str(run.get("event") or "")
    if event in ("pull_request", "pull_request_target"):
        return False
    head_branch = str(run.get("head_branch") or "")
    return not branch or head_branch == branch


def collect_github_observations(
    *,
    repo: str,
    token: str,
    workflows: Sequence[str] = DEFAULT_WORKFLOWS,
    branch: str = "main",
    days: int = DEFAULT_DAYS,
    max_runs_per_workflow: int = DEFAULT_MAX_RUNS,
    now: datetime | None = None,
    api_get: Callable[[str, str, dict[str, Any] | None], dict[str, Any]] = _api_get_json,
    download_zip: Callable[[str, str], bytes] = _download_artifact_zip,
) -> list[TestObservation]:
    """Collect ``flake-report-*`` artifacts across recent main/canary/release runs."""
    ref_now = now if now is not None else datetime.now(UTC)
    cutoff_iso = (ref_now - timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    observations: list[TestObservation] = []
    seen_run_ids: set[str] = set()

    for workflow in workflows:
        payload = api_get(
            f"/repos/{repo}/actions/workflows/{urllib.parse.quote(workflow, safe='')}/runs",
            token,
            {"per_page": 100, "status": "completed"},
        )
        runs = [
            r
            for r in (payload.get("workflow_runs") or [])
            if isinstance(r, dict) and _run_in_scope(r, branch=branch, cutoff_iso=cutoff_iso)
        ][:max_runs_per_workflow]

        for run in runs:
            run_id = str(run.get("id") or "")
            if not run_id or run_id in seen_run_ids:
                continue
            seen_run_ids.add(run_id)
            timestamp = str(run.get("created_at") or "")
            head_sha = str(run.get("head_sha") or "")

            arts_payload = api_get(
                f"/repos/{repo}/actions/runs/{run_id}/artifacts",
                token,
                {"per_page": 100},
            )
            for art in arts_payload.get("artifacts") or []:
                if not isinstance(art, dict) or art.get("expired"):
                    continue
                name = str(art.get("name") or "")
                download_url = str(art.get("archive_download_url") or "")
                if not name.startswith(ARTIFACT_PREFIX) or not download_url:
                    continue
                try:
                    blob = download_zip(download_url, token)
                except RuntimeError as exc:
                    print(f"::warning::skipping artifact {name} (run {run_id}): {exc}", file=sys.stderr)
                    continue
                observations.extend(
                    parse_artifact_zip(blob, run_id=run_id, timestamp=timestamp, head_sha=head_sha)
                )

    return observations


# ── Rolling GitHub maintenance issue ────────────────────────────────────────


def find_rolling_issue(issues: Sequence[dict[str, Any]]) -> int | None:
    """Newest open non-PR issue whose title starts with ``ISSUE_TITLE_PREFIX``."""
    matching = [
        issue
        for issue in issues
        if isinstance(issue, dict)
        and "pull_request" not in issue
        and str(issue.get("title") or "").startswith(ISSUE_TITLE_PREFIX)
        and isinstance(issue.get("number"), int)
    ]
    if not matching:
        return None
    matching.sort(key=lambda item: str(item.get("created_at") or ""), reverse=True)
    return int(matching[0]["number"])


def plan_issue_action(
    open_issues: Sequence[dict[str, Any]],
    report: FlakeReport,
) -> tuple[Literal["create", "update", "close", "noop"], int | None]:
    """Decide whether to create, update, close, or skip the single rolling issue."""
    existing = find_rolling_issue(open_issues)
    if report.needs_attention:
        return ("update", existing) if existing is not None else ("create", None)
    if existing is not None:
        return ("close", existing)
    return ("noop", None)


def _gh_api(*args: str, body: dict[str, Any] | None = None) -> Any:
    cmd = [os.environ.get("FLAKE_WATCHDOG_GH", "gh"), "api", *args]
    if body is not None:
        cmd += ["--input", "-"]
    proc = subprocess.run(
        cmd,
        input=json.dumps(body).encode("utf-8") if body is not None else None,
        capture_output=True,
        timeout=_GH_TIMEOUT_S,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stderr.decode("utf-8", errors="replace").strip()[:300])
    return json.loads(proc.stdout.decode("utf-8-sig")) if proc.stdout.strip() else None


def sync_rolling_issue(
    *,
    repo: str,
    report: FlakeReport,
    body: str,
    dry_run: bool = False,
    gh_api: Callable[..., Any] = _gh_api,
) -> tuple[str, int | None]:
    """Create, update in-place, or close the single rolling ``[flake-watchdog]`` issue."""
    open_issues = gh_api(f"repos/{repo}/issues?state=open&per_page=100") or []
    action, number = plan_issue_action(open_issues, report)
    if dry_run or action == "noop":
        return action, number
    if action == "create":
        created = gh_api(
            f"repos/{repo}/issues",
            "-X",
            "POST",
            body={"title": ISSUE_TITLE, "body": body},
        )
        return action, int(created["number"]) if isinstance(created, dict) and "number" in created else None
    if action == "update":
        assert number is not None
        gh_api(
            f"repos/{repo}/issues/{number}",
            "-X",
            "PATCH",
            body={"title": ISSUE_TITLE, "body": body},
        )
        return action, number
    assert number is not None
    gh_api(
        f"repos/{repo}/issues/{number}",
        "-X",
        "PATCH",
        body={"title": ISSUE_TITLE, "body": body, "state": "closed"},
    )
    return action, number


# ── CLI ─────────────────────────────────────────────────────────────────────


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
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
    parser.add_argument("--today", default=None, help="Override UTC date (YYYY-MM-DD)")
    parser.add_argument("--run-url", default="", help="Optional watchdog workflow run URL")
    parser.add_argument("--summary-out", type=Path, default=None, help="Append Markdown report here")
    parser.add_argument("--json-out", type=Path, default=None, help="Write structured JSON report here")
    parser.add_argument("--update-issue", action="store_true", help="Create/update/close the rolling GitHub issue")
    parser.add_argument("--dry-run", action="store_true", help="Print planned report/issue action without writing to GitHub")
    return parser


def _report_to_dict(report: FlakeReport) -> dict[str, Any]:
    def _stat(s: TestFlakeStats) -> dict[str, Any]:
        return {
            "suite": s.suite,
            "test_id": s.test_id,
            "runs": s.runs,
            "passed": s.passed,
            "flaky": s.flaky,
            "failed": s.failed,
            "flake_events": s.flake_events,
            "flake_rate": round(s.flake_rate, 6),
            "trailing_regression": s.trailing_regression,
            "quarantined": s.quarantined,
        }

    def _entry(e: QuarantineEntry, st: TestFlakeStats | None) -> dict[str, Any]:
        return {
            "suite": e.suite,
            "test_id": e.test_id,
            "owner": e.owner,
            "issue": e.issue,
            "expires_at": e.expires_at.isoformat(),
            "stats": _stat(st) if st is not None else None,
        }

    return {
        "generated_at": report.generated_at.isoformat(),
        "as_of": report.as_of.isoformat(),
        "threshold": report.threshold,
        "min_runs": report.min_runs,
        "runs_analyzed": report.runs_analyzed,
        "observations_count": report.observations_count,
        "needs_attention": report.needs_attention,
        "newly_flaky": [_stat(s) for s in report.newly_flaky],
        "persistent_failures": [_stat(s) for s in report.persistent_failures],
        "expired_quarantines": [_entry(e, st) for e, st in report.expired_quarantines],
        "healthy_quarantines": [_entry(e, st) for e, st in report.healthy_quarantines],
        "active_quarantines": [_entry(e, st) for e, st in report.active_quarantines],
    }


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
    observations = load_reports_from_paths(
        reports_dir=args.reports_dir,
        playwright_files=args.playwright_json,
        junit_files=args.junit_xml,
    )

    if args.from_github:
        if not args.repo:
            parser.error("--from-github requires --repo or GITHUB_REPOSITORY")
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN") or ""
        if not token:
            print("::error::flake_watchdog: GH_TOKEN or GITHUB_TOKEN is required for --from-github", file=sys.stderr)
            return 2
        workflows = [w.strip() for w in args.workflows.split(",") if w.strip()]
        try:
            observations.extend(
                collect_github_observations(
                    repo=args.repo,
                    token=token,
                    workflows=workflows,
                    branch=args.branch,
                    days=args.days,
                    max_runs_per_workflow=args.max_runs,
                    now=now,
                )
            )
        except RuntimeError as exc:
            print(f"::error::flake_watchdog: {exc}", file=sys.stderr)
            return 2

    report = aggregate_observations(
        observations,
        quarantined_entries=entries,
        today=today,
        threshold=args.threshold,
        min_runs=args.min_runs,
        generated_at=now,
    )
    markdown = render_markdown(report, repo=args.repo, run_url=args.run_url)

    if args.summary_out is not None:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.summary_out, "a", encoding="utf-8") as fh:
            fh.write(markdown)
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(_report_to_dict(report), indent=2) + "\n", encoding="utf-8")

    if args.update_issue:
        if not args.repo:
            parser.error("--update-issue requires --repo or GITHUB_REPOSITORY")
        try:
            action, number = sync_rolling_issue(
                repo=args.repo, report=report, body=markdown, dry_run=args.dry_run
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


if __name__ == "__main__":
    raise SystemExit(main())
