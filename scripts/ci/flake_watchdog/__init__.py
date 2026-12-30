"""CI flake telemetry & quarantine SLA watchdog package.

Module layout:
  - ``models``: shared dataclasses and constants (``TestObservation``, ``FlakeReport``, ``CollectionResult``)
  - ``parsers``: Playwright JSON, pytest JUnit XML, and Actions artifact zip readers
  - ``stats``: per-test flake-rate aggregation and quarantine manifest cross-reference
  - ``render``: GitHub-flavored Markdown dashboard and JSON report serialization
  - ``github_api``: paginated Actions artifact collection and bot-owned rolling issue sync
  - ``cli``: argument parsing and top-level orchestration (``python3 -m scripts.ci.flake_watchdog``)
"""

from __future__ import annotations

from scripts.ci.flake_watchdog.cli import main
from scripts.ci.flake_watchdog.github_api import (
    collect_github_observations,
    find_rolling_issue,
    is_owned_rolling_issue,
    list_open_rolling_issues,
    plan_issue_action,
    sync_rolling_issue,
)
from scripts.ci.flake_watchdog.models import (
    API_BASE,
    ARTIFACT_PREFIX,
    CollectionResult,
    DEFAULT_ALLOWED_AUTHORS,
    DEFAULT_DAYS,
    DEFAULT_MAX_RUNS,
    DEFAULT_MIN_RUNS,
    DEFAULT_THRESHOLD,
    DEFAULT_WORKFLOWS,
    FlakeReport,
    ISSUE_MARKER,
    ISSUE_TITLE,
    ISSUE_TITLE_PREFIX,
    Outcome,
    TestFlakeStats,
    TestObservation,
)
from scripts.ci.flake_watchdog.parsers import (
    load_reports_from_paths,
    parse_artifact_zip,
    parse_artifact_zip_result,
    parse_junit_xml,
    parse_playwright_json,
)
from scripts.ci.flake_watchdog.render import render_markdown, report_to_dict
from scripts.ci.flake_watchdog.stats import aggregate_observations

__all__ = [
    "API_BASE",
    "ARTIFACT_PREFIX",
    "DEFAULT_ALLOWED_AUTHORS",
    "DEFAULT_DAYS",
    "DEFAULT_MAX_RUNS",
    "DEFAULT_MIN_RUNS",
    "DEFAULT_THRESHOLD",
    "DEFAULT_WORKFLOWS",
    "ISSUE_MARKER",
    "ISSUE_TITLE",
    "ISSUE_TITLE_PREFIX",
    "CollectionResult",
    "FlakeReport",
    "Outcome",
    "TestFlakeStats",
    "TestObservation",
    "aggregate_observations",
    "collect_github_observations",
    "find_rolling_issue",
    "is_owned_rolling_issue",
    "list_open_rolling_issues",
    "load_reports_from_paths",
    "main",
    "parse_artifact_zip",
    "parse_artifact_zip_result",
    "parse_junit_xml",
    "parse_playwright_json",
    "plan_issue_action",
    "render_markdown",
    "report_to_dict",
    "sync_rolling_issue",
]
