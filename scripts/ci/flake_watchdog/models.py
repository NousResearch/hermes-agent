"""Data models and shared constants for the CI flake telemetry watchdog."""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date, datetime
from typing import Literal

from scripts.ci.test_quarantine import QuarantineEntry

API_BASE = "https://api.github.com"
ARTIFACT_PREFIX = "flake-report-"
# Every step that uploads one is named like this (tests/ci/test_quarantine.py holds them to it).
UPLOAD_STEP_RE = re.compile(r"Upload .*flake telemetry")
ISSUE_TITLE_PREFIX = "[flake-watchdog]"
ISSUE_TITLE = f"{ISSUE_TITLE_PREFIX} CI test flake & quarantine SLA report"
ISSUE_MARKER = "<!-- hermes-flake-watchdog:rolling-v1 -->"
DEFAULT_ALLOWED_AUTHORS = frozenset({"github-actions[bot]"})
DEFAULT_WORKFLOWS = ("ci.yaml", "stable-release.yml")
DEFAULT_THRESHOLD = 0.02
DEFAULT_MIN_RUNS = 5
DEFAULT_DAYS = 14
DEFAULT_MAX_RUNS = 30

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
    lane: str = ""  # the artifact it came from: a retry is in the same one, another OS is not


@dataclass(frozen=True)
class CollectionResult:
    """Result of collecting test reports from local paths or GitHub Actions."""

    observations: tuple[TestObservation, ...]
    runs_inspected: int = 0
    artifacts_matched: int = 0
    reports_parsed: int = 0
    failures: int = 0
    blocking_reports: int = 0  # those not from an observation pass (``*quarantine*``)

    @property
    def complete(self) -> bool:
        """True only when usable reports were parsed with zero collection failures."""
        return self.failures == 0 and self.reports_parsed > 0 and bool(self.observations)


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
    collection_complete: bool = True
    collection_failures: int = 0

    @property
    def needs_attention(self) -> bool:
        return bool(self.newly_flaky or self.expired_quarantines or self.healthy_quarantines)

    @property
    def can_close_existing(self) -> bool:
        """True only when clean, usable telemetry proves no attention items remain."""
        return (
            not self.needs_attention
            and self.collection_complete
            and self.collection_failures == 0
            and self.runs_analyzed > 0
            and self.observations_count > 0
        )
