"""Per-test flake-rate statistics and quarantine manifest cross-referencing."""

from __future__ import annotations

import re
from collections.abc import Sequence
from datetime import UTC, date, datetime

from scripts.ci.flake_watchdog.models import (
    DEFAULT_MIN_RUNS,
    DEFAULT_THRESHOLD,
    FlakeReport,
    Outcome,
    TestFlakeStats,
    TestObservation,
)
from scripts.ci.test_quarantine import (
    DESKTOP_CORE_PREFIX,
    QuarantineEntry,
    match_python_nodeid,
    playwright_entry_pattern,
)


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
    collection_complete: bool = True,
    collection_failures: int = 0,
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

    effective_complete = collection_complete and collection_failures == 0 and bool(observations)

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
        collection_complete=effective_complete,
        collection_failures=collection_failures,
    )
