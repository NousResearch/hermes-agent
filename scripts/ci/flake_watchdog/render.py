"""Markdown dashboard rendering and JSON serialization for flake reports."""

from __future__ import annotations

from typing import Any

from scripts.ci.flake_watchdog.models import FlakeReport, ISSUE_MARKER, TestFlakeStats
from scripts.ci.test_quarantine import MAX_TTL_DAYS, QuarantineEntry

_MAX_BODY_CHARS = 55_000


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
        ISSUE_MARKER,
        "## CI Test Flake & Quarantine SLA Report",
        "",
        f"- **Updated:** {stamp}",
        f"- **Runs analyzed:** {report.runs_analyzed} ({report.observations_count} test observations)",
        f"- **Flake threshold:** > {_fmt_pct(report.threshold)} (min {report.min_runs} runs, or any within-run retry flake)",
        f"- **Active quarantines:** {len(report.active_quarantines)} (max SLA: {MAX_TTL_DAYS} days)",
    ]
    if report.collection_failures > 0:
        lines.append(
            f"- **Collection status:** incomplete ({report.collection_failures} report/artifact "
            "failure(s); auto-close paused)"
        )
    elif not report.collection_complete or report.observations_count == 0:
        lines.append("- **Collection status:** no usable test observations collected (auto-close paused)")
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
        if report.can_close_existing:
            lines += [
                "All observed tests are below the flake threshold and no quarantine SLAs are breached.",
                "",
            ]
        else:
            lines += [
                "No complete test telemetry was collected; existing alerts (if any) are left unchanged.",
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


def report_to_dict(report: FlakeReport) -> dict[str, Any]:
    """Serialize a ``FlakeReport`` to a JSON-compatible dictionary."""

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
        "collection_complete": report.collection_complete,
        "collection_failures": report.collection_failures,
        "needs_attention": report.needs_attention,
        "can_close_existing": report.can_close_existing,
        "newly_flaky": [_stat(s) for s in report.newly_flaky],
        "persistent_failures": [_stat(s) for s in report.persistent_failures],
        "expired_quarantines": [_entry(e, st) for e, st in report.expired_quarantines],
        "healthy_quarantines": [_entry(e, st) for e, st in report.healthy_quarantines],
        "active_quarantines": [_entry(e, st) for e, st in report.active_quarantines],
    }
