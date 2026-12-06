#!/usr/bin/env python3
"""Evaluate CI job execution times against per-lane budgets in ``ci_budgets.json``.

Reads the ``ci-timings.json`` emitted by ``scripts/ci/timings_report.py`` without modifying
``timings_report.py``. Only successful jobs' execution duration (``duration_s``, excluding
runner queue time) is judged against each budget pattern.

Usage:
    python3 scripts/ci/check_ci_budgets.py \
        --timings ci-timings.json \
        --budgets scripts/ci/ci_budgets.json \
        [--summary-out summary.md] \
        [--review-status-out review-status-budgets.json] \
        [--strict]
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BUDGETS = Path(__file__).resolve().with_name("ci_budgets.json")
SUPPORTED_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class BudgetEntry:
    pattern: str
    max_s: float


@dataclass(frozen=True)
class BudgetEvaluation:
    job_name: str
    workflow_name: str
    duration_s: float
    budget_s: float
    pattern: str

    @property
    def overage_s(self) -> float:
        return self.duration_s - self.budget_s

    @property
    def breached(self) -> bool:
        return self.duration_s > self.budget_s


def load_budgets(path: Path) -> list[BudgetEntry]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))  # NOSONAR  # path is supplied by the repo's own CI invocation, not external input
    if not isinstance(raw, dict):
        raise ValueError(f"{path}: expected JSON object")
    version = raw.get("version")
    if isinstance(version, bool) or version != SUPPORTED_SCHEMA_VERSION:
        raise ValueError(
            f"{path}: unsupported budget schema version {version!r} "
            f"(expected {SUPPORTED_SCHEMA_VERSION})"
        )
    items = raw.get("budgets")
    if not isinstance(items, list) or not items:
        raise ValueError(f"{path}: expected non-empty 'budgets' list")
    entries: list[BudgetEntry] = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f"{path}: budget entry must be an object: {item!r}")
        pattern = item.get("pattern")
        max_s = item.get("max_s")
        if not isinstance(pattern, str) or not pattern.strip():
            raise ValueError(f"{path}: budget entry missing pattern: {item!r}")
        if not isinstance(max_s, (int, float)) or isinstance(max_s, bool) or max_s <= 0:
            raise ValueError(f"{path}: budget entry for {pattern!r} needs positive max_s: {max_s!r}")
        entries.append(BudgetEntry(pattern=pattern.strip(), max_s=float(max_s)))
    return entries


def _match_budget(job_name: str, budgets: list[BudgetEntry]) -> BudgetEntry | None:
    parts = job_name.split(" / ")
    candidates = [" / ".join(parts[i:]) for i in range(len(parts))]
    for entry in budgets:
        if any(fnmatch.fnmatchcase(name, entry.pattern) for name in candidates):
            return entry
    return None


def _successful_jobs(timings: dict) -> list[tuple[str, str, float]]:
    out: list[tuple[str, str, float]] = []
    for job in timings.get("jobs") or []:
        if not isinstance(job, dict) or job.get("conclusion") != "success":
            continue
        dur = job.get("duration_s")
        if not isinstance(dur, (int, float)) or isinstance(dur, bool) or dur < 0:
            continue
        out.append((str(job.get("name") or ""), str(job.get("workflow_name") or ""), float(dur)))
    return out


def evaluate_budgets(timings: dict, budgets: list[BudgetEntry]) -> list[BudgetEvaluation]:
    """Match completed successful jobs' execution duration against ``budgets``."""
    results: list[BudgetEvaluation] = []
    for name, workflow_name, dur in _successful_jobs(timings):
        entry = _match_budget(name, budgets)
        if entry is None:
            continue
        results.append(
            BudgetEvaluation(
                job_name=name,
                workflow_name=workflow_name,
                duration_s=dur,
                budget_s=entry.max_s,
                pattern=entry.pattern,
            )
        )
    return sorted(results, key=lambda r: (not r.breached, -r.overage_s, r.job_name))


def find_coverage_gaps(
    timings: dict,
    budgets: list[BudgetEntry],
    evaluations: list[BudgetEvaluation],
) -> tuple[list[tuple[str, float]], list[str]]:
    """Return ``(unbudgeted_successful_jobs, unmatched_budget_patterns)`` for drift visibility."""
    unbudgeted = sorted(
        ((name, dur) for name, _, dur in _successful_jobs(timings) if _match_budget(name, budgets) is None),
        key=lambda item: item[0],
    )
    matched_patterns = {e.pattern for e in evaluations}
    unmatched_patterns = [entry.pattern for entry in budgets if entry.pattern not in matched_patterns]
    return unbudgeted, unmatched_patterns


def _fmt_s(seconds: float) -> str:
    if seconds < 59.95:
        return f"{seconds:.1f}s"
    s = round(seconds)
    return f"{s // 60}m{s % 60:02d}s"


def render_summary(
    evaluations: list[BudgetEvaluation],
    *,
    unbudgeted: Sequence[tuple[str, float]] = (),
    unmatched_patterns: Sequence[str] = (),
) -> str:
    breaches = [e for e in evaluations if e.breached]
    lines = ["## CI Execution Budget Check\n"]
    if not evaluations:
        lines.append("_No budgeted jobs completed in this run._\n")
    else:
        if breaches:
            lines.append(f"**Status:** {len(breaches)} of {len(evaluations)} budgeted job(s) exceeded execution budget.\n")
        else:
            lines.append(f"**Status:** All {len(evaluations)} budgeted job(s) within execution budget.\n")
        lines.append("| Job | Execution | Budget | Headroom / Overage | Status |")
        lines.append("|---|---:|---:|---:|---|")
        for e in evaluations:
            label = f"{e.workflow_name} / {e.job_name}" if e.workflow_name else e.job_name
            delta = e.overage_s
            delta_str = f"+{_fmt_s(delta)}" if delta > 0 else f"-{_fmt_s(-delta)}"
            status = "OVER BUDGET" if e.breached else "ok"
            lines.append(f"| {label} | {_fmt_s(e.duration_s)} | {_fmt_s(e.budget_s)} | {delta_str} | {status} |")
        lines.append("")
    if unbudgeted:
        joined = ", ".join(f"`{name}` ({_fmt_s(dur)})" for name, dur in unbudgeted)
        lines.append(f"**Unbudgeted successful lanes ({len(unbudgeted)}):** {joined}\n")
    if unmatched_patterns:
        joined = ", ".join(f"`{pattern}`" for pattern in unmatched_patterns)
        lines.append(f"**Unmatched budget patterns ({len(unmatched_patterns)}):** {joined}\n")
    return "\n".join(lines)


def build_review_status(evaluations: list[BudgetEvaluation], report_url: str = "") -> list[dict]:
    breaches = [e for e in evaluations if e.breached]
    if breaches:
        detail = "\n".join(
            f"- {e.job_name}: {_fmt_s(e.duration_s)} > {_fmt_s(e.budget_s)} budget (+{_fmt_s(e.overage_s)})"
            for e in breaches
        )
        result: dict = {
            "kind": "warning",
            "title": "CI execution budget",
            "summary": f"{len(breaches)} job(s) exceeded execution budget.",
            "detail": detail,
        }
    else:
        result = {
            "kind": "debug",
            "title": "CI execution budget",
            "summary": f"All {len(evaluations)} budgeted job(s) within execution budget.",
            "detail": "",
        }
    if report_url:
        result["link"] = report_url
        result["link_label"] = "View timing report"
    return [{"source": "ci budgets", "results": [result]}]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--timings", type=Path, required=True, help="Path to ci-timings.json")
    parser.add_argument("--budgets", type=Path, default=DEFAULT_BUDGETS, help="Path to ci_budgets.json")
    parser.add_argument("--summary-out", type=Path, default=None, help="Append Markdown summary here")
    parser.add_argument("--review-status-out", type=Path, default=None, help="Write review_status= JSON line here")
    parser.add_argument("--report-url", default="", help="Optional link to HTML timing report artifact")
    parser.add_argument("--strict", action="store_true", help="Exit 1 when any job exceeds its execution budget")
    args = parser.parse_args(argv)

    budgets = load_budgets(args.budgets)
    timings = json.loads(args.timings.read_text(encoding="utf-8-sig"))
    evaluations = evaluate_budgets(timings, budgets)
    unbudgeted, unmatched_patterns = find_coverage_gaps(timings, budgets, evaluations)
    breaches = [e for e in evaluations if e.breached]

    summary = render_summary(
        evaluations,
        unbudgeted=unbudgeted,
        unmatched_patterns=unmatched_patterns,
    )
    if args.summary_out:
        args.summary_out.parent.mkdir(parents=True, exist_ok=True)
        with open(args.summary_out, "a", encoding="utf-8") as fh:  # NOSONAR  # output path is supplied by the repo's own CI invocation (e.g. $GITHUB_STEP_SUMMARY)
            fh.write(summary)
    else:
        print(summary)

    if args.review_status_out:
        args.review_status_out.parent.mkdir(parents=True, exist_ok=True)
        status = build_review_status(evaluations, report_url=args.report_url)
        args.review_status_out.write_text(f"review_status={json.dumps(status)}\n", encoding="utf-8")

    for e in breaches:
        print(
            f"CI budget exceeded: {e.job_name} ran {_fmt_s(e.duration_s)} (budget {_fmt_s(e.budget_s)})",
            file=sys.stderr,
        )

    return 1 if (args.strict and breaches) else 0


if __name__ == "__main__":
    raise SystemExit(main())
