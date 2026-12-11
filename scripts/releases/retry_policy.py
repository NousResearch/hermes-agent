"""Classify Stable Release failures before the sequencer auto-retries them.

Blindly calling ``/rerun-failed-jobs`` on deterministic failures (Vitest/pytest
regressions, lint errors, repository guards, broken packaging or signing) burns
attempts 2 and 3 for tens of minutes before marking the attempt burned.

This module uses the checkout's workflow graph (``scripts/releases/workflow_jobs.py``)
so retryability is keyed by exact ``(workflow, job_id)`` pairs rather than brittle
display-name substrings:

- Cascading aggregators (``if: always()`` jobs whose upstream scope had a failure)
  and summary gates (``waiver.GATES``) are ignored so only root-cause failures are
  judged. When an aggregator or gate fails on its own with no upstream failure, it
  is judged directly.
- Jobs in ``FLAKY_RETRY_JOBS`` (real-process E2E suites, install/update matrices,
  signed-package upgrade acceptance, and native desktop smokes) remain eligible
  for automatic retries up to ``sequencer.MAX_ATTEMPTS``.
- Every other job (deterministic CI checks, unit/OS test suites, lints, guards,
  planners, builds, signing, Docker, Nix, publication) is non-retryable **unless**
  positive evidence shows an infra, runner, timeout, or transient network/service
  fault (``timed_out``/``cancelled``, missing/non-failing/lifecycle-only steps, or
  failing-step log matching ``scripts/build/transient-failures.json`` or GitHub
  runner-shutdown messages).
- An attempt is retryable only when **every** root-cause failed job is retryable.
"""
from __future__ import annotations

import enum
import functools
import json
import re
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from scripts.releases import waiver, workflow_jobs
from scripts.releases.progress import warning

_TRANSIENT_FAILURES = Path(__file__).resolve().parents[2] / "scripts" / "build" / "transient-failures.json"
_JUDGED_LINES = 600
_LOG_RETRIES = 2
_LOG_RETRY_DELAY_S = 2.0
_MAX_NAMED_JOBS = 5

_PASSED = frozenset({"success", "skipped", "neutral"})
_TIMEOUT_CONCLUSIONS = frozenset({"timed_out", "cancelled", None})
_NON_RETRYABLE_CONCLUSIONS = frozenset({"startup_failure", "action_required"})
_RUNNER_LIFECYCLE_STEPS = frozenset({"Set up job", "Complete job"})

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
_TIMESTAMP_RE = re.compile(r"^(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?(Z|[+-]\d\d:\d\d) (.*)$")

# GitHub Actions runner-level infrastructure crashes printed inside job logs.
_RUNNER_INFRA_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"the runner has received a shutdown signal", re.IGNORECASE),
    re.compile(r"lost communication with the server", re.IGNORECASE),
    re.compile(r"has exceeded the maximum execution time", re.IGNORECASE),
    re.compile(r"runner was shut down", re.IGNORECASE),
)

# Live E2E / GUI / multi-process environment suites eligible for automatic rerun
# up to sequencer.MAX_ATTEMPTS. Every entry is a verified (workflow, job_id) pair
# reachable from .github/workflows/stable-release.yml.
FLAKY_RETRY_JOBS: frozenset[tuple[str, str]] = frozenset({
    # Full CI pipeline — real-process / Playwright / OS E2E suites
    ("tests.yml", "e2e"),
    ("tests.yml", "e2e-upgrade"),
    ("tests-os.yml", "e2e-windows"),
    ("windows-install-update-e2e.yml", "install-update"),
    ("e2e-desktop-core.yml", "core"),
    ("e2e-desktop-update.yml", "update"),
    # Standalone live E2E & install/update suites
    ("windows-venv-e2e.yml", "venv-holder-e2e"),
    ("install-e2e-run.yml", "e2e"),
    ("install-e2e-windows-run.yml", "e2e"),
    ("install-e2e-macos-run.yml", "gui-e2e"),
    ("install-e2e-windows-bundled.yml", "bundled-e2e"),
    ("install-e2e-macos-bundled.yml", "bundled-e2e"),
    # Native packaged desktop install + chat smokes
    ("desktop-bundle-smoke.yml", "smoke"),
})


class FailureKind(enum.Enum):
    FLAKY_E2E = "flaky E2E job"
    INFRA_TIMEOUT = "job timed out or cancelled"
    INFRA_RUNNER = "runner crash or setup failure"
    TRANSIENT_LOG = "transient network or service fault in log"
    DETERMINISTIC = "deterministic failure"
    WAIVED = "excused by waiver"


@dataclass(frozen=True)
class JobFailure:
    """Retryability verdict for one root-cause failed job."""

    name: str
    conclusion: str | None
    kind: FailureKind
    retryable: bool
    detail: str
    workflow: str | None = None
    job_id: str | None = None


@dataclass(frozen=True)
class RetryDecision:
    """Whether a completed non-green Stable Release attempt should auto-retry."""

    retryable: bool
    reason: str
    failures: tuple[JobFailure, ...] = ()

    @property
    def non_retryable(self) -> tuple[JobFailure, ...]:
        return tuple(item for item in self.failures if not item.retryable)


@functools.cache
def _transient_patterns() -> tuple[re.Pattern[str], ...]:
    definition = json.loads(_TRANSIENT_FAILURES.read_text(encoding="utf-8-sig"))
    compiled = tuple(re.compile(pattern, re.IGNORECASE) for pattern in definition["patterns"])
    return (*compiled, *_RUNNER_INFRA_PATTERNS)


def _parse_iso_epoch(raw: object) -> float | None:
    if not isinstance(raw, str) or not raw:
        return None
    # Clamp fractional digits to 6 so Python 3.11+ parses GitHub's 7-digit timestamps.
    match = re.fullmatch(r"(\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d)(?:\.(\d+))?(Z|[+-]\d\d:\d\d)", raw.strip())
    if match is None:
        return None
    base, frac, tz = match.groups()
    tz = "+00:00" if tz == "Z" else tz
    normalized = f"{base}.{frac[:6]:0<6}{tz}" if frac else f"{base}{tz}"
    try:
        return datetime.fromisoformat(normalized).timestamp()
    except ValueError:
        return None


def _strip_line(raw: str) -> tuple[float | None, str]:
    clean = _ANSI_RE.sub("", raw.lstrip("\ufeff"))
    match = _TIMESTAMP_RE.match(clean)
    if match is None:
        return None, clean
    base, frac, tz, body = match.groups()
    tz = "+00:00" if tz == "Z" else tz
    normalized = f"{base}.{frac[:6]:0<6}{tz}" if frac else f"{base}{tz}"
    try:
        epoch = datetime.fromisoformat(normalized).timestamp()
    except ValueError:
        epoch = None
    return epoch, body


def _failed_step_windows(steps: Sequence[Mapping[str, object]] | None) -> list[tuple[float, float | None]]:
    if not steps:
        return []
    windows: list[tuple[float, float | None]] = []
    for step in steps:
        if not isinstance(step, Mapping) or step.get("conclusion") != "failure":
            continue
        start = _parse_iso_epoch(step.get("started_at"))
        if start is None:
            continue
        end = _parse_iso_epoch(step.get("completed_at"))
        # GitHub API step timestamps have 1-second floor resolution.
        windows.append((start, None if end is None else end + 1.0))
    return windows


def _drop_passing_groups(lines: list[str]) -> list[str]:
    """Exclude ``##[group]PASS ...`` blocks emitted by workspace check runners."""
    kept: list[str] = []
    in_passing_group = False
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("##[group]PASS "):
            in_passing_group = True
            continue
        if in_passing_group:
            if stripped == "##[endgroup]":
                in_passing_group = False
            continue
        kept.append(line)
    return kept


def transient_log_signature(log: str, *, steps: Sequence[Mapping[str, object]] | None = None) -> str | None:
    """Last line of the failing step(s) naming a transient network/service or runner fault.

    When step timestamps are present and the log lines carry GitHub Actions timestamps,
    only lines emitted during failing step(s) are judged so an earlier succeeded setup
    step's recovered warning cannot mask a deterministic test failure. Passing check
    groups (``##[group]PASS ...``) and lines announcing retries are ignored.
    """
    raw_lines = re.split(r"\r?\n", log)
    windows = _failed_step_windows(steps)
    parsed = [_strip_line(line) for line in raw_lines]
    if windows and any(epoch is not None for epoch, _body in parsed):
        # A failing step that logged nothing leaves no lines to judge: another step's
        # lines are no evidence about it.
        candidate_lines = [
            body for epoch, body in parsed
            if epoch is not None and any(start <= epoch and (end is None or epoch < end) for start, end in windows)
        ]
    else:
        candidate_lines = [body for _, body in parsed]
    judged = _drop_passing_groups(candidate_lines)[-_JUDGED_LINES:]
    patterns = _transient_patterns()
    hits = [
        line.strip()
        for line in judged
        if "retrying" not in line.lower() and any(pattern.search(line) for pattern in patterns)
    ]
    return hits[-1][:300] if hits else None


def read_job_log(repository: str, job_id: int, run, *, sleep=time.sleep) -> str | None:
    """Fetch a single job's plain-text log; warn and return None when unavailable."""
    endpoint = f"repos/{repository}/actions/jobs/{job_id}/logs"
    for attempt in range(1, _LOG_RETRIES + 1):
        try:
            return run(["gh", "api", endpoint])
        except subprocess.CalledProcessError as error:
            if attempt < _LOG_RETRIES:
                sleep(_LOG_RETRY_DELAY_S * attempt)
                continue
            warning(f"could not read log for job {job_id}: {error}")
            return None
    return None


def _excused_waived_legs(conclusions: dict[str, str | None], waivers: Sequence[dict], run_id: int | None) -> set[str]:
    """Failed leg names already excused by valid waivers recorded on ``run_id``."""
    if not waivers or run_id is None:
        return set()
    by_caller: dict[str, set[str]] = {}
    for entry in waivers:
        if entry.get("runId") != run_id:
            continue
        for caller, names in (entry.get("jobs") or {}).items():
            by_caller.setdefault(caller, set()).update(names)
    excused: set[str] = set()
    for caller, names in by_caller.items():
        if caller in waiver.WAIVABLE and waiver.excuse(caller, conclusions, names) is None:
            excused.update(names)
    return excused


def _is_advisory(resolved: tuple[str, workflow_jobs.Job] | None) -> bool:
    if resolved is None:
        return False
    _caller, wf_job = resolved
    return workflow_jobs.is_continue_on_error(wf_job.workflow, wf_job.id)


def _aggregator_explained(
    caller: str,
    wf_job: workflow_jobs.Job,
    failed_leaf_callers: set[str],
    failed_all_callers: set[str],
    failed_aggs_by_scope: dict[tuple[str, str], set[str]],
) -> bool:
    """Whether an ``if: always()`` aggregator's failure is explained by an upstream failure.

    Tracks upstream failures across both leaf jobs and upstream aggregators (transitive
    ``needs``) so a timeout in an upstream gate/aggregator (e.g. a candidate phase gate
    or ``archive-inputs``) explains downstream cascading gates such as ``candidate-manifest``.
    """
    if wf_job.workflow == workflow_jobs.ROOT:
        upstream = workflow_jobs.ancestors(workflow_jobs.ROOT, wf_job.id)
        return bool(upstream & (failed_all_callers - {wf_job.id}))
    if caller in failed_leaf_callers:
        return True
    same_wf_aggs = failed_aggs_by_scope.get((caller, wf_job.workflow), set()) - {wf_job.id}
    return bool(workflow_jobs.ancestors(wf_job.workflow, wf_job.id) & same_wf_aggs)


def _root_summary_gates(
    summary_gates: list[tuple[Mapping[str, object], tuple[str, workflow_jobs.Job] | None]],
) -> list[tuple[Mapping[str, object], tuple[str, workflow_jobs.Job] | None]]:
    """Among failed summary gates, keep only those with no upstream failed summary gate."""
    failed_gate_ids = {
        resolved[1].id for _job, resolved in summary_gates
        if resolved is not None and resolved[1].workflow == workflow_jobs.ROOT
    }
    roots = [
        item for item in summary_gates
        if item[1] is None or item[1][1].workflow != workflow_jobs.ROOT
        or not (workflow_jobs.ancestors(workflow_jobs.ROOT, item[1][1].id) & failed_gate_ids)
    ]
    return roots or summary_gates


def _caller_of(name: str, resolved: tuple[str, workflow_jobs.Job] | None) -> str | None:
    """The top-level caller a failed job runs under, or None when no single caller owns it.

    A job this checkout's workflows cannot place (renamed since the claimed commit) usually
    still carries its caller's name.
    """
    if resolved is not None:
        return resolved[0]
    owners = [caller for caller in workflow_jobs.jobs_of(workflow_jobs.ROOT) if workflow_jobs.owns(caller, name)]
    return owners[0] if len(owners) == 1 else None


def _gate_explained(gate: tuple[str, workflow_jobs.Job] | None, unexcused: list[str | None]) -> bool:
    """Whether a failed summary gate waits on the caller of an unexcused root failure.

    ``unexcused`` holds each failure's caller; an unplaced one (None) explains every gate.
    """
    if gate is None or gate[1].workflow != workflow_jobs.ROOT:
        return bool(unexcused)
    waits_on = workflow_jobs.ancestors(workflow_jobs.ROOT, gate[1].id)
    return any(caller is None or caller in waits_on for caller in unexcused)


def _select_root_failures(
    failed_jobs: list[Mapping[str, object]],
    listing: frozenset[str],
    excused: set[str],
) -> list[tuple[Mapping[str, object], tuple[str, workflow_jobs.Job] | None]]:
    """Filter cascading aggregators, advisory jobs, and summary gates to root-cause failures."""
    resolved_rows = [(job, workflow_jobs.resolve(str(job["name"]), listing)) for job in failed_jobs]
    blocking = [item for item in resolved_rows if not _is_advisory(item[1])]
    if not blocking:
        return []

    leaf_or_needed: list[tuple[Mapping[str, object], tuple[str, workflow_jobs.Job] | None]] = []
    scoped_aggregators: list[tuple[Mapping[str, object], tuple[str, workflow_jobs.Job] | None]] = []
    summary_gates: list[tuple[Mapping[str, object], tuple[str, workflow_jobs.Job] | None]] = []

    for job, resolved in blocking:
        name = str(job["name"])
        if name in waiver.GATES:
            summary_gates.append((job, resolved))
        elif resolved is not None and resolved[1].kind is workflow_jobs.Kind.AGGREGATOR:
            scoped_aggregators.append((job, resolved))
        else:
            leaf_or_needed.append((job, resolved))

    failed_leaf_callers = {resolved[0] for _job, resolved in leaf_or_needed if resolved is not None}
    failed_all_callers = failed_leaf_callers | {
        resolved[0] for _job, resolved in scoped_aggregators if resolved is not None
    }
    failed_aggs_by_scope: dict[tuple[str, str], set[str]] = {}
    for _job, resolved in scoped_aggregators:
        if resolved is not None:
            failed_aggs_by_scope.setdefault((resolved[0], resolved[1].workflow), set()).add(resolved[1].id)

    unexplained_aggregators = [
        (job, resolved) for job, resolved in scoped_aggregators
        if resolved is not None and not _aggregator_explained(
            resolved[0], resolved[1], failed_leaf_callers, failed_all_callers, failed_aggs_by_scope,
        )
    ]
    roots = leaf_or_needed + unexplained_aggregators
    # A failed summary gate is judged too unless an unexcused root failure it waits on explains
    # it: a gate that failed beside an unrelated or waived failure failed for its own reason.
    unexcused = [_caller_of(str(job["name"]), resolved) for job, resolved in roots if str(job["name"]) not in excused]
    gates = [item for item in _root_summary_gates(summary_gates) if not _gate_explained(item[1], unexcused)]
    return [*roots, *gates]


def _infra_step_reason(steps: object) -> str | None:
    """Reason string when ``steps`` structurally prove a runner crash or lifecycle failure."""
    if not isinstance(steps, list):
        return None
    if not steps:
        return "no steps ran (runner provisioning or crash)"
    failed_steps = [step for step in steps if isinstance(step, Mapping) and step.get("conclusion") == "failure"]
    if not failed_steps:
        return "job failed with no failed step (runner crash or timeout)"
    if all(step.get("name") in _RUNNER_LIFECYCLE_STEPS for step in failed_steps):
        names = ", ".join(str(step.get("name")) for step in failed_steps)
        return f"runner lifecycle step failed ({names})"
    return None


def _failed_step_detail(steps: object) -> str:
    if isinstance(steps, list):
        names = [
            str(step["name"]) for step in steps
            if isinstance(step, Mapping) and step.get("conclusion") == "failure" and step.get("name")
        ]
        if names:
            return f"step '{names[0]}' failed"
    return "deterministic failure"


def _classify_job(
    job: Mapping[str, object],
    resolved: tuple[str, workflow_jobs.Job] | None,
    *,
    excused: set[str],
    read_log: Callable[[int], str | None] | None,
) -> JobFailure:
    name = str(job["name"])
    conclusion = job.get("conclusion")
    conclusion_str = conclusion if isinstance(conclusion, str) or conclusion is None else str(conclusion)
    wf_name = resolved[1].workflow if resolved is not None else None
    wf_job_id = resolved[1].id if resolved is not None else None

    if name in excused:
        return JobFailure(name, conclusion_str, FailureKind.WAIVED, True, "excused by waiver", wf_name, wf_job_id)
    if conclusion_str in _NON_RETRYABLE_CONCLUSIONS:
        return JobFailure(name, conclusion_str, FailureKind.DETERMINISTIC, False,
                          f"conclusion={conclusion_str}", wf_name, wf_job_id)
    if conclusion_str in _TIMEOUT_CONCLUSIONS:
        return JobFailure(name, conclusion_str, FailureKind.INFRA_TIMEOUT, True,
                          f"conclusion={conclusion_str or 'missing'}", wf_name, wf_job_id)
    if wf_name is not None and wf_job_id is not None and (wf_name, wf_job_id) in FLAKY_RETRY_JOBS:
        return JobFailure(name, conclusion_str, FailureKind.FLAKY_E2E, True,
                          f"flaky-eligible E2E job ({wf_name}:{wf_job_id})", wf_name, wf_job_id)

    steps = job.get("steps")
    infra_reason = _infra_step_reason(steps)
    if infra_reason is not None:
        return JobFailure(name, conclusion_str, FailureKind.INFRA_RUNNER, True, infra_reason, wf_name, wf_job_id)

    raw_id = job.get("id")
    if read_log is not None and isinstance(raw_id, int) and not isinstance(raw_id, bool):
        log_text = read_log(raw_id)
        if log_text:
            signature = transient_log_signature(log_text, steps=steps if isinstance(steps, list) else None)
            if signature is not None:
                return JobFailure(name, conclusion_str, FailureKind.TRANSIENT_LOG, True,
                                  f"transient log match: {signature}", wf_name, wf_job_id)

    return JobFailure(name, conclusion_str, FailureKind.DETERMINISTIC, False,
                      _failed_step_detail(steps), wf_name, wf_job_id)


def _format_job_list(items: Sequence[JobFailure]) -> str:
    shown = [item.name for item in items[:_MAX_NAMED_JOBS]]
    extra = len(items) - len(shown)
    return ", ".join(shown) + (f" (+{extra} more)" if extra > 0 else "")


def classify_attempt(
    run_jobs: Sequence[Mapping[str, object]],
    *,
    run_conclusion: str | None = None,
    read_log: Callable[[int], str | None] | None = None,
    waivers: Sequence[dict] = (),
    run_id: int | None = None,
) -> RetryDecision:
    """Decide whether a completed non-green Stable Release attempt should auto-retry.

    Pure given ``run_jobs`` and optional ``read_log(job_id)`` callback.
    """
    if run_conclusion in _NON_RETRYABLE_CONCLUSIONS:
        return RetryDecision(False, f"workflow run ended with {run_conclusion}")

    listing = frozenset(str(job["name"]) for job in run_jobs if isinstance(job, Mapping) and job.get("name"))
    conclusions: dict[str, str | None] = {
        str(job["name"]): (raw if isinstance(raw := job.get("conclusion"), str) else None)
        for job in run_jobs if isinstance(job, Mapping) and job.get("name")
    }
    failed_jobs = [
        job for job in run_jobs
        if isinstance(job, Mapping) and job.get("name") and job.get("conclusion") not in _PASSED
    ]
    excused = _excused_waived_legs(conclusions, waivers, run_id)
    roots = _select_root_failures(failed_jobs, listing, excused)
    if not roots:
        label = run_conclusion or "non-success"
        return RetryDecision(True, f"no deterministic job failure listed (run {label})")

    classified = tuple(
        _classify_job(job, resolved, excused=excused, read_log=read_log)
        for job, resolved in roots
    )
    non_retryable = tuple(item for item in classified if not item.retryable)
    if non_retryable:
        return RetryDecision(
            False,
            f"deterministic failure in {_format_job_list(non_retryable)}",
            classified,
        )
    kinds = ", ".join(dict.fromkeys(item.kind.value for item in classified))
    return RetryDecision(
        True,
        f"retryable ({kinds}): {_format_job_list(classified)}",
        classified,
    )
