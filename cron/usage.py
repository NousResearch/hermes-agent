"""What a routine costs: the checks its schedule will make, and what its past runs spent.

``forecast_checks`` counts the fires a schedule makes over the next day with the scheduler's own
``parse_schedule`` / ``compute_next_run`` (so a custom phrase reads exactly as the ticker reads it),
capped by the runs a repeat limit leaves. It counts CHECKS, never model calls: how many model calls
a check makes depends on the job (a script gate may never wake the agent), so callers pair it with
``rollup_job_usage`` over real history instead of guessing.

``rollup_job_usage`` folds one job's runs (``UsageAnalytics.cron_job_run_usage``) and its execution
ledger counts (``cron.executions.execution_analytics``) into the per-job figures the Desktop shows.
Unpriced spend stays unknown: it is counted in ``unknown_cost_runs`` and never added as 0.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import Any, Optional

from cron.jobs import compute_next_run, parse_schedule
from hermes_time import now as _hermes_now

__all__ = ["FORECAST_HORIZON_HOURS", "forecast_checks", "rollup_job_usage"]

FORECAST_HORIZON_HOURS = 24
# Every minute for a day, plus the fire at the start: a schedule cannot fire more often than cron's
# one-minute grain (intervals are whole minutes too), so this bound never truncates a real answer.
_MAX_CHECKS = 24 * 60 + 1


def forecast_checks(
    schedule: str, *, repeat: Optional[int] = None, completed: int = 0, timezone: Any = None,
    now: Optional[datetime] = None, next_run_at: Optional[str] = None,
) -> dict[str, Any]:
    """Fires of ``schedule`` in the next ``FORECAST_HORIZON_HOURS``: ``checks`` (after the cap),
    ``scheduled`` (before it), ``remaining`` (runs a repeat limit leaves, None without one),
    ``limited`` (the cap cut the count), ``first_at`` / ``last_at`` (ISO, None without a fire) and
    ``kind``. ``next_run_at`` is a saved job's stored next fire for this same schedule: the count
    continues from it, so an interval keeps its position instead of restarting at ``now``. The
    horizon is elapsed time (UTC), so a daylight-saving change never makes the day 23 or 25 hours.
    Raises ValueError for a schedule the scheduler would refuse."""
    parsed = parse_schedule(schedule, timezone=timezone)
    start = now or _hermes_now()
    end = (start.astimezone(UTC) + timedelta(hours=FORECAST_HORIZON_HOURS)).astimezone(start.tzinfo)
    fires: list[datetime] = []
    cursor = start.isoformat()
    stored = _aware(next_run_at) if parsed["kind"] != "once" else None
    if stored is not None and stored.tzinfo is not None and stored >= start:
        if stored <= end:
            fires.append(stored)
        cursor = stored.isoformat()
    if parsed["kind"] == "once":
        # The saved fire when there is one (``saved_next_fire`` keeps a one-shot the scan still
        # runs), else the parsed instant itself: ``compute_next_run`` judges a one-shot against the
        # wall clock, not against ``start``.
        run_at = _aware(next_run_at) or _aware(parsed.get("run_at"))
        fires = [run_at] if run_at is not None and start <= run_at <= end else []
    elif stored is None or stored <= end:
        while len(fires) < _MAX_CHECKS:
            fire = _aware(compute_next_run(parsed, cursor, timezone=timezone))
            if fire is None or fire > end:
                break
            fires.append(fire)
            cursor = fire.isoformat()
    remaining = None if repeat is None else max(0, int(repeat) - max(0, int(completed)))
    checks = len(fires) if remaining is None else min(len(fires), remaining)
    kept = fires[:checks]
    return {
        "kind": parsed["kind"],
        "horizon_hours": FORECAST_HORIZON_HOURS,
        "scheduled": len(fires),
        "checks": checks,
        "remaining": remaining,
        "limited": checks < len(fires),
        "first_at": kept[0].isoformat() if kept else None,
        "last_at": kept[-1].isoformat() if kept else None,
    }


def _aware(stamp: Optional[str]) -> Optional[datetime]:
    return datetime.fromisoformat(stamp) if stamp else None


def saved_next_fire(job: dict[str, Any], now: datetime) -> Optional[str]:
    """The saved job's next fire as the due scan reads it, for ``forecast_checks(next_run_at=)``. A
    legacy naive stamp goes through the scan's ``_ensure_aware`` (system-local wall time, converted
    into the job's zone). Lateness is elapsed real time, never a wall-clock difference, so a
    daylight-saving change neither hides nor invents an hour. A fire already past still runs at the
    next tick (returned as ``now``) within its grace (a one-shot's is ``ONESHOT_GRACE_SECONDS``) or
    when the job catches up (a one-shot only with an explicit ``catch_up``); otherwise the scheduler
    skips it and None lets the count restart from now."""
    from cron import jobs_time
    from cron.jobs import ONESHOT_GRACE_SECONDS, _compute_grace_seconds, _elapsed_seconds, _ensure_aware
    from cron.missed_runs import job_catches_up

    stamp = job.get("next_run_at")
    if not stamp:
        return None
    try:
        fire = _ensure_aware(datetime.fromisoformat(stamp), jobs_time.zone_for_job(job))
    except ValueError:
        return None
    late = _elapsed_seconds(now, fire)
    if late <= 0:
        return fire.isoformat()
    schedule = job.get("schedule") or {}
    grace = (ONESHOT_GRACE_SECONDS if schedule.get("kind") == "once"
             else _compute_grace_seconds(schedule, job.get("grace_minutes")))
    if late <= grace or job_catches_up(job):
        return now.isoformat()
    return None


def rollup_job_usage(runs: list[dict[str, Any]], attempts: dict[str, Any]) -> dict[str, Any]:
    """One job's period figures. A check is one execution attempt (retries included, each once);
    a legacy job with no ledger rows counts its runs. ``silent_checks`` are COMPLETED checks that
    made no model call (a script that did not wake the agent, a script-only job): a running attempt,
    or a failed one with no usage behind it, is never claimed as one. Per-run averages divide by the
    runs that called a model (tokens) or were priced (cost)."""
    model_runs = [run for run in runs if run["api_calls"] or run["tokens"]]
    priced = [run for run in model_runs if run["cost_usd"] is not None]
    checks = max(int(attempts.get("attempts") or 0), len(runs))
    ended_model_runs = sum(1 for run in model_runs if run.get("ended_at") is not None)
    if attempts.get("attempts"):
        silent = max(0, int(attempts.get("completed") or 0) - ended_model_runs)
    else:
        silent = sum(1 for run in runs if run.get("ended_at") is not None) - ended_model_runs
    tokens = sum(run["tokens"] for run in runs)
    cost = sum(run["cost_usd"] for run in priced)
    last_run = max((float(run["started_at"]) for run in runs), default=None)
    return {
        "checks": checks,
        "model_runs": len(model_runs),
        "silent_checks": silent,
        "retries": int(attempts.get("retry_attempts") or 0),
        "failed": int(attempts.get("failed") or 0) + int(attempts.get("unknown") or 0),
        "manual_runs": int(attempts.get("manual_runs") or 0),
        "tokens": tokens,
        "share_tokens": sum(int(run.get("session_tokens") or 0) for run in runs),
        "api_calls": sum(run["api_calls"] for run in runs),
        "cost_usd": cost if priced else None,
        "included_runs": sum(1 for run in priced if run["cost_kind"] == "included"),
        "unknown_cost_runs": len(model_runs) - len(priced),
        "tokens_per_run": tokens / len(model_runs) if model_runs else None,
        "calls_per_run": sum(run["api_calls"] for run in model_runs) / len(model_runs) if model_runs else None,
        "cost_per_run": cost / len(priced) if priced else None,
        "models": sorted({run["model"] for run in model_runs if run.get("model")}),
        "last_run_at": last_run,
        "last_attempt_at": attempts.get("last_attempt_at"),
        "history_limited": bool(attempts.get("history_limited")),
    }
