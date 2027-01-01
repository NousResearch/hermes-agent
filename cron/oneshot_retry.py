"""Re-runs for a one-time job whose AI provider was down when it fired.

A recurring job gets its re-runs from ``cron/unreachable_retry.py``; a one-time job has no next occurrence,
so its only run was spent on a call nothing answered. The re-runs use the same 5/15/30 minute steps and
the same proof that the run did nothing (``flag_transient_retry_failure``: no model call completed).

A re-run is late by design, so only a job that may run late gets one (``missed_runs.job_catches_up``).
"""

from __future__ import annotations

import logging
from datetime import timedelta
from typing import Any

logger = logging.getLogger("cron.scheduler")

# {"attempt": re-runs planned so far, "at": the job's time while one is pending}. A new time given by
# the user no longer matches "at", so an edited job starts over.
STATE_KEY = "oneshot_retry"


def _delay_for_next(job: dict[str, Any]) -> tuple[int, int] | None:
    """(attempt number, seconds to wait) of the next re-run, or None when the job gets none."""
    from cron.jobs import _already_due
    from cron.missed_runs import job_catches_up
    from cron.unreachable_retry import RETRY_DELAYS_SECONDS, retry_enabled

    schedule = job.get("schedule") or {}
    if schedule.get("kind") != "once" or not job_catches_up(job) or not retry_enabled():
        return None
    if not _already_due(schedule.get("run_at")):
        return None  # moved to a later time while this run was in flight
    state = job.get(STATE_KEY) or {}
    attempt = state.get("attempt", 0) if state.get("at") == schedule.get("run_at") else 0
    return (attempt + 1, RETRY_DELAYS_SECONDS[attempt]) if attempt < len(RETRY_DELAYS_SECONDS) else None


def will_park(job: dict[str, Any]) -> bool:
    """True when ``park`` will plan a re-run for this flagged failure, so its notice can wait."""
    return bool(job.get("_model_unreachable")) and _delay_for_next(job) is not None


def park(job: dict[str, Any]) -> bool:
    """Move the job to its next re-run and hand back the dispatch ``claim_dispatch`` took. Runs under the
    jobs lock instead of ``_advance_after_run``; False leaves the job to be retired as usual."""
    from cron.jobs import _hermes_now

    planned = _delay_for_next(job)
    if planned is None:
        return False
    attempt, delay = planned
    at = (_hermes_now() + timedelta(seconds=delay)).isoformat()
    repeat = job.get("repeat") or {}
    if repeat.get("completed"):
        repeat["completed"] -= 1
    job["schedule"] = {**job["schedule"], "run_at": at}
    job["next_run_at"] = at
    job[STATE_KEY] = {"attempt": attempt, "at": at}
    logger.info("Job '%s': provider unavailable before any reply; one-time job re-runs at %s (try %d)",
                job.get("name", job.get("id", "?")), at, attempt)
    return True
