"""What a pause and a resume write on a job record. Record edits only: ``cron.jobs`` (one job) and
``cron.pause_all`` (every job, one save) load, lock and store."""
from __future__ import annotations

import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

# Set by ``pause_job(skip_missed=True)`` (a transfer's paused copy), cleared when the job runs
# again: its first resume starts at the next future occurrence, never an overdue one.
SKIP_MISSED_ON_RESUME = "skip_missed_on_resume"
# When that first resume happened: the stale-error re-arm counts from it, so an old failed run on
# the other computer does not fire the copy before its next scheduled time.
SKIP_MISSED_RESUMED_AT = "skip_missed_resumed_at"
# ``paused_at`` of a pause for a run of unknown outcome that ``pause all`` found in place
# (cron/pause_all.py): when that run settles, the job returns to pause all's hold. Any new pause
# or activation drops it, so a stale value never outlives the pause it was recorded for.
HELD_BY_PAUSE_ALL = "pause_all_held_at"


def pause_fields(reason: Optional[str], now: str, *, skip_missed: bool = False) -> dict[str, Any]:
    """The update that pauses a job at *now* (ISO)."""
    fields = {"enabled": False, "state": "paused", "paused_at": now, "paused_reason": reason}
    return {**fields, SKIP_MISSED_ON_RESUME: True} if skip_missed else fields


def resume_fields(job: dict[str, Any]) -> dict[str, Any]:
    """The update that resumes the normalized record *job*; ``ValueError`` when its one-shot time
    has passed.

    A recurring job paused across one of its slots must not lose that slot silently: the stored
    ``next_run_at`` (already past) survives resume as the due instant, and the ordinary late /
    catch-up / ``cron.catch_up_missed`` policy in the due scan decides what happens to it — one
    fire or a logged skip, never a silent re-anchor past it (#113603). One-shots and future
    instants recompute from now as before.
    """
    # health: allow PLC0415 -- cron.jobs imports this module at its top
    from cron import jobs as store

    stored_next = job.get("next_run_at")
    stored_dt = store._parse_aware(stored_next) if stored_next else None
    skip_missed = bool(job.get(SKIP_MISSED_ON_RESUME))
    if (
        job["schedule"].get("kind") in {"cron", "interval"}
        and not skip_missed
        and stored_dt is not None
        and store._instant_at_or_before(stored_dt, store._hermes_now())
    ):
        next_run_at = stored_next
        logger.info(
            "Job '%s' resumed with occurrence %s that elapsed while paused kept due; the next "
            "tick fires it (late/catch-up) or logs the skip.",
            job.get("name", job["id"]), stored_next)
    else:
        next_run_at = store.compute_next_run(job["schedule"], timezone=job.get("timezone"))
    next_dt = store._parse_aware(next_run_at) if next_run_at else None
    if job["schedule"].get("kind") == "once" and (next_run_at is None or (
            skip_missed and next_dt is not None
            and store._instant_at_or_before(next_dt, store._hermes_now()))):
        run_at = job["schedule"].get("run_at", "unknown")
        raise ValueError(
            f"Cannot resume: one-shot time {run_at} is in the past "
            f"(grace window: {0 if skip_missed else store.ONESHOT_GRACE_SECONDS}s) and will never fire.")
    return {
        "enabled": True,
        "state": "scheduled",
        "paused_at": None,
        "paused_reason": None,
        "next_run_at": next_run_at,
        **({SKIP_MISSED_ON_RESUME: None, SKIP_MISSED_RESUMED_AT: store._hermes_now().isoformat()}
           if skip_missed else {}),
    }


def drop_stale_hold(updated: dict[str, Any], updates: dict[str, Any]) -> None:
    """A new pause replaces the one pause all held; a resume, run-now or enabling edit ends it."""
    if HELD_BY_PAUSE_ALL not in updates and ("paused_at" in updates or updates.get("enabled") is True):
        updated.pop(HELD_BY_PAUSE_ALL, None)


def activate(job: dict[str, Any]) -> None:
    """Clear pause markers in place so *job* is runnable again."""
    job.update(enabled=True, state="scheduled", paused_at=None, paused_reason=None)
    job.pop(SKIP_MISSED_ON_RESUME, None)
    job.pop(HELD_BY_PAUSE_ALL, None)
