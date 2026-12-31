"""A stored cron expression that cannot be read: the job says so instead of looking scheduled.

``create``/``edit`` validate expressions, so these come from a hand-edited or imported ``jobs.json``.
The record goes to the recoverable ``state=error`` without a ``next_run_at``; the due scan's existing
missing-``next_run_at`` recovery re-arms it as soon as the expression is readable again.
"""

import logging
from typing import Any

logger = logging.getLogger("cron.jobs")

_PREFIX = "This job's schedule cannot be read: "


def flag_unreadable_schedule(job: dict[str, Any], scan: Any) -> bool:
    """True when *job*'s cron expression is unreadable; the reason is persisted and logged once."""
    from cron import jobs

    schedule = job.get("schedule") or {}
    if schedule.get("kind") != "cron" or not jobs._ensure_croniter() or jobs.croniter is None:
        return False
    try:
        jobs.croniter(schedule.get("expr"))
        return False
    except (ValueError, KeyError, TypeError, AttributeError) as exc:  # CroniterError is a ValueError
        reason = (f"{_PREFIX}{schedule.get('expr')!r} ({exc}). It will not run until you set a new one: "
                  f"hermes cron edit {job.get('id')} --schedule \"0 9 * * *\"")
    if job.get("last_error") != reason or job.get("next_run_at"):
        logger.error("Job '%s' (%s): %s", job.get("name"), job.get("id"), reason)
        scan.persist(job["id"], state="error", next_run_at=None, pending_slot=None, last_error=reason)
    return True


def readable_again(job: dict[str, Any]) -> dict[str, Any]:
    """The fields that undo :func:`flag_unreadable_schedule` once *job* has a readable schedule."""
    if str(job.get("last_error") or "").startswith(_PREFIX):
        return {"state": "scheduled", "last_error": None}
    return {}
