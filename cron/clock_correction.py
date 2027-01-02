"""Recurring jobs parked on a clock that ran far ahead and was then set back.

A board without a clock chip, a dead battery or a resumed VM can run for a while with the wall
clock years ahead. Every recurring job that runs, is created or is edited then gets a
``next_run_at`` in that future, and after the clock is corrected it silently waits for it.

A far-away next run alone proves nothing (yearly crons, explicit start times). The hint is a
stamp this store wrote when it last computed the next run and that now lies in the future. That
also happens on a machine that boots with its clock BEHIND and has yet to sync, where the record
is right and the present is wrong. So nothing is touched until the stamp has stayed in the future
for ``CONFIRM_SECONDS`` of real time; a clock that syncs meanwhile ends the suspicion.
"""
from __future__ import annotations

import logging
from datetime import datetime
from time import monotonic
from typing import Any, Optional

from cron.constants import is_recurring

logger = logging.getLogger("cron.jobs")

# Time sync after a boot needs seconds to a few minutes, longer behind a slow network. Waiting too
# long only delays a parked job a little more; too short would rewrite correct schedules.
CONFIRM_SECONDS = 15 * 60
# When ``next_run_at`` was last rewritten without a run (an edit, a skipped miss): those writes
# leave none of the other stamps behind.
SET_AT_KEY = "next_run_set_at"

# (store directory, job id) -> (future stamp, monotonic time it was first seen). Guarded by the
# jobs lock; in memory only, so a restart starts the wait again.
_suspects: dict[tuple[str, str], tuple[str, float]] = {}


def forget_stores(stores: set[str]) -> None:
    """Time away from the ticker cannot count towards clock confirmation."""
    from cron.jobs import _jobs_file_lock

    with _jobs_file_lock:
        for key in list(_suspects):
            if key[0] in stores:
                del _suspects[key]


def _seconds_ahead(value: Any, now: datetime) -> Optional[float]:
    """How far the stamp *value* lies after *now*. None for a naive stamp: a change of the system
    timezone alone would move it."""
    from cron.jobs import _elapsed_seconds
    from cron.occurrences import scheduled_instant

    instant = scheduled_instant(value)
    return None if instant is None else _elapsed_seconds(datetime.fromisoformat(instant), now)


def _future_stamp(job: dict[str, Any], slot: Optional[str], now: datetime) -> Optional[str]:
    """A stamp from after *now* that the next run *slot* can have been computed at (so not later than
    it), or None. Only stamps written as the clock's "now" count."""
    from cron import extra_fire, quota_hold

    ahead = _seconds_ahead(slot, now)
    if ahead is None or not is_recurring(job):
        return None
    job = {**job, "next_run_at": slot}
    stamps = [job.get("last_run_at")]
    # A quota hold is made in the same save as ``last_run_at``, so older stamps say nothing about
    # it, and it moves a queued run-now's ``manual_run_at`` to the provider's reopening time.
    if job.get(quota_hold.STATE_KEY) != job.get("next_run_at"):
        stamps += [job.get("created_at"), job.get(SET_AT_KEY)]
        if extra_fire.queued(job):
            stamps.append(job.get("manual_run_at"))
        for key, field in (("last_dispatch", "dispatched_at"), ("fire_claim", "at")):
            record = job.get(key)
            stamps.append(record.get(field) if isinstance(record, dict) else None)
    return next((s for s in stamps if 0 < (_seconds_ahead(s, now) or 0) <= ahead), None)


def keep_proof(job: dict[str, Any], now: datetime) -> None:
    """Called before a run-now overwrites ``fire_claim`` or ``last_run_at``. It leaves the pending slot
    in place, so a future stamp that shows the slot was computed on a wrong clock must outlive it."""
    from cron import extra_fire

    if stamp := _future_stamp(job, extra_fire.restore_target(job), now):
        job[SET_AT_KEY] = stamp


def _confirmed(store: str, job: dict[str, Any], stamp: Optional[str]) -> bool:
    """Whether the same future *stamp* has been seen for ``CONFIRM_SECONDS``; None forgets it."""
    key = (store, str(job.get("id")))
    if stamp is None:
        _suspects.pop(key, None)
        return False
    seen = _suspects.get(key)
    if seen is None or seen[0] != stamp:
        seen = _suspects[key] = (stamp, monotonic())
    return monotonic() - seen[1] >= CONFIRM_SECONDS


def reanchor(job: dict[str, Any], scan: Any, next_run: Optional[str]) -> Optional[str]:
    """The next run the due scan should judge: *next_run*, or one recomputed from the present (and
    persisted) once it is confirmed that the clock was set back. Always the schedule's own next
    occurrence, so nothing fires at once and no slot is replayed."""
    from cron import extra_fire, quota_hold, unreachable_retry
    from cron.jobs import (
        FIRE_CLAIM_TTL_SECONDS, _claim_is_live, _job_running_in_this_process, compute_next_run)

    now = scan.now
    ahead = _seconds_ahead(next_run, now)
    # A due run-now is judged by the slot it gives back, so pressing it does not restart the wait. It is
    # never moved itself: the recomputed run below is always later than one that is due.
    due = ahead is not None and ahead <= 0
    stamp = _future_stamp(job, extra_fire.restore_target(job) if due else next_run, now)
    if (not _confirmed(scan.store_key, job, stamp) or _job_running_in_this_process(str(job["id"]))
            or _claim_is_live(job.get("fire_claim"), now, FIRE_CLAIM_TTL_SECONDS)):
        return next_run
    fresh = compute_next_run(job["schedule"], now.isoformat(), timezone=job.get("timezone"))
    fresh_ahead = _seconds_ahead(fresh, now)
    if fresh is None or fresh_ahead is None or ahead is None or fresh_ahead >= ahead:
        return next_run
    _release_ledgers(job["id"], now)
    logger.warning(
        "Job '%s': the clock was set back (stored stamp %s is in the future); next run moved from "
        "%s to %s", job.get("name", job["id"]), stamp, next_run, fresh)
    # Parked retries, provider holds and a pending run-now were all timed on the wrong clock.
    for record in (job, scan.find(job["id"])):
        quota_hold.clear_state(record)
        unreachable_retry.clear_state(record)
        for key in extra_fire._MARKERS:
            record.pop(key, None)
    job["next_run_at"] = fresh
    scan.persist(job["id"], next_run_at=fresh)
    return fresh


def _release_ledgers(job_id: str, now: datetime) -> None:
    """Undo what runs under the wrong clock left in the ledgers: they completed slots that are
    still to come (one claimed by now is a real, slightly early run and stays completed), and
    their failure alert would mute repeats until that future date.
    Runs before the job record changes, so a ledger error leaves the repair for the next tick."""
    from cron import executions, incidents
    from cron.occurrences import scheduled_instant

    with executions._transaction() as conn:
        rows = conn.execute(
            "SELECT id, claimed_at FROM executions WHERE job_id=? AND status='completed' "
            "AND scheduled_instant>?", (job_id, scheduled_instant(now.isoformat()))).fetchall()
        conn.executemany(
            "UPDATE executions SET scheduled_instant=NULL WHERE id=?",
            [(row["id"],) for row in rows if (_seconds_ahead(row["claimed_at"], now) or 0) > 0])
    with incidents._transaction() as conn:
        rows = conn.execute(
            "SELECT id, alerted_at FROM cron_incidents WHERE job_id=?", (job_id,)).fetchall()
        conn.executemany(
            "UPDATE cron_incidents SET alerted_at=NULL WHERE id=?",
            [(row["id"],) for row in rows if (_seconds_ahead(row["alerted_at"], now) or 0) > 0])
