"""Manual runs are EXTRA fires: a run-now (``cronjob run``, ``hermes cron run``, dashboard Run,
gateway-forwarded ``trigger_job``) leaves the job's pending scheduled occurrence and its
``repeat`` budget alone. Without this a test-fire of an ``in 30m`` reminder completed the
one-shot and the real reminder never fired; a recurring ``repeat.times=N`` job lost one of N.

The claim (``claim_job_for_fire``) decides once, under the jobs lock, and stamps the pending
slot on ``fire_claim["extra_slot"]``; every later step (``claim_dispatch``, ``mark_job_run``)
reads that stamp, so a crash between claim and completion leaves ``next_run_at`` on the slot.
"""
from datetime import datetime
from typing import Any, Optional

RESTORE_KEY = "manual_run_restore_at"  # trigger_job's overwritten next_run_at
_CLAIM_KEY = "extra_slot"


def queued(job: dict[str, Any]) -> bool:
    """A ``trigger_job`` run-now not claimed yet: ``next_run_at`` still holds its "now" stamp and
    the overwritten slot waits in RESTORE_KEY. This pair IS the durable manual intent, so the tick's
    pre-run advance leaves such a job alone (the claim restores the slot and owns the advance)."""
    marker = job.get("manual_run_at")
    return marker is not None and marker == job.get("next_run_at") and RESTORE_KEY in job


def restore_target(job: dict[str, Any]) -> Optional[str]:
    """The slot a new ``trigger_job`` must save: a repeated trigger before the claim keeps the
    first trigger's saved slot, never that trigger's own "now"."""
    from cron.occurrences import pending_slot_instant

    if queued(job):
        return job.get(RESTORE_KEY)
    # A tick may already have advanced next_run_at while its due worker waits in the pool.
    return pending_slot_instant(job) or job.get("next_run_at")


def _future_slot(value: Any, now: datetime) -> Optional[str]:
    from cron.jobs import _parse_aware

    parsed = _parse_aware(value) if isinstance(value, str) else None
    return value if parsed is not None and parsed > now else None


def pending_slot(job: dict[str, Any], now: datetime, manual_fire: bool) -> Optional[str]:
    """The still-future scheduled instant an explicit run-now must leave in place, or None when
    this fire IS the scheduled occurrence (a tick, a provider fire, or a run-now once the slot
    is already due: nothing to preserve, no double fire)."""
    stored = job.get("next_run_at")
    if job.get("manual_run_at") == stored:  # trigger_job replaced next_run_at with "now"
        return _future_slot(job.get(RESTORE_KEY), now)
    return _future_slot(restore_target(job), now) if manual_fire else None


def stamp_claim(job: dict[str, Any], slot: str) -> None:
    """Mark the fresh ``fire_claim`` as an extra fire and put ``next_run_at`` back on *slot* in the
    same save, so the scheduled occurrence survives a crash before ``mark_job_run``."""
    job["fire_claim"][_CLAIM_KEY] = slot
    job["next_run_at"] = slot
    job.pop(RESTORE_KEY, None)


_SLOT_FIELDS = ("next_run_at", "pending_slot", RESTORE_KEY)
_SCHEDULE_FIELDS = (*_SLOT_FIELDS, "schedule", "timezone", "enabled", "state", "manual_run_at")


def claim_slot(job: dict[str, Any], now: datetime, manual_fire: bool, *, save_manual_undo: bool) -> Optional[dict[str, Any]]:
    from cron.jobs import compute_next_run

    undo = {key: job[key] for key in _SLOT_FIELDS if key in job} if save_manual_undo else None
    slot = pending_slot(job, now, manual_fire)
    job.pop("pending_slot", None)
    if slot:
        stamp_claim(job, slot)
    elif job.get("schedule", {}).get("kind") in {"cron", "interval"}:
        nxt = compute_next_run(job["schedule"], now.isoformat(), timezone=job.get("timezone"))
        if nxt:
            job["next_run_at"] = nxt
    return undo


def release_unstarted_manual_claim(claimed_job: dict[str, Any]) -> bool:
    """Release only an unchanged claim. Restore its schedule as a unit, never across an edit or a tick."""
    from cron.jobs import _under_fire_fence, _with_job, save_jobs

    claim = claimed_job.get("fire_claim")
    undo = claimed_job.get("_unstarted_undo")
    if not isinstance(claim, dict) or not claim.get("by") or not isinstance(undo, dict) or claimed_job.get("execution_id"):
        return False

    def apply(jobs, _i, job):
        if job.get("fire_claim") != claim:
            return False
        job["fire_claim"] = None
        if all(job.get(key) == claimed_job.get(key) and (key in job) == (key in claimed_job) for key in _SCHEDULE_FIELDS):
            for key in _SLOT_FIELDS:
                job.pop(key, None)
            job.update(undo)
        save_jobs(jobs)
        return True

    job_id = claimed_job["id"]
    return _under_fire_fence(job_id, lambda: _with_job(job_id, apply, False))


def keep_moved_slot(before: dict[str, Any], after: dict[str, Any], now: datetime) -> None:
    """An edit gave a one-shot another time: that is a new occurrence, so nothing the old one did may
    use it up. ``repeat`` gets room for it, a run in flight becomes an extra fire that leaves it
    pending, and a dispatch whose run has not started is dropped (``moved_away`` refuses its claim)."""
    from cron.constants import FIRE_CLAIM_TTL_SECONDS
    from cron.jobs import _claim_is_live
    from cron.occurrences import scheduled_instant

    schedule = after.get("schedule", {})
    # The schedule's own time, never next_run_at: a run-now, a resume or a timezone edit rewrites that one too.
    moved = scheduled_instant(schedule.get("run_at")) != scheduled_instant(before.get("schedule", {}).get("run_at"))
    slot = schedule.get("run_at") if after.get("state") == "paused" else after.get("next_run_at")
    if schedule.get("kind") != "once" or not slot or not moved:
        return
    after["next_run_at"] = slot  # an edit while paused leaves it on the old time
    repeat = after.get("repeat") or {}
    times = repeat.get("times") or 0
    if 0 < times <= repeat.get("completed", 0):
        after["repeat"] = {**repeat, "completed": times - 1}
    claim = after.get("fire_claim")
    if isinstance(claim, dict) and _claim_is_live(claim, now, FIRE_CLAIM_TTL_SECONDS):
        after["fire_claim"] = {**claim, _CLAIM_KEY: slot}
    elif after.get("run_claim"):
        after["run_claim"] = None


def moved_away(job: dict[str, Any], occurrence: Optional[str]) -> bool:
    """Whether a fire for *occurrence* is late to a one-shot that an edit has since moved to a later time."""
    from cron.occurrences import scheduled_instant

    fired, stored = scheduled_instant(occurrence), scheduled_instant(job.get("next_run_at"))
    return (job.get("schedule", {}).get("kind") == "once" and fired is not None and stored is not None
            and datetime.fromisoformat(fired) < datetime.fromisoformat(stored))


def is_extra(job: dict[str, Any]) -> Optional[str]:
    """The pending slot this fire leaves in place, or None when the fire is the scheduled occurrence."""
    claim = job.get("fire_claim")
    return claim.get(_CLAIM_KEY) if isinstance(claim, dict) else None


_MARKERS = ("manual_run_at", RESTORE_KEY, "manual_run_prompt")


def held_markers(job: dict[str, Any]) -> dict[str, Any]:
    """The run-now markers of a ``trigger_job`` that landed while this extra fire was in flight: the
    claim popped RESTORE_KEY in its own save, so a ``queued`` job at completion was triggered
    after the claim (``fire_claim.at`` cannot tell: the heartbeat refreshes it). That trigger is
    its own run-now, so the caller puts these back after the outcome clears the markers."""
    return {key: job[key] for key in _MARKERS if key in job} if queued(job) else {}


def reschedule(job: dict[str, Any], at: str) -> None:
    """Move ``next_run_at`` from a failure-path planner (the quota hold). A queued
    run-now's marker moves with it: the run-now is delayed, not turned into a scheduled fire that
    would spend a repeat run and drop the slot saved in RESTORE_KEY."""
    if queued(job):
        job["manual_run_at"] = at
    job["next_run_at"] = at


def settle(job: dict[str, Any], now: str) -> None:
    """After an extra fire: ``repeat.completed`` untouched, the job keeps its pending slot, and a
    run-now queued during the run (``queued``) is left for its own claim. A slot that passed while
    the run was in flight: a one-shot fires at once; a recurring job DROPS it and takes its next
    natural occurrence, as on a scheduled run (the tick's pre-run advance has usually moved it
    already, and keeping it due would make every tick during the run log a lost-claim fire)."""
    from cron.jobs import compute_next_run

    if queued(job) or _future_slot(job.get("next_run_at"), datetime.fromisoformat(now)):
        return
    if job.get("schedule", {}).get("kind") == "once":
        job["next_run_at"] = now
    else:
        job["next_run_at"] = compute_next_run(
            job["schedule"], now, timezone=job.get("timezone")) or job.get("next_run_at")
