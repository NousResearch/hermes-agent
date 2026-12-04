"""Exact scheduled identities, independent of mutable jobs.json dispatch stamps, plus the
profile-local stale-schedule catch-up counter marker."""
from datetime import datetime, timedelta, timezone, UTC
import logging

logger = logging.getLogger(__name__)


def scheduled_instant(value):
    """Canonicalize aware instants; legacy/ambiguous values carry no exact identity."""
    if not isinstance(value, str):
        return None
    try:
        instant = datetime.fromisoformat(value)
        if instant.tzinfo is None:
            return None
        return instant.astimezone(UTC).isoformat()
    except ValueError:
        return None


def completed_occurrence(job, instant):
    """Unknown/failed/pruned attempts cannot prove completion: keep them eligible."""
    from cron.constants import FIRE_CLAIM_SKEW_SECONDS
    from cron.executions import _transaction

    instant = scheduled_instant(instant)
    if instant is None:
        return False
    # A skewed early fire (see claim_job_for_fire) legitimately completes just before its slot.
    earliest_real = datetime.fromisoformat(instant) - timedelta(seconds=FIRE_CLAIM_SKEW_SECONDS)
    try:
        with _transaction() as conn:
            rows = conn.execute(
                "SELECT id, finished_at, claimed_at FROM executions "
                "WHERE job_id=? AND scheduled_instant=? "
                "AND status='completed'", (str(job['id']), instant)
            ).fetchall()
        for row in rows:
            completed_at = scheduled_instant(row["finished_at"] or row["claimed_at"])
            # Legacy or malformed timestamps remain proof; only positively identified poison
            # rows — completions recorded before their claimed occurrence — are ignored.
            if completed_at is None or datetime.fromisoformat(completed_at) >= earliest_real:
                # Both dedup gates (due scan and fire claim) consume the slot on True without a
                # run or a ledger row, so this line is the only trace the skip leaves (#111414).
                logger.warning(
                    "Job '%s' (%s): scheduled occurrence %s was already completed by execution "
                    "%s (finished %s); skipping the due slot without a new run",
                    job.get("name", job.get("id")), job.get("id"), instant, row["id"],
                    row["finished_at"] or row["claimed_at"])
                return True
        return False
    except Exception:
        logger.warning("Cannot check completed occurrence for job %s", job['id'], exc_info=True)
        return False


def redelivered_occurrence_taken(job, occurrence, current_instant):
    """Whether *occurrence*, the slot an external fire names (NAS sends the ``fire_at`` it was
    armed for), is a past slot a run already took: it completed, or it is still in flight. A
    redelivery (the hosted caller timed out while the first delivery waited on a busy ledger, then
    retried) would otherwise claim as an off-tick fire once the first run cleared its claim, and
    run the job twice. In flight is read off the ledger, not the fire claim, because completion
    clears the claim before the ledger row turns ``completed``. Failed, unknown and cancelled
    attempts stay eligible, as for :func:`completed_occurrence`. Raises when the ledger cannot be
    read, so the transport answers a retryable error instead of running twice."""
    from cron.executions import _transaction

    instant = scheduled_instant(occurrence)
    if instant is None or instant == current_instant:
        return False  # no identity, or the job's own current slot (the claim checks that one)
    with _transaction() as conn:
        in_flight = conn.execute(
            "SELECT 1 FROM executions WHERE job_id=? AND scheduled_instant=? "
            "AND status IN ('claimed','running') LIMIT 1", (str(job['id']), instant)).fetchone()
    return in_flight is not None or completed_occurrence(job, instant)


# --- Pending slot: the occurrence a tick took off the schedule but has not yet claimed ---
#
# The tick advances a recurring job's ``next_run_at`` BEFORE dispatch (at-most-once: a crash
# mid-run must not re-fire on every restart). That leaves a window — advance done, fire claim
# not yet taken (interpreter finalizing, executor refusing work, process killed) — in which the
# process exiting loses the occurrence silently: the restarted scan sees a future ``next_run_at``
# and nothing ever ran (#107485). ``pending_slot`` is the durable record of that window: the due
# scan stamps it with the exact stored instant plus the stamping owner, ``claim_job_for_fire``
# (the point after which side effects may exist) clears it, and any explicit rewrite of the
# schedule drops it. A slot still pending once its owner is provably gone (or its lease has
# expired) was never claimed, so it is restored ONCE as the due instant and then flows through
# the ordinary late / fast-forward / ``cron.catch_up_missed`` policy — never N replays.

def pending_slot_stamp(next_run, now):
    """Store value for a recurring occurrence about to be handed to the dispatcher."""
    from cron.jobs import _machine_id

    return {"scheduled_at": next_run, "at": now.isoformat(), "by": _machine_id()}


def unclaimed_pending_slot(job, now):
    """Stored instant of a slot the dispatcher never claimed, or None.

    None for non-recurring jobs and malformed stamps (never a fire) and for a job still in this
    process's running set (its queued worker will claim and clear the slot itself). A stamp by
    THIS process on a job not running here is orphaned (dispatch refused). A stamp by another
    process is honoured while that owner may still be alive within the fire-claim lease — a
    second live gateway on the same store is mid-dispatch, not dead."""
    from cron.constants import FIRE_CLAIM_TTL_SECONDS
    from cron.jobs import _claim_is_live, _job_running_in_this_process, _machine_id

    pending = job.get("pending_slot")
    if not isinstance(pending, dict):
        return None
    slot = pending.get("scheduled_at")
    if job.get("schedule", {}).get("kind") not in {"cron", "interval"} or not isinstance(slot, str):
        return None
    try:
        datetime.fromisoformat(slot)
    except ValueError:
        return None
    if _job_running_in_this_process(str(job.get("id", ""))):
        return None
    if pending.get("by") != _machine_id() and _claim_is_live(pending, now, FIRE_CLAIM_TTL_SECONDS):
        return None
    return slot


def refresh_pending_slots(job_ids) -> int:
    """Re-stamp ``at`` on this process's still-unclaimed ``pending_slot`` stamps for *job_ids*.

    A job queued in this process's pool (behind a long run at ``max_parallel_jobs: 1``) has no
    fire claim yet; once its stamp ages past the lease another process's scan would restore the
    slot and run it, and this process's worker would run it again later. A sync tick that waits
    outside the tick lock keeps its queued stamps fresh with this. Returns stamps refreshed."""
    from cron.jobs import _hermes_now, _jobs_lock, _machine_id, load_jobs, save_jobs

    ids = {str(i) for i in job_ids}
    if not ids:
        return 0
    me, now, refreshed = _machine_id(), _hermes_now().isoformat(), 0
    with _jobs_lock():
        jobs = load_jobs()
        for job in jobs:
            pending = job.get("pending_slot")
            if str(job.get("id")) in ids and isinstance(pending, dict) and pending.get("by") == me:
                pending["at"] = now
                refreshed += 1
        if refreshed:
            save_jobs(jobs)
    return refreshed


def get_catch_up_occurrence_count() -> int:
    """Return the profile-local stale-schedule catch-up count."""
    from cron.jobs import _current_cron_store

    path = _current_cron_store().cron_dir / "catch_up_occurrences"
    try:
        return max(0, int(path.read_text(encoding="utf-8-sig").strip()))
    except (OSError, ValueError):
        return 0


def record_catch_up_occurrence() -> None:
    """Increment the profile-local stale-schedule catch-up counter, best effort."""
    from cron.jobs import _write_marker

    _write_marker("catch_up_occurrences", str(get_catch_up_occurrence_count() + 1), ".count_")
