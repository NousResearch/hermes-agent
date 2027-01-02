"""Exact scheduled identities, independent of mutable jobs.json dispatch stamps, plus the
profile-local stale-schedule catch-up counter marker."""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone, UTC
import hashlib
import logging
import os
import secrets
import sqlite3
import threading

logger = logging.getLogger(__name__)

# The ticker fires up to one tick after a slot; a spread never reaches into the catch-up window.
_SPREAD_TICK_SLACK_SECONDS = 60


def _spread_salt():
    """Profile-local random salt, created once and kept, so offsets survive restarts but differ
    between installs that share job ids. Empty when the store cannot hold it (offsets then key on
    job and slot only, still stable)."""
    from cron.jobs import _current_cron_store

    path = _current_cron_store().cron_dir / "spread_salt"
    try:
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(secrets.token_hex(16))
    except FileExistsError:
        pass
    except OSError:
        return ""
    try:
        return path.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return ""


def _spread_grace_seconds(job, schedule, grace_minutes, raw_instant, instant_iso):
    """Grace window anchored to the slot in the job's schedule timezone (not wall clock) so
    irregular cron schedules keep the exact same jitter bound and offset across restarts."""
    from cron import jobs as _jobs, jobs_time

    override = jobs_time.grace_seconds_override(grace_minutes)
    if override is not None:
        return max(override, _jobs._MIN_GRACE_SECONDS)
    expr = schedule.get("expr") if isinstance(schedule, dict) else None
    if expr and _jobs._ensure_croniter() and _jobs.croniter is not None:
        try:
            anchor = _jobs._parse_aware(raw_instant) if isinstance(raw_instant, str) else None
            if anchor is None:
                anchor = datetime.fromisoformat(instant_iso)
            zone = jobs_time.zone_for_job(job)
            if zone is not None:
                anchor = anchor.astimezone(zone)
            next_slot = _jobs.croniter(expr, anchor).get_next(datetime)
            gap = (next_slot.astimezone(UTC) - anchor.astimezone(UTC)).total_seconds()
            if gap > 0:
                return max(_jobs._MIN_GRACE_SECONDS, min(int(gap / 2), _jobs._MAX_GRACE_SECONDS))
        except (ValueError, TypeError, KeyError, OverflowError):
            logger.debug("Falling back to cached cadence for expr %r", expr, exc_info=True)
    return _jobs._compute_grace_seconds(schedule, grace_minutes)


def spread_offset_seconds(job, instant):
    """Fixed late-only start offset for one cron slot of an opted-in job (``jitter_seconds``).

    Deterministic in (local salt, job id, nominal slot), so a restart, a second scan or a restored
    pending slot all wait the same amount, and the slot keeps its nominal identity. Bounded below
    the job's catch-up window so a spread run is never booked as missed. Zero for one-shots and
    interval jobs (their next slot follows the run), for manual fires, and for jobs that did not
    opt in."""
    raw_instant = instant
    instant = scheduled_instant(instant)
    schedule = job.get("schedule") or {}
    if (not job.get("jitter_seconds") or instant is None or schedule.get("kind") != "cron"
            or job.get("manual_run_at") == job.get("next_run_at")):
        return 0
    cap = _spread_grace_seconds(job, schedule, job.get("grace_minutes"), raw_instant, instant) - _SPREAD_TICK_SLACK_SECONDS
    bound = min(int(job["jitter_seconds"]), max(0, cap))
    key = f"{_spread_salt()}|{job['id']}|{instant}".encode()
    return int.from_bytes(hashlib.sha256(key).digest()[:8], "big") % (bound + 1)


def spread_holds(job, due_at, now):
    """Whether an opted-in job's due slot is still inside its spread offset (not due yet). Stamps
    the offset on the dispatch snapshot so lateness is judged against the spread start."""
    from cron.jobs import _elapsed_seconds

    offset = spread_offset_seconds(job, job.get("next_run_at"))
    job["_spread_seconds"] = offset
    return offset > 0 and _elapsed_seconds(now, due_at) < offset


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


# The due scan's one executions.db connection (#133883): an open per job recreates and deletes the
# -wal/-shm files and re-runs the pragmas and schema each time. Thread-local; only a scan sets it.
_scan_ledger = threading.local()

_OCCURRENCE_QUERY = ("SELECT id, finished_at, claimed_at FROM executions "
                     "WHERE job_id=? AND scheduled_instant=? AND status='completed'")


@contextmanager
def shared_ledger_connection():
    """Let every ``completed_occurrence()`` call inside this block reuse one read connection,
    opened by the first lookup (a scan with nothing to look up opens none) and closed on exit."""
    _scan_ledger.active, _scan_ledger.conn = True, None
    try:
        yield
    finally:
        _scan_ledger.active = False
        _close_scan_ledger()


def _close_scan_ledger():
    from cron.executions import _lock

    conn, _scan_ledger.conn = _scan_ledger.conn, None
    if conn is not None:
        with _lock:
            conn.close()


def _completed_rows(job_id, instant):
    """The occurrence rows for one job, on the scan's shared connection when a scan is running."""
    from cron.executions import _connect, _lock, _transaction

    if not getattr(_scan_ledger, "active", False):
        with _transaction() as conn:
            return conn.execute(_OCCURRENCE_QUERY, (job_id, instant)).fetchall()
    with _lock:
        # Autocommit SELECT: each lookup reads the latest committed state, like a fresh connection.
        if _scan_ledger.conn is not None:
            try:
                return _scan_ledger.conn.execute(_OCCURRENCE_QUERY, (job_id, instant)).fetchall()
            except sqlite3.Error:
                # A completion that cannot be read lets its slot run again, so a connection that
                # broke mid-scan is replaced and only a fresh one's failure counts.
                logger.debug("Reopening the due scan's ledger connection", exc_info=True)
                _close_scan_ledger()
        _scan_ledger.conn = _connect()
        return _scan_ledger.conn.execute(_OCCURRENCE_QUERY, (job_id, instant)).fetchall()


def completed_occurrence(job, instant):
    """Unknown/failed/pruned attempts cannot prove completion: keep them eligible."""
    from cron.constants import FIRE_CLAIM_SKEW_SECONDS

    instant = scheduled_instant(instant)
    if instant is None:
        return False
    # A skewed early fire (see claim_job_for_fire) legitimately completes just before its slot.
    earliest_real = datetime.fromisoformat(instant) - timedelta(seconds=FIRE_CLAIM_SKEW_SECONDS)
    try:
        rows = _completed_rows(str(job['id']), instant)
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


UPCOMING_RUNS_PREVIEW = 3


def _first_upcoming(job):
    """Where the preview starts: the stored ``next_run_at`` only while it is a coming slot of the
    CURRENT schedule. A paused job keeps the instant of its old schedule across an edit, and a
    retry, provider-hold recovery or run-now parks an extra instant off the schedule."""
    from cron import extra_fire, jobs, jobs_time, unreachable_retry

    schedule, zone = job.get("schedule") or {}, job.get("timezone")
    state = jobs.effective_job_state(job)
    if state == "completed":
        return None
    stored = extra_fire.restore_target(job)
    if state != "paused" and stored:
        if unreachable_retry.is_retry_fire(job, stored):  # an interval restarts from its re-run
            stored = jobs.compute_next_run(schedule, stored, timezone=zone)
        at = jobs._parse_aware(stored, jobs_time.zone_for_job(job))
        if (at is not None and jobs._instant_after(at, jobs._hermes_now())
                and jobs._cron_next_run_matches_expr(schedule, at)):
            return stored
    return jobs.compute_next_run(schedule, timezone=zone)


def upcoming_runs(job, count=UPCOMING_RUNS_PREVIEW):
    """The next ``count`` slots of ``job``'s schedule as ISO strings (for a paused job, the ones it
    would get if resumed now); a finite repeat budget caps the list and a one-shot has at most one.
    Returned to the agent on create/update so a schedule it authored ("weekdays at 9", a cron
    expression) can be checked against the user's intent BEFORE the first fire — the single
    ``next_run_at`` cannot show a wrong weekday rule."""
    from cron.jobs import compute_next_run

    repeat = job.get("repeat") or {}
    if repeat.get("times") is not None:
        count = min(count, repeat["times"] - (repeat.get("completed") or 0))
    runs = []
    try:
        next_run = _first_upcoming(job)
        while next_run and next_run not in runs and len(runs) < count:
            runs.append(next_run)
            next_run = compute_next_run(job["schedule"], next_run, timezone=job.get("timezone"))
    except (ValueError, OverflowError):
        # No further date (a six-field expression can run out, an interval can pass year 9999). The
        # job is already saved: an error here would read as a failed create and invite a duplicate.
        logger.debug("Upcoming runs of job %s end early", job.get("id"), exc_info=True)
    return runs
