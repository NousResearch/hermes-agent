"""Pause every active job in the current profile, and resume only the ones that pause paused.

``pause_all`` stamps each job it pauses with :data:`PAUSE_ALL_REASON` in the ordinary
``paused_reason`` field (the one ``pause_job`` already writes); ``resume_all`` resumes exactly the
jobs still carrying that reason. A job the user paused by itself, one created paused, or one a
pairing revoke or the scheduler paused has a different reason and stays paused. A job that is
running when ``pause_all`` runs finishes its run: pausing only stops future fires.

Each call edits the loaded records and saves them once, inside one ``_jobs_lock`` section: a pause
another window or process records while the bulk call runs cannot be overwritten by it, and a save
that fails changes no job. The store is the calling profile's (``cron.jobs`` resolves it from the
active ``HERMES_HOME`` at call time), so neither call reaches another profile's jobs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cron import jobs as store
from cron.jobs import (
    _has_pause_marker,
    _is_recoverable_error_job,
    _jobs_lock,
    _normalize_job_record,
    is_job_runnable,
    is_terminal_job,
    load_jobs,
    merge_job_updates,
    pause_job,
    resolve_job_ref,
)
from cron.pause_state import HELD_BY_PAUSE_ALL, pause_fields, resume_fields

# The marker ``resume_all`` matches. Fixed text, not a translated string: a stored reason must keep
# matching whatever language the user later switches to.
PAUSE_ALL_REASON = "Paused by pause all (resume all resumes it)"


@dataclass(frozen=True)
class PauseAllResult:
    paused: list[dict[str, Any]] = field(default_factory=list)
    # Already held for a run whose outcome is not confirmed yet: they stay paused, and once that
    # run settles they return to pause all's hold, so a later ``resume all`` resumes them.
    held: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ResumeAllResult:
    resumed: list[dict[str, Any]] = field(default_factory=list)
    # Paused for any other reason (by the user, created paused, revoked, auto-paused): left alone.
    kept_paused: list[dict[str, Any]] = field(default_factory=list)
    # Paused by pause all but not resumable (a one-shot whose time passed): still paused.
    failed: list[tuple[dict[str, Any], str]] = field(default_factory=list)
    # Held until a run of unknown outcome is confirmed: never re-armed here. Once confirmed, a job
    # pause all covered returns to its hold and needs another ``resume all`` (documented intent).
    pending: list[dict[str, Any]] = field(default_factory=list)


def _finished(job: dict[str, Any]) -> bool:
    """No runs left, the test ``pause_job`` applies: a recurring job in ``state=error`` still fires."""
    return is_terminal_job(job) and not _is_recoverable_error_job(job)


def pause_unless_paused(job_id: str, reason: str, *, permanent: bool = False) -> dict[str, Any] | None:
    """Pause for ``reason`` unless a pause already holds the job; return the pause this call made.

    A fire in flight when ``pause all`` (or the user) paused its job must not restamp that pause
    with its own reason: the fire's receipt lifts the pause it recorded, so a restamped
    ``pause all`` would be resumed by the run it was meant to stop. ``None`` = nothing to lift.

    ``permanent``: the job is broken, not waiting. That replaces a pause something will undo (pause
    all's, or the one an unconfirmed run's receipt lifts), never one the user made.
    """
    from cron.scheduler_authority import recorded_pauses
    with _jobs_lock():
        job = resolve_job_ref(job_id)
        if job is None:
            return None
        if _has_pause_marker(job) and not (permanent and (
                job.get("paused_reason") == PAUSE_ALL_REASON or _pause_key(job) in recorded_pauses())):
            return None
        return pause_job(job["id"], reason=reason)


def pause_for_uncertainty(job_id: str, reason: str) -> tuple[dict[str, Any] | None, bool]:
    """Pause for an unverified admission; return ``(pause made, replaced pause all's)``.

    A pause the user made stays (:func:`pause_unless_paused`). ``pause all``'s marker is replaced,
    since ``resume all`` re-enables anything carrying it and this run may already have executed; the
    second value tells the receipt to restore that marker, not resume, once the run proves terminal.
    """
    with _jobs_lock():
        job = resolve_job_ref(job_id)
        if job is None:
            return None, False
        bulk = _has_pause_marker(job) and job.get("paused_reason") == PAUSE_ALL_REASON
        if _has_pause_marker(job) and not bulk:
            return None, False
        return pause_job(job["id"], reason=reason), bulk


def pause_all() -> PauseAllResult:
    """Pause every job that would fire, tagging each with :data:`PAUSE_ALL_REASON`.

    A job already held for a run of unknown outcome keeps that pause (its receipt must still find
    it) and is marked :data:`HELD_BY_PAUSE_ALL` with that pause's ``paused_at``: once the run
    settles, the receipt hands the job to pause all instead of resuming it. A later resume or
    pause clears the mark (``drop_stale_hold``), so the user's choice stands. Other pauses are not
    touched.
    """
    from cron.scheduler_authority import recorded_pauses
    paused, held, changed = [], [], False
    with _jobs_lock():
        pending, jobs = recorded_pauses(), load_jobs()
        now = store._hermes_now().isoformat()
        for i, job in enumerate(jobs):
            if is_job_runnable(job) and not _finished(job):
                updates, bucket = pause_fields(PAUSE_ALL_REASON, now), paused
            elif _pause_key(job) in pending:
                updates, bucket = {HELD_BY_PAUSE_ALL: job["paused_at"]}, held
            else:
                continue
            updated = job
            if bucket is paused or job.get(HELD_BY_PAUSE_ALL) != job["paused_at"]:
                updated = jobs[i] = merge_job_updates(job, updates)
                changed = True
            bucket.append(_normalize_job_record(updated))
        if changed:
            store.save_jobs(jobs)
    if paused:
        from cron.scheduler import _notify_provider_jobs_changed
        _notify_provider_jobs_changed()
    return PauseAllResult(paused=paused, held=held)


def resume_all() -> ResumeAllResult:
    """Resume the jobs ``pause_all`` paused; report the paused jobs it leaves alone.

    A job held until a run of unknown outcome is confirmed is reported apart and never resumed,
    whichever came first; once that run settles, the next ``resume all`` resumes it."""
    from cron.scheduler_authority import recorded_pauses
    resumed, kept, failed, held = [], [], [], []
    with _jobs_lock():
        pending, jobs = recorded_pauses(), load_jobs()
        for i, job in enumerate(jobs):
            if is_job_runnable(job) or _finished(job):
                continue
            if (restore := pending.get(_pause_key(job))) is not None:
                # Only bulk-held jobs require a second resume after confirmation.
                if restore or job.get(HELD_BY_PAUSE_ALL) == job.get("paused_at"):
                    held.append(job)
                else:
                    kept.append(job)
                continue
            if job.get("paused_reason") != PAUSE_ALL_REASON:
                kept.append(job)
                continue
            try:
                updated = jobs[i] = merge_job_updates(job, resume_fields(_normalize_job_record(job)))
            except ValueError as exc:
                failed.append((job, str(exc)))
                continue
            resumed.append(_normalize_job_record(updated))
        if resumed:
            store.save_jobs(jobs)
    if resumed:
        from cron.scheduler import _notify_provider_jobs_changed
        _notify_provider_jobs_changed()
    return ResumeAllResult(resumed=resumed, kept_paused=kept, failed=failed, pending=held)


def _pause_key(job: dict[str, Any]) -> tuple:
    return job["id"], job.get("paused_at"), job.get("paused_reason")
