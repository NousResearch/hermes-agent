"""Pause every active job in the current profile, and resume only the ones that pause paused.

``pause_all`` stamps each job it pauses with :data:`PAUSE_ALL_REASON` in the ordinary
``paused_reason`` field (the one ``pause_job`` already writes); ``resume_all`` resumes exactly the
jobs still carrying that reason. A job the user paused by itself, one created paused, or one a
pairing revoke or the scheduler paused has a different reason and stays paused. A job that is
running when ``pause_all`` runs finishes its run: pausing only stops future fires.

The store is the calling profile's (``cron.jobs`` resolves it from the active ``HERMES_HOME`` at
call time), so neither call reaches another profile's jobs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from cron.jobs import (
    is_job_runnable,
    is_terminal_job,
    load_jobs,
    pause_job,
    resume_job,
)

# The marker ``resume_all`` matches. Fixed text, not a translated string: a stored reason must keep
# matching whatever language the user later switches to.
PAUSE_ALL_REASON = "Paused by pause all (resume all resumes it)"


@dataclass(frozen=True)
class PauseAllResult:
    paused: list[dict[str, Any]] = field(default_factory=list)


@dataclass(frozen=True)
class ResumeAllResult:
    resumed: list[dict[str, Any]] = field(default_factory=list)
    # Paused for any other reason (by the user, created paused, revoked, auto-paused): left alone.
    kept_paused: list[dict[str, Any]] = field(default_factory=list)
    # Paused by pause all but refused by resume_job (a one-shot whose time passed): still paused.
    failed: list[tuple[dict[str, Any], str]] = field(default_factory=list)


def _is_paused(job: dict[str, Any]) -> bool:
    return not is_job_runnable(job) and not is_terminal_job(job)


def pause_all() -> PauseAllResult:
    """Pause every job that would fire, tagging each with :data:`PAUSE_ALL_REASON`."""
    paused = []
    for job in load_jobs():
        if not is_job_runnable(job) or is_terminal_job(job):
            continue
        updated = pause_job(job["id"], reason=PAUSE_ALL_REASON)
        if updated:
            paused.append(updated)
    return PauseAllResult(paused=paused)


def resume_all() -> ResumeAllResult:
    """Resume the jobs ``pause_all`` paused; report the paused jobs it leaves alone."""
    resumed, kept, failed = [], [], []
    for job in load_jobs():
        if not _is_paused(job):
            continue
        if job.get("paused_reason") != PAUSE_ALL_REASON:
            kept.append(job)
            continue
        try:
            updated = resume_job(job["id"])
        except ValueError as exc:
            failed.append((job, str(exc)))
            continue
        if updated:
            resumed.append(updated)
    return ResumeAllResult(resumed=resumed, kept_paused=kept, failed=failed)
