"""Routines that run when the user comes back to Hermes after time away (``"on return after 30m"``).

A ``return`` schedule never comes due on the clock: ``compute_next_run`` answers None for it, so the
due scan never picks it. Instead the gateway's housekeeping thread samples presence once a tick
(``observe``) and, when the newest input follows a gap of at least a job's ``away_minutes``, queues
that job for the next tick with the absence as one-fire context (``fire_return_jobs``).

Presence is the Desktop and Webapp windows' own ``client.activity`` reports
(``gateway.session_presence.newest_reported_input``): the OS idle clock on macOS/Windows, input
inside the Hermes window elsewhere. Input the gateway merely saw (a ``prompt.submit``) does not
count, because a script driving ``hermes chat -q`` at 3am submits prompts too.

The newest input time is kept in ``<launch home>/cron/presence.json``, so a gateway restarted while
the user was away still sees the gap; with no record, the first sample is only a baseline, never a
fire. A return moves that record only after every profile's fire pass finished, and each queued job
is stamped with the absence it answered (``RETURN_STAMP``), so a pass that failed half-way retries
on the next tick without firing the finished half twice. The gap is measured between two samples,
so it can read up to one tick (60s) longer than the real absence.
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

logger = logging.getLogger(__name__)

KIND = "return"
DEFAULT_AWAY_MINUTES = 30
MIN_AWAY_MINUTES = 5
RETURN_STAMP = "return_answered_since"  # the absence start (wall time) a job last fired for
_PHRASE = re.compile(
    r"^(?:on return|when i (?:return|come back|get back|am back)|when i'm back)"
    r"(?:\s+after\s+(?P<away>.+?))?(?:\s+away)?$")


def parse_return_schedule(text: str) -> Optional[dict[str, Any]]:
    """``{"kind": "return", "away_minutes": N, "display": "on return after Nm"}`` for a return
    phrase (``"on return"``, ``"when I come back after 2h away"``), None for any other text. The
    display is itself a return phrase, so an editor that saves it back keeps the schedule."""
    match = _PHRASE.match(" ".join(text.lower().split()))
    if match is None:
        return None
    minutes = DEFAULT_AWAY_MINUTES
    if match["away"]:
        from cron.jobs import parse_duration
        minutes = parse_duration(match["away"])
    if minutes < MIN_AWAY_MINUTES:
        raise ValueError(f"A return routine needs at least {MIN_AWAY_MINUTES}m away, got {minutes}m.")
    away = f"{minutes // 60}h" if minutes % 60 == 0 else f"{minutes}m"
    return {"kind": KIND, "away_minutes": minutes, "display": f"on return after {away}"}


def _read_last(path: Path) -> Optional[float]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig")).get("last_input")
    except (OSError, ValueError, AttributeError):
        return None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _write_last(path: Path, value: float) -> None:
    from utils import atomic_write_text
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps({"last_input": value}))


def observe(runner, path: Path, now: Optional[float] = None) -> Optional[tuple[float, float]]:
    """Sample presence; ``(newest_input, last_active)`` wall times when this sample shows the user
    came back after at least ``MIN_AWAY_MINUTES``, else None. Any other new input moves the record
    in *path* at once; a return leaves it for ``commit`` once the fire pass is done."""
    from gateway.session_presence import newest_reported_input
    reported = newest_reported_input(runner)
    if reported is None:
        return None
    newest = (time.time() if now is None else now) - (time.monotonic() - reported)
    last = _read_last(path)
    if last is not None and newest <= last + 1:
        return None
    if last is not None and newest - last >= MIN_AWAY_MINUTES * 60:
        return newest, last
    _write_last(path, newest)
    return None


def _context(away_seconds: float, last_active: float) -> str:
    from datetime import datetime

    from hermes_time import now as hermes_now
    since = datetime.fromtimestamp(last_active, tz=hermes_now().tzinfo).strftime("%H:%M")
    return (f"This run was started because the user came back after about "
            f"{round(away_seconds / 60)} minutes away (last active at {since}).")


def _queue(job_id: str, away_seconds: float, last_active: float) -> bool:
    """Queue one return job for the next tick, all checks and the write under the store lock, so a
    Pause or edit that lands first wins. Unlike ``trigger_job`` it never enables or un-pauses."""
    from cron import extra_fire
    from cron.jobs import _hermes_now, _with_job, is_job_runnable, is_terminal_job, save_jobs

    def apply(jobs, _i, job):
        schedule = job.get("schedule") or {}
        if (schedule.get("kind") != KIND or not is_job_runnable(job) or is_terminal_job(job)
                or job.get(RETURN_STAMP) == last_active
                or away_seconds < float(schedule.get("away_minutes") or DEFAULT_AWAY_MINUTES) * 60):
            return False
        stamp = _hermes_now().isoformat()
        job.update({"next_run_at": stamp, "manual_run_at": stamp,
                    extra_fire.RESTORE_KEY: extra_fire.restore_target(job),
                    "manual_run_prompt": _context(away_seconds, last_active), RETURN_STAMP: last_active})
        save_jobs(jobs)
        return True

    return bool(_with_job(job_id, apply, missing=False))


def fire_return_jobs(newest: float, last_active: float) -> list[str]:
    """Queue every runnable return job of the bound cron store whose ``away_minutes`` the absence
    reached and that has not answered this absence yet; the ids queued."""
    from cron.jobs import load_jobs
    away = newest - last_active
    return [job["id"] for job in load_jobs()
            if (job.get("schedule") or {}).get("kind") == KIND and _queue(job["id"], away, last_active)]


def housekeeping_chore(runner, homes: Callable[[], Iterable[Path]]) -> Callable[[], None]:
    """The gateway housekeeping chore: one presence sample per tick, then a fire pass in each home
    the cron ticker serves (*homes*); the record moves only when every pass finished."""
    from cron.scheduler_provider import _profile_cron_scope
    from hermes_constants import get_hermes_home
    path = get_hermes_home() / "cron" / "presence.json"

    def chore() -> None:
        returned = observe(runner, path)
        if returned is None:
            return
        logger.info("User back after %.0f min away; checking return routines", (returned[0] - returned[1]) / 60)
        failed = False
        for home in homes():
            try:
                with _profile_cron_scope(home):
                    fire_return_jobs(*returned)
            except Exception:
                failed = True
                logger.warning("Return routines in %s not checked; retrying next tick", home, exc_info=True)
        if not failed:
            _write_last(path, returned[0])

    return chore
