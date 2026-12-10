"""Routines that run when the user comes back to Hermes after time away (``"on return after 30m"``).

A ``return`` schedule never comes due on the clock: ``compute_next_run`` answers None for it, so the
due scan never picks it. Instead the gateway's housekeeping thread samples presence once a tick
(``observe``) and, when the newest input follows a gap of at least a job's ``away_minutes``, fires
that job through ``trigger_job`` with the absence as one-fire context (``fire_return_jobs``).

Presence is the Desktop and Webapp windows' own ``client.activity`` reports
(``gateway.session_presence``): the OS idle clock on macOS/Windows, input inside the Hermes window
elsewhere. Input the gateway merely saw (a ``prompt.submit``) does not count, because a script
driving ``hermes chat -q`` at 3am submits prompts too and would read as the user coming back.

The newest input time is kept in ``<launch home>/cron/presence.json``, so a gateway restarted while
the user was away (an update overnight) still sees the gap; with no record, the first sample is only
a baseline, never a fire. The gap is measured between two samples, so it can read up to one tick
(60s) longer than the real absence.
"""
from __future__ import annotations

import json
import logging
import re
import time
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

KIND = "return"
DEFAULT_AWAY_MINUTES = 30
MIN_AWAY_MINUTES = 5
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


def _newest_report(runner, now: float) -> Optional[float]:
    """Wall time of the newest reported input on any live client connection, or None."""
    from gateway.session_authorities import all_authorities
    from gateway.session_presence import active_clients
    authorities = all_authorities(runner)
    if not authorities:
        return None
    idles = [client["idle_seconds"] for client in active_clients(authorities[0], reported_only=True)
             if client.get("idle_seconds") is not None]
    return now - min(idles) if idles else None


def _read_last(path: Path) -> Optional[float]:
    try:
        value = json.loads(path.read_text(encoding="utf-8-sig")).get("last_input")
    except (OSError, ValueError, AttributeError):
        return None
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def observe(runner, path: Path, now: Optional[float] = None) -> Optional[tuple[float, float]]:
    """Sample presence; ``(away_seconds, last_active_wall)`` when this sample shows the user came
    back after at least ``MIN_AWAY_MINUTES``, else None. Records the newest input in *path*."""
    now = time.time() if now is None else now
    newest = _newest_report(runner, now)
    if newest is None:
        return None
    last = _read_last(path)
    if last is not None and newest <= last + 1:
        return None
    from utils import atomic_write_text
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(path, json.dumps({"last_input": newest}))
    if last is None or newest - last < MIN_AWAY_MINUTES * 60:
        return None
    return newest - last, last


def _context(away_seconds: float, last_active: float) -> str:
    from datetime import datetime

    from hermes_time import now as hermes_now
    since = datetime.fromtimestamp(last_active, tz=hermes_now().tzinfo).strftime("%H:%M")
    return (f"This run was started because the user came back after about "
            f"{round(away_seconds / 60)} minutes away (last active at {since}).")


def fire_return_jobs(away_seconds: float, last_active: float) -> list[str]:
    """Fire every runnable return job of the bound profile whose ``away_minutes`` the absence
    reached; the ids fired."""
    from cron.jobs import is_job_runnable, is_terminal_job, load_jobs, trigger_job
    fired = []
    for job in load_jobs():
        schedule = job.get("schedule") or {}
        if schedule.get("kind") != KIND or not is_job_runnable(job) or is_terminal_job(job):
            continue
        if away_seconds < float(schedule.get("away_minutes") or DEFAULT_AWAY_MINUTES) * 60:
            continue
        try:
            trigger_job(job["id"], extra_prompt=_context(away_seconds, last_active))
            fired.append(job["id"])
        except ValueError as exc:
            logger.warning("Return routine %s not fired: %s", job.get("name") or job["id"], exc)
    return fired


def housekeeping_chore(runner, for_each_profile: Callable[[Callable[[str], Any]], None]) -> Callable[[], None]:
    """The gateway housekeeping chore: one presence sample per tick, then a fire pass per served
    profile when it shows a return."""
    from hermes_constants import get_hermes_home
    path = get_hermes_home() / "cron" / "presence.json"

    def chore() -> None:
        returned = observe(runner, path)
        if returned is None:
            return
        logger.info("User back after %.0f min away; checking return routines", returned[0] / 60)
        for_each_profile(lambda _label: fire_return_jobs(*returned))

    return chore
