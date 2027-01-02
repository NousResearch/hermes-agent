"""Runs a cron job soon after app events asked for it, one run for a burst.

Only a head start: what the job has to do is saved already, and its next scheduled run finds it just the same.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import TYPE_CHECKING, Iterable

from agent.estop import check_paused
from agent.runtime_scope import bind_profile_scope
from cron import jobs
from gateway.cron_fire import cron_run_now_verb
from hermes_constants import get_hermes_home

if TYPE_CHECKING:
    from gateway.run import GatewayRunner

logger = logging.getLogger(__name__)

_SETTLE_SECONDS = 3.0  # a burst arrives over several frames
_GAP_SECONDS = 20.0  # between two runs of one job, so a busy hour is not one model call for each mail
_TRIES = 5

_waiting: dict[tuple[str, str], asyncio.Task[None] | None] = {}
_last_run: dict[tuple[str, str], float] = {}


def start_jobs(runner: GatewayRunner | None, home: Path | None, job_ids: Iterable[str]) -> None:
    """Called on the gateway's loop. Without a live gateway the ticker alone runs them."""
    if runner is None:
        return
    where = home or get_hermes_home()
    for job_id in job_ids:
        key = (str(where), job_id)
        if key not in _waiting:
            _waiting[key] = asyncio.create_task(_run_soon(runner, where, job_id))


async def _run_soon(runner: GatewayRunner, home: Path, job_id: str) -> None:
    key, loop = (str(home), job_id), asyncio.get_running_loop()
    for _ in range(_TRIES):
        _waiting[key] = asyncio.current_task()
        last = _last_run.get(key)
        try:
            await asyncio.sleep(max(_SETTLE_SECONDS, last + _GAP_SECONDS - time.monotonic() if last else 0))
        finally:
            del _waiting[key]  # this run may miss an event that comes from here on, so that one asks for its own
        _last_run[key] = time.monotonic()
        try:
            if await asyncio.to_thread(_run_now, runner, loop, home, job_id):
                return
        except Exception:  # health: allow BLE001 -- the job's own schedule still runs it
            logger.exception("the job for new app events could not be started early")
            return
        if key in _waiting:
            return


def _run_now(runner: GatewayRunner, loop: asyncio.AbstractEventLoop, home: Path, job_id: str) -> bool:
    """Whether nothing is left to try: the run was claimed, or the job may not run."""
    with bind_profile_scope(home, hydrate_secrets=False):
        job = jobs.get_job(job_id)
        if job is None or not jobs.is_job_runnable(job) or check_paused("app-events", logger):
            return True
    return bool(cron_run_now_verb(runner, loop)({"job_id": job_id, "home": str(home)})["body"].get("claimed"))
