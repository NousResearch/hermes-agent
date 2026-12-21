"""Opt-in notice sent as a catch-up run starts (``cron.announce_catch_up``, default off).

The due scan already collapses a gap of missed slots into one run and stamps the dispatch
``kind: catch_up`` with the slot count (``cron/missed_runs.py``). When the option is on, the
fire path sends one short message to the job's delivery target before that run begins: which
job, the first slot it missed, how many slots were folded in, the owning profile, and how to stop
the run.

A replayed fire of the same slot (a tick that died after dispatch, a restart-safe worker
re-adopting the attempt, a second scheduler on the same home) must not announce twice, so each
(job, slot) pair claims a marker file with ``O_EXCL`` first. The skip policy books its miss and
never dispatches, so it never reaches this path.
"""

from __future__ import annotations

import hashlib
import logging
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

from cron.occurrences import scheduled_instant

logger = logging.getLogger("cron.scheduler")

_MARKER_DIR = "catch_up_notices"


def _enabled() -> bool:
    from cron.jobs import _cron_config_number

    return bool(_cron_config_number("announce_catch_up", False, lambda raw: raw is True))


def catch_up_slot(job: dict[str, Any]) -> Optional[tuple[str, int]]:
    """``(first missed slot, slot count)`` when this fire is the catch-up its dispatch stamped.

    A manual run carries no scheduled instant, and a stamp left from an earlier slot names a
    different one, so neither announces."""
    stamp = job.get("last_dispatch")
    slot = job.get("_scheduled_instant")
    if not (isinstance(stamp, dict) and slot and stamp.get("kind") == "catch_up"):
        return None
    if scheduled_instant(stamp.get("scheduled_at")) != slot:
        return None
    count = stamp.get("missed_slots")
    return str(stamp["scheduled_at"]), count if isinstance(count, int) and count > 0 else 1


def _claim(job_id: str, slot: str) -> bool:
    """First caller for (job, slot) wins; older markers for the job are dropped."""
    from cron.jobs import _current_cron_store

    folder = Path(_current_cron_store().cron_dir) / _MARKER_DIR
    folder.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256(slot.encode("utf-8")).hexdigest()[:16]
    name = f"{job_id}.{digest}"
    try:
        os.close(os.open(folder / name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
    except FileExistsError:
        return False
    for stale in folder.glob(f"{job_id}.*"):
        if stale.name != name:
            stale.unlink(missing_ok=True)
    return True


def _nominal(slot: str) -> str:
    try:
        return datetime.fromisoformat(slot).strftime("%a %b %d %H:%M")
    except ValueError:
        return slot


def notice_text(job: dict[str, Any], slot: str, count: int) -> str:
    from hermes_cli.profiles import current_profile_name

    name = job.get("name") or job["id"]
    missed = "1 scheduled run" if count == 1 else f"{count} scheduled runs"
    return (
        f"Catching up: \"{name}\" missed {missed} (first due {_nominal(slot)}) and is running "
        f"once now.\nOwner: {current_profile_name('default') or 'default'} profile.\n"
        f"To stop this run: hermes cron cancel {job['id']}"
    )


def announce_catch_up_start(job: dict[str, Any], *, adapters: Any = None, loop: Any = None) -> bool:
    """Send the start notice to the job's delivery target when opted in and not already sent for
    this slot; True if sent.

    Runs on the fire path BEFORE the restart-safe worker handoff: the detached worker has no live
    adapters and keys its one queued send on the execution id, which the run's result needs.
    Best effort: a failed send is logged and never blocks the run."""
    found = catch_up_slot(job)
    if found is None or not _enabled():
        return False
    slot, count = found
    from cron.scheduler import _deliver_result, _fire_secret_scope

    try:
        if not _claim(str(job["id"]), slot):
            return False
        # A copy: delivery stamps run-status fields on the dict it is given.
        with _fire_secret_scope():
            error = _deliver_result(
                dict(job, wrap_response=False, attach_to_session=False),
                notice_text(job, slot, count), adapters=adapters, loop=loop)
    except Exception:
        logger.warning("Job '%s': catch-up start notice failed", job.get("id"), exc_info=True)
        return False
    if error:
        logger.warning("Job '%s': catch-up start notice not delivered: %s", job.get("id"), error)
    return True
