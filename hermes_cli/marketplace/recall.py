"""What happens to an installed agent once the catalog lists it under ``removed.yaml``.

Its routines are paused once per recall reason/date and its shipped baseline skills are disabled
(via ``tools.skill_revocation``). Chat, memories, and the user's own skills keep working, and a
routine the user turns back on stays on: the recall is recorded in the copy's ``profile.yaml``, so
it is never acted on twice.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from cron import jobs
from hermes_cli import agent_catalog, profiles
from hermes_cli.marketplace import ownership
from utils import atomic_yaml_write

_HANDLED = "catalog_recall"
_PAUSED_BY = "This agent was removed from Agents Marketplace: "
logger = logging.getLogger(__name__)


def _package_routines(home: Path) -> set[str] | None:
    """The routines the package shipped; None when a legacy or damaged copy does not say."""
    try:
        baseline = ownership.read_baseline(home)
    except (OSError, ownership.LifecycleError):
        return None
    return set(baseline.routines) if baseline else None


def find_recall(
    home: Path, *, live: bool = True
) -> agent_catalog.RemovedAgentEntry | None:
    """The catalog's removal of the agent installed in *home*, by name or by the repository it came from.
    The copy's own saved list counts too, whichever profile asks."""
    meta = profiles._load_yaml_dict(home / "profile.yaml") or {}
    key = meta.get("catalog_id")
    if not isinstance(key, str) or not key:
        return None
    repo = str(meta.get("catalog_repo") or "")
    return agent_catalog.is_removed(key, repo, live=live, home=home)


def recall_reason(removed: agent_catalog.RemovedAgentEntry) -> str:
    return str(agent_catalog.RemovedAgentError(removed))


def _held(job: dict[str, Any]) -> bool:
    return not jobs.is_job_runnable(job) and str(
        job.get("paused_reason") or ""
    ).startswith(_PAUSED_BY)


def held_reason(home: Path, job_id: str) -> str | None:
    """Why a recall keeps this routine off; None when it does not, or the user turned it back on."""
    with jobs.use_cron_store(home):
        job = jobs.get_job(job_id)
    return job["paused_reason"] if job is not None and _held(job) else None


def holds_a_routine(home: Path) -> bool:
    """Whether a routine is still off because a recall paused it. One the user turned back on, or had
    already paused, does not count."""
    with jobs.use_cron_store(home):
        return any(_held(job) for job in jobs.load_jobs())


def pause_routines(home: Path, removed: agent_catalog.RemovedAgentEntry) -> set[str]:
    """Pause the package's running routines unless this recall already did, and return their ids. The
    caller has bound *home*'s profile scope."""
    path = home / "profile.yaml"
    stamp = removed.date or removed.name
    handled = f"{stamp}:{removed.reason}" if removed.reason else stamp
    if (profiles._load_yaml_dict(path) or {}).get(_HANDLED) == handled:
        return set()
    ours = _package_routines(home)
    why = _PAUSED_BY + recall_reason(removed)
    paused = set()
    with jobs.use_cron_store(home):
        for job in jobs.load_jobs():
            if jobs.is_job_runnable(job) and (ours is None or job["id"] in ours):
                jobs.pause_job(job["id"], why)
                paused.add(job["id"])
    # Read again: pausing took the store lock, and a rename may have landed meanwhile.
    meta = profiles._load_yaml_dict(path) or {}
    atomic_yaml_write(path, {**meta, _HANDLED: handled}, sort_keys=False)
    logger.warning(
        "Agent %s was removed from the catalog; paused %d routine(s)",
        removed.name,
        len(paused),
    )
    return paused
