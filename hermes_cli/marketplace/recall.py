"""What happens to an installed agent once the catalog lists it under ``removed.yaml``.

Its routines are paused once per recall reason/date and its shipped baseline skills are disabled
(via ``tools.skill_revocation``). Chat, memories, and the user's own skills keep working, and a
routine the user turns back on stays on: every recall acted on is recorded in the copy's
``profile.yaml``, so none is acted on twice, even when two saved lists disagree.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from cron import jobs
from hermes_cli import agent_catalog, profiles
from hermes_cli.marketplace import ownership
from utils import atomic_yaml_write

_HANDLED = "catalog_recall"  # the newest one; the only field older versions read and write
_ALL_HANDLED = "catalog_recalls_handled"
_DATED = re.compile(r"(\d{4}-\d{2}-\d{2})(?::|$)")
_PAUSED_BY = "This agent was removed from Agents Marketplace: "
logger = logging.getLogger(__name__)


def _package_routines(home: Path) -> set[str] | None:
    """The routines the package shipped; None when a legacy or damaged copy does not say."""
    try:
        baseline = ownership.read_baseline(home)
    except (OSError, ownership.LifecycleError):
        return None
    if baseline is None:
        return None
    ours = set(baseline.shipped_routines)
    try:
        # An unfinished update has not recorded the routines it added yet.
        marker = ownership.read_bytes(home, ownership._PENDING)
        return ours | ownership.added_routines(marker)
    except (OSError, ValueError):
        return ours


def known_recalls(
    home: Path, *, live: bool = True
) -> list[agent_catalog.RemovedAgentEntry]:
    """The catalog's removals of the agent installed in *home*, by name or by the repository it came
    from. The copy's own saved list counts too, whichever profile asks."""
    meta = profiles._load_yaml_dict(home / "profile.yaml") or {}
    key = meta.get("catalog_id")
    if not isinstance(key, str) or not key:
        return []
    repo = str(meta.get("catalog_repo") or "")
    return agent_catalog.known_removals(key, repo, live=live, home=home)


def find_recall(
    home: Path, *, live: bool = True
) -> agent_catalog.RemovedAgentEntry | None:
    """The newest of :func:`known_recalls`, which is the one the user is shown."""
    return agent_catalog.latest_removal(known_recalls(home, live=live))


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


def _key(removed: agent_catalog.RemovedAgentEntry) -> str:
    stamp = removed.date or removed.name
    return f"{stamp}:{removed.reason}" if removed.reason else stamp


def _handled(meta: dict[str, Any]) -> list[str]:
    saved = meta.get(_ALL_HANDLED)
    keys = [*(saved if isinstance(saved, list) else []), meta.get(_HANDLED)]
    return list(dict.fromkeys(str(key) for key in keys if key))


def _unhandled(
    recalls: list[agent_catalog.RemovedAgentEntry], handled: list[str]
) -> list[agent_catalog.RemovedAgentEntry]:
    """Those not acted on yet. One dated before a handled one is an old copy of the list, not news."""
    newest = max((m[1] for key in handled if (m := _DATED.match(key))), default="")
    return [
        r
        for r in recalls
        if _key(r) not in handled and not (_DATED.match(r.date) and r.date < newest)
    ]


def pause_routines(home: Path, *removed: agent_catalog.RemovedAgentEntry) -> set[str]:
    """Pause the package's running routines unless every recall known here already did, and return
    their ids. *removed* is what the caller knows of, which *home* may not have saved. The caller has
    bound *home*'s profile scope."""
    path = home / "profile.yaml"
    known = [*removed, *known_recalls(home, live=False)]
    meta = profiles._load_yaml_dict(path) or {}
    news = agent_catalog.latest_removal(_unhandled(known, _handled(meta)))
    if news is None:
        return set()
    ours = _package_routines(home)
    why = _PAUSED_BY + recall_reason(news)
    paused = set()
    with jobs.use_cron_store(home):
        for job in jobs.load_jobs():
            if jobs.is_job_runnable(job) and (ours is None or job["id"] in ours):
                jobs.pause_job(job["id"], why)
                paused.add(job["id"])
    # Read again: pausing took the store lock, and a rename may have landed meanwhile.
    meta = profiles._load_yaml_dict(path) or {}
    meta[_ALL_HANDLED] = list(dict.fromkeys([*_handled(meta), *map(_key, known)]))
    meta[_HANDLED] = _key(agent_catalog.latest_removal(known) or news)
    atomic_yaml_write(path, meta, sort_keys=False)
    logger.warning(
        "Agent %s was removed from the catalog; paused %d routine(s)",
        news.name,
        len(paused),
    )
    return paused
