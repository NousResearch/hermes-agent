"""Jobs that run when another job finishes (``"after Morning fetch"``).

An ``after`` schedule never comes due on the clock: ``compute_next_run`` answers None for it. When the
job it follows records a run, ``mark_job_run`` queues it for the next tick in the same locked save
(``queue_children``), so a crash can neither lose the hand-off nor hand it over twice. The queued run
reads the output of the very run that started it (``hand_off_context``).

Three forms: ``after X`` (X succeeded and had something to report), ``after X fails`` and
``after X finishes`` (every run). Chains are per profile, like ``context_from``.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Callable, Collection, Optional

logger = logging.getLogger(__name__)

KIND = "after"
# The waiting hand-off: which run of the followed job ended, and how. The claim moves it onto
# ``fire_claim``, so it belongs to one run, which is the scheduled one and not an extra fire.
HANDED_OFF = "handed_off"
_FORMS = {"succeeds": "ok", "fails": "error", "finishes": "any"}
_WORDS = {"ok": "", "error": " fails", "any": " finishes"}
_PHRASE = re.compile(r"^after\s+(?P<ref>.+)$", re.IGNORECASE | re.DOTALL)


def is_after(job: dict[str, Any]) -> bool:
    schedule = job.get("schedule")
    return isinstance(schedule, dict) and schedule.get("kind") == KIND


def _find(ref: str) -> Optional[dict[str, Any]]:
    from cron.jobs import AmbiguousJobReference, resolve_job_ref
    try:
        return resolve_job_ref(ref.strip().strip("\"'").strip())
    except AmbiguousJobReference as exc:
        ids = ", ".join(match["id"] for match in exc.matches)
        raise ValueError(f"More than one job is named '{ref}'. Use its ID instead: {ids}.") from exc


def _schedule(parent: dict[str, Any], on: str) -> dict[str, Any]:
    name = parent.get("name") or parent["id"]
    return {"kind": KIND, "job_id": parent["id"], "job_name": name, "on": on,
            "display": f'after "{name}"{_WORDS[on]}'}


def parse_after_schedule(text: str) -> Optional[dict[str, Any]]:
    """The ``after`` schedule *text* names, or None for any other text. The whole name is tried before
    a trailing "fails"/"finishes" is read as the condition, so a job called "Backup fails" is reachable."""
    match = _PHRASE.match(text.strip())
    if match is None:
        return None
    ref = match["ref"].strip()
    if parent := _find(ref):
        return _schedule(parent, "ok")
    name, _, word = ref.rpartition(" ")
    if name and word.lower() in _FORMS and (parent := _find(name)):
        return _schedule(parent, _FORMS[word.lower()])
    raise ValueError(f"No job '{ref}' to run after. Use the name or ID of an existing job "
                     "(for a delay use 'in 30m').")


def validate(job_id: Optional[str], schedule: dict[str, Any]) -> None:
    """Refuse a chain that can never run (missing or finished job) or never stops (a loop)."""
    if schedule.get("kind") != KIND:
        return
    from cron.jobs import is_terminal_job, load_jobs
    by_id = {job.get("id"): job for job in load_jobs()}
    parent = by_id.get(schedule.get("job_id"))
    if parent is None:
        raise ValueError("The job this one runs after no longer exists. Choose another schedule.")
    if is_terminal_job(parent):
        raise ValueError(f"'{parent.get('name')}' has already finished and will not run again.")
    seen: set[Any] = set()
    while parent is not None and parent.get("id") not in seen:
        if parent.get("id") == job_id:
            raise ValueError("That would make these jobs start each other forever.")
        seen.add(parent.get("id"))
        parent = by_id.get(parent["schedule"].get("job_id")) if is_after(parent) else None


def relabel(jobs: list[dict[str, Any]], renamed: dict[str, Any]) -> None:
    """Show *renamed*'s new name on the jobs that run after it."""
    for job in jobs:
        if is_after(job) and job["schedule"].get("job_id") == renamed.get("id"):
            job["schedule"] = _schedule(renamed, job["schedule"].get("on") or "ok")
            job["schedule_display"] = job["schedule"]["display"]


def pause_orphans(jobs: list[dict[str, Any]], removed_ids: Collection[str]) -> None:
    """Pause the jobs that ran after a removed one, saying why, instead of leaving them waiting."""
    from cron.jobs import _hermes_now, is_job_runnable, is_terminal_job
    for job in jobs:
        if (is_after(job) and job["schedule"].get("job_id") in removed_ids
                and is_job_runnable(job) and not is_terminal_job(job)):
            job.update(enabled=False, state="paused", next_run_at=None, paused_at=_hermes_now().isoformat(),
                       paused_reason="The job it runs after was removed.")


def _outcome(parent: dict[str, Any], success: bool, status: Optional[str], previous: Optional[str],
             silent: bool) -> Optional[tuple[str, bool]]:
    """``(outcome, quiet)`` of a run that really ended, else None: an operator's stop, a failure that is
    about to be retried, and a repeat of the same configuration block are not endings to react to."""
    from cron.unreachable_retry import STATE_KEY
    if status == "cancelled" or parent.get(STATE_KEY):
        return None
    if status == "blocked_config" and previous == status:
        return None
    return ("ok" if success else "error"), silent


def queue_children(jobs: list[dict[str, Any]], parent: dict[str, Any], *, success: bool,
                   status: Optional[str], previous_status: Optional[str], silent: bool,
                   output_file: Optional[str]) -> bool:
    """Queue, in place, every runnable job that follows *parent* and wants this outcome; True when any
    was. Called under the store lock before its save. Never un-pauses, unlike ``trigger_job``."""
    from cron import extra_fire
    from cron.jobs import _hermes_now, is_job_runnable, is_terminal_job
    ended = _outcome(parent, success, status, previous_status, silent)
    if ended is None:
        return False
    outcome, quiet = ended
    label = parent.get("name") or parent.get("id")
    ending = {"job_id": parent.get("id"), "name": label, "ok": success,
              "output": None if silent else output_file,
              "error": None if success else str(parent.get("last_error") or "").strip()}
    queued = False
    for job in jobs:
        schedule = job.get("schedule") or {}
        on = schedule.get("on") or "ok"
        if (schedule.get("kind") != KIND or schedule.get("job_id") != parent.get("id")
                or on not in (outcome, "any") or (quiet and on == "ok")
                or not is_job_runnable(job) or is_terminal_job(job)):
            continue
        stamp = _hermes_now().isoformat()
        job.update({"next_run_at": stamp, "manual_run_at": stamp, extra_fire.RESTORE_KEY: None,
                    HANDED_OFF: dict(ending)})
        logger.info("Job '%s' (%s) queued job '%s'", label, outcome, job.get("name") or job.get("id"))
        queued = True
    return queued


def _hand_off(job: dict[str, Any]) -> Optional[dict[str, Any]]:
    claim = job.get("fire_claim")
    found = claim.get(HANDED_OFF) if isinstance(claim, dict) else None
    return found if isinstance(found, dict) else None


def context_sources(job: dict[str, Any]) -> list[Any]:
    """``context_from``, and for a test run (no hand-off) the latest output of the job this one runs
    after. A handed-off run reads that job through ``hand_off_context`` instead."""
    refs = job.get("context_from") or []
    refs = [refs] if isinstance(refs, str) else list(refs)
    if not is_after(job):
        return refs
    refs = [ref for ref in refs if ref != job["schedule"].get("job_id")]
    return refs if _hand_off(job) else [*refs, job["schedule"].get("job_id")]


def hand_off_context(job: dict[str, Any], read_answer: Callable[[Path], str]) -> Optional[tuple[str, str]]:
    """``(why this run started, what the run that started it reported)``, None without a hand-off. The
    report is that run's own output or error: empty when it had none, never an older run's."""
    ending = _hand_off(job)
    if ending is None:
        return None
    from cron.jobs import get_cron_output_dir
    name = " ".join(str(ending.get("name")).split())
    why = f'This run was started because the job "{name}" {"finished" if ending.get("ok") else "failed"}.'
    report = ""
    if ending.get("output"):
        path = get_cron_output_dir() / str(ending["job_id"]) / Path(str(ending["output"])).name
        try:
            report = read_answer(path)
        except OSError as exc:
            logger.warning("Job '%s': cannot read %s: %s", job.get("id"), path, exc)
    return why, report or str(ending.get("error") or "")
