"""Exact commands a person allowed ONE cron job to run unattended, and the ones its runs were refused.

With ``approvals.cron_mode: deny`` (the default) a cron run refuses every command the approval gate
would ask about, because nobody is there to answer. The gate records each refusal here, so after a
trial run (``hermes cron rehearse <job>``) a person can see what the job actually tried and allow
individual commands for that job only (``hermes cron grants <job> --allow N``).

A grant binds four things, all re-checked at call time: the job id, the profile it runs for, the
job's definition (:data:`cron.job_definition.JOB_DEFINITION_FIELDS`; any edit voids it) and the
exact command text (another target is another command, so it is refused and listed for review).
Revoking deletes the grant from the file the gate reads on every call, so it holds from the next
command on. Grants only narrow the unattended deny: the hardline floor and ``approvals.deny`` are
decided before any approval and never consult this store. The file is a protected Hermes store
(``hermes_cli.home_data_layout.HERMES_PROTECTED_SUBPATHS``), and the CLI that writes grants is an
approval-gated command, so an agent cannot grant itself.
"""

from __future__ import annotations

import hashlib
import json
import secrets
from pathlib import Path
from typing import Any, Optional

from cron.job_definition import JOB_DEFINITION_FIELDS
from cron.constants import FIRE_CLAIM_TTL_SECONDS
from cron.execution_identity import CronExecution, current_cron_definition, current_cron_execution
from cron.jobs import (
    _claim_is_live, _current_cron_store, _ensure_cron_dir, _jobs_lock, _machine_id, _under_fire_fence, _with_job,
    get_job, save_jobs,
)
from hermes_cli.profiles import current_profile_name
from hermes_time import now as _hermes_now
from utils.files import atomic_json_write

GRANTS_FILE = "grants.json"
MAX_REFUSED_PER_JOB = 20


# Authored values outside JOB_DEFINITION_FIELDS that still change what an unattended run may do.
_EXTRA_AUTHORED_FIELDS = ("interpreter",)


def definition_hash(job: dict[str, Any]) -> str:
    """The version of *job* a grant is bound to: its authored fields (the ``repeat.times`` limit
    too, not the ``repeat.completed`` counter), never scheduler state."""
    # ``schedule_display`` is derived from ``schedule`` and only filled on some loaded copies.
    keys = sorted(JOB_DEFINITION_FIELDS.union(_EXTRA_AUTHORED_FIELDS) - {"schedule_display"})
    authored = {key: job.get(key) for key in keys if job.get(key) is not None}
    times = (job.get("repeat") or {}).get("times") if isinstance(job.get("repeat"), dict) else None
    if times is not None:
        authored["repeat.times"] = times
    return hashlib.sha256(json.dumps(authored, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _profile() -> str:
    return current_profile_name("default") or "default"


def _running() -> Optional[tuple[CronExecution, str]]:
    """The cron fire this code runs inside and the definition hash of the job copy it was admitted
    with, or None outside one (and inside a delegated child, which is not the scheduled occurrence).

    None too when the stored job no longer has that definition: a run admitted before an edit is
    neither granted the new version's commands nor files its refusals under it."""
    execution = current_cron_execution()
    admitted = current_cron_definition()
    if execution is None or admitted is None:
        return None
    job = get_job(execution.job_id)
    return (execution, admitted) if job is not None and definition_hash(job) == admitted else None


def refusal_id(entry: dict[str, Any]) -> str:
    """Stable id of one refused command for one job version and profile (``--allow <id>``)."""
    key = "\0".join(str(entry.get(k) or "") for k in ("definition", "profile", "command"))
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:10]


def _path() -> Path:
    return _current_cron_store().cron_dir / GRANTS_FILE


def _load() -> dict[str, Any]:
    try:
        data = json.loads(_path().read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(data: dict[str, Any]) -> None:
    path = _path()
    _ensure_cron_dir(path.parent)
    atomic_json_write(path, data, mode=0o600)


def _entry(data: dict[str, Any], job_id: str) -> dict[str, list]:
    entry = data.setdefault(job_id, {})
    entry.setdefault("grants", [])
    entry.setdefault("refused", [])
    return entry


def covers(command: str) -> bool:
    """True when the running cron job holds a grant for exactly *command* at its current
    definition and profile. False outside a cron run."""
    running = _running()
    if running is None:
        return False
    execution, definition = running
    grants = (_load().get(execution.job_id) or {}).get("grants") or []
    return any(
        grant.get("command") == command and grant.get("definition") == definition
        and grant.get("profile") == execution.profile
        for grant in grants if isinstance(grant, dict))


def note_refused(command: str, pattern_keys: list[str], description: str) -> None:
    """Record that the running job was refused *command* so a person can review it."""
    running = _running()
    if running is None:
        return
    execution, definition = running
    with _jobs_lock():
        data = _load()
        refused = _entry(data, execution.job_id)["refused"]
        refused[:] = [r for r in refused if not (r.get("command") == command and r.get("definition") == definition)]
        refused.append({
            "command": command, "pattern_keys": list(pattern_keys), "description": description,
            "definition": definition, "profile": execution.profile, "execution_id": execution.execution_id,
            "at": _hermes_now().isoformat(),
        })
        del refused[:-MAX_REFUSED_PER_JOB]
        _save(data)


def review(job: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """``{"grants": [...], "refused": [...]}`` for *job*. Each grant carries ``active`` (still bound
    to this definition and profile); ``refused`` lists only refusals at the current definition that
    no active grant covers, oldest first, numbered from 1 by the CLI."""
    current, profile = definition_hash(job), _profile()
    entry = _load().get(str(job["id"])) or {}
    grants = [dict(g, active=g.get("definition") == current and g.get("profile") == profile)
              for g in entry.get("grants") or [] if isinstance(g, dict)]
    allowed = {g["command"] for g in grants if g["active"]}
    refused = [dict(r, id=refusal_id(r)) for r in entry.get("refused") or [] if isinstance(r, dict)
               and r.get("definition") == current and r.get("profile") == profile and r.get("command") not in allowed]
    return {"grants": grants, "refused": refused}


def allow(job: dict[str, Any], refused: dict[str, Any]) -> dict[str, Any]:
    """Grant *job* the exact command of one entry from :func:`review`'s ``refused`` list."""
    if refused.get("definition") != definition_hash(job) or refused.get("profile") != _profile():
        raise ValueError("the job changed since this command was refused; rehearse it again")
    grant = {
        "id": secrets.token_hex(4), "command": refused["command"],
        "pattern_keys": list(refused.get("pattern_keys") or []), "description": refused.get("description", ""),
        "definition": refused["definition"], "profile": _profile(), "granted_at": _hermes_now().isoformat(),
    }
    with _jobs_lock():
        data = _load()
        entry = _entry(data, str(job["id"]))
        entry["grants"].append(grant)
        entry["refused"] = [r for r in entry["refused"] if r.get("command") != grant["command"]]
        _save(data)
    return grant


def revoke(job_id: str, grant_id: Optional[str] = None) -> int:
    """Delete one grant (by id) or every grant of *job_id*; returns how many were removed."""
    with _jobs_lock():
        data = _load()
        entry = data.get(job_id)
        if not entry:
            return 0
        before = entry.get("grants") or []
        entry["grants"] = [g for g in before if grant_id is not None and g.get("id") != grant_id]
        removed = len(before) - len(entry["grants"])
        if removed:
            _save(data)
    return removed


def claim_trial(job_id: str) -> Optional[str]:
    """Take the job's fire claim for a rehearsal trial; the owner token, or None while another run
    (scheduled, manual or another trial) holds a live claim. Unlike a fire it advances nothing:
    no ``next_run_at``, no occurrence, no resume, so scheduled fires simply wait for the release."""
    def apply(jobs, _i, job):
        now = _hermes_now()
        if _claim_is_live(job.get("fire_claim"), now, FIRE_CLAIM_TTL_SECONDS):
            return None
        owner = f"{_machine_id()}:rehearsal:{secrets.token_hex(8)}"
        job["fire_claim"] = {"at": now.isoformat(), "by": owner}
        save_jobs(jobs)
        return owner

    return _under_fire_fence(job_id, lambda: _with_job(job_id, apply, None)) or None


def release_trial(job_id: str, owner: str) -> None:
    """Drop the trial's fire claim if it still holds it."""
    def apply(jobs, _i, job):
        claim = job.get("fire_claim")
        if isinstance(claim, dict) and claim.get("by") == owner:
            job["fire_claim"] = None
            save_jobs(jobs)

    _with_job(job_id, apply)
