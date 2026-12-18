"""Exact commands a person allowed ONE cron job to run unattended, and the ones its runs were refused.

With ``approvals.cron_mode: deny`` (the default) a cron run refuses every command the approval gate
would ask about, because nobody is there to answer. The gate records each refusal here, so after a
trial run (``hermes cron rehearse <job>``) a person can see what the job actually tried and allow
individual commands for that job only (``hermes cron grants <job> --allow N``).

A grant binds five things, all re-checked at call time: the job id, the profile it runs for, the
job's definition (:data:`cron.job_definition.JOB_DEFINITION_FIELDS`; any edit voids it), the exact
command text, and the resource each of its words resolves to (:func:`resources`). Another target is
refused and listed for review, whether it is another command or the same text now reaching another
file (a retargeted symlink, a path that appeared or vanished).
Revoking deletes the grant from the file the gate reads on every call, so it holds from the next
command on. Grants only narrow the unattended deny: the hardline floor and ``approvals.deny`` are
decided before any approval and never consult this store. The file is a protected Hermes store
(``hermes_cli.home_data_layout.HERMES_PROTECTED_SUBPATHS``), and the CLI that writes grants is an
approval-gated command, so an agent cannot grant itself.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import shlex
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


_MAX_RESOURCE_WORDS = 64


def _words(command: str, depth: int = 0) -> list[str]:
    """Shell words of *command*, re-split inside quoted words that hold a script (``sh -c '...'``)."""
    try:
        words = shlex.split(command, posix=True)
    except ValueError:
        words = command.split()
    out: list[str] = []
    for word in words:
        out.extend(_words(word, depth + 1) if depth < 2 and any(c.isspace() for c in word) else [word])
    return out


def resources(command: str, workdir: Optional[str]) -> Optional[dict[str, Optional[str]]]:
    """What each non-option word of *command* resolves to on this host: its real path, or None when
    nothing is there. Relative words resolve against the job's workdir (else the process cwd).

    Every word counts, not a guessed list of path arguments, so any change in what the text reaches
    fails toward review. None (never equal to a stored binding) when the command has too many words
    to bind cheaply."""
    base = workdir or os.getcwd()
    words = [w for w in _words(command) if w and not w.startswith("-")]
    if len(words) > _MAX_RESOURCE_WORDS:
        return None
    bound: dict[str, Optional[str]] = {}
    for word in words:
        path = os.path.expanduser(word)
        path = path if os.path.isabs(path) else os.path.join(base, path)
        bound[word] = os.path.realpath(path) if os.path.lexists(path) else None
    return bound


def _running() -> Optional[tuple[CronExecution, str, Optional[str]]]:
    """The cron fire this code runs inside, the definition hash of the job copy it was admitted
    with and that job's workdir, or None outside one (and inside a delegated child, which is not the scheduled occurrence).

    None too when the stored job no longer has that definition: a run admitted before an edit is
    neither granted the new version's commands nor files its refusals under it."""
    execution = current_cron_execution()
    admitted = current_cron_definition()
    if execution is None or admitted is None:
        return None
    job = get_job(execution.job_id)
    if job is None or definition_hash(job) != admitted:
        return None
    return execution, admitted, (job.get("workdir") or "").strip() or None


def refusal_id(entry: dict[str, Any]) -> str:
    """Stable id of one refused command for one job version and profile (``--allow <id>``)."""
    key = "\0".join(str(entry.get(k) or "") for k in ("definition", "profile", "command"))
    key += "\0" + json.dumps(entry.get("resources"), sort_keys=True)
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
    definition and profile, and the command still reaches the resources it was allowed for.
    False outside a cron run."""
    running = _running()
    if running is None:
        return False
    execution, definition, workdir = running
    grants = [grant for grant in (_load().get(execution.job_id) or {}).get("grants") or []
              if isinstance(grant, dict) and grant.get("command") == command
              and grant.get("definition") == definition and grant.get("profile") == execution.profile]
    if not grants:
        return False
    now = resources(command, workdir)
    return now is not None and any(grant.get("resources") == now for grant in grants)


def note_refused(command: str, pattern_keys: list[str], description: str) -> None:
    """Record that the running job was refused *command* so a person can review it."""
    running = _running()
    if running is None:
        return
    execution, definition, workdir = running
    bound = resources(command, workdir)
    with _jobs_lock():
        data = _load()
        refused = _entry(data, execution.job_id)["refused"]
        refused[:] = [r for r in refused if not (r.get("command") == command and r.get("definition") == definition)]
        refused.append({
            "command": command, "pattern_keys": list(pattern_keys), "description": description,
            "resources": bound, "definition": definition, "profile": execution.profile, "execution_id": execution.execution_id,
            "at": _hermes_now().isoformat(),
        })
        del refused[:-MAX_REFUSED_PER_JOB]
        _save(data)


def review(job: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    """``{"grants": [...], "refused": [...]}`` for *job*. Each grant carries ``active`` (still bound
    to this definition and profile); ``refused`` lists only refusals at the current definition that
    no active grant covers, oldest first, numbered from 1 by the CLI. A refusal whose command an
    active grant names, but for other resources, carries ``target_changed``."""
    current, profile = definition_hash(job), _profile()
    entry = _load().get(str(job["id"])) or {}
    grants = [dict(g, active=g.get("definition") == current and g.get("profile") == profile)
              for g in entry.get("grants") or [] if isinstance(g, dict)]
    allowed = {(g["command"], _key(g.get("resources"))) for g in grants if g["active"]}
    named = {command for command, _ in allowed}
    refused = [dict(r, id=refusal_id(r), target_changed=r.get("command") in named)
               for r in entry.get("refused") or [] if isinstance(r, dict)
               and r.get("definition") == current and r.get("profile") == profile
               and (r.get("command"), _key(r.get("resources"))) not in allowed]
    return {"grants": grants, "refused": refused}


def _key(bound: Any) -> str:
    return json.dumps(bound, sort_keys=True)


def allow(job: dict[str, Any], refused: dict[str, Any]) -> dict[str, Any]:
    """Grant *job* the exact command of one entry from :func:`review`'s ``refused`` list."""
    if refused.get("definition") != definition_hash(job) or refused.get("profile") != _profile():
        raise ValueError("the job changed since this command was refused; rehearse it again")
    grant = {
        "id": secrets.token_hex(4), "command": refused["command"],
        "pattern_keys": list(refused.get("pattern_keys") or []), "description": refused.get("description", ""),
        "resources": refused.get("resources"), "definition": refused["definition"], "profile": _profile(), "granted_at": _hermes_now().isoformat(),
    }
    with _jobs_lock():
        data = _load()
        entry = _entry(data, str(job["id"]))
        # The new review replaces an older grant of the same text for this version: one resource each.
        entry["grants"] = [g for g in entry["grants"] if not (
            g.get("command") == grant["command"] and g.get("definition") == grant["definition"]
            and g.get("profile") == grant["profile"])]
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
