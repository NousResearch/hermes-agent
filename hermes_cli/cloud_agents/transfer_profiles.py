"""Copy this computer's agents (profiles) into a Hermes Cloud machine, beside the agents it has.

``hermes cloud transfer``'s default, and what Settings ▸ Backup & Transfer runs in Desktop: the
chosen profiles packed here (:mod:`hermes_cli.profile_transfer`: each one's files, chats and API
keys; never its sign-ins), posted to the cloud machine's ``/api/ops/transfer/chunk`` like a
replace's backup, then ``/api/ops/transfer/profiles`` adds each as a new profile under the name
chosen here (:mod:`hermes_cli.profile_transfer_receive`). A name the cloud machine already uses
must be renamed first; the machine re-checks when it publishes each one, so a name taken meanwhile
fails that agent alone. Nothing on this computer changes.

The request carries a key, so a reply lost on the way back is retried and answers with the run it
already started. :func:`undo` removes exactly the agents that run created.
"""

from __future__ import annotations

import contextvars
import secrets
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Optional

from hermes_cli.cloud_agents.transfer import (
    _POLL_FAILURES, _POLL_S, AgentDashboard, Progress, TransferError, _final, _HttpError, _retry, copy_archive,
    wait_reachable)
from hermes_cli.profile_transfer import LocalProfile, run_id_for, suggest_name, valid_name

_DEFAULT = {"profile": "default"}


@dataclass(frozen=True)
class Choice:
    """One local agent to copy and the name it gets on the cloud machine."""

    profile: LocalProfile
    name: str


@dataclass(frozen=True)
class ProfilesResult:
    action_id: str
    created: tuple[str, ...]
    failed: tuple[tuple[str, str], ...]
    messaging_off: dict[str, list[str]] = field(default_factory=dict)
    routines_paused: dict[str, int] = field(default_factory=dict)
    #: Sign-ins each created agent had here, which did not come (provider names), by its new name.
    sign_ins: dict[str, tuple[str, ...]] = field(default_factory=dict)
    #: Set when the run stopped before it finished: the agents in ``created`` arrived all the same,
    #: and Undo (by ``action_id``) still removes them.
    error: str = ""


def check_receivable(status: dict[str, Any], name: str) -> None:
    if not status.get("profile_import"):
        raise TransferError(f"{name} needs a Hermes update to receive agents side by side.")
    if status.get("config_file_tooling") is False:
        raise TransferError(f"{name} keeps its settings in remote configuration, so it cannot receive agents.")


def cloud_names(dashboard: AgentDashboard) -> list[str]:
    """The names the cloud machine's agents already use."""
    return [str(name) for name in dashboard.call("GET", "/api/ops/transfer/profiles", params=_DEFAULT,
                                                 timeout=30.0).get("names") or []]


def plan(profiles: Iterable[LocalProfile], taken: Iterable[str], renames: Optional[dict[str, str]] = None,
         host: Optional[str] = None) -> list[Choice]:
    """Each profile with its *renames* entry, else its own name when free, else a suggestion. Names
    the batch already uses count as taken: renames and the free own names of the other profiles (so a
    default agent shown as "Work" beside an agent ``work`` is not offered ``work`` too), then each
    suggestion made before."""
    profiles, taken, renames = list(profiles), list(taken), renames or {}
    used = {name.casefold() for name in taken}
    reserved = {p.name: renames.get(p.name) or (p.name if p.name != "default" and p.name not in used else "")
                for p in profiles}
    choices: list[Choice] = []
    for p in profiles:
        others = [name for owner, name in reserved.items() if owner != p.name and name]
        name = renames.get(p.name) or suggest_name(p, [*taken, *others, *(c.name for c in choices)], host)
        choices.append(Choice(p, name))
    return choices


def name_problem(choice: Choice, choices: list[Choice], taken: Iterable[str]) -> str:
    """Why *choice*'s name cannot be used ("" when it can): the rules a profile name follows,
    not in use on the cloud machine, and not chosen twice."""
    canon = valid_name(choice.name)
    if canon is None:
        return f"{choice.name!r} cannot name an agent (lowercase letters, digits, - and _; not 'default')."
    if canon in {name.casefold() for name in taken}:
        return f"The cloud machine already has an agent called {canon}. Pick a new name for this one."
    if sum(1 for other in choices if valid_name(other.name) == canon) > 1:
        return f"{canon} is chosen for two agents."
    return ""


def pack(names: list[str], progress: Progress) -> Path:
    """The transfer archive of *names*, in this Hermes home's ``backups/`` folder."""
    from hermes_cli.profile_transfer import pack_profiles
    from hermes_constants import get_default_hermes_root
    # A random suffix: two commands packing in the same second never share (or delete) one pack.
    stamp = f"{datetime.now():%Y-%m-%d-%H%M%S}-{secrets.token_hex(4)}"
    out = get_default_hermes_root() / "backups" / f"transfer-profiles-{stamp}.tar"
    progress(f"Packing {len(names)} agent(s) ...")
    try:
        pack_profiles(names, out)
    except (OSError, ValueError) as exc:
        out.unlink(missing_ok=True)
        raise TransferError(f"Could not pack the agents, so nothing was sent: {exc}") from None
    return out


def wait_for_run(dashboard: AgentDashboard, action_id: str, progress: Progress, *,
                 sleep: Callable[[float], None] = time.sleep) -> dict[str, Any]:
    """Poll the run until it stops; its status with ``result``. A run that stopped short is returned
    too, with ``error`` set: what it added before that is in its result and Undo still applies."""
    failures, shown = 0, 0
    while True:
        sleep(_POLL_S)
        try:
            status = dashboard.call("GET", "/api/ops/transfer/profiles/status",
                                    params={**_DEFAULT, "action_id": action_id}, timeout=30.0)
            failures = 0
        except TransferError as exc:
            failures += 1
            if _final(exc) or failures > _POLL_FAILURES:
                raise
            continue
        lines = [str(line) for line in status.get("lines") or []]
        total = int(status.get("line_count") or len(lines))  # the status carries only the last lines
        for line in lines[max(0, len(lines) - (total - shown)):] if total > shown else []:
            progress(line)
        shown = max(shown, total)
        if status.get("interrupted"):
            return {**status, "error": "The cloud machine stopped before it added every agent."}
        if not status.get("running"):
            if status.get("exit_code") != 0:
                return {**status, "error": "\n".join(lines[-3:]) or "The cloud machine could not add the agents."}
            return status


def _result(action_id: str, status: dict[str, Any], choices: list[Choice]) -> ProfilesResult:
    result = status.get("result") or {}
    created = tuple(str(item.get("name")) for item in result.get("created") or []
                    if isinstance(item, dict) and not item.get("pending"))
    failed = tuple((str(item.get("name")), str(item.get("error"))) for item in result.get("failed") or []
                   if isinstance(item, dict))
    # By the name the machine published: the canonical one (``--only default=Work`` creates ``work``).
    canon = {c: valid_name(c.name) or c.name for c in choices}
    signins = {canon[c]: c.profile.sign_ins for c in choices if canon[c] in created and c.profile.sign_ins}
    return ProfilesResult(action_id, created, failed, dict(result.get("messaging_off") or {}),
                          dict(result.get("routines_paused") or {}), signins, str(status.get("error") or ""))


def transfer(dashboard: AgentDashboard, name: str, choices: list[Choice], progress: Progress,
             on_fraction: Callable[[float], None], *, source: contextvars.Context,
             sleep: Callable[[float], None] = time.sleep) -> ProfilesResult:
    """Pack *choices* here (in *source*, the context of the Hermes home the command runs for), copy
    them to the cloud machine and add them there."""
    status = wait_reachable(dashboard, progress, sleep=sleep)
    check_receivable(status, name)
    archive = source.run(pack, [c.profile.name for c in choices], progress)
    try:
        progress(f"Copying {archive.stat().st_size / 1e6:.1f} MB to {name} ...")
        size, upload_id = copy_archive(dashboard, archive, on_fraction, sleep=sleep)
    finally:
        archive.unlink(missing_ok=True)  # it holds the agents' API keys; the cloud machine has it now
    # The key is minted here, so the run's id (and its Undo) is known even when no reply comes back.
    request_key = secrets.token_hex(16)
    action_id = run_id_for(request_key)
    body = {"size": size, "upload_id": upload_id, "request_key": request_key,
            "profiles": [{"archive_root": c.profile.name, "name": c.name} for c in choices]}
    progress(f"Adding the agents on {name} ...")
    started = None
    try:
        started = _retry(lambda: dashboard.call("POST", "/api/ops/transfer/profiles", params=_DEFAULT, json=body),
                         sleep)
        action_id = str(started.get("action_id") or action_id)
        status = wait_for_run(dashboard, action_id, progress, sleep=sleep)
    except TransferError as exc:
        if started is None and _final(exc):
            raise  # refused (a name, an import running): that answer comes on every attempt, nothing started
        # The run may have started: its id stays known, so the report still offers its Undo.
        return ProfilesResult(action_id, (), (), error=f"{exc} It may still have added agents.")
    return _result(action_id, status, choices)


def undo(dashboard: AgentDashboard, action_id: str) -> dict[str, Any]:
    """Remove exactly the agents the run *action_id* created on the cloud machine. A run the machine
    has no record of (a start that never arrived) added nothing: there is nothing to undo."""
    try:
        return dashboard.call("POST", "/api/ops/transfer/profiles/undo", params=_DEFAULT,
                              json={"action_id": action_id})
    except _HttpError as exc:
        if exc.status == 404 and isinstance(exc.detail, dict) and exc.detail.get("code") == "unknown_action":
            return {"ok": True, "removed": [], "failed": []}
        raise
