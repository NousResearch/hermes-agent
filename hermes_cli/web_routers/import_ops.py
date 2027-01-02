"""The cloud agent's authority over its imports, for the routes that start one or ask about one.

``hermes import`` replaces the whole agent, so two at once, or a client's retry of one whose reply
it lost, would replace it twice. The routes that start one (``/api/ops/import``,
``/api/ops/import-upload``, ``/api/ops/transfer/restore``) go through :func:`start_import`:

- one import at a time: while one runs, from this dashboard or (per the home's import record,
  ``hermes_cli.import_record``) from a dashboard that has since restarted or from the CLI, another
  is refused with 409 ``import_running`` and the running one's ``action_id``;
- every import gets an ``action_id``. With a ``request_key`` the id is derived from the profile and
  the key, so a request repeated after a lost reply answers with the import it already started
  (``"replayed": true``) instead of starting a second one.

:func:`refuse_superseded_undo` refuses (409 ``undo_superseded``) an undo whose undo point a later
import has replaced, and :func:`operation_status` answers ``/api/actions/import/status`` for one
``action_id``, including after a dashboard restart; an import neither this dashboard nor the
record knows is 404 ``unknown_action``, never a stopped import without an exit code.
"""

from __future__ import annotations

import hashlib
import secrets
from pathlib import Path
from typing import Any, Optional

from fastapi import HTTPException

from hermes_cli import import_record
from hermes_constants import get_hermes_home
from hermes_cli.web_deps import LateState, late
from hermes_cli.web_routers._common import http_failure

_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
_profile_cli_args = late("_profile_cli_args", "hermes_cli.web_server_profiles")
_spawn_hermes_action = late("_spawn_hermes_action", "hermes_cli.web_server_gateway")
_ACTION_IDS = LateState("_ACTION_IDS", "hermes_cli.web_server_gateway")
_ACTION_PROCS = LateState("_ACTION_PROCS", "hermes_cli.web_server_gateway")
_ACTION_RESULTS = LateState("_ACTION_RESULTS", "hermes_cli.web_server_gateway")

REQUEST_KEY_MAX = 128


def profile_home(profile: Optional[str]) -> Path:
    with _config_profile_scope(profile):
        return get_hermes_home()


def _action_id(profile: Optional[str], request_key: Optional[str]) -> str:
    if not request_key:
        return secrets.token_hex(16)
    return hashlib.sha256(f"{profile or ''}\0{request_key}".encode()).hexdigest()[:32]


def _own_action_id() -> Optional[str]:
    """The import this dashboard spawned last: running, or finished as its status route saw."""
    return _ACTION_IDS.get("import") or (_ACTION_RESULTS.get("import") or {}).get("action_id")


def _started(action_id: str, home: Path) -> Optional[dict]:
    if action_id == _own_action_id():
        proc = _ACTION_PROCS.get("import")
        pid = proc.pid if proc is not None else (_ACTION_RESULTS.get("import") or {}).get("pid")
    else:
        entry = import_record.find(home, action_id)
        if entry is None:
            return None
        pid = entry.pid
    return {"ok": True, "name": "import", "pid": pid, "action_id": action_id, "replayed": True}


def _refuse_while_running(home: Path) -> None:
    proc = _ACTION_PROCS.get("import")
    if proc is not None and proc.poll() is None:
        running = _ACTION_IDS.get("import")
    else:
        entry = import_record.running(home)
        if entry is None:
            return
        running = entry.action_id
    raise HTTPException(status_code=409, detail={
        "code": "import_running", "action_id": running,
        "message": "Another import is still running on this agent; nothing was started.",
    })


def start_import(args: list[str], profile: Optional[str], request_key: Optional[str], *,
                 undo_archive: Optional[str] = None) -> dict:
    """Spawn ``hermes <args>`` (an import) under the rules above."""
    if request_key is not None and not 0 < len(request_key) <= REQUEST_KEY_MAX:
        raise HTTPException(status_code=400, detail=f"request_key must be 1 to {REQUEST_KEY_MAX} characters")
    home = profile_home(profile)
    action_id = _action_id(profile, request_key)
    with http_failure("Failed to spawn import", 500, "Failed to run import"), import_record.record_lock(home):
        if request_key and (started := _started(action_id, home)) is not None:
            return started
        if undo_archive is not None:
            refuse_superseded_undo(undo_archive, profile)
        _refuse_while_running(home)
        proc = _spawn_hermes_action(_profile_cli_args(profile) + args, "import",
                                    env_overrides={"HERMES_ACTION_ID": action_id})
        import_record.register_child(home, action_id, proc.pid, "--keep-host" in args)
    return {"ok": True, "pid": proc.pid, "name": "import", "action_id": action_id}


def refuse_superseded_undo(archive: str, profile: Optional[str]) -> None:
    if import_record.undo_superseded(profile_home(profile), archive):
        raise HTTPException(status_code=409, detail={
            "code": "undo_superseded",
            "message": "A later restore replaced what this undo point would put back; nothing was started.",
        })


def operation_status(response: dict[str, Any], action_id: str, profile: Optional[str],
                     report: Any) -> dict[str, Any]:
    """*response* (the generic import status) for the import *action_id* names. *report* reads
    that import's own section of the action log, given its pid and id."""
    if action_id == _own_action_id():
        return {**response, **report(response["pid"], action_id), "action_id": action_id, "interrupted": False}
    entry = import_record.find(profile_home(profile), action_id)
    if entry is None:
        raise HTTPException(status_code=404, detail={
            "code": "unknown_action", "message": "This agent has no record of that import.",
        })
    return {"name": "import", **report(entry.pid, action_id), **entry.status(), "pid": entry.pid}
