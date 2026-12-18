"""Gateway restart/drain, Hermes update and background-action status dashboard routes.

Extracted from ``hermes_cli.web_server``; helpers/state that tests monkeypatch on
``web_server`` stay there and are late-bound (cycle-safe).
"""

import asyncio
import contextlib
import hashlib
import json
import logging
import os
import re
import secrets
import subprocess
import time
import weakref
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request, Response

from gateway.action_handoff import restart_successor_result
from hermes_cli.config import format_docker_update_message, recommended_update_command_for_method
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_cli.update_contract import COMMIT_BUILD_UPDATE_MESSAGE, is_commit_build
from hermes_cli.version_info import get_version_info
from hermes_cli.web_deps import LateState, late
from hermes_cli.web_server_gateway import _ACTION_LOG_FILES
from hermes_cli.web_routers import import_ops
from hermes_cli.web_routers._common import config_scoped_to_thread, http_failure

_log = logging.getLogger("hermes_cli.web_server")
router = APIRouter()
status_router = APIRouter()
# Per-event-loop serialization for POST /api/hermes/update check -> finalize -> spawn so
# concurrent retries after an exit cannot both yield across exit finalization and double-spawn.
_UPDATE_START_LOCKS: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, asyncio.Lock]" = weakref.WeakKeyDictionary()


def _update_start_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    lock = _UPDATE_START_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _UPDATE_START_LOCKS[loop] = lock
    return lock

# Late-bound so a test's monkeypatch on the owning module wins at call time.
_dashboard_local_update_managed_externally = late("_dashboard_local_update_managed_externally", "hermes_cli.web_server_files")
_spawn_gateway_restart = late("_spawn_gateway_restart")
_spawn_hermes_action = late("_spawn_hermes_action", "hermes_cli.web_server_gateway")
detect_install_method = late("detect_install_method", "hermes_cli.config")
get_hermes_home = late("get_hermes_home", "hermes_cli.config")
_config_profile_scope = late("_config_profile_scope", "hermes_cli.web_server_profiles")
_ACTION_COMMANDS = LateState("_ACTION_COMMANDS", "hermes_cli.web_server_gateway")
_ACTION_IDS = LateState("_ACTION_IDS", "hermes_cli.web_server_gateway")
_ACTION_PROCS = LateState("_ACTION_PROCS", "hermes_cli.web_server_gateway")
_ACTION_RESULTS = LateState("_ACTION_RESULTS", "hermes_cli.web_server_gateway")


def _server_path(name: str) -> Path:
    """Live Path value (``_ACTION_LOG_DIR`` on web_server_gateway, ``PROJECT_ROOT`` on
    web_server; plain values are not proxied by LateState)."""
    import hermes_cli.web_server as ws
    import hermes_cli.web_server_gateway as gw
    return getattr(gw if name == "_ACTION_LOG_DIR" else ws, name)


_ACTION_LOG_TAIL_MAX_BYTES = 256 * 1024
_ACTION_LOG_TAIL_INITIAL_CHUNK_BYTES = 8 * 1024
_ACTION_LOG_TAIL_MAX_CHUNK_BYTES = 64 * 1024

_UPDATE_ACTION_COMPLETED_RE = re.compile(r"^=== hermes-update completed ([0-9a-f]{32}) ===$")
_UPDATE_ACTION_STARTED_RE = re.compile(r"^=== hermes-update started .* ([0-9a-f]{32}) ===$")

_MANAGED_EXTERNALLY_MESSAGE = "Hermes updates are managed outside this dashboard in containerized environments."

# Per-kind dashboard error codes the UI keys on, by admission-refusal code.
_UPDATE_REFUSAL_ERROR_CODES = {
    "docker": "docker_update_unsupported", "image-marker": "docker_update_unsupported",
    "image-marker-invalid": "docker_update_unsupported", "apt": "apt_update_required",
    "nix": "nix_update_unsupported",
}


def _finish_action(name: str, exit_code: Optional[int], pid: Optional[int]) -> None:
    """Record a terminal result (with the action's id) and drop the live-process registries for ``name``."""
    _ACTION_RESULTS[name] = {"exit_code": exit_code, "pid": pid, "action_id": _ACTION_IDS.get(name)}
    for registry in (_ACTION_PROCS, _ACTION_COMMANDS, _ACTION_IDS):
        registry.pop(name, None)


def _record_completed_action(name: str, message: str, exit_code: int = 1) -> None:
    """Record a non-spawned action result and write it to the action log."""
    log_dir = _server_path("_ACTION_LOG_DIR")
    log_dir.mkdir(parents=True, exist_ok=True)
    with open(log_dir / _ACTION_LOG_FILES[name], "ab", buffering=0) as log_file:
        log_file.write(f"\n=== {name} completed {time.strftime('%Y-%m-%d %H:%M:%S')} ===\n".encode())
        log_file.write(message.encode("utf-8", errors="replace"))
        if not message.endswith("\n"):
            log_file.write(b"\n")
    _finish_action(name, exit_code, None)


def _tail_lines(path: Path, n: int) -> list[str]:
    """Return the last ``n`` lines of ``path`` without loading huge logs."""
    try:
        size = path.stat().st_size
    except OSError:
        return []
    if n <= 0 or size <= 0:
        return []

    min_offset = max(0, size - _ACTION_LOG_TAIL_MAX_BYTES)
    offset = size
    chunk_size = _ACTION_LOG_TAIL_INITIAL_CHUNK_BYTES
    newline_count = 0
    chunks: list[bytes] = []
    drop_partial_first_line = False
    try:
        with path.open("rb") as handle:
            while offset > min_offset and newline_count <= n:
                read_size = min(chunk_size, offset - min_offset)
                offset -= read_size
                handle.seek(offset)
                chunk = handle.read(read_size)
                chunks.append(chunk)
                newline_count += chunk.count(b"\n")
                chunk_size = min(chunk_size * 2, _ACTION_LOG_TAIL_MAX_CHUNK_BYTES)
            if offset > 0:
                handle.seek(offset - 1)
                drop_partial_first_line = handle.read(1) != b"\n"
    except OSError:
        return []

    lines = b"".join(reversed(chunks)).decode("utf-8", errors="replace").splitlines()
    if drop_partial_first_line and lines:
        lines = lines[1:]
    return lines[-n:]


def _durable_completed_update_action_id(lines: list[str]) -> Optional[str]:
    """Latest successful update id from ``update.log`` — the durable record that survives
    the update restarting the dashboard (losing the in-memory ``Popen``/result registries).
    Only a completion marker after the latest start marker counts, so a stale success
    cannot mask a newer failed attempt."""
    last_start = last_completed = -1
    completed_action_id: Optional[str] = None
    for index, line in enumerate(lines):
        if line.startswith("=== hermes update started "):
            last_start = index
        match = _UPDATE_ACTION_COMPLETED_RE.fullmatch(line.strip())
        if match:
            last_completed = index
            completed_action_id = match.group(1)
    return completed_action_id if completed_action_id and last_completed > last_start else None


def _latest_spawned_update_action_id(lines: list[str]) -> Optional[str]:
    """Action id named by the latest ``hermes-update started`` header of THIS dashboard's log."""
    for line in reversed(lines):
        if line.startswith("=== hermes-update started "):
            match = _UPDATE_ACTION_STARTED_RE.fullmatch(line.strip())
            return match.group(1) if match else None
    return None


def _persisted_action_id(log_dir: Path, name: str) -> Optional[str]:
    """Action id of the latest spawn of ``name`` from its sidecar (survives the log's tail
    bound and rotation). A visible start header wins: a dashboard predating the sidecar wrote
    only the header, and the newest header IS the latest spawn."""
    with contextlib.suppress(OSError, UnicodeDecodeError):
        value = (log_dir / f"{name}.action_id").read_text(encoding="utf-8-sig").strip()
        return value if re.fullmatch(r"[0-9a-f]{32}", value) else None
    return None


@router.post("/api/gateway/restart")
async def restart_gateway(profile: Optional[str] = None):
    """Kick off a ``hermes gateway restart --interrupt`` in the background: the user-commanded force
    path that supersedes a drain (D6, 19b26244046), so live sessions do not refuse it."""
    with http_failure("Failed to spawn gateway restart", 500, "Failed to restart gateway"):
        proc, _reused = _spawn_gateway_restart(profile, interrupt=True)
    return {"ok": True, "pid": proc.pid, "name": "gateway-restart"}


@router.get("/api/gateway/migrate/plan")
async def gateway_migrate_plan():
    """Preflight for folding per-profile gateways into one multiplexer (same JSON as the CLI plan)."""
    from hermes_cli.gateway_migrate import build_migration_plan
    plan = await asyncio.to_thread(build_migration_plan)
    return plan.to_dict()


@router.post("/api/gateway/migrate")
async def gateway_migrate():
    """Run ``hermes gateway migrate --multiplex --yes`` detached; the CLI re-runs the preflight and
    refuses (exit 1 into the action log) when blocked, so the UI should gate on the plan first."""
    from hermes_cli.web_server_gateway import _spawn_hermes_action
    with http_failure("Failed to spawn gateway migrate", 500, "Failed to start gateway migration"):
        proc = _spawn_hermes_action(["gateway", "migrate", "--multiplex", "--yes"], "gateway-migrate")
    return {"ok": True, "pid": proc.pid, "name": "gateway-migrate"}


# ``hermes gateway migrate --backends`` (old dashboard/serve -> the gateway's Webapp): same gate as above.
from hermes_cli.web_routers import backend_migration as _backend_migration

router.include_router(_backend_migration.router)


@router.post("/api/gateway/drain")
async def gateway_drain(request: Request):
    """Begin or cancel an external (NAS-driven) gateway drain.

    Authenticated by the non-interactive token-auth seam (the ``dashboard_auth/drain``
    plugin registers this path as a token route and verifies the bearer secret);
    without that plugin the cookie gate covers a gated bind and the legacy
    session-token gate a loopback bind — never unauthenticated on a network bind.

    Body ``{"action": "drain"|"cancel"}``. Only the ``.drain_request.json`` marker is
    written/removed here — the gateway's ``_drain_control_watcher`` owns the state
    transition (the marker IS the control channel). Idempotent on both sides;
    ``POST /api/gateway/restart`` is the force-override that supersedes a drain.
    """
    from gateway.drain_control import clear_drain_request, drain_requested, write_drain_request

    try:
        body = await request.json()
    except Exception:
        body = {}
    body = body or {}
    action = str(body.get("action", "drain")).strip().lower()
    # Attribute to the verified token principal when the token-auth seam attached one.
    principal = getattr(getattr(request.state, "token_principal", None), "principal", None) or "dashboard"

    if action == "cancel":
        existed = clear_drain_request()
        _log.info("Gateway drain CANCEL requested by %s (existed=%s)", principal, existed)
        return {"ok": True, "action": "cancel", "was_draining": existed}
    if action != "drain":
        raise HTTPException(status_code=400, detail=f"Unknown drain action {action!r}; expected 'drain' or 'cancel'")

    payload = write_drain_request(
        principal=str(principal), suppress_notification=bool(body.get("suppress_notification", False)),
    )
    _log.info(
        "Gateway drain BEGIN requested by %s (suppress_notification=%s)", principal, payload["suppress_notification"],
    )
    return {
        "ok": True, "action": "drain", "requested_at": payload["requested_at"],
        # Echo so a caller polling /api/status knows the marker is now set;
        # the gateway watcher flips gateway_state -> draining within ~1s.
        "draining": drain_requested(), "suppress_notification": payload["suppress_notification"],
    }


def _update_refused(error: str, message: str, update_command: str) -> dict[str, Any]:
    _record_completed_action("hermes-update", message, exit_code=1)
    return {
        "ok": False, "pid": None, "name": "hermes-update", "error": error, "message": message,
        "update_command": update_command,
    }


@status_router.get("/api/hermes/update/active-work")
async def get_update_active_work():
    """Active work units that would hold an in-place ``hermes update`` pause."""
    from hermes_cli.web_routers.update_wait import collect_update_active_work

    active_work = await asyncio.to_thread(collect_update_active_work)
    return {"active_work": active_work, "count": len(active_work)}


async def _read_json_dict(request: Optional[Request]) -> dict[str, Any]:
    if request is None:
        return {}
    with contextlib.suppress(Exception):
        body = await request.json()
        if isinstance(body, dict):
            return body
    return {}


def _current_update_wait_state(log_dir: Path) -> tuple[Optional[str], dict[str, Any]]:
    from hermes_cli.web_routers.update_wait import detect_update_wait_state

    tail = _tail_lines(log_dir / _ACTION_LOG_FILES["hermes-update"], 2000)
    action_id = _ACTION_IDS.get("hermes-update") or _persisted_action_id(log_dir, "hermes-update")
    return action_id, detect_update_wait_state(tail, running=True, action_id=action_id)


def _finalize_observed_update_exit(action_id: str, log_path: Path, tail_lines: Optional[list[str]] = None) -> None:
    """Persist terminal cancel state (if cancelled) and retire the gate ONLY if persistence succeeded."""
    from hermes_cli.update_cancel_gate import (
        clear_gate,
        read_cancelled_action_state,
        read_gate_state,
        record_cancelled_action,
    )
    from hermes_cli.web_routers.update_wait import append_cancel_log, has_cancel_marker_for_action

    was_cancelled = (
        read_gate_state(action_id) == "cancel"
        or read_cancelled_action_state(action_id) in ("cancelling", "cancelled")
    )
    if was_cancelled:
        persisted = record_cancelled_action(action_id, finished=True)
        if tail_lines is None or not has_cancel_marker_for_action(tail_lines, action_id):
            append_cancel_log(log_path, action_id)
        if not persisted:
            return
    clear_gate(action_id)


@router.post("/api/hermes/update")
async def update_hermes(request: Request):
    """Kick off ``hermes update`` or escalate an already-waiting update when ``escalate: true``."""
    body = await _read_json_dict(request)
    force = body.get("force") is True
    escalate = body.get("escalate") is True
    raw_action_id = body.get("action_id")
    expected_action_id = raw_action_id.strip() if isinstance(raw_action_id, str) and raw_action_id.strip() else None

    if is_commit_build(_server_path("PROJECT_ROOT")):
        return _update_refused("commit-build", COMMIT_BUILD_UPDATE_MESSAGE, "")

    if _dashboard_local_update_managed_externally():
        message = _MANAGED_EXTERNALLY_MESSAGE + " The built-in local updater is disabled here."
        # No runnable command exists here: the outer launcher/image owns updates.
        return _update_refused("dashboard_update_managed_externally", message, "")

    # Shared admission gate: marker-first, then the docker/nix/apt heuristics —
    # one decision with the CLI paths.
    from hermes_cli.update_contract import evaluate_update_admission, record_refusal_receipt

    refusal = evaluate_update_admission(_server_path("PROJECT_ROOT"))
    if refusal is not None:
        response = _update_refused(
            _UPDATE_REFUSAL_ERROR_CODES.get(refusal.code, "update_not_in_place"), refusal.message, refusal.update_command,
        )
        record_refusal_receipt(refusal)
        return response

    existing = _ACTION_PROCS.get("hermes-update")
    if escalate:
        if existing is None or existing.poll() is not None:
            raise HTTPException(status_code=409, detail="No running update to force-stop.")
        log_dir = _server_path("_ACTION_LOG_DIR")
        current_id, wait_state = _current_update_wait_state(log_dir)
        if expected_action_id and current_id != expected_action_id:
            raise HTTPException(status_code=409, detail="Update action is no longer current.")
        if not wait_state["waiting_for_idle"]:
            raise HTTPException(status_code=409, detail="Update is no longer waiting for active work.")
        from hermes_cli.web_routers.update_wait import escalate_running_update_force
        escalated = await asyncio.to_thread(escalate_running_update_force, current_id)
        response: dict[str, Any] = {
            "ok": True, "pid": existing.pid, "name": "hermes-update",
            "already_running": True, "forced": escalated,
        }
        if current_id:
            response["action_id"] = current_id
        return response

    already_running_target: Optional[tuple[Any, Optional[str], dict[str, Any]]] = None
    async with _update_start_lock():
        existing = _ACTION_PROCS.get("hermes-update")
        if existing is not None and existing.poll() is None:
            log_dir = _server_path("_ACTION_LOG_DIR")
            current_id, wait_state = _current_update_wait_state(log_dir)
            if expected_action_id and current_id != expected_action_id:
                raise HTTPException(status_code=409, detail="Update action is no longer current.")
            already_running_target = (existing, current_id, wait_state)
        else:
            if existing is not None:
                prev_action_id = _ACTION_IDS.get("hermes-update")
                if prev_action_id:
                    log_dir = _server_path("_ACTION_LOG_DIR")
                    await asyncio.to_thread(
                        _finalize_observed_update_exit,
                        prev_action_id,
                        log_dir / _ACTION_LOG_FILES["hermes-update"],
                    )
            action_id = secrets.token_hex(16)
            subcommand = ["update", "--force"] if force else ["update"]
            with http_failure("Failed to spawn hermes update", 500, "Failed to start update"):
                proc = _spawn_hermes_action(subcommand, "hermes-update", env_overrides={"HERMES_ACTION_ID": action_id})
            payload: dict[str, Any] = {"ok": True, "pid": proc.pid, "name": "hermes-update", "action_id": action_id}
            if force:
                payload["forced"] = True
            return payload

    existing, current_id, wait_state = already_running_target
    escalated = False
    if force and wait_state["waiting_for_idle"]:
        from hermes_cli.web_routers.update_wait import escalate_running_update_force
        escalated = await asyncio.to_thread(escalate_running_update_force, current_id)
    response = {
        "ok": True, "pid": existing.pid, "name": "hermes-update", "already_running": True,
    }
    if force:
        response["forced"] = escalated
    if current_id:
        response["action_id"] = current_id
    return response


@router.post("/api/hermes/update/cancel")
async def cancel_hermes_update(request: Request):
    """Cancel an in-flight ``hermes update`` through the atomic pre-commit cancel gate."""
    from hermes_cli.update_cancel_gate import CancelGateError, clear_gate, record_cancelled_action
    from hermes_cli.web_routers.update_wait import append_cancel_log, claim_action_cancel

    body = await _read_json_dict(request)
    raw_action_id = body.get("action_id")
    expected_action_id = raw_action_id.strip() if isinstance(raw_action_id, str) and raw_action_id.strip() else None

    proc = _ACTION_PROCS.get("hermes-update")
    if proc is None or proc.poll() is not None:
        raise HTTPException(status_code=409, detail="No running update to cancel.")

    log_dir = _server_path("_ACTION_LOG_DIR")
    action_id, wait_state = _current_update_wait_state(log_dir)
    if expected_action_id and action_id != expected_action_id:
        raise HTTPException(status_code=409, detail="Update action is no longer current.")
    if not action_id or not wait_state["can_cancel"]:
        raise HTTPException(
            status_code=409,
            detail="Update has already begun modifying files and can no longer be cancelled safely.",
        )

    try:
        claimed = await asyncio.to_thread(claim_action_cancel, action_id)
    except CancelGateError as exc:
        raise HTTPException(status_code=500, detail=f"Could not persist cancel request: {exc}") from None
    if not claimed:
        raise HTTPException(
            status_code=409,
            detail="Update has already committed and can no longer be cancelled safely.",
        )

    pid = proc.pid
    # Once Cancel wins the atomic gate, leave gateway cancellation and rollback exclusively to
    # the updater — never signal it mid-rollback or send a competing gateway cancel.
    with contextlib.suppress(subprocess.TimeoutExpired):
        await asyncio.to_thread(proc.wait, 15)
    exit_code = proc.poll()
    if exit_code is None:
        # Cancel durably won the gate and the updater is still winding down / rolling back:
        # report accepted-pending so Desktop suppresses follow-up legs and keeps polling until exit.
        return {"ok": True, "cancelled": True, "pending_exit": True}
    persisted = await asyncio.to_thread(record_cancelled_action, action_id, finished=True)
    await asyncio.to_thread(append_cancel_log, log_dir / _ACTION_LOG_FILES["hermes-update"], action_id)
    if _ACTION_PROCS.get("hermes-update") is proc:
        _finish_action("hermes-update", exit_code, pid)
    if persisted:
        await asyncio.to_thread(clear_gate, action_id)
    return {"ok": True, "cancelled": True, "pending_exit": False}


_NON_APPLYABLE_MESSAGES = {
    "docker": format_docker_update_message,
    "apt": lambda: "Hermes is managed by Termux APT; run `pkg upgrade hermes-agent`.",
}


_ALLOWED_UPDATE_CHANNELS = ("stable", "canary", "main")


def _source_release_label(status: dict[str, Any]) -> str:
    version = status.get("sourceVersion")
    return f"{status.get('channel') or 'stable'} release" + (f" v{version}" if version else "")


def _update_channel_config_locked(root: Path) -> bool:
    """True when managed config locks ``update.installs.<sha16>`` against user writes."""
    from hermes_cli import managed_scope
    from hermes_cli.config import is_managed
    from hermes_cli.update_channel import install_id

    if is_managed():
        return True
    key = f"update.installs.{install_id(root)}"
    pins = managed_scope.managed_config_keys()
    return any(f"{key}.".startswith(f"{pin}.") or f"{pin}.".startswith(f"{key}.") for pin in pins)


def _backend_channel_selectable(root: Path, install_method: str) -> bool:
    """True when this host can persist a source update channel via ``POST /api/hermes/update/channel``."""
    if install_method != "git":
        return False
    from hermes_cli.update_channel import _package_channel, _read_stamp
    from hermes_cli.update_contract import evaluate_update_admission

    if evaluate_update_admission(root) is not None:
        return False
    stamp = _read_stamp(root)
    if _package_channel(stamp) or stamp.get("updateMechanism") == "external":
        return False
    return not _update_channel_config_locked(root)


async def _build_update_check_payload(*, force: bool, profile: Optional[str]) -> dict[str, Any]:
    root = _server_path("PROJECT_ROOT")
    if is_commit_build(root):
        return {
            "install_method": "desktop-app",
            "current_version": get_version_info().derived_version,
            "behind": None, "update_available": False, "can_apply": False,
            "channel_selectable": False,
            "update_command": "", "message": COMMIT_BUILD_UPDATE_MESSAGE,
        }

    if _dashboard_local_update_managed_externally():
        return {
            "install_method": "managed-runtime",
            "current_version": get_version_info().derived_version,
            "behind": None,
            "update_available": False, "can_apply": False,
            "channel_selectable": False,
            "update_command": "", "message": _MANAGED_EXTERNALLY_MESSAGE,
        }

    # The apply route refuses it (update_contract.evaluate_update_admission); offer no Update button.
    from hermes_cli.update_contract import evaluate_update_admission

    refusal = evaluate_update_admission(root)
    if refusal is not None and refusal.code == "launcher-environment":
        return {
            "install_method": "launcher-environment",
            "current_version": get_version_info().derived_version,
            "behind": None,
            "update_available": False, "can_apply": False,
            "channel_selectable": False,
            "update_command": "", "message": refusal.message,
        }

    install_method = detect_install_method(root)
    payload: dict[str, Any] = {
        "install_method": install_method,
        "current_version": get_version_info().derived_version,
        "behind": None,
        "update_available": False, "can_apply": install_method == "git",
        "channel_selectable": False,
        "update_command": recommended_update_command_for_method(install_method), "message": None,
    }
    non_applyable = _NON_APPLYABLE_MESSAGES.get(install_method)
    if non_applyable is not None:
        payload["message"] = non_applyable()
        return payload

    payload["channel_selectable"] = _backend_channel_selectable(root, install_method)

    # source_check.check_for_updates() handles git / nix-revision paths through the GitHub API and
    # caches the result for 24h. ``force`` busts the cache so "Check now" reflects reality.
    status: dict[str, Any] = {}
    try:
        from hermes_cli.source_check import check_for_updates

        with _config_profile_scope(profile):
            status = await asyncio.to_thread(check_for_updates, force=force)
        behind = status.get("behind")
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- a failed check answers behind: null (the outage is a SystemExit)
        _log.exception("Update check failed")
        behind = None

    payload["behind"] = behind
    if behind is None:
        if status.get("channel") is not None or status.get("branch") is not None:
            payload["channel"] = status.get("channel")
            payload["branch"] = status.get("branch")
        payload["message"] = "Couldn't reach the update source — try again later."
    else:
        payload.update(
            channel=status.get("channel"),
            branch=status.get("branch"),
            source_version=status.get("sourceVersion"),
            ahead_of_release=status.get("aheadOfRelease"),
        )
        if behind == 0 and status.get("held"):
            payload.update(
                held=status["held"],
                message=f"This build is newer than {_source_release_label(status)}, which predates the gateway "
                        "runtime its sessions use. It stays on this build until a newer release ships.",
            )
        elif behind == 0:
            payload["message"] = "You're on the latest version."
        else:
            payload["update_available"] = True
            if status.get("rollback"):
                # A stable release this build already contains: applying it moves back.
                payload.update(rollback_to=status.get("sourceVersion"),
                               message=f"This build is newer than {_source_release_label(status)}. "
                                       "Updating moves it back to that release.")
            payload["commits"] = [{**row, "sha": row["sha"][:7], "at": row["at"] // 1000}
                                  for row in status.get("commits", [])[:20]]
    return payload


_UPDATE_CHECK_CACHE: dict[tuple, tuple[float, bytes, str, dict[str, Any]]] = {}
_UPDATE_CHECK_TTL_S = 30.0


def _update_check_stat_sig(root: Path, profile: Optional[str]) -> tuple:
    try:
        from hermes_cli.source_check import check_for_updates as _cfu
    except ImportError:
        _cfu = None
    try:
        from hermes_cli.update_contract import evaluate_update_admission as _eua
    except ImportError:
        _eua = None
    try:
        cfg_path = Path(get_hermes_home()) / "config.yaml"
        st = cfg_path.stat()
        cfg_sig = (st.st_mtime_ns, st.st_size)
    except OSError:
        cfg_sig = None
    try:
        git_head = (root / ".git" / "HEAD").read_bytes()
    except OSError:
        git_head = b""
    return (
        str(root),
        profile or "",
        os.environ.get("HERMES_HOME", ""),
        cfg_sig,
        git_head,
        bool(_dashboard_local_update_managed_externally()),
        id(_cfu),
        id(_eua),
        id(get_version_info),
        id(is_commit_build),
        id(detect_install_method._target() if hasattr(detect_install_method, "_target") else detect_install_method),
    )


@router.get("/api/hermes/update/check")
async def check_hermes_update(request: Request, force: bool = False, profile: Optional[str] = None):
    """Report whether a Hermes update is available, without applying it.

    Returns install_method ('apt'|'git'|'docker'|'nix'|'nixos'|'unknown'),
    current_version, behind (commits behind, 0 = up to date, -1 = unknown count,
    null = check could not run), update_available, can_apply (git only — the
    dashboard button can apply in place), channel_selectable (git source installs
    that can persist a channel via POST /api/hermes/update/channel), update_command,
    message (guidance for non-applyable methods), channel/branch/source_version/
    ahead_of_release when resolved, and for git installs that are behind, commits
    [{sha, summary, author, at}] (additive; existing consumers ignore them).
    """
    root = _server_path("PROJECT_ROOT")
    key = _update_check_stat_sig(root, profile)
    now = time.monotonic()
    if not force:
        cached = _UPDATE_CHECK_CACHE.get(key)
        if cached is not None and (now - cached[0]) < _UPDATE_CHECK_TTL_S:
            _, body, etag, _ = cached
            if request.headers.get("if-none-match") == etag:
                return Response(status_code=304, headers={"ETag": etag})
            return Response(content=body, media_type="application/json", headers={"ETag": etag})

    payload = await _build_update_check_payload(force=force, profile=profile)
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    etag = f'W/"{hashlib.sha256(body).hexdigest()[:16]}"'
    if len(_UPDATE_CHECK_CACHE) >= 16:
        _UPDATE_CHECK_CACHE.clear()
    _UPDATE_CHECK_CACHE[key] = (time.monotonic(), body, etag, payload)
    if not force and request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})
    return Response(content=body, media_type="application/json", headers={"ETag": etag})


@router.post("/api/hermes/update/channel")
async def set_hermes_update_channel(request: Request, profile: Optional[str] = None):
    """Persist this source install's update channel (``stable`` | ``canary`` | ``main``)
    in root ``config.yaml`` and return a fresh forced update check."""
    body = await _read_json_dict(request)
    raw_channel = body.get("channel")
    channel = raw_channel.strip().lower() if isinstance(raw_channel, str) else ""
    if channel not in _ALLOWED_UPDATE_CHANNELS:
        raise HTTPException(status_code=400, detail="Update channel must be stable, canary, or main.")

    root = _server_path("PROJECT_ROOT")
    if is_commit_build(root):
        raise HTTPException(status_code=409, detail=COMMIT_BUILD_UPDATE_MESSAGE)
    if _dashboard_local_update_managed_externally():
        raise HTTPException(status_code=409, detail=_MANAGED_EXTERNALLY_MESSAGE)

    from hermes_cli.update_contract import evaluate_update_admission

    refusal = evaluate_update_admission(root)
    if refusal is not None:
        raise HTTPException(status_code=409, detail=refusal.message)

    install_method = detect_install_method(root)
    if install_method != "git":
        non_applyable = _NON_APPLYABLE_MESSAGES.get(install_method)
        detail = non_applyable() if non_applyable is not None else "Update channels only apply to git source installs."
        raise HTTPException(status_code=409, detail=detail)

    if _update_channel_config_locked(root):
        raise HTTPException(status_code=403, detail="Update channel is managed and cannot be changed.")

    from hermes_cli.update_channel import set_install_channel
    from hermes_cli.update_lock import UpdateLock

    def _save_channel() -> bool:
        lock = UpdateLock(install_root=root)
        if not lock.acquire():
            return False
        try:
            set_install_channel(channel, root)
            return True
        finally:
            lock.release()

    async with _update_start_lock():
        existing = _ACTION_PROCS.get("hermes-update")
        if existing is not None and existing.poll() is None:
            raise HTTPException(status_code=409, detail="Cannot change the update channel while an update is running.")
        try:
            with http_failure("Failed to save update channel", 500, "Failed to save update channel"):
                try:
                    saved = await config_scoped_to_thread(profile, _save_channel)
                except ValueError as exc:
                    raise HTTPException(status_code=409, detail=str(exc)) from exc
            if not saved:
                raise HTTPException(
                    status_code=409,
                    detail="Cannot change the update channel while an update is running.",
                )
        except HTTPException:
            raise
        except ConfigBackendUnavailable as exc:
            raise HTTPException(status_code=503, detail="Configuration storage is currently unavailable.") from exc

    _UPDATE_CHECK_CACHE.clear()
    return await _build_update_check_payload(force=True, profile=profile)


def _action_result(name: str, log_dir: Path) -> Optional[dict[str, Any]]:
    result = _ACTION_RESULTS.get(name)
    if result is None and name == "gateway-restart":
        return restart_successor_result(log_dir)
    return result


def _completed_exit_code(
    result: Optional[dict[str, Any]], durable_action_id: Optional[str], receipt: Optional[dict[str, Any]],
) -> Optional[int]:
    """Exit code for an action with no live process: in-memory result, else durable evidence."""
    if result is not None:
        return result.get("exit_code")
    if durable_action_id:
        return 0
    if receipt is not None and receipt.get("outcome") in ("success", "partial"):
        # No in-memory result and no log marker (e.g. log rotated), but THIS
        # action's receipt proves a completed run: report its outcome rather than
        # a null clients time out on. ``partial`` maps to exit 1 like the CLI.
        return 0 if receipt["outcome"] == "success" else 1
    return None


def _import_section_start(log_path: Path, pid: Optional[int], action_id: Optional[str]) -> Optional[int]:
    """Where the import this dashboard spawned as *pid* starts in the action log, else (after a
    restart) the one whose started-header carries *action_id*, within the bounded tail."""
    from hermes_cli.web_server_gateway import _ACTION_LOG_STARTS
    start = _ACTION_LOG_STARTS.get("import")
    current_id = _ACTION_IDS.get("import") or (_ACTION_RESULTS.get("import") or {}).get("action_id")
    if start is not None and start[0] == pid and (not action_id or action_id == current_id):
        return start[1]
    if not action_id:
        return None
    try:
        with log_path.open("rb") as log:
            size = log.seek(0, 2)
            log.seek(max(size - _ACTION_LOG_TAIL_MAX_BYTES, 0))
            window_start = log.tell()
            window = log.read()
    except OSError:
        return None
    header = re.search(rb"\n=== import started [^\n]* " + re.escape(action_id.encode()) + rb" ===\n", window)
    return None if header is None else window_start + header.start()


def _import_report(log_path: Path, pid: Optional[int], action_id: Optional[str] = None, *,
                   limit: int = 200) -> dict[str, Any]:
    """What a keep-host import reported in its own section of the action log (the one this dashboard
    spawned as *pid*, else the one *action_id* names): its undo point as soon as it exists (also when
    the import fails), the messaging platforms ``--messaging-off`` switched off, how many scheduled
    jobs ``--routines-paused`` paused, and a gateway that did not start again."""
    from hermes_cli.backup_keep_host import (
        GATEWAY_DOWN_LINE, MESSAGING_OFF_LINE, ROUTINES_PAUSED_LINE, UNDO_POINT_LINE,
    )
    report: dict[str, Any] = {"undo_archive": None}
    if action_id:
        report["lines"] = []
    start = _import_section_start(log_path, pid, action_id)
    if start is None:
        return report
    try:
        with log_path.open("rb") as log:
            log.seek(start)
            section = log.read(_ACTION_LOG_TAIL_MAX_BYTES).decode("utf-8", errors="replace")
    except OSError:
        return report
    lines = section.lstrip("\n").split("\n=== import started", 1)[0].splitlines()
    if action_id:
        report["lines"] = lines[-limit:]
    report["undo_archive"] = next((line[len(UNDO_POINT_LINE):].strip() for line in lines
                                   if line.startswith(UNDO_POINT_LINE)), None)
    off = next((line[len(MESSAGING_OFF_LINE):] for line in lines if line.startswith(MESSAGING_OFF_LINE)), None)
    if off is not None:
        report["messaging_off"] = [name.strip() for name in off.split(",") if name.strip()]
    paused = next((line[len(ROUTINES_PAUSED_LINE):].strip() for line in lines
                   if line.startswith(ROUTINES_PAUSED_LINE)), None)
    if paused is not None and paused.isdigit():
        report["routines_paused"] = int(paused)
    down = next((line[len(GATEWAY_DOWN_LINE):].strip() for line in lines if line.startswith(GATEWAY_DOWN_LINE)), None)
    if down is not None:
        report["gateway_down"] = down
    return report


@status_router.get("/api/actions/{name}/status")
async def get_action_status(name: str, lines: int = 200, action_id: Optional[str] = None,
                            profile: Optional[str] = None):
    """Tail an action log and report whether the process is still running. For ``import``,
    *action_id* (with the *profile* it ran in) asks about that one import (``import_ops``)."""
    log_file_name = _ACTION_LOG_FILES.get(name)
    if log_file_name is None:
        raise HTTPException(status_code=404, detail=f"Unknown action: {name}")

    log_dir = _server_path("_ACTION_LOG_DIR")
    requested_lines = min(max(lines, 1), 2000)
    tail = _tail_lines(log_dir / log_file_name, requested_lines)

    durable_update_action_id = None
    spawned_action_id = None
    action_log_tail: list[str] = tail
    update_receipt_summary = action_receipt_summary = None
    if name == "hermes-update":
        # ``hermes update`` mirrors to the ROOT home's update.log (main_dashboard), never this
        # dashboard's profile home: read it where it is written.
        from hermes_cli.logs import log_file_path

        durable_update_action_id = _durable_completed_update_action_id(_tail_lines(log_file_path("update"), 2000))
        action_log_tail = _tail_lines(log_dir / log_file_name, 2000)
        spawned_action_id = (_latest_spawned_update_action_id(action_log_tail)
                             or _persisted_action_id(log_dir, name) or _ACTION_IDS.get(name))
        if durable_update_action_id != spawned_action_id:
            # The root log is shared by every profile: another profile's (or an older) run's
            # completion never certifies the action this dashboard started.
            durable_update_action_id = None
        if durable_update_action_id:
            marker = f"=== hermes-update completed {durable_update_action_id} ==="
            if marker not in tail:
                tail = [*tail, marker][-requested_lines:]
        # The update receipt is the durable, structured truth about the last
        # update (written by every run, incl. refused/failed; survives the
        # dashboard restarting itself mid-action). Surface it so clients READ
        # the outcome instead of inferring it from liveness probes.
        # See #81193, #87359, #91277.
        # The store is root-wide (every profile's runs): show THIS action's receipt when one exists.
        update_receipt_summary = _latest_update_receipt_summary(spawned_action_id)
        if spawned_action_id and (update_receipt_summary or {}).get("action_id") == spawned_action_id:
            action_receipt_summary = update_receipt_summary

    proc = _ACTION_PROCS.get(name)
    observed_exit_action_id = None
    if proc is None:
        result = _action_result(name, log_dir)
        running = bool(result and result.get("running"))
        pid = result.get("pid") if result else None
        exit_code = _completed_exit_code(result, durable_update_action_id, action_receipt_summary)
    else:
        exit_code = proc.poll()
        running = exit_code is None
        pid = proc.pid
        if exit_code is not None:
            observed_exit_action_id = _ACTION_IDS.get(name)
            with contextlib.suppress(Exception):
                proc.wait(timeout=1)
            _finish_action(name, exit_code, pid)

    response: dict[str, Any] = {"name": name, "running": running, "exit_code": exit_code, "pid": pid, "lines": tail}
    if name == "import":
        if action_id:
            return import_ops.operation_status(
                response, action_id, profile, partial(_import_report, log_dir / log_file_name, limit=requested_lines))
        response.update(_import_report(log_dir / log_file_name, pid))
    if name == "hermes-update":
        from hermes_cli.web_routers.update_wait import (
            collect_update_active_work,
            dedupe_drain_heartbeat_lines,
            detect_update_wait_state,
            resolve_update_cancel_status,
        )

        queried_action_id = action_id.strip() if isinstance(action_id, str) and action_id.strip() else None
        response["lines"] = dedupe_drain_heartbeat_lines(tail)
        active_action_id = durable_update_action_id or (_ACTION_IDS.get(name) if running else None) or (
            spawned_action_id if running else None
        )
        if active_action_id:
            response["action_id"] = active_action_id
        # Clean up gate/targets ONLY on verified terminal exit of that exact action (never on
        # mere absence from _ACTION_PROCS or an in-progress receipt with outcome="running" after
        # a dashboard restart while a detached updater may still be alive).
        terminal_receipt_id = (
            action_receipt_summary.get("action_id")
            if isinstance(action_receipt_summary, dict)
            and action_receipt_summary.get("finished_at")
            and action_receipt_summary.get("outcome") not in (None, "", "running")
            else None
        )
        verified_done_id = observed_exit_action_id or durable_update_action_id or terminal_receipt_id
        target_action_id = queried_action_id or active_action_id or observed_exit_action_id or spawned_action_id
        target_receipt_summary = action_receipt_summary
        if target_action_id and target_action_id != spawned_action_id:
            queried_receipt = _latest_update_receipt_summary(target_action_id)
            target_receipt_summary = (
                queried_receipt
                if isinstance(queried_receipt, dict) and queried_receipt.get("action_id") == target_action_id
                else None
            )

        active_work = await asyncio.to_thread(collect_update_active_work) if running else []
        wait_state = detect_update_wait_state(
            action_log_tail,
            running=running,
            action_id=active_action_id,
        )
        cancelling, cancelled = await asyncio.to_thread(
            resolve_update_cancel_status,
            action_log_tail,
            running=running,
            target_action_id=target_action_id,
            active_action_id=active_action_id,
            verified_done_id=verified_done_id,
            receipt_summary=target_receipt_summary,
        )
        response["waiting_for_idle"] = wait_state["waiting_for_idle"] and not cancelling
        response["can_cancel"] = wait_state["can_cancel"] and not cancelling
        response["cancelling"] = cancelling or wait_state["cancelling"]
        response["cancelled"] = cancelled
        response["wait_remaining_s"] = wait_state["wait_remaining_s"] if response["waiting_for_idle"] else None
        if cancelled and target_action_id and "action_id" not in response and not (
            spawned_action_id and spawned_action_id != target_action_id
        ):
            response["action_id"] = target_action_id
        if response["waiting_for_idle"] or active_work:
            response["active_work"] = active_work
        if not running and verified_done_id:
            await asyncio.to_thread(
                _finalize_observed_update_exit,
                verified_done_id,
                log_dir / log_file_name,
                action_log_tail,
            )
    if update_receipt_summary is not None:
        response["receipt"] = update_receipt_summary
    return response


def _read_latest_receipt() -> Optional[dict[str, Any]]:
    """Latest update receipt, or None on any failure (never raises)."""
    try:
        from hermes_cli.update_receipt import read_latest_receipt
        return read_latest_receipt() or None
    except Exception:
        return None


def _latest_update_receipt_summary(action_id: Optional[str] = None) -> Optional[dict[str, Any]]:
    """Compact summary of dashboard action ``action_id``'s receipt when one exists, else of the
    latest receipt (written by EVERY ``hermes update`` run, incl. refused/failed), or None; never
    raises. Steps/skips stay in the full endpoint. ``action_id`` names the writer so a client
    never credits another action's run.

    Phase-1 bullet 3 (#91277): the receipt (written by EVERY ``hermes update`` run since #91283, including
    refused and failed ones, with a ``latest.json`` pointer) is the durable success signal the Desktop and
    dashboard should read instead of inferring outcomes from liveness probes across the update's stop/start
    gap (#81193, #87359).
    """
    receipt = None
    if action_id:
        from hermes_cli.update_receipt import read_receipt_for_action
        receipt = read_receipt_for_action(action_id)
    receipt = receipt or _read_latest_receipt()
    if not receipt:
        return None
    try:
        post = receipt.get("post_update") or {}
        return {
            **{k: receipt.get(k) for k in ("outcome", "started_at", "finished_at", "action_id")},
            "pre_sha": (receipt.get("pre_update") or {}).get("sha"),
            "post_sha": post.get("sha"), "post_version": post.get("version"),
            "fleet_states": sorted({str(e.get("state")) for e in receipt.get("fleet") or [] if isinstance(e, dict)}),
            # C3: a committed run is ``success`` even while post-commit steps are owed; carry them
            # so a client reports the owed step and its remedy instead of plain success.
            "followups": [{"step": str(f.get("step")), "reason": str(f.get("reason") or "")}
                          for f in receipt.get("followups") or [] if isinstance(f, dict)],
            "user_action": receipt.get("user_action") if isinstance(receipt.get("user_action"), dict) else None,
        }
    except Exception:
        return None


@status_router.get("/api/hermes/update/receipt")
async def get_update_receipt():
    """The FULL latest update receipt (steps, skips, gateway restart outcome, fleet
    matrix) plus a compact ``summary``; 404 when no update has run since receipts landed.
    Clients read this instead of inferring success from backend liveness, which misread
    the update's own restart gap as a failed update/boot.

    See #81193, #87359, #91277.
    """
    receipt = _read_latest_receipt()
    if not receipt:
        raise HTTPException(status_code=404, detail="No update receipt found (no `hermes update` run recorded).")
    return {"receipt": receipt, "summary": _latest_update_receipt_summary()}
