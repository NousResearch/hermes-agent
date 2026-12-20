"""The dispatch seam for ``device="user"``: one tool call on the user's computer.

``tools.calls`` hands every registry dispatch here. A call without ``device`` (or with
``device="agent"``) runs as before. A ``device="user"`` call: finds the session's device route from
its task id; fails with the not-connected error when the Desktop connection is gone; asks
``device.authorize`` (reusing the chat's live session grant) and fails with the declined error on a
no; then runs the SAME tool handler under the device task key, whose environment is the ``device``
terminal backend, so the terminal and every file tool act on the user's computer through
``device.exec``; a once-grant is released when the call ends (kept while a background process it
started may still be read).
"""
from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from typing import Any, Callable

from terminal_backends.lifecycle import cleanup_vm
from terminal_backends.process_registry import process_registry
from tools.context import is_interrupted
from tools.builtin.files.state import bind_target_id, is_valid_enrolled_target_id, set_task_target
from tools.builtin.files.v4a import PatchShape, patch_shape
from tools.registry import registry, tool_error
from tools.terminal_tool import (
    _qualify_task_key, _resolve_container_alias, clear_session_cwd, record_session_cwd,
    register_task_env_overrides, resolve_task_overrides,
)
from tools.user_device.descriptor import DEVICE_TOOL_NAMES, device_tool_names
from tools.user_device.binding import (
    bind_machine_shell, bind_process_owner, device_env_key, register_env_route, route_for_task,
    ssh_machine_env_key, ssh_machine_shell_chain)
from tools.user_device.machines import list_agent_machines, ssh_machine_overrides
from tools.user_device.routes import CallGrant, DeviceRequestError, current_call

NOT_CONNECTED_ERROR = (
    "The user's computer is not connected right now: the Hermes Desktop app with \"Execution on this "
    "computer\" turned on must be open and connected to this chat. Ask the user to open it, or use "
    "device=\"agent\".")
WITHDRAWN_ERROR = (
    "The user turned off \"Execution on this computer\" for you in the Hermes Desktop app, so nothing can run on "
    "their computer right now. Tell them they can turn it back on with the This computer switch on your "
    "agent's page in the app, or use device=\"agent\".")
_AUTHORIZE_TIMEOUT_S = 600  # an older app's Ask-every-time card waits for the person
_RELEASE_TIMEOUT_S = 10
_DETAIL_MAX = 1_000_000  # the consent card scrolls; the contract's cap (DeviceAuthorizeRequestParams.detail)
_SUMMARY_MAX = 500


def _clip(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    note = f"\n… ({len(text) - limit + 80} more characters not shown)"
    return text[:limit - 80] + note


def _terminal_call(args: dict) -> tuple[str, str]:
    command = str(args.get("command") or "")
    where = f" in {args['workdir']}" if args.get("workdir") else ""
    verb = "Start a background command" if args.get("background") else "Run a command"
    first = command.strip().splitlines()[0] if command.strip() else ""
    return f"{verb}{where}: {first}", command


def _patch_call(args: dict) -> tuple[str, str]:
    if patch_shape(args) is PatchShape.V4A:  # the shape the tool itself will apply, read the same way
        return "Apply a patch", str(args.get("patch") or "")
    return (f"Edit {args.get('path') or ''}",
            f"--- replace ---\n{args.get('old_string') or ''}\n--- with ---\n{args.get('new_string') or ''}")


# tool -> (args -> (one-line summary, full detail the consent card shows))
_DESCRIBE: dict[str, Callable[[dict], tuple[str, str]]] = {
    "terminal": _terminal_call,
    "read_file": lambda a: (f"Read {a.get('path') or ''}", str(a.get("path") or "")),
    "write_file": lambda a: (f"Write {a.get('path') or ''}", str(a.get("content") or "")),
    "patch": _patch_call,
    "search_files": lambda a: (f"Search {a.get('path') or '.'} for {a.get('pattern') or ''}",
                               json.dumps(a, ensure_ascii=False)),
    "computer_use": lambda a: (f"Use your screen: {a.get('action') or ''}", json.dumps(a, ensure_ascii=False)),
}


def _describe(name: str, args: dict) -> tuple[str, str]:
    summary, detail = _DESCRIBE.get(name, lambda a: (f"Use {name}", json.dumps(a, ensure_ascii=False)))(args)
    return _clip(summary, _SUMMARY_MAX), _clip(detail, _DETAIL_MAX)


class _Refused(Exception):
    def __init__(self, message: str) -> None:
        self.message = message
        self.result = _failure(message)


def _failure(message: str) -> str:
    return json.dumps({"success": False, "error": message}, ensure_ascii=False)


def _authorize(route, name: str, args: dict, tool_call_id, cancelled=is_interrupted,
               described: tuple[str, str] | None = None) -> tuple[str, bool]:
    """``(grant, once)`` for this call; raises :class:`_Refused` with the tool result otherwise.
    *described* is the card's ``(summary, detail)`` when the call is not a registry tool's (a file transfer)."""
    grant = route.grants.session_grant()
    if grant:
        return grant, False
    summary, detail = described or _describe(name, args)
    params = {"device_id": route.descriptor.get("device_id"), "tool": name, "summary": summary, "detail": detail}
    if tool_call_id:
        params["tool_call_id"] = str(tool_call_id)[:200]
    try:
        answer = route.request("device.authorize", params, timeout=_AUTHORIZE_TIMEOUT_S, cancelled=cancelled)
    except DeviceRequestError as exc:
        if exc.code == 0 and not route.connected():
            raise _Refused(NOT_CONNECTED_ERROR) from exc
        raise _Refused(f"The user's computer did not allow this action ({exc.message}).") from exc
    grant = answer.get("grant") if isinstance(answer, dict) else None
    if not grant or answer.get("denied"):
        reason = (answer or {}).get("reason") if isinstance(answer, dict) else None
        why = (" because \"Execution on this computer\" is turned off for you in the Hermes Desktop app" if reason == "off"
               else f" ({reason})" if reason else "")
        raise _Refused(
            f"The user declined to let you {summary[:1].lower()}{summary[1:]} on their computer{why}. "
            "Do not retry the same action there unless the user asks; ask them, or use device=\"agent\".")
    if answer.get("scope") == "session":
        route.grants.keep_session(grant, answer.get("expires_in_s"))
        return grant, False
    return grant, True


def _ensure_device_env(route, env_task: str) -> None:
    """Key *env_task* to the ``device`` backend, starting in the device's own directory (once: the record
    then follows its ``cd``s, under the device task alone; ``terminal_tool.session_cwd_key``)."""
    register_env_route(env_task, route)
    if resolve_task_overrides(env_task).get("env_type") != "device":
        register_task_env_overrides(env_task, {"env_type": "device"})
        record_session_cwd(env_task, str(route.descriptor.get("cwd") or ""))


_ssh_bind_locks_guard = threading.Lock()
_ssh_bind_locks: dict[str, threading.Lock] = {}


def _ssh_bind_lock_for(env_task: str) -> threading.Lock:
    with _ssh_bind_locks_guard:
        lock = _ssh_bind_locks.get(env_task)
        if lock is None:
            lock = threading.Lock()
            _ssh_bind_locks[env_task] = lock
        return lock


def _named_device_env_key(device: str, alias: str, epoch: Any) -> str:
    if (isinstance(epoch, int) and not isinstance(epoch, bool)) or (isinstance(epoch, str) and epoch.strip()):
        tag = epoch.strip() if isinstance(epoch, str) else epoch
        return f"named-device:{device}:{alias}:e{tag}"
    return f"named-device:{device}:{alias}"


def _dispatch_named_device(
    name: str, device: str, route: Any, args: dict, kwargs: dict, tool_call_id: Any,
    call: Callable[[Any, dict], Any],
) -> Any:
    target_id = f"device:{device}"
    if not is_valid_enrolled_target_id(target_id):
        return tool_error(f"Invalid device identifier {device!r}.")
    desc = getattr(route, "descriptor", None)
    if not isinstance(desc, Mapping) or name not in device_tool_names(desc):
        return tool_error(f'device="{device}" is not supported for {name}.')
    if getattr(route, "withdrawn", False):
        return _failure(f'Remote device "{device}" is disabled right now. Use device="agent".')
    if not route.connected():
        return _failure(f'Remote device "{device}" is not connected right now. Use device="agent".')
    task_id = kwargs.get("task_id")
    owner = str(task_id or "default")
    alias = _resolve_container_alias(owner)
    env_task = _named_device_env_key(device, alias, getattr(route, "epoch", None))
    _ensure_device_env(route, env_task)
    set_task_target(_qualify_task_key(env_task), target_id, windows=desc.get("os") == "windows")
    try:
        grant, once = _authorize(route, name, args, tool_call_id)
    except _Refused as refused:
        return refused.result
    renewed: list[str] = []

    def reauthorize(cancelled) -> str | None:
        try:
            fresh, fresh_once = _authorize(
                route, name, args, tool_call_id, cancelled=lambda: is_interrupted() or cancelled())
        except _Refused:
            return None
        if fresh_once:
            renewed.append(fresh)
        return fresh

    held = CallGrant(grant, reauthorize, route, owner_task_id=task_id)
    token = current_call.set(held)
    try:
        with (
            bind_process_owner(owner if task_id else None, machine_id=device),
            bind_target_id(target_id),
        ):
            return call(args, {**kwargs, "task_id": env_task})
    finally:
        held.active = False
        current_call.reset(token)
        job = process_registry.get(held.background_id) if held.background_id else None
        keep = job is not None and not job.exited
        for used in ([grant] if once else []) + renewed:
            if keep:
                route.grants.keep_for_background(used)
            else:
                _release(route, used)


def _dispatch_ssh_machine(name: str, device: str, args: dict, kwargs: dict, call: Callable[[Any, dict], Any]) -> Any:
    task_id = kwargs.get("task_id")
    machines = list_agent_machines()
    machine = next((m for m in machines if m["id"] == device), None)
    if machine is None:
        choices = ['"agent"']
        if route_for_task(task_id) is not None:
            choices.append('"user"')
        choices.extend(f'"{m["id"]}"' for m in machines)
        return tool_error(f"Unknown or disabled device {device!r}. Valid choices: {', '.join(choices)}.")
    if name not in DEVICE_TOOL_NAMES:
        return tool_error(f'device="{device}" is not supported for {name}.')
    owner = str(task_id or "default")
    env_task = ssh_machine_env_key(machine["id"], owner)
    desired = ssh_machine_overrides(machine)
    with _ssh_bind_lock_for(env_task):
        current = resolve_task_overrides(env_task)
        if any(current.get(k) != v for k, v in desired.items()):
            if current:
                cleanup_vm(env_task)
                for key in current.get("ssh_child_cwds", ()):
                    clear_session_cwd(key)
            register_task_env_overrides(env_task, desired)
            record_session_cwd(env_task, "~")
            current = desired
        chain = ssh_machine_shell_chain(env_task, owner, current)

    def record_cwd(key: str, cwd: str) -> None:
        # A late result must not recreate a directory cleared by a host change.
        with _ssh_bind_lock_for(env_task):
            if resolve_task_overrides(env_task) is current:
                record_session_cwd(key, cwd)

    with (
        bind_machine_shell(env_task, chain, record_cwd),
        bind_process_owner(owner if task_id else None, machine_id=machine["id"]),
        bind_target_id(f"ssh:{machine['id']}"),
    ):
        return call(args, {**kwargs, "task_id": env_task})


def device_dispatch(name: str, args: Any, kwargs: dict, tool_call_id, call: Callable[[Any, dict], Any]) -> Any:
    """Run ``call(args, kwargs)`` (the registry dispatch) where *args*' ``device`` says."""
    if not isinstance(args, dict) or "device" not in args:
        return call(args, kwargs)
    # Let the registry validate plugin and MCP arguments against their served schemas.
    # Built-ins only warn on unknown arguments, so keep refusing unsupported targets here.
    if name not in DEVICE_TOOL_NAMES and name != "computer_use":
        entry = registry.get_entry(name)
        if entry is not None and not registry.is_builtin(entry):
            return call(args, kwargs)
    args = dict(args)
    device = args.pop("device")
    task_id = kwargs.get("task_id")
    if device is not None and str(device).strip() != "":
        from agent.subagents.placement import is_placed_task  # health: allow PLC0415 -- avoids pulling agent.subagents into tool-dispatch load
        if is_placed_task(task_id):
            return _failure(
                f"Explicit device={device!r} switching is not allowed inside a remotely placed subagent. "
                "Omit the device argument to run on the assigned remote worker."
            )
    if device in (None, "", "agent"):
        return call(args, kwargs)
    if device != "user":
        target = str(device)
        cleaned = target.strip()
        if cleaned not in ("agent", "user") and not any(m["id"] == cleaned for m in list_agent_machines()):
            from agent.placement_registry import (  # health: allow PLC0415 -- avoids pulling placement registry into tool-dispatch load
                resolve_registered_named_device,
            )
            if (named_route := resolve_registered_named_device(cleaned)) is not None:
                return _dispatch_named_device(name, cleaned, named_route, args, kwargs, tool_call_id, call)
        return _dispatch_ssh_machine(name, target, args, kwargs, call)
    route = route_for_task(task_id)
    if route is None or name not in device_tool_names(route.descriptor):
        return tool_error(f"device=\"user\" is not available for {name} in this session: no computer of the user's "
                          "is connected to it. Use device=\"agent\".")
    if route.withdrawn:  # Off: answered here, before any request reaches the app
        return _failure(WITHDRAWN_ERROR)
    if not route.connected():
        return _failure(NOT_CONNECTED_ERROR)
    env_task = device_env_key(route, str(task_id or "default"))
    _ensure_device_env(route, env_task)
    try:
        grant, once = _authorize(route, name, args, tool_call_id)
    except _Refused as refused:
        return refused.result
    renewed: list[str] = []

    def reauthorize(cancelled) -> str | None:
        try:
            fresh, fresh_once = _authorize(route, name, args, tool_call_id,
                                           cancelled=lambda: is_interrupted() or cancelled())
        except _Refused:
            return None
        if fresh_once:
            renewed.append(fresh)
        return fresh
    held = CallGrant(grant, reauthorize, route, owner_task_id=task_id)
    token = current_call.set(held)
    try:
        return call(args, {**kwargs, "task_id": env_task})
    finally:
        held.active = False
        current_call.reset(token)
        # A process the call left running (background=true, or a trailing `&` the terminal promoted) is polled
        # and killed later under the call's grant: keep it, whatever the arguments said.
        job = process_registry.get(held.background_id) if held.background_id else None
        keep = job is not None and not job.exited
        for used in ([grant] if once else []) + renewed:
            if keep:
                route.grants.keep_for_background(used)
            else:
                _release(route, used)


def _release(route, grant: str) -> None:
    try:
        route.request("device.release", {"device_id": route.descriptor.get("device_id"), "grant": grant},
                      timeout=_RELEASE_TIMEOUT_S)
    except DeviceRequestError:
        pass  # the app forgets a once-grant on its own when it expires
