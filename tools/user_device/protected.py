"""Protected files on the user's computer: the agent holds an opaque handle, the file is read only there.

``protected_file(action="open", path=...)`` asks the user's computer (the same ``device.authorize`` grant every
``device="user"`` call uses) to run the fixed helper ``hermes protected-input``
(:mod:`tools.user_device.protected_reader`) on the file and answers with a handle (``pf_<hex>``), the file's kind,
size and a short digest, never its path's contents. ``action="summary"`` with that handle answers with the typed
summary :class:`Summary` admits (visible sheets, row and column counts, column headers, per-column statistics):
nothing else the helper printed reaches the agent, and every failure is a fixed message chosen here from the
helper's error code, never text read from the file or the helper's output.

Opening a handle locks the chat: from then on every raw ``device="user"`` tool call there (terminal, file tools,
computer use, connector transfers) is refused, so the planner cannot read the protected file another way. The
lock lasts as long as the gateway process; a new chat starts unlocked.
"""
from __future__ import annotations

import contextlib
import json
import secrets
import uuid
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from tools.context import is_interrupted
from tools.registry import tool_error
from tools.terminal_tool import tool_session_cwd
from tools.user_device.binding import add_protected_handle, device_env_key, protected_handle_path, route_for_task
from tools.user_device.dispatch import NOT_CONNECTED_ERROR, WITHDRAWN_ERROR, _authorize, _ensure_device_env, _Refused, _release
from tools.user_device.paths import device_path, native_path, shell_path
from tools.user_device.protected_reader import MAX_COLUMNS, MAX_SHEETS, NAME_MAX
from tools.user_device.routes import DeviceRequestError
from tools.user_device.transfer import decode_transfer_answer

HELPER_COMMAND = "hermes protected-input"
_EXEC_TIMEOUT_S = 300
_EXEC_GRACE_S = 30
_CANCEL_TIMEOUT_S = 10

# Helper error code -> what the agent is told. Anything else (an older or broken helper) is PROTECTED_UNREADABLE.
_ERRORS = {
    "PROTECTED_NOT_FOUND": "No such file on the user's computer.",
    "PROTECTED_UNSUPPORTED_TYPE": "Only .xlsx, .xlsm and .csv files can be opened as protected files.",
    "PROTECTED_TOO_LARGE": "The file is larger than protected files allow (200 MB).",
    "PROTECTED_BAD_REQUEST": "The protected-file request was malformed.",
    "PROTECTED_UNREADABLE": "The user's computer could not read the file as a spreadsheet. Nothing from it was shared.",
}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Opened(_Model):
    kind: Literal["xlsx", "csv"]
    bytes: int = Field(ge=0)
    digest: str = Field(pattern=r"^[0-9a-f]{16}$")


class ColumnStats(_Model):
    column: str = Field(pattern=r"^[A-Z]{1,3}$")
    header: str = Field(max_length=NAME_MAX)
    count: int = Field(ge=0)
    sum: float
    mean: float
    min: float
    max: float


class SheetSummary(_Model):
    name: str = Field(max_length=NAME_MAX)
    rows: int = Field(ge=0)
    columns: int = Field(ge=0)
    headers: list[str] = Field(max_length=MAX_COLUMNS)
    numeric: list[ColumnStats] = Field(max_length=MAX_COLUMNS)


class Summary(_Model):
    kind: Literal["xlsx", "csv"]
    sheets: list[SheetSummary] = Field(max_length=MAX_SHEETS)


class _Failed(Exception):
    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


def _run_helper(route, grant: str, cwd: str, payload: dict) -> dict:
    device_id = route.descriptor.get("device_id")
    exec_id = uuid.uuid4().hex
    params = {"device_id": device_id, "exec_id": exec_id, "grant": grant, "command": HELPER_COMMAND, "login": True,
              "timeout_s": _EXEC_TIMEOUT_S, "cwd": cwd, "stdin": json.dumps(payload)}
    try:
        answer = route.request("device.exec", params, timeout=_EXEC_TIMEOUT_S + _EXEC_GRACE_S, cancelled=is_interrupted)
    except DeviceRequestError as exc:
        if exc.code == 0:
            with contextlib.suppress(DeviceRequestError):
                route.request("device.cancel", {"device_id": device_id, "exec_id": exec_id}, timeout=_CANCEL_TIMEOUT_S)
        raise _Failed("The user's computer did not run the protected read. Nothing from the file was shared.") from exc
    if int(answer.get("exit_code", 1)) == 127:
        raise _Failed("The Hermes CLI on the user's computer has no `protected-input`; ask them to update Hermes there.")
    body = decode_transfer_answer(str(answer.get("output") or ""))
    if body is None:
        raise _Failed(_ERRORS["PROTECTED_UNREADABLE"])
    error = body.get("error")
    if isinstance(error, dict):
        raise _Failed(_ERRORS.get(str(error.get("code")), _ERRORS["PROTECTED_UNREADABLE"]))
    return body


def _call(task_id: Optional[str], tool_call_id, summary: str, payload_for) -> tuple[str, dict]:
    route = route_for_task(task_id)
    if route is None:
        raise _Failed("protected_file needs the user's computer connected to this chat (Hermes Desktop).")
    if route.withdrawn:
        raise _Failed(WITHDRAWN_ERROR)
    if not route.connected():
        raise _Failed(NOT_CONNECTED_ERROR)
    env_task = device_env_key(route, str(task_id or "default"))
    _ensure_device_env(route, env_task)
    windows = route.descriptor.get("os") == "windows"
    cwd = shell_path(str(tool_session_cwd(env_task) or route.descriptor.get("cwd") or ""), windows=windows)
    payload = payload_for(env_task, route, cwd, windows)
    try:
        grant, once = _authorize(route, "protected_file", {}, tool_call_id,
                                 described=(summary, f"Runs: {HELPER_COMMAND} (only counts and statistics leave your computer)"))
    except _Refused as refused:
        raise _Failed(refused.message) from refused
    try:
        return env_task, _run_helper(route, grant, cwd, payload)
    finally:
        if once:
            _release(route, grant)


def _open(args: dict, task_id, tool_call_id) -> dict:
    path = str(args.get("path") or "").strip()
    if not path:
        raise _Failed("path is required to open a protected file.")
    resolved: dict[str, str] = {}

    def payload(env_task, route, cwd, windows):
        resolved["path"] = str(device_path(path, route.descriptor, cwd))
        return {"operation": "open", "path": native_path(resolved["path"], windows=windows)}
    env_task, body = _call(task_id, tool_call_id, f"Open {path} as a protected file", payload)
    try:
        opened = Opened.model_validate(body)
    except ValidationError as exc:
        raise _Failed(_ERRORS["PROTECTED_UNREADABLE"]) from exc
    handle = f"pf_{secrets.token_hex(6)}"
    add_protected_handle(env_task, handle, resolved["path"])
    return {"handle": handle, **opened.model_dump()}


def _summary(args: dict, task_id, tool_call_id) -> dict:
    handle = str(args.get("handle") or "")

    def payload(env_task, route, cwd, windows):
        path = protected_handle_path(env_task, handle)
        if path is None:
            raise _Failed(f"Unknown protected-file handle {handle[:40]!r} in this chat; open the file first.")
        return {"operation": "summary", "path": native_path(path, windows=windows)}
    _env, body = _call(task_id, tool_call_id, "Summarize a protected file", payload)
    try:
        return Summary.model_validate(body).model_dump()
    except ValidationError as exc:
        raise _Failed(_ERRORS["PROTECTED_UNREADABLE"]) from exc


_ACTIONS = {"open": _open, "summary": _summary}


def protected_file_tool(args: dict, task_id: Optional[str] = None, tool_call_id=None, **_kw) -> str:
    action = _ACTIONS.get(str(args.get("action") or ""))
    if action is None:
        return tool_error("action must be \"open\" or \"summary\".")
    try:
        return json.dumps({"success": True, **action(args, task_id, tool_call_id)}, ensure_ascii=False)
    except _Failed as failed:
        return json.dumps({"success": False, "error": failed.message}, ensure_ascii=False)


PROTECTED_FILE_SCHEMA = {
    "name": "protected_file",
    "description": (
        "Summarize a private spreadsheet without its contents entering the chat. Works on .xlsx, .xlsm and "
        ".csv files on the user's computer. open returns an opaque handle; summary returns only visible sheets' "
        "row/column counts, column "
        "headers and per-column numeric statistics (count, sum, mean, min, max). Hidden sheets, rows and columns "
        "are never read. Use it when the user asks you to keep a file private. Opening one turns off raw "
        "device=\"user\" access for the rest of the chat."),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["open", "summary"]},
            "path": {"type": "string", "description": "open: the file's path on the user's computer."},
            "handle": {"type": "string", "description": "summary: the handle open returned."},
        },
        "required": ["action"],
    },
}
