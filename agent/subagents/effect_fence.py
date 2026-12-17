"""Execution fence for a resumed child's uncertain side effects (RUN-036).

A child stopped by a crash, restart or limit can leave a mutating tool call with no recorded result: it may or may
not have run. Before any resume (automatic or a parent's continue), :func:`reconcile` finds those calls in the child's saved transcript, asks a
declared readback adapter (:func:`register_readback`) whether each one took effect, and fences every call it cannot
prove absent. While fenced, an IDENTICAL call (same tool, same canonical arguments) from that child is refused with a
``blocked`` receipt (:func:`refusal`) instead of being submitted again; reads and different calls still run, so the
child can look the effect up. Only a readback proving absence or the owner's :func:`approve` lifts it.

The record is durable and owner-scoped: ``<profile home>/subagents/effect_fences/<subagent id>.json`` names the
owning parent session and stores only a redacted operation identity (a digest of tool + arguments, never the
arguments), so a second crash before resolution keeps the fence.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import threading
from pathlib import Path
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)

# Tools that only read: never fenced. Every other tool counts as a declared mutator (unknown tools included).
READ_ONLY_TOOLS = frozenset({
    "read_file", "search_files", "session_search", "skill_view", "skills_list", "vision_analyze", "web_extract",
    "web_search",
})
ABSENT, PRESENT, UNRESOLVED, APPROVED = "absent", "present", "unresolved", "approved"
_FENCED = (PRESENT, UNRESOLVED)

_lock = threading.Lock()
_readbacks: dict[str, Callable[[dict[str, Any]], Optional[str]]] = {}
_fences: dict[str, dict[str, dict[str, Any]]] = {}  # child session id -> digest -> op


def register_readback(tool: str, fn: Callable[[dict[str, Any]], Optional[str]]) -> None:
    """Declare how to read back whether a call of *tool* took effect: ``fn(args)`` returns ``"absent"``,
    ``"present"`` or None (cannot tell)."""
    _readbacks[tool] = fn


def _write_file_readback(args: dict[str, Any]) -> Optional[str]:
    """``write_file`` overwrites the whole file, so its effect is exactly "the file now holds ``content``":
    ``present`` when it does, ``absent`` when it does not (a replay then makes the intended state, never a second
    effect). A relative path depends on the child's cwd, so it cannot be told (None)."""
    path, content = args.get("path"), args.get("content")
    if not isinstance(path, str) or not isinstance(content, str):
        return None
    target = Path(path).expanduser()
    if not target.is_absolute():
        return None
    try:
        return PRESENT if target.read_text(encoding="utf-8") == content else ABSENT
    except FileNotFoundError:
        return ABSENT
    except (OSError, UnicodeDecodeError):
        return None


def operation_digest(tool: str, args: Any) -> str:
    """The redacted, stable identity of one call: equal for equal tool + canonical arguments."""
    canon = json.dumps(args if isinstance(args, dict) else {}, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(f"{tool}\0{canon}".encode()).hexdigest()[:24]


def _args(call: dict[str, Any]) -> dict[str, Any]:
    raw = (call.get("function") or {}).get("arguments")
    if isinstance(raw, dict):
        return raw
    try:
        out = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return out if isinstance(out, dict) else {}


def _underlying(name: str, args: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    """The calls a ``tool_call`` bridge wrapper runs (each reaches the dispatch guard under its own name), so a
    wrapped original and a direct replay share one identity; any other call is itself."""
    from tools.deferral import TOOL_CALL_NAME, normalize_tool_call_entries
    if name != TOOL_CALL_NAME:
        return [(name, args)]
    entries, err = normalize_tool_call_entries(args)
    if err or not entries:
        return [(name, args)]
    out: list[tuple[str, dict[str, Any]]] = []
    for entry in entries:
        entry_args = entry.get("arguments")
        out.append((str(entry.get("name") or ""), entry_args if isinstance(entry_args, dict) else {}))
    return out


def uncertain_calls(history: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any], str]]:
    """``(tool, args, call_id)`` for each mutating tool call in *history* with no tool result."""
    answered = {m.get("tool_call_id") for m in history if m.get("role") == "tool"}
    out = []
    for msg in history:
        for call in (msg.get("tool_calls") or []) if msg.get("role") == "assistant" else ():
            if call.get("id") in answered:
                continue
            for name, args in _underlying((call.get("function") or {}).get("name") or "", _args(call)):
                if name and name not in READ_ONLY_TOOLS:
                    out.append((name, args, str(call.get("id") or "")))
    return out


def _path(sid: str) -> Path:
    from hermes_constants import get_hermes_home
    safe = hashlib.sha256(sid.encode()).hexdigest()[:32]
    return get_hermes_home() / "subagents" / "effect_fences" / f"{safe}.json"


def _load(sid: str) -> dict[str, Any]:
    try:
        data = json.loads(_path(sid).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def _save(sid: str, record: dict[str, Any]) -> None:
    path = _path(sid)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(record, sort_keys=True), encoding="utf-8")
    os.replace(tmp, path)


def _readback(tool: str, args: dict[str, Any]) -> str:
    fn = _readbacks.get(tool)
    if fn is None:
        return UNRESOLVED
    try:
        verdict = fn(args)
    except Exception:  # health: allow BLE001 -- an adapter failure proves nothing: the call stays fenced
        logger.warning("effect readback for %s failed", tool, exc_info=True)
        return UNRESOLVED
    return verdict if verdict in (ABSENT, PRESENT) else UNRESOLVED


def reconcile(sid: str, owner: str, session_id: str, history: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Reconcile *sid*'s uncertain mutating calls before it resumes on *session_id*; returns the fenced ops.
    Ops already on the owner's durable record keep their state (an approved or absent one stays lifted)."""
    record = _load(sid)
    if record.get("owner") not in (None, owner):
        record = {}  # another owner's record never governs this one
    ops: dict[str, dict[str, Any]] = {o["operation"]: o for o in record.get("ops") or () if o.get("operation")}
    for tool, args, call_id in uncertain_calls(history):
        digest = operation_digest(tool, args)
        if ops.get(digest, {}).get("status") in (ABSENT, APPROVED):
            continue
        ops[digest] = {"operation": digest, "tool": tool, "call_id": call_id, "status": _readback(tool, args)}
    fenced = [o for o in ops.values() if o["status"] in _FENCED]
    if ops:
        _save(sid, {"owner": owner, "subagent_id": sid, "session_id": session_id, "ops": list(ops.values())})
    with _lock:
        if fenced:
            _fences[session_id] = {o["operation"]: o for o in fenced}
        else:
            _fences.pop(session_id, None)
    return fenced


def approve(sid: str, owner: str, operation: str) -> bool:
    """The owner allows *operation* to run again; False when it is not on this owner's record."""
    record = _load(sid)
    if record.get("owner") != owner:
        return False
    hit = False
    for op in record.get("ops") or ():
        if op.get("operation") == operation:
            op["status"], hit = APPROVED, True
    if hit:
        _save(sid, record)
        with _lock:
            _fences.get(str(record.get("session_id")), {}).pop(operation, None)
    return hit


def fence_note(fenced: list[dict[str, Any]]) -> str:
    """The sentence the resume message carries for fenced calls ('' when none)."""
    if not fenced:
        return ""
    names = ", ".join(f"{o['tool']} (operation {o['operation']}, {o['status']})" for o in fenced)
    return (f" These calls may already have taken effect and are fenced: {names}. Repeating one identically is "
            "refused; check its effect with a read instead. If you cannot establish it, finish with a result that "
            "starts with \"BLOCKED:\" naming it.")


def refusal(session_id: Optional[str], tool: str, args: Any) -> Optional[str]:
    """A ``blocked`` receipt (tool result JSON) when *session_id* repeats a fenced call, else None."""
    if not session_id or not _fences:
        return None
    with _lock:
        op = _fences.get(session_id, {}).get(operation_digest(tool, args))
    if op is None:
        return None
    return json.dumps({
        "status": "blocked", "operation": op["operation"], "tool": tool, "readback": op["status"],
        "error": (f"BLOCKED: this exact {tool} call may already have run before the restart ({op['status']}); "
                  "it was not submitted again. Look its effect up with a read, or report BLOCKED to your parent."),
    })


def release(session_id: str) -> None:
    """Drop the in-memory fence of a finished run (its durable record stays for the next resume)."""
    with _lock:
        _fences.pop(session_id, None)


register_readback("write_file", _write_file_readback)
