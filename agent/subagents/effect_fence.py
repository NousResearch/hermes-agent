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
_fences: dict[str, dict[str, dict[str, Any]]] = {}  # child session id -> occurrence -> op
_refused: dict[str, set[str]] = {}  # child session id -> tools whose fenced call was refused this attempt


def register_readback(tool: str, fn: Callable[[dict[str, Any]], Optional[str]]) -> None:
    """Declare how to read back whether a call of *tool* took effect: ``fn(args)`` returns ``"absent"``,
    ``"present"`` or None (cannot tell)."""
    _readbacks[tool] = fn


def carry_fence(previous: str, current: str, *, home: Optional[Path] = None) -> None:
    """Keep an interrupted child's unresolved operations across a compression rotation."""
    if previous and current and previous != current:
        with _lock:
            if refused := _refused.pop(previous, None):
                _refused.setdefault(current, set()).update(refused)
            if ops := _fences.get(previous):
                _fences[current] = ops
                _fences.pop(previous)
                first = next(iter(ops.values()))
                sid = first["subagent_id"]
                op_home = home or (Path(first["home"]) if first.get("home") else None)
                try:
                    record = _load(sid, home=op_home)
                    if record.get("session_id") == previous:
                        _save(sid, {**record, "session_id": current}, home=op_home)
                except (OSError, ValueError):
                    logger.warning("effect fence record hand-off failed for %s", sid, exc_info=True)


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
    from session_rules.tool_call_entries import TOOL_CALL_NAME, normalize_tool_call_entries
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


def saved_transcript(store: Any, sid: str, session_id: str) -> list[dict[str, Any]]:
    """Every row child *sid* saved up to its segment *session_id*, oldest first, as evidence for :func:`reconcile`.

    The live rows alone are not evidence: a compaction archives a call whose outcome is still unknown, and a rotation
    by an older build left it in the previous segment. Never replay this to the model; it undoes the compaction.
    Only segments stamped with *sid* count: a child row that does not name its real parent reads as that parent's
    continuation. A failed read raises, so nothing resumes on part of the evidence."""
    from agent.subagents.sessions import SUBAGENT_ID_KEY
    from persistence.conversation.messages import ConversationRequest, TranscriptView
    rows: dict[Any, dict[str, Any]] = {}
    for segment in store.lineage.delegated_child_lineage_ids(session_id):
        if segment != session_id and store.sessions.get(segment).model_config.get(SUBAGENT_ID_KEY) != sid:
            continue
        # Unrepaired: the replay repair drops an assistant turn whose calls never got a result, which is exactly the
        # crash-after-effect evidence.
        for message in store.messages.read_conversation(segment, ConversationRequest(view=TranscriptView.DISPLAY)):
            # A rotation's carried copy is the same attempt, and the copy is what a later result answers.
            key = message.message_uid or object()
            rows.pop(key, None)
            rows[key] = message.as_openai_message()
    return list(rows.values())


def uncertain_calls(history: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any], str]]:
    """Unresolved mutations, distinguishing repeated calls within a single bridge batch."""
    from agent.subagents.effect_occurrences import pending_calls

    out = []
    for call, uid in pending_calls(history):
        tool = (call.get("function") or {}).get("name") or ""
        for index, (name, args) in enumerate(_underlying(tool, _args(call))):
            if name and name not in READ_ONLY_TOOLS:
                out.append((name, args, f"{uid}:{index}"))
    return out


def _path(sid: str, home: Optional[Path] = None) -> Path:
    safe = hashlib.sha256(sid.encode()).hexdigest()[:32]
    if home is not None:
        return home / "subagents" / "effect_fences" / f"{safe}.json"
    from hermes_constants import get_hermes_home
    return get_hermes_home() / "subagents" / "effect_fences" / f"{safe}.json"


def _load(sid: str, *, home: Optional[Path] = None) -> dict[str, Any]:
    try:
        data = json.loads(_path(sid, home).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict) or not isinstance(data.get("ops"), list):
        raise ValueError("Invalid saved operation record")
    return data


def _save(sid: str, record: dict[str, Any], *, home: Optional[Path] = None) -> None:
    path = _path(sid, home)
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


def reconcile(
    sid: str, owner: str, session_id: str, history: list[dict[str, Any]], *, home: Optional[Path] = None,
) -> list[dict[str, Any]]:
    """Read back each uncertain attempt. A decision never authorizes a later identical write."""
    record = _load(sid, home=home)
    if record.get("owner") not in (None, owner):
        raise ValueError("Saved operation belongs to a different parent")
    from tools.arg_coercion import coerce_tool_args
    ops = {o["operation"]: o for o in record.get("ops", [])}
    for tool, args, occurrence in uncertain_calls(history):
        digest = operation_digest(tool, args)
        coerced_digest = operation_digest(tool, coerce_tool_args(tool, args))
        digests = [digest] if coerced_digest == digest else [digest, coerced_digest]
        operation = operation_digest(digest, {"occurrence": occurrence})
        if ops.get(operation, {}).get("status") in (ABSENT, APPROVED):
            continue
        ops[operation] = {
            "operation": operation, "digest": digest, "digests": digests,
            "tool": tool, "status": _readback(tool, args),
        }
    fenced = [o for o in ops.values() if o["status"] in _FENCED]
    home_str = str(home) if home is not None else None
    with _lock:
        if ops:
            _save(sid, {"owner": owner, "subagent_id": sid, "session_id": session_id, "ops": list(ops.values())}, home=home)
        if fenced:
            _fences[session_id] = {o["operation"]: {**o, "subagent_id": sid, "home": home_str} for o in fenced}
        else:
            _fences.pop(session_id, None)
    return fenced


def approve(sid: str, owner: str, operation: str, *, home: Optional[Path] = None) -> bool:
    """Release only this unresolved attempt on the current session segment."""
    with _lock:
        record = _load(sid, home=home)
        if record.get("owner") != owner:
            return False
        for op in record["ops"]:
            if op["operation"] == operation and op["status"] in _FENCED:
                op["status"] = APPROVED
                _save(sid, record, home=home)
                _fences.get(record["session_id"], {}).pop(operation, None)
                return True
    return False


def fence_note(fenced: list[dict[str, Any]]) -> str:
    """The sentence the resume message carries for fenced calls ('' when none)."""
    if not fenced:
        return ""
    names = ", ".join(f"{o['tool']} (operation {o['operation']}, {o['status']})" for o in fenced)
    return (f" These calls may already have taken effect and are fenced: {names}. Repeating one identically is "
            "refused; check its effect with a read instead. If you cannot establish it, finish with a result that "
            "starts with \"BLOCKED:\" naming it.")


def has_fence(session_id: Optional[str]) -> bool:
    """Fast check whether *session_id* currently holds any active effect fence."""
    return bool(session_id and _fences and session_id in _fences)


def refusal(session_id: Optional[str], tool: str, args: Any) -> Optional[str]:
    """A ``blocked`` receipt (tool result JSON) when *session_id* repeats a fenced call, else None."""
    if not session_id or not _fences:
        return None
    candidates = _underlying(tool, args) if isinstance(args, dict) else [(tool, args)]
    with _lock:
        fenced = _fences.get(session_id, {})
        if not fenced:
            return None
        for cand_tool, cand_args in candidates:
            digest = operation_digest(cand_tool, cand_args)
            op = next((item for item in fenced.values()
                       if digest in item.get("digests", (item.get("digest", item["operation"]),))), None)
            if op is not None:
                _refused.setdefault(session_id, set()).add(cand_tool)
                return json.dumps({
                    "status": "blocked", "operation": op["operation"], "tool": cand_tool, "readback": op["status"],
                    "error": (f"BLOCKED: this exact {cand_tool} call may already have run before the restart ({op['status']}); "
                              "it was not submitted again. Look its effect up with a read, or report BLOCKED to your parent."),
                })
    return None


def take_refusals(session_id: Optional[str]) -> list[str]:
    """Names of the tools whose fenced call *session_id* tried and was refused since the last take (no arguments).
    The child's completion carries them whatever its final prose says, so a parent never reads a run that hit the
    fence as an ordinary success."""
    with _lock:
        return sorted(_refused.pop(session_id, ())) if session_id else []


def release(session_id: str) -> None:
    """Drop the in-memory fence and attempt-local refusals of a finished run (its durable record stays)."""
    with _lock:
        _fences.pop(session_id, None)
        _refused.pop(session_id, None)
