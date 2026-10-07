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
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional

from agent.message_metadata import MESSAGE_UID, TOOL_CALL_UID, TOOL_CALL_UIDS
from agent.subagents.effect_occurrences import _occurrence_uids, pending_calls
from approval.model_context import without_context_args
from session_rules.tool_outcomes import is_unfinished_tool_result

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
    """The redacted, stable identity of one call: equal for equal tool + canonical arguments. A terminal
    call's model-written approval context never changes what runs, so it is not part of the identity."""
    args = without_context_args(tool, args)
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


@dataclass(eq=False)
class _Attempt:
    """One stored message and the tool results behind it, reduced to what pairing reads."""

    rows: list[dict[str, Any]]
    names: tuple[tuple[str, Any], ...] = ()  # what a carried copy of these calls can be recognised by, strongest first


def _attempt(row: dict[str, Any]) -> _Attempt:
    calls = [c for c in (row.get("tool_calls") or ()) if isinstance(c, dict)] if row["role"] == "assistant" else []
    if not calls:
        return _Attempt([{"role": row["role"]}])
    names: list[tuple[str, Any]] = [("message", row[MESSAGE_UID])] if row.get(MESSAGE_UID) else []
    uids = _occurrence_uids(row, calls)
    if all(uids):
        names.append(("calls", tuple(uids)))
    # Never the stored time and text: a rotation by a build without uids kept both, but an identical later write on a
    # repeated clock has them too, reply included, and nothing else stored tells the two apart.
    kept = {key: row[key] for key in ("role", "tool_calls", MESSAGE_UID, TOOL_CALL_UIDS) if key in row}
    return _Attempt([kept], tuple(names))


def _outcome(row: dict[str, Any]) -> dict[str, Any]:
    """A tool row without the text of a finished result: a long-lived child's outputs are most of its history."""
    kept = {key: row[key] for key in (
        "role", "tool_call_id", "tool_name", "name", MESSAGE_UID, TOOL_CALL_UID, "effect_disposition") if key in row}
    return {**kept, "content": row["content"] if is_unfinished_tool_result(row) else ""}


def _reply_keys(row: dict[str, Any]) -> tuple[Any, ...]:
    """What a carried copy of result *row* can be recognised by, strongest first; falsy where the row does not say.
    Calls sharing an id can share a uid too, so a full ``call|item`` id outranks it and the tool name counts beside each."""
    uid, call_id, tool = row.get(TOOL_CALL_UID), row.get("tool_call_id"), row.get("tool_name") or row.get("name")
    full = call_id if isinstance(call_id, str) and "|" in call_id else None
    return (full and tool and (full, tool), full, uid and tool and (uid, tool), uid,
            call_id and tool and (call_id, tool), call_id)


def _restore_lost(row: dict[str, Any], before: dict[str, Any], lost: dict[str, dict[str, Any]]) -> None:
    """Give *row*, a copy of the unfinished result *before*, back its word, and remember it under the copy's own uid:
    a later rotation keeping that uid carries this copy, not the original, so its copy is known wherever it lies."""
    row.update({field: before[field] for field in ("content", "effect_disposition") if field in before})
    if row.get(MESSAGE_UID):
        lost[row[MESSAGE_UID]] = row


def _distinct(before: dict[str, Any], row: dict[str, Any], receipts_kept: bool) -> bool:
    """Whether two results are told apart by what each row says of itself: their own ids, or (when the rotation kept
    the message's uid, so it kept its results' too) their own uids. A call key they share cannot make them one."""
    own = [(a, b) for a, b in ((before.get("tool_call_id"), row.get("tool_call_id")),
                               *([(before.get(MESSAGE_UID), row.get(MESSAGE_UID))] if receipts_kept else ())) if a and b]
    return any(a != b for a, b in own)


def _keep_lost_replies(original: _Attempt, copy: _Attempt, lost: dict[str, dict[str, Any]]) -> None:
    """Results are carried with their call and may be shortened on the way, which cuts what said a reply was lost. So
    the original's word on those stands and only a further result settles the call. The copy's text is no evidence
    either way: a shortened result can read like a finished one. A copy keeping its own uid was already given back its
    word (:func:`saved_transcript`); a result with a uid of its own on a call that kept its uid is a later one, not a
    copy. Order pairs only results nothing else tells apart."""
    left = [row for row in original.rows[1:] if row["role"] == "tool"]
    carried = [row for row in copy.rows[1:] if row["role"] == "tool"]
    receipts_kept = any(kind == "message" for kind, _ in set(original.names) & set(copy.names))
    for before in list(left):  # the same receipt, carried
        result = next((row for row in carried if before.get(MESSAGE_UID) and row.get(MESSAGE_UID) == before[MESSAGE_UID]), None)
        if result is not None:
            left.remove(before)
            carried.remove(result)
    for rank in range(6):  # every result a stronger key names is paired before a weaker one may take its copy
        for before in list(left):
            key = _reply_keys(before)[rank]
            result = next((row for row in carried if key and _reply_keys(row)[rank] == key
                           and not _distinct(before, row, receipts_kept)), None)
            if result is None:
                continue
            left.remove(before)
            carried.remove(result)
            if is_unfinished_tool_result(before):
                _restore_lost(result, before, lost)


def _replace_carried(
    known: dict[tuple[str, Any], list[_Attempt]], segment: list[_Attempt], lost: dict[str, dict[str, Any]],
) -> None:
    """Let each call *segment* carried over stand for its original in *known*: the copy is what a later result answers.

    The original goes with its own results, which could otherwise settle an identical earlier attempt; its lost replies
    stay on the copy. An approval follows by the uid the two share. A row without one, or whose uid fits several rows,
    replaces nothing: a call counted twice costs a readback, one taken for another runs again."""
    named = Counter(name for attempt in segment for name in attempt.names)
    for copy in segment:
        original = next((known[name][0] for name in copy.names if named[name] == 1 and len(known.get(name, ())) == 1), None)
        if original is not None:
            _keep_lost_replies(original, copy, lost)
            for name in original.names:
                known[name].remove(original)
            copy.names = tuple(dict.fromkeys((*copy.names, *original.names)))
            original.rows.clear()
    for attempt in segment:
        for name in attempt.names:
            known.setdefault(name, []).append(attempt)


def _segments(store: Any, session_id: str) -> list[str]:
    """Every segment up to *session_id*, oldest first. One store walk is bounded, and does not say when it stopped
    short, so walk on from the oldest segment until nothing older turns up (which also ends a parent loop)."""
    newest_first = {session_id: None}
    while True:
        walked = store.lineage.delegated_child_lineage_ids(next(reversed(newest_first)))
        older = [segment for segment in reversed(walked) if segment not in newest_first]
        if not older:
            return list(reversed(newest_first))
        newest_first.update(dict.fromkeys(older))


def saved_transcript(store: Any, sid: str, session_id: str) -> list[dict[str, Any]]:
    """Every call child *sid* saved up to its segment *session_id*, oldest first, as evidence for :func:`reconcile`:
    the rows :func:`uncertain_calls` pairs, without other messages' text or finished results' output.

    The live rows alone are not evidence: a compaction archives a call whose outcome is still unknown, and a rotation
    by an older build left it in the previous segment. Never replay this to the model; it undoes the compaction.
    Only segments stamped with *sid* count: a child row that does not name its real parent reads as that parent's
    continuation. A failed read raises, so nothing resumes on part of the evidence."""
    from agent.subagents.sessions import SUBAGENT_ID_KEY
    from persistence.conversation.messages import ConversationRequest, TranscriptView
    evidence: list[_Attempt] = []
    known: dict[tuple[str, Any], list[_Attempt]] = {}
    lost: dict[str, dict[str, Any]] = {}  # result uid -> that unfinished result, so a copy anywhere keeps its word
    for segment in _segments(store, session_id):
        if segment != session_id and store.sessions.get(segment).model_config.get(SUBAGENT_ID_KEY) != sid:
            continue
        saved: list[_Attempt] = []
        # Unrepaired: the replay repair drops an assistant turn whose calls never got a result, which is exactly the
        # crash-after-effect evidence.
        for message in store.messages.read_conversation(segment, ConversationRequest(view=TranscriptView.DISPLAY)):
            row = message.as_openai_message()
            if message.role == "tool":
                outcome, uid = _outcome(row), row.get(MESSAGE_UID)
                if is_unfinished_tool_result(outcome):
                    if uid:
                        lost[uid] = outcome
                elif uid in lost:
                    _restore_lost(outcome, lost[uid], lost)
                if saved:
                    saved[-1].rows.append(outcome)
                else:
                    saved.append(_Attempt([outcome]))
                continue
            attempt = _attempt(row)
            if saved and message.role != "user" and len(attempt.rows[0]) == 1:  # a note between a call and its results
                saved[-1].rows.append(attempt.rows[0])
            else:
                saved.append(attempt)
        _replace_carried(known, saved, lost)
        evidence += saved
    return [row for attempt in evidence for row in attempt.rows]


def uncertain_calls(history: list[dict[str, Any]]) -> list[tuple[str, dict[str, Any], str]]:
    """Unresolved mutations, distinguishing repeated calls within a single bridge batch."""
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
