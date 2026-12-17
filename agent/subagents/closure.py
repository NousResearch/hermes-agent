"""delegate_task(action='close'): retire a finished child for good without erasing its history.

A closed child is never continued, steered or resumed again (by its parent or the automatic scheduler), its worktree
pin is released, and its saved transcript is untouched. The durable record moves to ``closed`` (a state the TTL never
expires or deletes), so the refusal survives a restart; the in-process record is marked too, for a session without a
store. A running or still-stopping child is refused: stop it first. Closing a closed child again is a no-op.
"""

from __future__ import annotations

import json
from typing import Any, Optional

from agent.subagents import registry as _registry
from agent.subagents.resumable import _CAS_TRIES, _as_record, _db_path_for, _reclaim_dead_owner, _write
from persistence.authority.subagents import SubagentState as S
from tools.registry import tool_error

_CLOSED_NOTE = "closed by its parent"
_NOT_FOUND = ("No finished subagent '{sid}' in this conversation's spawn tree to close (unknown id, not yours, or no "
              "longer retained). Use action='list' to see your children.")


def closed_error(sid: str) -> str:
    return (f"Subagent '{sid}' is closed: it can no longer be continued or steered. Its transcript and result stay "
            "readable (action='list' shows its session_id). Spawn a new task instead.")


def _owned(record: Optional[dict[str, Any]], parent_agent: Any) -> bool:
    return record is not None and _registry._owns_subagent_record(record, parent_agent)


def _durable_owned(record: dict[str, Any], parent_agent: Any) -> bool:
    return _owned({"ancestor_owner_session_ids": record.get("owners") or ()}, parent_agent)


def _close_durable(sid: str, parent_agent: Any) -> Optional[str]:
    """Move this parent's durable record to ``closed``: ``"closed"``, ``"already_closed"``, ``"busy"`` (running or
    being continued) or None (no record of this parent, or no store)."""
    path = _db_path_for(parent_agent)
    if path is None:
        return None
    record = _write(path, lambda ledger: _as_record(ledger.get_subagent(subagent_id=sid)))
    if record is not None and record.get("state") in ("running", "claimed"):
        _reclaim_dead_owner(path, sid, record)  # a run whose process died is finished first, as a continue would
    closable = (S.RESUMABLE, S.COMPLETED, S.STOPPED, S.SUPERSEDED, S.EXPIRED)

    def do(ledger):
        for _ in range(_CAS_TRIES):
            current = _as_record(ledger.get_subagent(subagent_id=sid))
            if not current or not _durable_owned(current, parent_agent):
                return None
            if current["state"] == S.CLOSED:
                return "already_closed"
            if current["state"] in (S.RUNNING, S.CLAIMED):
                return "busy"
            # One guarded UPDATE from a finished state: a continue claiming it in between makes this match nothing.
            if ledger.note_subagent(subagent_id=sid, note=_CLOSED_NOTE, state=S.CLOSED, from_states=closable,
                                    unpin=True):
                return "closed"
        return "busy"
    return _write(path, do)


def close_subagent(subagent_id: Optional[str], parent_agent: Any) -> str:
    sid = (subagent_id or "").strip()
    if not sid:
        return tool_error("action='close' requires subagent_id (a finished child of yours, from action='list').")
    with _registry._active_subagents_lock:
        live, recent = _registry._active_subagents.get(sid), _registry._recent_subagents.get(sid)
    running = (f"Subagent '{sid}' is still running: stop it first (action='stop'), then close it once its "
               "result has arrived.")
    if _owned(live, parent_agent):
        return tool_error(running)
    recent = recent if _owned(recent, parent_agent) else None
    if recent is not None and recent.get("state") == "stopping":
        return tool_error(f"Subagent '{sid}' is still stopping: close it once its result has arrived.")
    durable = _close_durable(sid, parent_agent)
    if durable == "busy":
        return tool_error(running)
    if recent is None and durable is None:
        return tool_error(_NOT_FOUND.format(sid=sid))
    already = durable == "already_closed" or (durable is None and bool(recent and recent.get("closed")))
    if recent is not None:
        with _registry._active_subagents_lock:
            resume = recent.pop("resume", None) or {}
            recent.setdefault("session_id", resume.get("session_id"))
            recent["closed"] = True
    note = ("It will never be continued, steered or resumed again; its worktree is no longer kept. Its transcript "
            "and result stay readable.")
    return json.dumps({"action": "close", "subagent_id": sid, "status": "already_closed" if already else "closed",
                       "note": note}, ensure_ascii=False)


def closed_refusal(sid: str, parent_agent: Any) -> Optional[str]:
    """The refusal for a continue/steer/stop of a child this parent closed, else None."""
    with _registry._active_subagents_lock:
        recent = _registry._recent_subagents.get(sid)
    if recent is not None and recent.get("closed") and _owned(recent, parent_agent):
        return closed_error(sid)
    path = _db_path_for(parent_agent)
    record = _write(path, lambda ledger: _as_record(ledger.get_subagent(subagent_id=sid))) if path else None
    if record and record.get("state") == "closed" and _durable_owned(record, parent_agent):
        return closed_error(sid)
    return None


def closed_entries(parent_agent: Any) -> list[dict[str, Any]]:
    """``delegate_task(action='list')`` rows for this parent's closed children (durable first, then in-process)."""
    path = _db_path_for(parent_agent)
    rows = (_write(path, lambda ledger: ledger.list_closed_subagents()) if path is not None else None) or ()
    out: dict[str, dict[str, Any]] = {}
    for row in rows:
        doc = dict(row.document)
        if _durable_owned(doc, parent_agent):
            out[row.subagent_id] = {"subagent_id": row.subagent_id, "goal": doc.get("goal"), "model": doc.get("model"),
                                    "status": "closed", "session_id": doc.get("session_id"),
                                    "closed_at": row.updated_at}
    with _registry._active_subagents_lock:
        recent = [(sid, dict(r)) for sid, r in _registry._recent_subagents.items() if r.get("closed")]
    for sid, r in recent:
        if sid not in out and _owned(r, parent_agent):
            out[sid] = {"subagent_id": sid, "goal": r.get("goal"), "status": "closed", "session_id": r.get("session_id")}
    return list(out.values())
