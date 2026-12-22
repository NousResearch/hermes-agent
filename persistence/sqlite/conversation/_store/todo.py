"""The latest todo tool result of a session."""


from __future__ import annotations
import json
from typing import Any, Optional
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import (
    _display_dedupe_key, _display_identity, _is_explicit_fork_child_row, _resume_lineage_ids,
)


_TODO_TOOLS = "tool_name IN ('todo_list', 'todo')"


def get_latest_todo_result(holder: StoreHolder, session_id: str, *, max_chars: Optional[int] = None) -> Optional[str]:
    """Newest visible, paired and valid Todo result in the resume display scope.

    Search indexed, bounded pages rather than loading a potentially long transcript. A branch owns its
    copied history; compression continuations also show their ancestors' archived rows. Invalid results
    are skipped just as the model's Todo hydration does, and explicit empty results are retained. A result
    whose newest copy was removed (an undo in a compression child) is skipped too, as the display read
    hides it: its ancestor's copy must not bring the undone plan back.

    A branch child whose own copied history yields nothing (the visible projection drops tool rows)
    falls back to the branch parent's newest Todo result written before the branch point, so a
    cold-resumed branch keeps the seeded list (#136606); the parent's later writes never leak in.
    """
    if not session_id:
        return None
    if max_chars is None:
        from persistence.sqlite.conversation._store.rules import MAX_TODO_RESULT_CHARS
        max_chars = MAX_TODO_RESULT_CHARS
    session_ids = _resume_lineage_ids(holder, session_id)
    with holder._read_ctx() as conn:
        removed = _removed_todo_copies(holder, conn, session_ids)
        for sid in reversed(session_ids):
            found = _scan_latest_todo_result(holder, conn, sid, max_chars, removed)
            if found is not None:
                return found
    from persistence.sqlite.conversation._store.sessions import get_session
    session = get_session(holder, session_id)
    if not session or not _is_explicit_fork_child_row(holder, session):
        return None
    parent_id = session.get("parent_session_id")
    branch_point = session.get("started_at")
    if not parent_id or branch_point is None:
        return None
    try:
        branch_point = float(branch_point)
    except (TypeError, ValueError):
        return None
    with holder._read_ctx() as conn:
        removed = _removed_todo_copies(holder, conn, [parent_id])
        return _scan_latest_todo_result(holder, conn, parent_id, max_chars, removed, before_ts=branch_point)


def _scan_latest_todo_result(holder: StoreHolder, conn, session_id: str, max_chars: int,
                             removed: dict[Any, int], *, before_ts: Optional[float] = None) -> Optional[str]:
    """One session's scan for :func:`get_latest_todo_result`; ``before_ts`` bounds it to rows written at or
    before a branch point, so a branch parent's later writes stay the parent's."""
    before_id = 2**63 - 1
    time_filter = "AND timestamp <= ? " if before_ts is not None else ""
    while True:
        params = (session_id, before_id, max_chars, before_ts) if before_ts is not None \
            else (session_id, before_id, max_chars)
        rows = conn.execute(
            "SELECT id, role, content, timestamp, tool_call_id, tool_calls, tool_name, message_uid, "
            "absorbed_message_uids FROM messages INDEXED BY idx_messages_session_id "
            f"WHERE session_id = ? AND id < ? AND role = 'tool' AND {_TODO_TOOLS} AND (active = 1 OR compacted = 1) "
            f"AND length(content) <= ? {time_filter}ORDER BY id DESC LIMIT 100",
            params,
        ).fetchall()
        if not rows:
            return None
        for row in rows:
            call_id = row["tool_call_id"]
            if not call_id or _todo_copy_removed(holder, row, removed):
                continue
            prior = conn.execute(
                "SELECT role, tool_calls FROM messages INDEXED BY idx_messages_session_id "
                "WHERE session_id = ? AND id < ? AND role IN ('assistant', 'user', 'system') "
                "AND (active = 1 OR compacted = 1) ORDER BY id DESC LIMIT 1",
                (session_id, row["id"]),
            ).fetchone()
            if prior is None or prior["role"] != "assistant":
                continue
            try:
                calls = json.loads(prior["tool_calls"]) if prior["tool_calls"] else []
                def is_todo_call(call):
                    if not isinstance(call, dict) or call.get("id") != call_id:
                        return False
                    function = call.get("function")
                    if not isinstance(function, dict):
                        return False
                    if function.get("name") in ("todo_list", "todo"):
                        return True
                    if function.get("name") != "tool_call":
                        return False
                    arguments = function.get("arguments")
                    if isinstance(arguments, str):
                        arguments = json.loads(arguments)
                    if not isinstance(arguments, dict):
                        return False
                    inner_calls = arguments.get("calls")
                    return isinstance(inner_calls, list) and any(
                        isinstance(inner, dict) and inner.get("name") in ("todo_list", "todo")
                        for inner in inner_calls)

                paired = isinstance(calls, list) and any(is_todo_call(call) for call in calls)
                if not paired:
                    continue
                data = json.loads(row["content"])
                if not isinstance(data, dict) or not isinstance(data.get("todos"), list):
                    continue
                int(data.get("revision") or 0)
            except (ValueError, TypeError):
                continue
            return row["content"]
        before_id = rows[-1]["id"]


def _todo_copies(holder: StoreHolder, row, identity: Any = None) -> list[Any]:
    """The copy identities ``_dedupe_display_generations(drop_removed=True)`` gives a Todo result row."""
    from persistence.sqlite.conversation._store.identity import _uid_list
    hashed = identity or _display_identity(_display_dedupe_key(holder, row))
    return [hashed, *(("uid", uid) for uid in (row["message_uid"], *_uid_list(row["absorbed_message_uids"])) if uid)]


def _removed_todo_copies(holder: StoreHolder, conn, session_ids: list[str]) -> dict[Any, int]:
    """Copy identity -> newest removed (``active=0, compacted=0``) Todo result row id in the lineage."""
    removed: dict[Any, int] = {}
    for row in conn.execute(
            "SELECT id, role, timestamp, tool_call_id, tool_calls, tool_name, message_uid, absorbed_message_uids, "
            "display_identity, CASE WHEN display_identity IS NULL THEN content END AS content "
            f"FROM messages WHERE session_id IN ({','.join('?' * len(session_ids))}) AND active = 0 "
            f"AND compacted = 0 AND role = 'tool' AND {_TODO_TOOLS}", tuple(session_ids)):
        for copy in _todo_copies(holder, row, row["display_identity"]):
            removed[copy] = max(removed.get(copy, 0), row["id"])
    return removed


def _todo_copy_removed(holder: StoreHolder, row, removed: dict[Any, int]) -> bool:
    """A newer copy of *row* was removed: the display read hides it, so the resume must not restore it."""
    return bool(removed) and any(removed.get(copy, 0) > row["id"] for copy in _todo_copies(holder, row))
