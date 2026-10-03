"""One tool call's display metadata: the MCP App view record a gateway client reads back."""


from __future__ import annotations
from typing import Any, Optional
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.messages import _decode_display_metadata, _resume_lineage_ids
from persistence.sqlite.conversation._store.messages_sql import _DISPLAY_ACTIVE_CLAUSE


def get_tool_call(holder: StoreHolder, session_id: str, tool_call_id: str) -> Optional[dict[str, Any]]:
    """``display_metadata`` of the newest visible tool row answering *tool_call_id* in the resume
    display scope (``{}`` when the row carries none), or None when no row answers it. Provider ids
    repeat, so newest wins. Compression continuations also see their ancestors' archived rows."""
    if not session_id or not tool_call_id:
        return None
    for sid in reversed(_resume_lineage_ids(holder, session_id)):
        row = holder._read_one(
            "SELECT display_metadata FROM messages INDEXED BY idx_messages_session_id WHERE session_id = ? "
            f"AND role = 'tool' AND tool_call_id = ?{_DISPLAY_ACTIVE_CLAUSE} ORDER BY id DESC LIMIT 1",
            (sid, tool_call_id))
        if row is not None:
            return _decode_display_metadata(row[0]) or {}
    return None
