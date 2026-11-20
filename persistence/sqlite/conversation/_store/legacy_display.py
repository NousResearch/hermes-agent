"""Legacy read-only display paging (for stores without persisted display_order/display_identity)."""

from __future__ import annotations

from typing import Any, Optional

from persistence.sqlite.conversation._store.sql_common import _placeholders
from persistence.sqlite.conversation._store.tool_preview import build_tool_preview_select


def legacy_display_page(
    holder,
    session_id: str,
    *,
    active_clause: str,
    limit: Optional[int],
    offset: int,
    latest: bool,
    tool_preview_chars: Optional[int] = None,
    extra_whole_tool_names: frozenset[str] = frozenset(),
) -> list[Any]:
    """Project a legacy read-only display page without retaining transcript payloads."""
    from persistence.sqlite.conversation._store.messages import (
        _display_dedupe_key, _display_identity, _is_model_only_row,
    )

    representatives: dict[bytes, tuple[int, int]] = {}
    with holder._read_ctx() as conn:
        conn.execute("BEGIN")
        try:
            has_session_index = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?",
                ("idx_messages_session_id",),
            ).fetchone() is not None
            index_hint = "INDEXED BY idx_messages_session_id" if has_session_index else "NOT INDEXED"
            rows = conn.execute(
                "SELECT id, role, content, timestamp, tool_call_id, tool_calls, tool_name, active, api_content, "
                f"display_kind, display_metadata FROM messages {index_hint} "
                f"WHERE session_id = ?{active_clause} ORDER BY id ASC",
                (session_id,))
            for row in rows:
                if _is_model_only_row(holder, row):
                    continue
                identity = _display_identity(_display_dedupe_key(holder, row))
                current = representatives.get(identity)
                candidate = (row["active"], row["id"])
                if current is None or candidate > current:
                    representatives[identity] = candidate
            rows.close()

            identities = list(representatives)
            identities = identities[::-1][offset:][:limit][::-1] if latest else identities[offset:][:limit]
            selected_ids = [representatives[identity][1] for identity in identities]
            selected = {}
            if tool_preview_chars is not None:
                cols_sql, preview_params = build_tool_preview_select(
                    conn, "messages", limit=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names)
            else:
                cols_sql, preview_params = "*", []
            for start in range(0, len(selected_ids), 900):
                chunk = selected_ids[start:start + 900]
                selected.update({row["id"]: row for row in conn.execute(
                    f"SELECT {cols_sql} FROM messages WHERE session_id = ?{active_clause} "
                    f"AND id IN ({_placeholders(chunk)})",
                    [*preview_params, session_id, *chunk])})
            return [selected[row_id] for row_id in selected_ids if row_id in selected]
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
