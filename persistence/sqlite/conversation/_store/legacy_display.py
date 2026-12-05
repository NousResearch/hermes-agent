"""Legacy read-only display paging (for stores without persisted display_order/display_identity)."""

from __future__ import annotations

from typing import Any, Optional

from persistence.sqlite.conversation._store.sql_common import _placeholders
from persistence.sqlite.conversation._store.tool_preview import build_tool_preview_select


def legacy_display_page_with_cursor(
    holder,
    session_id: str,
    *,
    active_clause: str,
    limit: Optional[int],
    offset: int,
    latest: bool,
    before_cursor: Optional[tuple[int, int]] = None,
    tool_preview_chars: Optional[int] = None,
    extra_whole_tool_names: frozenset[str] = frozenset(),
) -> tuple[list[Any], bool, Optional[tuple[int, int]]]:
    """Project a legacy read-only display page plus ``(has_more, (position, durable_id))``."""
    from persistence.sqlite.conversation._store.messages import (
        _display_dedupe_key, _display_identity, _is_model_only_row,
    )

    if limit == 0:
        return [], False, None

    representatives: dict[bytes, tuple[int, int]] = {}
    first_seen: dict[bytes, int] = {}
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
                first_seen.setdefault(identity, int(row["id"]))
                current = representatives.get(identity)
                candidate = (row["active"], int(row["id"]))
                if current is None or candidate > current:
                    representatives[identity] = candidate
            rows.close()

            ordered = [(first_seen[ident], representatives[ident][1]) for ident in representatives]
            if before_cursor is not None:
                pos, durable = before_cursor
                exact = next((i for i, (fid, rep) in enumerate(ordered) if fid == durable or rep == durable), None)
                end = exact if exact is not None else next((i for i, (fid, _rep) in enumerate(ordered) if fid >= pos), len(ordered))
                start = 0 if limit is None else max(0, end - limit)
                page_entries = ordered[start:end]
                has_more = start > 0
            elif (limit is not None and limit < 0) or offset < 0:
                page_entries = ordered[::-1][offset:][:limit][::-1] if latest else ordered[offset:][:limit]
                has_more = False
            elif latest:
                end = max(0, len(ordered) - offset)
                start = 0 if limit is None else max(0, end - limit)
                page_entries = ordered[start:end]
                has_more = start > 0
            else:
                page_entries = ordered[offset:] if limit is None else ordered[offset:offset + limit]
                has_more = limit is not None and (offset + limit) < len(ordered)

            selected_ids = [rep_id for _fid, rep_id in page_entries]
            selected = {}
            if tool_preview_chars is not None:
                cols_sql, preview_params = build_tool_preview_select(
                    conn, "messages", limit=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names)
            else:
                cols_sql, preview_params = "*", []
            for start_idx in range(0, len(selected_ids), 900):
                chunk = selected_ids[start_idx:start_idx + 900]
                selected.update({row["id"]: row for row in conn.execute(
                    f"SELECT {cols_sql} FROM messages WHERE session_id = ?{active_clause} "
                    f"AND id IN ({_placeholders(chunk)})",
                    [*preview_params, session_id, *chunk])})
            result_rows = [selected[row_id] for row_id in selected_ids if row_id in selected]
            cursor_key = (page_entries[0][0], page_entries[0][0]) if (latest and has_more and page_entries) else None
            return result_rows, has_more, cursor_key
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")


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
    rows, _has_more, _cursor = legacy_display_page_with_cursor(
        holder,
        session_id,
        active_clause=active_clause,
        limit=limit,
        offset=offset,
        latest=latest,
        tool_preview_chars=tool_preview_chars,
        extra_whole_tool_names=extra_whole_tool_names,
    )
    return rows
