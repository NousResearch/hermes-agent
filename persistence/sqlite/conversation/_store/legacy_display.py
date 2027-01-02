"""Legacy read-only display paging (for stores without persisted display_order/display_identity)."""

from __future__ import annotations

from typing import Any, Optional

from persistence.sqlite.conversation._store.compaction_display import legacy_copy_filter
from persistence.sqlite.conversation._store.messages_sql import _DISPLAY_ACTIVE_CLAUSE
from persistence.sqlite.conversation._store.sql_common import _id_chunks, _placeholders
from persistence.sqlite.conversation._store.uid_projection import is_occurrence, resolve_uid_rows, uid_admit_sql
from persistence.sqlite.conversation._store.tool_preview import build_tool_preview_select, is_plain_tool_output


def _latest_slots(
    holder, conn, sql: str, session_id: str, limit: int, *, omit_tool_outputs: bool,
) -> Optional[list[tuple[int, int]]]:
    """Read one extra visible slot for has_more, stopping before older payloads.

    After UID admission an occurrence (or a row with no UID) is keyed by its
    own row ID. Older rows cannot move it. A summary or restatement can share
    an earlier slot, so leave the entire page to the original projection.
    """
    from persistence.sqlite.conversation._store.messages import _is_model_only_row

    slots = []
    rows = conn.execute(sql + " ORDER BY id DESC", (session_id,))
    try:
        for row in rows:
            if _is_model_only_row(holder, row) or (omit_tool_outputs and is_plain_tool_output(row)):
                continue
            if row["message_uid"] and not is_occurrence(row):
                return None
            slots.append((row["id"], row["id"]))
            if len(slots) > limit:
                break
    finally:
        rows.close()
    slots.reverse()
    return slots


def _all_slots(
    holder, conn, sql: str, session_id: str, uid_slots: bool, *, omit_tool_outputs: bool,
) -> list[tuple[int, int]]:
    from persistence.sqlite.conversation._store.messages import (
        _display_dedupe_key, _display_identity, _is_model_only_row,
    )

    representatives: dict[bytes, tuple[int, int]] = {}
    first_seen: dict[bytes, int] = {}
    rows = conn.execute(sql + " ORDER BY id ASC", (session_id,))
    for row in rows:
        if _is_model_only_row(holder, row) or (omit_tool_outputs and is_plain_tool_output(row)):
            continue
        identity = _display_identity(("slot", row["id"]) if uid_slots and (not row["message_uid"] or is_occurrence(row))
                                     else _display_dedupe_key(holder, row))
        first_seen.setdefault(identity, int(row["id"]))
        current = representatives.get(identity)
        candidate = (row["active"], int(row["id"]))
        if current is None or candidate > current:
            representatives[identity] = candidate
    rows.close()

    return [(first_seen[ident], representatives[ident][1]) for ident in representatives]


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
    omit_tool_outputs: bool = False,
) -> tuple[list[Any], bool, Optional[tuple[int, int]]]:
    """Project a legacy read-only display page plus ``(has_more, (position, durable_id))``."""
    if limit == 0:
        return [], False, None

    with holder._read_ctx() as conn:
        conn.execute("BEGIN")
        try:
            has_session_index = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?",
                ("idx_messages_session_id",),
            ).fetchone() is not None
            index_hint = "INDEXED BY idx_messages_session_id" if has_session_index else "NOT INDEXED"
            copies = legacy_copy_filter(conn) if active_clause == _DISPLAY_ACTIVE_CLAUSE else ""
            # A pre-slot DB can still have durable uids. Apply admission before slicing,
            # then fetch the chosen live bodies only for this page.
            extra = ""
            if copies:
                extra = "message_uid, compacted, _compressed_summary, "
                copies += uid_admit_sql(conn, "messages", indexed=False)
            sql = (
                "SELECT id, role, content, timestamp, tool_call_id, tool_calls, tool_name, active, api_content, "
                f"{extra}display_kind, display_metadata FROM messages {index_hint} "
                f"WHERE session_id = ?{active_clause}{copies}"
            )
            ordered = None
            if extra and latest and not offset and before_cursor is None and limit is not None and limit > 0:
                ordered = _latest_slots(holder, conn, sql, session_id, limit, omit_tool_outputs=omit_tool_outputs)
            if ordered is None:
                ordered = _all_slots(holder, conn, sql, session_id, bool(extra), omit_tool_outputs=omit_tool_outputs)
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
            if tool_preview_chars is not None:
                cols_sql, preview_params = build_tool_preview_select(
                    conn, "messages", limit=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names)
            else:
                cols_sql, preview_params = "*", []

            def fetch(ids):
                return {row["id"]: row for chunk in _id_chunks(ids) for row in conn.execute(
                    f"SELECT {cols_sql} FROM messages WHERE session_id = ?{active_clause} "
                    f"AND id IN ({_placeholders(chunk)})",
                    [*preview_params, session_id, *chunk])}

            selected = fetch(selected_ids)
            result_rows = [selected[row_id] for row_id in selected_ids if row_id in selected]
            if extra:
                result_rows = resolve_uid_rows(conn, session_id, result_rows, fetch, indexed=False)
            cursor_key = (page_entries[0][0], page_entries[0][0]) if (latest and has_more and page_entries) else None
            return result_rows, has_more, cursor_key
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
