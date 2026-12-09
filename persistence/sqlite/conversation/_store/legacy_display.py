"""Legacy read-only display paging (for stores without persisted display_order/display_identity)."""

from __future__ import annotations

from typing import Any, Optional

from persistence.sqlite.conversation._store.compaction_display import NonToolUidFolder
from persistence.sqlite.conversation._store.sql_common import _placeholders
from persistence.sqlite.conversation._store.tool_preview import build_tool_preview_select

_OPTIONAL_DISPLAY_COLUMNS = (
    "session_id",
    "compacted",
    "display_order",
    "message_uid",
    "absorbed_message_uids",
    "_compressed_summary",
)


def _record_representative(
    first_seen: dict[bytes, int],
    representatives: dict[bytes, tuple[int, int]],
    ident: bytes,
    active: int,
    rid: int,
) -> None:
    first_seen.setdefault(ident, rid)
    current = representatives.get(ident)
    candidate = (active, rid)
    if current is None or candidate > current:
        representatives[ident] = candidate


def _stream_legacy_display_order(
    holder: Any,
    session_id: str,
    rows: Any,
    columns: set[str],
) -> list[tuple[int, int]]:
    """Stream legacy/unindexed rows to ``[(first_id, representative_id), ...]`` with O(1) payload memory.

    Applies the same tool-copy, summary-carrier/restatement, and non-tool ``message_uid`` rules as
    the indexed display read whenever the optional columns exist, without retaining row payloads
    in memory (#106838).
    """
    from persistence.sqlite.conversation._store.messages import (
        _display_dedupe_key, _display_identity, _fold_summary_carrier, _is_model_only_row,
    )

    has_uid = "message_uid" in columns
    has_compacted = "compacted" in columns
    has_order = "display_order" in columns
    has_summary = has_uid and "_compressed_summary" in columns and "absorbed_message_uids" in columns

    slot_by_ident: dict[bytes, int] = {}
    uid_key: dict[str, bytes] = {}
    non_tool_folder = NonToolUidFolder()
    representatives: dict[bytes, tuple[int, int]] = {}
    first_seen: dict[bytes, int] = {}
    # Tool metadata only (zero payload bytes retained) so later_tool_copy suppression runs accurately.
    tool_entries: list[tuple[int, bytes, int, int, Optional[str], Optional[str], int]] = []
    first_tool_slot: dict[tuple[str, Optional[str]], int] = {}

    for row in rows:
        if _is_model_only_row(holder, row):
            continue
        rid = int(row["id"])
        ident = _display_identity(_display_dedupe_key(holder, row))
        active = int(row["active"])
        if row["role"] == "tool" and has_uid and has_compacted:
            stored_order = row["display_order"] if has_order else None
            slot = int(stored_order) if stored_order is not None else slot_by_ident.setdefault(ident, rid)
            compacted = int(row["compacted"])
            uid = row["message_uid"] or None
            call_id = row["tool_call_id"]
            if uid and not active and compacted:
                owner = (uid, call_id)
                first_tool_slot[owner] = min(first_tool_slot.get(owner, slot), slot)
            tool_entries.append((rid, ident, active, compacted, uid, call_id, slot))
            continue
        if has_summary:
            ident = _fold_summary_carrier(row, ident, uid_key)
        ident = non_tool_folder.fold_row(row, ident, session_id=session_id)
        _record_representative(first_seen, representatives, ident, active, rid)
    rows.close()

    for rid, ident, active, _compacted, uid, call_id, slot in tool_entries:
        if uid and first_tool_slot.get((uid, call_id), slot) < slot:
            continue
        _record_representative(first_seen, representatives, ident, active, rid)
    return sorted(((first_seen[ident], representatives[ident][1]) for ident in representatives), key=lambda pair: pair[0])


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
    from persistence.sqlite.conversation._store.messages import _message_column_names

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
            columns = set(_message_column_names(holder, conn))
            optional = [col for col in _OPTIONAL_DISPLAY_COLUMNS if col in columns]
            extra_sql = f", {', '.join(optional)}" if optional else ""
            rows = conn.execute(
                "SELECT id, role, content, timestamp, tool_call_id, tool_calls, tool_name, active, api_content, "
                f"display_kind, display_metadata{extra_sql} FROM messages {index_hint} "
                f"WHERE session_id = ?{active_clause} ORDER BY id ASC",
                (session_id,),
            )

            ordered = _stream_legacy_display_order(holder, session_id, rows, columns)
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

