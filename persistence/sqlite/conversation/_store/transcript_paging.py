"""Cursor-aware transcript page reads for SQLite (HADESK-354).

Single-segment ``DISPLAY`` reads seek ``idx_messages_display_page`` directly via
``display_order < ?`` (reusing ``_transcript_cursor_slot`` / ``_transcript_durable_firsts``
from ``stored_reads`` so in-place compaction never shifts page boundaries). Multi-segment
rotated compression lineages match by durable first-row id with a monotonic sort-position
fallback when the boundary row was removed.
"""

from __future__ import annotations

from typing import Any, Optional

from persistence.conversation.messages import TranscriptCursor, TranscriptView
from persistence.core.identity import MessageId, SessionId
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.legacy_display import legacy_display_page_with_cursor
from persistence.sqlite.conversation._store.messages import (
    _active_clause,
    _dedupe_display_generations,
    _display_rows_from_conn,
    _display_set,
    _ensure_display_order,
    _resume_lineage_ids,
    _row_to_message_dict,
)
from persistence.sqlite.conversation._store.messages_sql import _lineage_rows_sql
from persistence.sqlite.conversation._store.sql_common import _in_one_read
from persistence.sqlite.conversation._store.stored_reads import (
    _transcript_cursor_slot,
    _transcript_durable_firsts,
)
from persistence.sqlite.conversation._store.tool_preview import (
    fetch_rows_by_ids_with_preview,
    read_plain_rows_with_preview,
)


def _validate_cursor_lineage(
    before_cursor: Optional[TranscriptCursor],
    session_ids: list[str],
    view: TranscriptView,
) -> None:
    if before_cursor is None:
        return
    if before_cursor.view is not view:
        raise ValueError("before_cursor view does not match TranscriptRead.view")
    if before_cursor.lineage_root is not None and str(before_cursor.lineage_root) not in session_ids:
        raise ValueError("before_cursor does not belong to this session lineage")


def _slice_lineage_rows(
    rows: list[Any],
    first_ids: dict[int, int],
    sort_positions: dict[int, int],
    *,
    limit: Optional[int],
    offset: int,
    latest: bool,
    before_cursor: Optional[TranscriptCursor],
) -> tuple[list[Any], bool]:
    if before_cursor is not None:
        durable_target = int(before_cursor.durable_id)
        exact = next(
            (idx for idx, row in enumerate(rows) if first_ids.get(row["id"], row["id"]) == durable_target),
            None,
        )
        if exact is not None:
            end = exact
        else:
            end = next(
                (idx for idx, row in enumerate(rows) if sort_positions.get(row["id"], row["id"]) >= before_cursor.position),
                len(rows),
            )
        start = 0 if limit is None else max(0, end - limit)
        return rows[start:end], start > 0
    if latest:
        end = max(0, len(rows) - offset)
        start = 0 if limit is None else max(0, end - limit)
        return rows[start:end], start > 0
    selected = rows[offset:] if limit is None else rows[offset:offset + limit]
    has_more = limit is not None and (offset + limit) < len(rows)
    return selected, has_more


def _read_lineage_page(
    holder: StoreHolder,
    session_ids: list[str],
    *,
    view: TranscriptView,
    active_clause: str,
    limit: Optional[int],
    offset: int,
    latest: bool,
    before_cursor: Optional[TranscriptCursor],
    tool_preview_chars: Optional[int],
    extra_whole_tool_names: frozenset[str],
) -> tuple[list[Any], bool, Optional[TranscriptCursor]]:
    display = view is TranscriptView.DISPLAY
    sql = _lineage_rows_sql("*", session_ids, active_clause)
    fetched = _display_set(holder, sql, session_ids) if display else holder._read_all(sql, session_ids)
    first_ids: dict[int, int] = {}
    sort_positions: dict[int, int] = {}
    deduped = _dedupe_display_generations(
        holder, fetched, drop_removed=display, first_ids=first_ids, sort_positions=sort_positions,
    )
    selected, has_more = _slice_lineage_rows(
        deduped, first_ids, sort_positions,
        limit=limit, offset=offset, latest=latest, before_cursor=before_cursor,
    )
    next_cursor: Optional[TranscriptCursor] = None
    if latest and has_more and selected:
        oldest_id = int(selected[0]["id"])
        next_cursor = TranscriptCursor(
            position=int(sort_positions.get(oldest_id, oldest_id)),
            durable_id=MessageId(int(first_ids.get(oldest_id, oldest_id))),
            view=view,
            lineage_root=SessionId(session_ids[0]),
        )
    if tool_preview_chars is not None and selected:
        selected_ids = [int(r["id"]) for r in selected]
        selected = holder._read_retrying_ioerr(lambda conn: fetch_rows_by_ids_with_preview(
            conn, selected_ids, tool_preview_chars=tool_preview_chars,
            extra_whole_tool_names=extra_whole_tool_names,
        ))
    return selected, has_more, next_cursor


def _read_indexed_display_page(
    holder: StoreHolder,
    session_id: str,
    *,
    limit: Optional[int],
    offset: int,
    latest: bool,
    before_cursor: Optional[TranscriptCursor],
    tool_preview_chars: Optional[int],
    extra_whole_tool_names: frozenset[str],
) -> tuple[list[Any], bool, Optional[TranscriptCursor]]:
    probe_limit = None if limit is None else limit + 1

    def _read(conn):
        after_slot: Optional[int] = None
        if before_cursor is not None:
            found = _transcript_cursor_slot(conn, session_id, int(before_cursor.durable_id))
            after_slot = before_cursor.position if found is None else found
        raw = _display_rows_from_conn(
            conn, session_id, limit=probe_limit, offset=offset, latest=latest, after=after_slot,
            tool_preview_chars=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names,
        )
        has_more = limit is not None and len(raw) > limit
        selected = (raw[-limit:] if latest else raw[:limit]) if has_more and limit is not None else raw
        next_cursor: Optional[TranscriptCursor] = None
        if latest and has_more and selected:
            oldest = selected[0]
            durable = _transcript_durable_firsts(conn, session_id, [oldest])[oldest["id"]]
            next_cursor = TranscriptCursor(
                position=int(oldest["display_order"]),
                durable_id=MessageId(int(durable)),
                view=TranscriptView.DISPLAY,
                lineage_root=SessionId(session_id),
            )
        return selected, has_more, next_cursor

    return _in_one_read(holder, _read)


def _read_plain_page(
    holder: StoreHolder,
    session_id: str,
    *,
    view: TranscriptView,
    active_clause: str,
    limit: Optional[int],
    offset: int,
    latest: bool,
    after_id: Optional[int],
    before_cursor: Optional[TranscriptCursor],
    tool_preview_chars: Optional[int],
    extra_whole_tool_names: frozenset[str],
) -> tuple[list[Any], bool, Optional[TranscriptCursor]]:
    before_id = None if before_cursor is None else int(before_cursor.durable_id)
    probe_limit = None if limit is None else limit + 1
    if tool_preview_chars is not None:
        raw = holder._read_retrying_ioerr(lambda conn: read_plain_rows_with_preview(
            conn, session_id, active_clause=active_clause, limit=probe_limit, offset=offset,
            latest=latest, after_id=after_id, before_id=before_id,
            tool_preview_chars=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names,
        ))
    else:
        bound_clause = " AND id > ?" if after_id is not None else (" AND id < ?" if before_id is not None else "")
        params: list[Any] = [session_id]
        if after_id is not None:
            params.append(after_id)
        elif before_id is not None:
            params.append(before_id)
        sql = f"SELECT * FROM messages WHERE session_id = ?{active_clause}{bound_clause} ORDER BY id {'DESC' if latest else 'ASC'}"
        if probe_limit is not None or offset:
            sql += " LIMIT ? OFFSET ?"
            params.extend([-1 if probe_limit is None else probe_limit, offset])
        raw = holder._read_all(sql, params)
    if latest:
        raw.reverse()
    has_more = limit is not None and len(raw) > limit
    selected = (raw[-limit:] if latest else raw[:limit]) if has_more and limit is not None else raw
    next_cursor: Optional[TranscriptCursor] = None
    if latest and has_more and selected:
        oldest_id = int(selected[0]["id"])
        next_cursor = TranscriptCursor(
            position=oldest_id,
            durable_id=MessageId(oldest_id),
            view=view,
            lineage_root=SessionId(session_id),
        )
    return selected, has_more, next_cursor


def get_messages_page(
    holder: StoreHolder,
    session_id: str,
    *,
    view: TranscriptView = TranscriptView.ACTIVE,
    limit: Optional[int] = None,
    offset: int = 0,
    latest: bool = False,
    after_id: Optional[int] = None,
    before_cursor: Optional[TranscriptCursor] = None,
    include_ancestors: bool = False,
    tool_preview_chars: Optional[int] = None,
    extra_whole_tool_names: frozenset[str] = frozenset(),
) -> tuple[list[dict[str, Any]], bool, Optional[TranscriptCursor]]:
    """Read one page of messages with exact ``has_more`` and backward ``next_cursor``."""
    include_inactive = view is TranscriptView.ALL
    include_compacted = view is TranscriptView.DISPLAY
    active_clause = _active_clause(include_inactive, include_compacted)
    session_ids = _resume_lineage_ids(holder, session_id) if include_ancestors else [session_id]
    _validate_cursor_lineage(before_cursor, session_ids, view)
    if limit == 0:
        return [], False, None

    if len(session_ids) > 1:
        rows, has_more, next_cursor = _read_lineage_page(
            holder, session_ids, view=view, active_clause=active_clause,
            limit=limit, offset=offset, latest=latest, before_cursor=before_cursor,
            tool_preview_chars=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names,
        )
    elif include_compacted and _ensure_display_order(holder, session_id):
        rows, has_more, next_cursor = _read_indexed_display_page(
            holder, session_id, limit=limit, offset=offset, latest=latest,
            before_cursor=before_cursor, tool_preview_chars=tool_preview_chars,
            extra_whole_tool_names=extra_whole_tool_names,
        )
    elif include_compacted:
        legacy_key = None if before_cursor is None else (before_cursor.position, int(before_cursor.durable_id))
        rows, has_more, cursor_key = legacy_display_page_with_cursor(
            holder, session_id, active_clause=active_clause, limit=limit, offset=offset,
            latest=latest, before_cursor=legacy_key, tool_preview_chars=tool_preview_chars,
            extra_whole_tool_names=extra_whole_tool_names,
        )
        next_cursor = (
            None if cursor_key is None else TranscriptCursor(
                position=cursor_key[0], durable_id=MessageId(cursor_key[1]),
                view=TranscriptView.DISPLAY, lineage_root=SessionId(session_id),
            )
        )
    else:
        rows, has_more, next_cursor = _read_plain_page(
            holder, session_id, view=view, active_clause=active_clause,
            limit=limit, offset=offset, latest=latest, after_id=after_id,
            before_cursor=before_cursor, tool_preview_chars=tool_preview_chars,
            extra_whole_tool_names=extra_whole_tool_names,
        )
    return (
        [_row_to_message_dict(holder, row, warn_context="get_messages_page", summary_flag=True) for row in rows],
        has_more,
        next_cursor,
    )
