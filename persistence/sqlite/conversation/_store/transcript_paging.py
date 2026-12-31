"""Canonical transcript page reader for SQLite (HADESK-354).

Both ``get_messages`` (rows only) and ``SQLiteMessageRepository.read_transcript_page``
(rows + ``has_more`` + ``next_cursor``) flow through ``get_messages_page`` so
lineage merging, display dedup, legacy fallback, and C1 tool previews have one
source of truth.
"""

from __future__ import annotations

from typing import Any, Optional

from persistence.conversation.messages import TranscriptCursor, TranscriptView
from persistence.core.identity import MessageId, SessionId
from persistence.sqlite._holder import StoreHolder
from persistence.sqlite.conversation._store.legacy_display import legacy_display_page_with_cursor
from persistence.sqlite.conversation._store.lineage_tail import read_lineage_tail_page, slice_lineage_rows
from persistence.sqlite.conversation._store.messages import (
    _REMOVED_IDENTITY_COLUMNS,
    _REMOVED_ROWS_CLAUSE,
    _active_clause,
    _dedupe_display_generations,
    _display_rows_from_conn,
    _display_set,
    _ensure_display_order,
    _resume_lineage_ids,
    _row_to_message_dict,
)
from persistence.sqlite.conversation._store.messages_sql import (
    REMOVED_ROW_BODY_BYTES_SQL,
    ROW_BODY_BYTES_SQL,
    _lineage_rows_sql,
)
from persistence.sqlite.conversation._store.sql_common import _in_one_read
from persistence.sqlite.conversation._store.stored_reads import (
    _transcript_cursor_slot,
    _transcript_durable_firsts,
)
from persistence.sqlite.conversation._store.tool_preview import (
    NOT_PLAIN_TOOL_OUTPUT_SQL,
    fetch_rows_by_ids_with_preview,
    is_plain_tool_output,
    read_plain_rows_with_preview,
)


def _transcript_session_ids(holder: StoreHolder, session_id: str, *, view: TranscriptView,
                            include_ancestors: bool) -> list[str]:
    return (_resume_lineage_ids(holder, session_id, display=view is TranscriptView.DISPLAY)
            if include_ancestors else [session_id])


def reads_display_index(holder: StoreHolder, session_id: str, *, view: TranscriptView, include_ancestors: bool) -> bool:
    """Whether the read pages a stored display index: a display read of one session. One across a lineage
    dedupes the rows themselves (``_read_lineage_page``)."""
    return view is TranscriptView.DISPLAY and len(
        _transcript_session_ids(holder, session_id, view=view, include_ancestors=include_ancestors)) == 1


def transcript_body_bytes(holder: StoreHolder, session_id: str, *, view: TranscriptView,
                          include_ancestors: bool) -> int:
    """The stored body bytes of every row *view* selects in the session (and its resume lineage with
    *include_ancestors*), summed in SQL without loading a body. A display view counts each archived
    generation it may dedupe away, so the count is an upper bound of what the read returns. Across a lineage it
    also counts what ``_display_set`` loads of the removed rows, through the same projection."""
    session_ids = _transcript_session_ids(holder, session_id, view=view, include_ancestors=include_ancestors)
    active_clause = _active_clause(view is TranscriptView.ALL, view is TranscriptView.DISPLAY)
    sql = (f"SELECT COALESCE(SUM({ROW_BODY_BYTES_SQL}), 0) FROM messages "
           f"WHERE session_id IN ({', '.join('?' for _ in session_ids)}){active_clause}")
    params = tuple(session_ids)
    if view is TranscriptView.DISPLAY and len(session_ids) > 1:
        removed = _lineage_rows_sql(_REMOVED_IDENTITY_COLUMNS, session_ids, _REMOVED_ROWS_CLAUSE)
        sql = f"SELECT ({sql}) + (SELECT COALESCE(SUM({REMOVED_ROW_BODY_BYTES_SQL}), 0) FROM ({removed}))"
        params *= 2
    row = holder._read_one(sql, params)
    return int(row[0]) if row is not None else 0


def _validate_page_args(
    *,
    after_id: Optional[int],
    latest: bool,
    offset: int,
    include_compacted: bool,
    include_ancestors: bool,
    tool_preview_chars: Optional[int],
    before_cursor: Optional[TranscriptCursor],
    session_ids: list[str],
    view: TranscriptView,
) -> None:
    if after_id is not None and (latest or offset):
        raise ValueError("after_id is incompatible with latest/offset paging")
    if after_id is not None and include_compacted:
        raise ValueError("after_id is incompatible with include_compacted (deduped display reads use offset paging)")
    if after_id is not None and include_ancestors:
        raise ValueError("after_id is incompatible with include_ancestors (merged-lineage reads use offset paging)")
    if tool_preview_chars is not None and (type(tool_preview_chars) is not int or tool_preview_chars <= 0):
        raise ValueError("tool_preview_chars must be a positive int or None")
    if before_cursor is None:
        return
    if before_cursor.view is not view:
        raise ValueError("before_cursor view does not match TranscriptRead.view")
    if not before_cursor.matches_lineage(session_ids):
        raise ValueError("before_cursor does not belong to this session lineage")


def _read_lineage_page(
    holder: StoreHolder,
    session_ids: list[str],
    *,
    view: TranscriptView,
    display: bool,
    active_clause: str,
    limit: Optional[int],
    offset: int,
    latest: bool,
    before_cursor: Optional[TranscriptCursor],
    with_pagination: bool,
    tool_preview_chars: Optional[int],
    extra_whole_tool_names: frozenset[str],
    omit_tool_outputs: bool,
) -> tuple[list[Any], bool, Optional[TranscriptCursor]]:
    tail_page = read_lineage_tail_page(
        holder, session_ids, display=display, active_clause=active_clause,
        limit=limit, offset=offset, latest=latest, before_cursor=before_cursor,
        omit_tool_outputs=omit_tool_outputs,
    )
    if tail_page is not None:
        selected, first_ids, sort_positions = tail_page
        has_more = True
    else:
        sql = _lineage_rows_sql("*", session_ids, active_clause)
        fetched = _display_set(holder, sql, session_ids) if display else holder._read_all(sql, session_ids)
        first_ids, sort_positions = {}, {}
        deduped = _dedupe_display_generations(
            holder, fetched, drop_removed=display, drop_model_only=display,
            first_ids=first_ids, sort_positions=sort_positions,
        )
        if omit_tool_outputs:
            deduped = [row for row in deduped if not is_plain_tool_output(row)]
        selected, has_more = slice_lineage_rows(
            deduped, first_ids, sort_positions,
            limit=limit, offset=offset, latest=latest, before_cursor=before_cursor,
        )
    next_cursor: Optional[TranscriptCursor] = None
    if with_pagination and latest and has_more and selected:
        oldest_id = int(selected[0]["id"])
        next_cursor = TranscriptCursor.for_lineage(
            position=int(sort_positions.get(oldest_id, oldest_id)),
            durable_id=MessageId(int(first_ids.get(oldest_id, oldest_id))),
            view=view,
            lineage_root=SessionId(session_ids[0]),
        )
    if tool_preview_chars is not None and selected:
        from persistence.sqlite.conversation._store.uid_projection import with_timestamp
        stamps = {r["id"]: r["timestamp"] for r in selected}
        selected_ids = [int(r["id"]) for r in selected]
        selected = holder._read_retrying_ioerr(lambda conn: fetch_rows_by_ids_with_preview(
            conn, selected_ids, tool_preview_chars=tool_preview_chars,
            extra_whole_tool_names=extra_whole_tool_names,
        ))
        selected = [with_timestamp(row, stamps[row["id"]]) for row in selected]
    return selected, has_more if with_pagination else False, next_cursor


def _read_indexed_display_page(
    holder: StoreHolder,
    session_id: str,
    *,
    limit: Optional[int],
    offset: int,
    latest: bool,
    before_cursor: Optional[TranscriptCursor],
    with_pagination: bool,
    tool_preview_chars: Optional[int],
    extra_whole_tool_names: frozenset[str],
    omit_tool_outputs: bool,
) -> tuple[list[Any], bool, Optional[TranscriptCursor]]:
    want_more = with_pagination and limit is not None and limit >= 0 and offset >= 0
    probe_limit = (limit + 1) if (want_more and limit is not None) else limit

    def _read(conn):
        after_slot: Optional[int] = None
        if before_cursor is not None:
            found = _transcript_cursor_slot(conn, session_id, int(before_cursor.durable_id))
            after_slot = before_cursor.position if found is None else found
        raw = _display_rows_from_conn(
            conn, session_id, limit=probe_limit, offset=offset, latest=latest, after=after_slot,
            tool_preview_chars=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names,
            omit_tool_outputs=omit_tool_outputs,
        )
        has_more = want_more and limit is not None and len(raw) > limit
        selected = (raw[-limit:] if latest else raw[:limit]) if (has_more and limit is not None) else raw
        next_cursor: Optional[TranscriptCursor] = None
        if with_pagination and latest and has_more and selected:
            oldest = selected[0]
            durable = _transcript_durable_firsts(conn, session_id, [oldest])[oldest["id"]]
            next_cursor = TranscriptCursor.for_lineage(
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
    with_pagination: bool,
    tool_preview_chars: Optional[int],
    extra_whole_tool_names: frozenset[str],
    omit_tool_outputs: bool,
) -> tuple[list[Any], bool, Optional[TranscriptCursor]]:
    if omit_tool_outputs:
        active_clause += NOT_PLAIN_TOOL_OUTPUT_SQL
    before_id = None if before_cursor is None else int(before_cursor.durable_id)
    want_more = with_pagination and limit is not None and limit >= 0 and offset >= 0
    probe_limit = (limit + 1) if (want_more and limit is not None) else limit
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
    has_more = want_more and limit is not None and len(raw) > limit
    selected = (raw[-limit:] if latest else raw[:limit]) if (has_more and limit is not None) else raw
    next_cursor: Optional[TranscriptCursor] = None
    if with_pagination and latest and has_more and selected:
        oldest_id = int(selected[0]["id"])
        next_cursor = TranscriptCursor.for_lineage(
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
    view: Optional[TranscriptView] = None,
    include_inactive: bool = False,
    include_compacted: bool = False,
    limit: Optional[int] = None,
    offset: int = 0,
    latest: bool = False,
    after_id: Optional[int] = None,
    before_cursor: Optional[TranscriptCursor] = None,
    include_ancestors: bool = False,
    tool_preview_chars: Optional[int] = None,
    extra_whole_tool_names: frozenset[str] = frozenset(),
    omit_tool_outputs: bool = False,
    with_pagination: bool = True,
) -> tuple[list[dict[str, Any]], bool, Optional[TranscriptCursor]]:
    """Read one page of messages with optional ``has_more`` and backward ``next_cursor``."""
    if view is not None:
        include_inactive = view is TranscriptView.ALL
        include_compacted = view is TranscriptView.DISPLAY
        effective_view = view
    else:
        effective_view = (
            TranscriptView.ALL if include_inactive
            else (TranscriptView.DISPLAY if include_compacted else TranscriptView.ACTIVE)
        )
    active_clause = _active_clause(include_inactive, include_compacted)
    session_ids = _transcript_session_ids(holder, session_id, view=effective_view, include_ancestors=include_ancestors)
    _validate_page_args(
        after_id=after_id, latest=latest, offset=offset,
        include_compacted=include_compacted, include_ancestors=include_ancestors,
        tool_preview_chars=tool_preview_chars, before_cursor=before_cursor,
        session_ids=session_ids, view=effective_view,
    )
    if limit == 0:
        return [], False, None

    if len(session_ids) > 1:
        rows, has_more, next_cursor = _read_lineage_page(
            holder, session_ids, view=effective_view, display=include_compacted and not include_inactive,
            active_clause=active_clause, limit=limit, offset=offset, latest=latest,
            before_cursor=before_cursor, with_pagination=with_pagination,
            tool_preview_chars=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names,
            omit_tool_outputs=omit_tool_outputs,
        )
    elif include_compacted and not include_inactive and _ensure_display_order(holder, session_id):
        rows, has_more, next_cursor = _read_indexed_display_page(
            holder, session_id, limit=limit, offset=offset, latest=latest,
            before_cursor=before_cursor, with_pagination=with_pagination,
            tool_preview_chars=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names,
            omit_tool_outputs=omit_tool_outputs,
        )
    elif include_compacted:
        legacy_key = None if before_cursor is None else (before_cursor.position, int(before_cursor.durable_id))
        rows, has_more, cursor_key = legacy_display_page_with_cursor(
            holder, session_id, active_clause=active_clause, limit=limit, offset=offset,
            latest=latest, before_cursor=legacy_key, tool_preview_chars=tool_preview_chars,
            extra_whole_tool_names=extra_whole_tool_names,
            omit_tool_outputs=omit_tool_outputs,
        )
        if not with_pagination:
            has_more, next_cursor = False, None
        else:
            next_cursor = (
                None if cursor_key is None else TranscriptCursor.for_lineage(
                    position=cursor_key[0], durable_id=MessageId(cursor_key[1]),
                    view=effective_view, lineage_root=SessionId(session_id),
                )
            )
    else:
        rows, has_more, next_cursor = _read_plain_page(
            holder, session_id, view=effective_view, active_clause=active_clause,
            limit=limit, offset=offset, latest=latest, after_id=after_id,
            before_cursor=before_cursor, with_pagination=with_pagination,
            tool_preview_chars=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names,
            omit_tool_outputs=omit_tool_outputs,
        )
    return (
        [_row_to_message_dict(holder, row, warn_context="get_messages", summary_flag=True) for row in rows],
        has_more,
        next_cursor,
    )
