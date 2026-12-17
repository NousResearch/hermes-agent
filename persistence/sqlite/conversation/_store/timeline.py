"""The session timeline and prompt pages, read in one snapshot."""


from __future__ import annotations
import re
from contextlib import contextmanager
from itertools import takewhile
from session_rules.turns import (
    STEER_DISPLAY_KIND, flatten_message_text, project_compaction_message_for_display, steer_marker_text,
    user_originated_turn_view,
)
from persistence.sqlite.conversation._store.compaction_display import display_copy_order_sql, not_a_later_tool_copy_sql
from persistence.sqlite.conversation._store.messages import (
    _decode_content, _decode_display_metadata, _dedupe_display_generations, _display_set, _encode_content,
    _resume_lineage_ids, _row_to_message_dict,
)
from persistence.sqlite.conversation._store.messages_sql import (
    _DISPLAY_ACTIVE_CLAUSE, DISPLAY_VISIBLE_SQL, _lineage_rows_sql,
)
from persistence.sqlite.conversation._store.sql_common import _placeholders
from persistence.sqlite.conversation._store.tool_preview import (
    build_tool_preview_select, fetch_rows_by_ids_with_preview,
)


_SYNTHETIC_PROMPT = re.compile(
    r"^\s*(?:\[IMPORTANT: Background process |\[ASYNC (?:DELEGATION )?(?:BATCH )?COMPLETE\b|"
    r"A background fan-out of \d+ subagent\(s\) you dispatched earlier has finished\.|"
    r"A background subagent you dispatched earlier has finished\.)",
    re.IGNORECASE,
)

# A page that starts at a prompt can leave the wanted row far below the fold (a
# tool-heavy turn runs to hundreds of display rows). Grow the page just enough to
# contain that row, with a few rows of trailing context, but never past the
# renderer's ceiling.
PAGE_TAIL_ROWS = 20
PAGE_MAX = 240


def _steer_without_marker(content, display_kind) -> bool:
    """A steer row whose content holds the turn's prompt (#132165): its words are only in the ``api_content``
    sidecar, a payload these reads never load, so it is no prompt entry and never stands for one."""
    return display_kind == STEER_DISPLAY_KIND and steer_marker_text(
        flatten_message_text(_decode_content(content))) is None


def _prompt_preview(db, content, display_kind, summary, display_metadata):
    message = project_compaction_message_for_display({
        "role": "user", "content": _decode_content(content),
        "display_kind": display_kind, "_compressed_summary": bool(summary),
        "display_metadata": _decode_display_metadata(display_metadata),  # names a re-stated request (#131104)
    })
    if message is None or user_originated_turn_view(message) is None:
        return ""
    content = message.get("content")
    if display_kind == STEER_DISPLAY_KIND:  # the user's words, not the marker wrapping them
        content = steer_marker_text(flatten_message_text(content))
        if content is None:
            return ""
    if isinstance(content, list):
        content = " ".join(
            part if isinstance(part, str) else part.get("text", "")
            for part in content if isinstance(part, (str, dict)))
    if not isinstance(content, str):
        return ""
    text = " ".join(content.split())
    if not text or _SYNTHETIC_PROMPT.match(text):
        return ""
    return text if len(text) <= 120 else text[:119].rstrip() + "…"


@contextmanager
def _snapshot(db):
    # The count and page must see the same compaction/rewind generation.
    with db._read_ctx() as conn:
        conn.execute("BEGIN")
        try:
            yield conn
        finally:
            if conn.in_transaction:
                conn.execute("ROLLBACK")


def _display_rows_sql(conn, session_id, *, users_only=False):
    """Return only representative ids and their stable first-row order, never bodies.

    Legacy stores cannot backfill on a GET. SQL groups their payload identities in
    SQLite; only user content crosses the Python boundary for carrier normalization.
    Current stores use the durable display index, including protected-tail copies.
    """
    filters = (" AND role = 'user'" if users_only else "") + DISPLAY_VISIBLE_SQL
    indexed = conn.execute(
        "SELECT 1 FROM messages WHERE session_id = ? AND (active = 1 OR compacted = 1) "
        f"{filters} AND (display_order IS NULL OR display_identity IS NULL) LIMIT 1",
        (session_id,),
    ).fetchone() is None
    # The timeline lists prompts: a steer row holding the turn's prompt is none and never stands for one (a row
    # stored before its sidecar was keyed shares the prompt's display slot; a group of such rows alone has no
    # representative, so it lists nothing).
    prompts = " AND NOT timeline_steer_without_marker({0}content, {0}display_kind)" if users_only else ""
    if indexed:
        return f"""WITH display_rows AS (
            SELECT (SELECT candidate.id FROM messages candidate
                    WHERE candidate.session_id = :sid
                      AND candidate.display_order = m.display_order
                      AND (candidate.active = 1 OR candidate.compacted = 1){DISPLAY_VISIBLE_SQL}{not_a_later_tool_copy_sql('candidate')}{prompts.format('candidate.')}
                    ORDER BY {display_copy_order_sql('candidate')} LIMIT 1) AS row_id,
                   m.display_order AS sort_id
            FROM messages m WHERE session_id = :sid AND (active = 1 OR compacted = 1){filters}{not_a_later_tool_copy_sql('m')}
            GROUP BY m.display_order
        )"""
    return f"""WITH ranked AS (
        SELECT id, MIN(id) OVER identity AS sort_id,
               ROW_NUMBER() OVER (identity ORDER BY active DESC, id DESC) AS preference
        FROM messages WHERE session_id = :sid AND (active = 1 OR compacted = 1){filters}{prompts.format('')}
        WINDOW identity AS (PARTITION BY role,
            CASE WHEN role = 'user' THEN timeline_identity_content(content, display_kind) ELSE content END,
            timestamp, tool_call_id, tool_calls, tool_name)
    ), display_rows AS (SELECT id AS row_id, sort_id FROM ranked WHERE preference = 1)"""


# What the shared display dedupe reads of a row: never reasoning or other payload columns. ``api_content`` only
# on a steer row, which is keyed on the words in that sidecar (#132165).
_DEDUPE_COLUMNS = ("id, session_id, role, content, timestamp, tool_call_id, tool_calls, tool_name, display_kind, "
                   "display_metadata, display_identity, display_order, active, compacted, message_uid, "
                   "absorbed_message_uids, _compressed_summary, "
                   f"CASE WHEN display_kind = '{STEER_DISPLAY_KIND}' THEN api_content END AS api_content")


def _lineage_display_rows(db, lineage, *, users_only=False):
    """A rotated lineage's display rows, deduped exactly as the /messages lineage read dedupes them, each with
    its message's first durable row id (the cursor no compaction or rotation moves). Per-segment
    ``display_order`` is not comparable across segments, so the single-segment SQL cannot serve a lineage."""
    first_ids = {}
    sql = _lineage_rows_sql(_DEDUPE_COLUMNS, lineage, _DISPLAY_ACTIVE_CLAUSE + (" AND role = 'user'" if users_only else ""))
    rows = _dedupe_display_generations(db, _display_set(db, sql, lineage), drop_removed=True, first_ids=first_ids)
    return [(row, first_ids.get(row["id"], row["id"])) for row in rows]


def _row_preview(db, row):
    return _prompt_preview(db, row["content"], row["display_kind"], row["_compressed_summary"], row["display_metadata"])


# Jump reads tried while a rewrite keeps removing listed rows between the list and the payload read.
_STABLE_READS = 3


def _lineage_read(db, session_id, read):
    """``(read(lineage),)`` for a rotated compression lineage, else None (a single segment reads in its own
    snapshot). With a pooled reader every statement shares ONE read snapshot. Without one (the web routes'
    read-only store) nothing can be pinned, since a nested read takes the store's lock again, so each read
    is its own: the display list is still one transaction, and the jump page checks its own rows."""
    if len(_resume_lineage_ids(db, session_id)) < 2:
        return None
    with db.transcript_read_snapshot():
        lineage = _resume_lineage_ids(db, session_id)
        return (read(lineage),) if len(lineage) > 1 else None


def _lineage_prompt_page(db, lineage, row_id, limit, tool_preview_chars=None, extra_whole_tool_names=frozenset()):
    """``(rows, offset, total)`` of the lineage display set from prompt *row_id*, else None. Offsets index the
    same list /messages pages with ``include_compacted``; full payloads are read for the page only.

    The page is good when the payload read finds every row the list selected. A rewrite committing in
    between can remove some: then the list is read again. An append only adds rows, so it never costs a
    retry; it can leave ``total`` short by the rows appended meanwhile, like any read racing a write. The
    last try keeps the found rows from the anchor up to the first missing one, so positions ``offset ..
    offset + returned - 1`` are exactly the rows returned (never a hole) and ``has_newer`` stays true for the
    rest; the anchor gone answers None."""
    shown, at, ids, full = [], 0, [], {}
    for _ in range(_STABLE_READS):
        shown = [row for row, _ in _lineage_display_rows(db, lineage)]
        at = next((i for i, row in enumerate(shown) if row["id"] == row_id), None)
        if at is None or shown[at]["role"] != "user" or not _row_preview(db, shown[at]):
            return None
        ids = [row["id"] for row in shown[at:at + limit]]
        with db._read_ctx() as conn:
            full = {row["id"]: row for row in (conn.execute(
                f"SELECT * FROM messages WHERE id IN ({_placeholders(ids)})", ids) if tool_preview_chars is None
                else fetch_rows_by_ids_with_preview(conn, ids, tool_preview_chars=tool_preview_chars,
                                                    extra_whole_tool_names=extra_whole_tool_names))}
        if len(full) == len(ids):
            return [full[i] for i in ids], at, len(shown)
    run = list(takewhile(lambda i: i in full, ids))
    return ([full[i] for i in run], at, len(shown)) if run else None


def _register_functions(db, conn):
    from session_rules.turns import split_user_originated_turn

    def identity_content(content, display_kind):
        handoff, live = split_user_originated_turn({
            "role": "user", "content": _decode_content(content), "display_kind": display_kind})
        return _encode_content(live.get("content")) if handoff is not None and live is not None else content

    conn.create_function("timeline_identity_content", 2, identity_content, deterministic=True)
    conn.create_function("timeline_steer_without_marker", 2, _steer_without_marker, deterministic=True)
    conn.create_function("timeline_preview", 4,
                         lambda content, kind, summary, metadata: _prompt_preview(db, content, kind, summary, metadata),
                         deterministic=True)


def _prompt_page_lineage(
    db, session_id, row_id, *, limit=120, tool_preview_chars=None, extra_whole_tool_names=frozenset(),
):
    """Read at most *limit* display rows starting at an exact human prompt.

    Existence probes/counts contain ids only. Full payloads are fetched only for
    the selected bounded page, even when the anchor is deep in a transcript.
    """
    found = _lineage_read(db, session_id, lambda lineage: _lineage_prompt_page(
        db, lineage, row_id, limit, tool_preview_chars, extra_whole_tool_names))
    if found is not None:
        (page,) = found
        if page is None:
            return None
        rows, offset, total = page
    else:
        found = _segment_prompt_page(db, session_id, row_id, limit, tool_preview_chars, extra_whole_tool_names)
        if found is None:
            return None
        rows, offset, total = found
    messages = [_row_to_message_dict(db, row, warn_context="timeline jump", summary_flag=True) for row in rows]
    return {"messages": messages, "pagination": {
        "row_id": row_id, "limit": limit, "returned": len(messages), "order": "oldest",
        "offset": offset, "total": total,
        "has_older": offset > 0,
        "has_newer": offset + len(messages) < total,
    }}


def _segment_prompt_page(db, session_id, row_id, limit, tool_preview_chars, extra_whole_tool_names):
    with _snapshot(db) as conn:
        _register_functions(db, conn)
        anchor = conn.execute(
            "SELECT content, display_kind, _compressed_summary, display_metadata FROM messages "
            "WHERE session_id = ? AND id = ? AND role = 'user' AND (active = 1 OR compacted = 1)",
            (session_id, row_id),
        ).fetchone()
        if anchor is None or not _prompt_preview(db, *anchor):
            return None
        sql = _display_rows_sql(conn, session_id)
        params = {"sid": session_id, "row_id": row_id, "limit": limit}
        selected = conn.execute(sql + """
            SELECT sort_id FROM display_rows WHERE row_id = :row_id
        """, params).fetchone()
        if selected is None:
            return None
        params["start"] = selected["sort_id"]
        counts = conn.execute(sql + """
            SELECT COUNT(*) AS total, COALESCE(SUM(sort_id < :start), 0) AS offset FROM display_rows
        """, params).fetchone()
        if tool_preview_chars is not None:
            cols_sql, preview_params = build_tool_preview_select(
                conn, "m", limit=tool_preview_chars, extra_whole_tool_names=extra_whole_tool_names, named=True)
            row_params = {**params, **preview_params}
        else:
            cols_sql, row_params = "m.*", params
        rows = conn.execute(sql + f"""
            SELECT {cols_sql} FROM (SELECT row_id, sort_id FROM display_rows
                            WHERE sort_id >= :start ORDER BY sort_id LIMIT :limit) AS page
            JOIN messages m ON m.id = page.row_id ORDER BY page.sort_id
        """, row_params).fetchall()
    return rows, counts["offset"], counts["total"]


def _prompt_anchor_row_id(conn, session_id, row_id):
    """The user prompt that owns *row_id*, or None.

    A search hit is any row inside a turn: an assistant answer or a tool result
    as often as a prompt. /messages/around pages from a prompt, so the raw hit
    id answered 404 and the jump had nothing to reveal — resolve the owning
    prompt here instead of failing the read."""
    row = conn.execute(
        "SELECT session_id, role FROM messages WHERE id = ?", (row_id,),
    ).fetchone()
    if row is None or row["session_id"] != session_id:
        # A row id is global, session ids are not: resolving a foreign row inside
        # whatever session got asked silently lands on THAT session's nearest
        # prompt — the reader sees an unrelated turn instead of no jump at all.
        return None
    if row["role"] == "user":
        return row_id
    owner = conn.execute(
        "SELECT MAX(id) AS id FROM messages WHERE session_id = ? AND id <= ? AND role = 'user' "
        "AND (active = 1 OR compacted = 1)", (session_id, row_id),
    ).fetchone()
    return None if owner is None else owner["id"]


def _display_page(db, conn, session_id, anchor_id, limit, hit_row_id=None,
                  tool_preview_chars=None, extra_whole_tool_names=frozenset()):
    """The live display page that starts at *anchor_id* (None when it has none).

    *hit_row_id* is the row the reader asked about; when it sits deeper into the
    turn than *limit* display rows, the page grows just enough to contain it
    (bounded by ``PAGE_MAX``) so the search term is on screen instead of a few
    thousand pixels below the anchor."""
    anchor = conn.execute(
        "SELECT content, display_kind, _compressed_summary, display_metadata FROM messages "
        "WHERE session_id = ? AND id = ? AND role = 'user' AND (active = 1 OR compacted = 1)",
        (session_id, anchor_id),
    ).fetchone()
    if anchor is None or not _prompt_preview(db, *anchor):
        return None
    sql = _display_rows_sql(conn, session_id)
    params = {"sid": session_id, "row_id": anchor_id, "limit": limit}
    selected = conn.execute(sql + """
        SELECT sort_id FROM display_rows WHERE row_id = :row_id
    """, params).fetchone()
    if selected is None:
        return None
    params["start"] = selected["sort_id"]
    if hit_row_id is not None and hit_row_id > anchor_id:
        ordinal = conn.execute(sql + """
            SELECT COUNT(*) FROM display_rows WHERE sort_id >= :start AND row_id <= :hit
        """, {**params, "hit": hit_row_id}).fetchone()[0]
        params["limit"] = limit = min(max(limit, ordinal + PAGE_TAIL_ROWS), PAGE_MAX)
    counts = conn.execute(sql + """
        SELECT COUNT(*) AS total, COALESCE(SUM(sort_id < :start), 0) AS offset FROM display_rows
    """, params).fetchone()
    if tool_preview_chars is not None:
        cols_sql, preview_params = build_tool_preview_select(
            conn, "m", limit=tool_preview_chars,
            extra_whole_tool_names=extra_whole_tool_names, named=True)
        row_params = {**params, **preview_params}
    else:
        cols_sql, row_params = "m.*", params
    rows = conn.execute(sql + f"""
        SELECT {cols_sql} FROM (SELECT row_id, sort_id FROM display_rows
                        WHERE sort_id >= :start ORDER BY sort_id LIMIT :limit) AS page
        JOIN messages m ON m.id = page.row_id ORDER BY page.sort_id
    """, row_params).fetchall()
    messages = [_row_to_message_dict(db, row, warn_context="timeline jump", summary_flag=True) for row in rows]
    return {"messages": messages, "pagination": {
        "row_id": anchor_id, "limit": limit, "returned": len(messages), "order": "oldest",
        "offset": counts["offset"], "total": counts["total"],
        "has_older": counts["offset"] > 0,
        "has_newer": counts["offset"] + len(messages) < counts["total"],
    }}


def _archived_page(db, conn, session_id, row_id, limit):
    """Raw window around a row the display index no longer carries.

    Intra-session compaction rewrites a turn to ``active = 0, compacted = 1``:
    the text stays searchable but loses its display row, so the live transcript
    can never page to it. A hit must still be able to show the text it matched —
    read the archived rows by id rather than answering 404."""
    half = max(1, limit // 2)
    owner = conn.execute("SELECT session_id FROM messages WHERE id = ?", (row_id,)).fetchone()
    if owner is None or owner["session_id"] != session_id:
        return None
    before = conn.execute(
        "SELECT * FROM messages WHERE session_id = ? AND (active = 1 OR compacted = 1) AND id <= ? "
        "ORDER BY id DESC LIMIT ?", (session_id, row_id, half)).fetchall()
    after = conn.execute(
        "SELECT * FROM messages WHERE session_id = ? AND (active = 1 OR compacted = 1) AND id > ? "
        "ORDER BY id ASC LIMIT ?", (session_id, row_id, limit - len(before))).fetchall()
    rows = list(reversed(before)) + list(after)
    if not rows:
        return None
    messages = [_row_to_message_dict(db, row, warn_context="timeline jump", summary_flag=True) for row in rows]
    offset = conn.execute(
        "SELECT COUNT(*) FROM messages WHERE session_id = ? AND (active = 1 OR compacted = 1) AND id < ?",
        (session_id, rows[0]["id"])).fetchone()[0]
    total = conn.execute(
        "SELECT COUNT(*) FROM messages WHERE session_id = ? AND (active = 1 OR compacted = 1)",
        (session_id,)).fetchone()[0]
    return {"messages": messages, "pagination": {
        "row_id": row_id, "limit": limit, "returned": len(messages), "order": "oldest",
        "offset": offset, "total": total, "has_older": offset > 0,
        "has_newer": offset + len(messages) < total, "archived": True,
    }}


def get_session_messages_around(
    db, session_id, row_id, *, limit=120, tool_preview_chars=None,
    extra_whole_tool_names=frozenset(), include_archived=False,
):
    """At most *limit* display rows for the turn that owns *row_id*.

    *row_id* may be any row of the turn (prompt, answer, tool result): the
    lineage/segment read answers prompts, the display read resolves anything
    else to the prompt that owns it. With *include_archived* a turn that
    intra-session compaction removed from the display index is read from its
    archived rows instead of reported missing.
    """
    page = _prompt_page_lineage(
        db, session_id, row_id, limit=limit,
        tool_preview_chars=tool_preview_chars,
        extra_whole_tool_names=extra_whole_tool_names)
    if page is not None:
        return page
    anchor_id = None
    with _snapshot(db) as conn:
        _register_functions(db, conn)
        anchor_id = _prompt_anchor_row_id(conn, session_id, row_id)
        if anchor_id is not None:
            page = _display_page(
                db, conn, session_id, anchor_id, limit, hit_row_id=row_id,
                tool_preview_chars=tool_preview_chars,
                extra_whole_tool_names=extra_whole_tool_names)
    if page is None and include_archived:
        with _snapshot(db) as conn:
            page = _archived_page(db, conn, session_id, row_id, limit)
    return page


def get_session_timeline(db, session_id, *, limit=500, after_row_id=0):
    """Chronological prompts across the compression lineage /messages shows. Cursor is the first physical
    row id of a logical turn."""
    found = _lineage_read(db, session_id, lambda lineage: [
        {"row_id": row["id"], "sort_id": first_id, "timestamp": row["timestamp"], "preview": preview}
        for row, first_id in _lineage_display_rows(db, lineage, users_only=True) if (preview := _row_preview(db, row))])
    if found is not None:
        (prompts,) = found  # one display-set read: a whole list
        total = len(prompts)
        rows = prompts[_lineage_resume_at(prompts, after_row_id):][:limit + 1]
    else:
        rows, total = _segment_timeline(db, session_id, limit=limit, after_row_id=after_row_id)
    has_more = len(rows) > limit
    page = rows[:limit]
    return {
        "entries": [{"row_id": row["row_id"], "preview": row["preview"], "timestamp": row["timestamp"]}
                    for row in page],
        "pagination": {"limit": limit, "after_row_id": after_row_id, "returned": len(page),
                       "total": total, "has_more": has_more,
                       "next_cursor": page[-1]["sort_id"] if has_more else None},
    }


def _lineage_resume_at(prompts, after_row_id):
    """Where a lineage page resumes: after the cursor's prompt in display order. A rewrite leaves durable
    ids out of display order, so comparing ids would skip prompts. A cursor no longer listed (rewritten
    away between pages) starts again from the first prompt: the client merges entries by row id, so a
    repeat costs a page, where a numeric guess could drop prompts for good."""
    if not after_row_id:
        return 0
    return next((i + 1 for i, prompt in enumerate(prompts) if prompt["sort_id"] == after_row_id), 0)


def _segment_timeline(db, session_id, *, limit, after_row_id):
    with _snapshot(db) as conn:
        _register_functions(db, conn)
        sql = _display_rows_sql(conn, session_id, users_only=True) + """,
            prompts AS MATERIALIZED (
                SELECT row_id, sort_id, m.timestamp,
                       timeline_preview(m.content, m.display_kind, m._compressed_summary, m.display_metadata) AS preview
                FROM display_rows JOIN messages m ON m.id = row_id
            ), eligible AS MATERIALIZED (SELECT * FROM prompts WHERE preview <> '')
        """
        params = {"sid": session_id, "after": after_row_id, "limit": limit + 1}
        rows = conn.execute(sql + """
            SELECT row_id, sort_id, timestamp, preview, (SELECT COUNT(*) FROM eligible) AS total
            FROM eligible WHERE sort_id > :after ORDER BY sort_id LIMIT :limit
        """, params).fetchall()
        total = rows[0]["total"] if rows else conn.execute(
            sql + "SELECT COUNT(*) FROM eligible", params).fetchone()[0]
    return rows, total
