"""The session timeline and prompt pages, read in one snapshot."""


from __future__ import annotations
import re
from contextlib import contextmanager
from functools import partial
from itertools import takewhile
from session_rules.turns import (
    HOOK_WAKE_PREFIX, STEER_DISPLAY_KIND, flatten_message_text, project_compaction_message_for_display, steer_marker_text,
    user_originated_turn_view,
)
from persistence.sqlite.conversation._store.compaction_display import (
    display_copy_order_sql, legacy_copy_filter, not_a_later_copy_sql,
)
from persistence.sqlite.conversation._store.messages import (
    _decode_content, _decode_display_metadata, _dedupe_display_generations, _display_set, _encode_content,
    _REMOVED_IDENTITY_COLUMNS, _resume_lineage_ids, _row_to_message_dict,
)
from persistence.sqlite.conversation._store.messages_sql import (
    _DISPLAY_ACTIVE_CLAUSE, DISPLAY_VISIBLE_SQL, _lineage_rows_sql,
)
from persistence.sqlite.conversation._store.rare_rows import ABSORBED, USER, rare_ids_query, rare_ids_sql
from persistence.sqlite.conversation._store.sql_common import _in_one_read, _placeholders
from persistence.sqlite.conversation._store.uid_projection import shown_id_sql, slot_sql, uid_admit_sql, with_earliest_timestamps, with_timestamp
from persistence.sqlite.conversation._store.tool_preview import (
    build_tool_preview_select, fetch_rows_by_ids_with_preview,
)


_SYNTHETIC_PROMPT = re.compile(
    r"^\s*(?:\[IMPORTANT: Background process |" + re.escape(HOOK_WAKE_PREFIX) + r"|\[ASYNC (?:DELEGATION )?(?:BATCH )?COMPLETE\b|"
    r"A background fan-out of \d+ subagent\(s\) you dispatched earlier has finished\.|"
    r"A background subagent you dispatched earlier has finished\.)",
    re.IGNORECASE,
)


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
    # One message per uid (uid_projection): only its first occurrence takes a slot, showing its live row.
    copies = legacy_copy_filter(conn, users_only=users_only)
    # The prompts are found through rare_rows: the session index would read every row of the chat for its role.
    of_session = f"m.id IN ({rare_ids_query(conn, ':sid', USER)[0]}) AND +m.session_id = :sid" if users_only else "m.session_id = :sid"
    admit = partial(uid_admit_sql, conn, sid=":sid", users_only=users_only, indexed=indexed)
    if indexed and copies:
        return f"""WITH display_slots AS (
            SELECT (SELECT candidate.id FROM messages candidate
                    WHERE candidate.session_id = :sid
                      AND candidate.display_order = m.display_order AND {slot_sql("candidate")} = {slot_sql("m")}
                      AND (candidate.active = 1 OR candidate.compacted = 1){DISPLAY_VISIBLE_SQL}{not_a_later_copy_sql('candidate', users_only=users_only)}{admit('candidate')}{prompts.format('candidate.')}
                    ORDER BY {display_copy_order_sql('candidate')} LIMIT 1) AS slot_id,
                   {slot_sql("m")} AS sort_id
            FROM messages m WHERE {of_session} AND (active = 1 OR compacted = 1){filters}{not_a_later_copy_sql('m', users_only=users_only)}{admit('m')}
            GROUP BY sort_id
        ), display_rows AS (SELECT {shown_id_sql('display_slots.slot_id', users_only=users_only)} AS row_id, sort_id FROM display_slots)"""
    # Pre-UID stores retain payload ranking and direct physical row ids.
    if copies:
        copies += admit("messages")
    shown = shown_id_sql("ranked.id", users_only=users_only, indexed=False) if copies else "ranked.id"
    tools = "" if users_only else ", tool_call_id, tool_calls, tool_name"
    return f"""WITH ranked AS (
        SELECT id, MIN(id) OVER identity AS sort_id,
               ROW_NUMBER() OVER (identity ORDER BY active DESC, id DESC) AS preference
        FROM messages WHERE {of_session.replace('m.', '')} AND (active = 1 OR compacted = 1){filters}{copies}{prompts.format('')}
        WINDOW identity AS (PARTITION BY {"id, " if copies else ""}role,
            CASE WHEN role = 'user' THEN timeline_identity_content(content, display_kind) ELSE content END,
            timestamp{tools})
    ), display_rows AS (SELECT {shown} AS row_id, sort_id FROM ranked WHERE preference = 1)"""


# What the shared display dedupe reads of a row: never reasoning or other payload columns. ``api_content`` only
# on a steer row, which is keyed on the words in that sidecar (#132165).
_DEDUPE_COLUMNS = ("id, session_id, role, content, timestamp, tool_call_id, tool_calls, tool_name, display_kind, "
                   "display_metadata, display_identity, display_order, active, compacted, message_uid, "
                   "absorbed_message_uids, _compressed_summary, "
                   f"CASE WHEN display_kind = '{STEER_DISPLAY_KIND}' THEN api_content END AS api_content")


def _lineage_display_rows(db, lineage, *, users_only=False, members=None):
    """A rotated lineage's display rows, deduped exactly as the /messages lineage read dedupes them, each with
    its message's first durable row id (the cursor no compaction or rotation moves). Per-segment
    ``display_order`` is not comparable across segments, so the single-segment SQL cannot serve a lineage.
    *members* gets each logical message's folded row ids (``_dedupe_display_generations``)."""
    first_ids = {}
    shown = (_in_one_read(db, partial(_lineage_user_rows, lineage)) if users_only
             else _display_set(db, _lineage_rows_sql(_DEDUPE_COLUMNS, lineage, _DISPLAY_ACTIVE_CLAUSE), lineage))
    rows = _dedupe_display_generations(db, shown, drop_removed=True, first_ids=first_ids, members=members)
    if members is not None:
        _add_linked_originals(shown, members)
    return [(row, first_ids.get(row["id"], row["id"])) for row in rows]


def _add_linked_originals(rows, members):
    """An archived original whose copy lost its uid points forward at that copy (``display_order`` > its id). The
    dedupe skips it without a member entry, but it is still a copy of that message. Newest first, for chains."""
    folded = {row_id: ids for ids in members.values() for row_id in ids}
    for row in reversed(rows):
        copy = row["display_order"] or 0
        if row["compacted"] and not row["active"] and copy > row["id"] and copy in folded and row["id"] not in folded:
            folded[copy].append(row["id"])
            folded[row["id"]] = folded[copy]


def _lineage_user_rows(lineage, conn):
    """The lineage's user rows, with the removed rows that can hide one: a removed user row, or one that absorbed it."""
    ids, params = rare_ids_sql(conn, lineage, USER, ABSORBED)
    of_lineage = f"FROM messages WHERE id IN ({ids}) AND +session_id IN ({_placeholders(lineage)})"
    users = conn.execute(f"SELECT {_DEDUPE_COLUMNS} {of_lineage}{_DISPLAY_ACTIVE_CLAUSE} AND role = 'user'",
                         (*params, *lineage)).fetchall()
    removed = conn.execute(f"SELECT {_REMOVED_IDENTITY_COLUMNS} {of_lineage} AND active = 0 AND compacted = 0",
                           (*params, *lineage)).fetchall()
    return sorted([*users, *removed], key=lambda row: row["id"])


def _display_copies(db, lineage):
    """``[(shown row, ids of every stored row folded into it)]`` in display order."""
    members = {}
    shown = [row for row, _ in _lineage_display_rows(db, lineage, members=members)]
    copies = {row_id: ids for ids in members.values() for row_id in ids}
    return [(row, tuple(copies.get(row["id"], (row["id"],)))) for row in shown]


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


def _lineage_prompt_page(db, lineage, row_id, limit, tool_preview_chars=None, extra_whole_tool_names=frozenset(),
                         *, match=False):
    """``(rows, offset, total)`` of the lineage display set from prompt *row_id*, else None. Offsets index the
    same list /messages pages with ``include_compacted``; full payloads are read for the page only. *match*
    anchors at the displayed message any stored copy *row_id* was folded into, prompt or not.

    The page is good when the payload read finds every row the list selected. A rewrite committing in
    between can remove some: then the list is read again. An append only adds rows, so it never costs a
    retry; it can leave ``total`` short by the rows appended meanwhile, like any read racing a write. The
    last try keeps the found rows from the anchor up to the first missing one, so positions ``offset ..
    offset + returned - 1`` are exactly the rows returned (never a hole) and ``has_newer`` stays true for the
    rest; the anchor gone answers None."""
    shown, at, ids, full = [], 0, [], {}
    for _ in range(_STABLE_READS):
        if match:
            listed = _display_copies(db, lineage)
            shown = [row for row, _ in listed]
            at = next((i for i, (_, copies) in enumerate(listed) if row_id in copies), None)
            if at is None:
                return None
        else:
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
        stamps = {row["id"]: row["timestamp"] for row in shown[at:at + limit]}
        if len(full) == len(ids):
            return [with_timestamp(full[i], stamps[i]) for i in ids], at, len(shown)
    run = list(takewhile(lambda i: i in full, ids))
    return ([with_timestamp(full[i], stamps[i]) for i in run], at, len(shown)) if run else None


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


def get_session_messages_around(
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
    return _display_page(db, rows, row_id, limit, offset, total)


def _display_page(db, rows, row_id, limit, offset, total):
    messages = [_row_to_message_dict(db, row, warn_context="timeline jump", summary_flag=True) for row in rows]
    return {"messages": messages, "pagination": {
        "row_id": row_id, "limit": limit, "returned": len(messages), "order": "oldest",
        "offset": offset, "total": total,
        "has_older": offset > 0,
        "has_newer": offset + len(messages) < total,
    }}


def get_display_copies(db, session_id):
    """The resume lineage's displayed messages in display order, each as ``(shown row id, ids of every stored
    row folded into it)``: ids only, from one display-set read."""
    with db.transcript_read_snapshot():
        listed = _display_copies(db, _resume_lineage_ids(db, session_id))
    return [(row["id"], copies) for row, copies in listed]


def get_session_match_page(db, session_id, row_id, *, limit=120, tool_preview_chars=None,
                           extra_whole_tool_names=frozenset()):
    """At most *limit* display rows starting at the displayed message stored row *row_id* was folded into (any
    copy, any segment of the resume lineage), else None. ``row_id`` in the pagination is the shown row."""
    with db.transcript_read_snapshot():
        page = _lineage_prompt_page(db, _resume_lineage_ids(db, session_id), row_id, limit, tool_preview_chars,
                                    extra_whole_tool_names, match=True)
    if page is None:
        return None
    rows, offset, total = page
    return _display_page(db, rows, rows[0]["id"], limit, offset, total)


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
        if legacy_copy_filter(conn):
            rows = with_earliest_timestamps(conn, session_id, rows)
    return rows, counts["offset"], counts["total"]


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
        if legacy_copy_filter(conn, users_only=True):
            rows = _at_earliest_timestamps(conn, session_id, rows)
    return rows, total


def _at_earliest_timestamps(conn, session_id, entries):
    """Timeline *entries* (``row_id``, ``timestamp`` ...) at their message's earliest timestamp (uid_projection)."""
    if not entries:
        return entries
    ids = [entry["row_id"] for entry in entries]
    shown = {row["id"]: row for row in with_earliest_timestamps(conn, session_id, conn.execute(
        "SELECT id, timestamp, active, compacted, message_uid, _compressed_summary, display_metadata, content "
        f"FROM messages WHERE id IN ({_placeholders(ids)})", ids).fetchall(), users_only=True)}
    return [dict(entry) | {"timestamp": shown[entry["row_id"]]["timestamp"]} if entry["row_id"] in shown else entry
            for entry in entries]
