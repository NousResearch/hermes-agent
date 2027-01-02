"""Listing changes the revision triggers do not see, journaled by the writer that makes them.

The ``sessions_list_revision`` triggers watch ``SESSION_PROJECTION_FIELDS``. A few other writes also move a
conversation into or out of a listing, or change the row it lists as. Each is rare, so its writer records it in
the same journal, in its own transaction, and a reader of the journal misses none of them.
"""

from __future__ import annotations

import functools
import json
import sqlite3
from contextlib import contextmanager
from typing import Any, Generator, Iterable, Mapping, Optional

from persistence.housekeeping.maintenance import (
    SESSION_CHANGE_JOURNAL, SESSION_CHANGE_JOURNAL_ROWS, SESSIONS_LIST_REVISION_KEY,
)
from persistence.sqlite._state.common import _shape_preview
from persistence.sqlite.conversation._store.sql_common import (
    CONTENT_REFUSED_DISPLAY_KIND, _PREVIEW_ELIGIBLE_SQL, _PREVIEW_RAW_SELECT, _PREVIEW_ROW_SELECT,
)

#: ``model_config`` keys a listing's filters, chain walk or rows read.
LISTING_MARKERS = frozenset({"_branched_from", "_delegate_from", "_reset_from", "_chat_adopted", "_voice_chat",
                             "_fork_after_row_id"})
#: Identity cells of a listed row outside ``SESSION_PROJECTION_FIELDS``, each filled in once.
_IDENTITY = ("created_source", "user_id", "chat_id", "chat_type", "thread_id", "transport_profile")
_ROW_STATE_SQL = f"SELECT model_config, {', '.join(_IDENTITY)} FROM sessions WHERE id = ?"
_SHOWN = f"m.role = 'user' AND m.content IS NOT NULL AND {_PREVIEW_ELIGIBLE_SQL}"
#: What one message gives a listing: its preview text, its text as a branch's first message, and a refused prompt
#: that is still shown. NULL text: the list passes the message over, where "" is a first prompt without text.
_MESSAGE_STATE_SQL = (f"SELECT CASE WHEN {_SHOWN} THEN COALESCE({_PREVIEW_ROW_SELECT}, '') END, "
                      f"CASE WHEN {_SHOWN} THEN COALESCE({_PREVIEW_RAW_SELECT}, '') END, "
                      f"m.compacted = 1 AND COALESCE(m.display_kind, '') = '{CONTENT_REFUSED_DISPLAY_KIND}' "
                      "FROM messages m WHERE m.id = ? AND m.session_id = ?")
#: Rows looked at for an earlier message that gives the preview. A chat that opens with more rows without one records
#: a revision its list did not need.
_EARLIER_ROWS = 32
_EARLIER_SHOWN_SQL = (
    "SELECT 1 FROM (SELECT e.role, e.content, e.display_kind FROM messages e INDEXED BY idx_messages_session "
    "WHERE e.session_id = ?1 AND (e.timestamp, e.id) < (SELECT timestamp, id FROM messages WHERE id = ?2) "
    f"ORDER BY e.timestamp, e.id LIMIT {_EARLIER_ROWS}) m WHERE {_SHOWN} LIMIT 1")


def journal_listing_change(conn, session_id: str) -> None:
    """Bump the list revision and journal *session_id* under it, as the triggers do."""
    conn.execute("INSERT INTO state_meta(key, value) VALUES (?, 1) "
                 "ON CONFLICT(key) DO UPDATE SET value = COALESCE(CAST(value AS INTEGER), 0) + 1", (SESSIONS_LIST_REVISION_KEY,))
    revision = conn.execute("SELECT CAST(value AS INTEGER) FROM state_meta WHERE key = ?",
                            (SESSIONS_LIST_REVISION_KEY,)).fetchone()[0]
    conn.execute(f"INSERT OR REPLACE INTO {SESSION_CHANGE_JOURNAL}(revision, session_id) VALUES (?, ?)",
                 (revision, session_id))
    conn.execute(f"DELETE FROM {SESSION_CHANGE_JOURNAL} WHERE revision <= ? OR revision > ?",
                 (revision - SESSION_CHANGE_JOURNAL_ROWS, revision))


def journal_generation(conn, session_id: str, step: int = 1) -> None:
    """After ``runtime_generation`` moved by *step*: a one-shot run lists once it has had a second turn, and one
    with messages before its first (``_NOT_A_BARE_ONESHOT_SQL``)."""
    row = conn.execute("SELECT runtime_generation, message_count FROM sessions WHERE id = ? AND source = 'oneshot'",
                       (session_id,)).fetchone()
    if row is None:
        return

    def listed(generation: int) -> bool:
        return generation > 1 or (generation == 0 and (row[1] or 0) > 0)
    if listed(row[0]) != listed(row[0] - step):
        journal_listing_change(conn, session_id)


def _markers(raw: Any) -> dict[str, Any]:
    try:
        config = json.loads(raw) if raw else {}
    except (TypeError, ValueError):
        return {}
    return {key: config[key] for key in LISTING_MARKERS if config.get(key) is not None} if isinstance(config, dict) else {}


def _journal_moved(conn, session_id: str) -> None:
    """A marker also decides whether a row continues its compressed parent, which then lists differently too."""
    journal_listing_change(conn, session_id)
    parent = conn.execute("SELECT p.id FROM sessions c JOIN sessions p ON p.id = c.parent_session_id "
                          "WHERE c.id = ? AND p.end_reason = 'compression'", (session_id,)).fetchone()
    if parent is not None:
        journal_listing_change(conn, parent[0])


def journal_marker_patch(conn, session_id: str, before: Mapping[str, Any], patch: Mapping[str, Any]) -> None:
    if any(key in LISTING_MARKERS and before.get(key) != value for key, value in patch.items()):
        _journal_moved(conn, session_id)


def read_row(conn, sql: str, params: tuple) -> Any:
    """The row, None without one, or a value equal to no other when its text is damaged: the write around this read
    must go through, as it may be the one that repairs it. Every other error is the caller's."""
    try:
        return conn.execute(sql, params).fetchone()
    except UnicodeDecodeError:
        return object()
    except sqlite3.OperationalError as exc:
        if "could not decode to utf-8" not in str(exc).lower():
            raise
        return object()


def row_state(conn, session_id: str) -> Any:
    """What a listing reads of the row itself that no trigger watches; None without a row."""
    row = read_row(conn, _ROW_STATE_SQL, (session_id,))
    return (_markers(row[0]), *row[1:]) if isinstance(row, (tuple, sqlite3.Row)) else row


def journal_row_difference(conn, session_id: str, before: Any) -> None:
    """Journal *session_id* when :func:`row_state` no longer reads *before*. A new or deleted row is the triggers' own."""
    if before is not None and (after := row_state(conn, session_id)) is not None and after != before:
        _journal_moved(conn, session_id)


@contextmanager
def journaled_row(conn, session_id: str) -> Generator[None, None, None]:
    before = row_state(conn, session_id)
    yield
    journal_row_difference(conn, session_id, before)


def _message_state(conn, session_id: str, row_id: int) -> Any:
    row = read_row(conn, _MESSAGE_STATE_SQL, (row_id, session_id))
    if not isinstance(row, (tuple, sqlite3.Row)):
        return row
    return *(None if text is None else _shape_preview(text) for text in row[:2]), bool(row[2])


@contextmanager
def journaled_message(conn, session_id: str, row_id: int) -> Generator[None, None, None]:
    """Around an edit of one stored message, which no trigger reports. The cost does not grow with the chat: the
    message is read by id, and only a changed one looks at the chat's first rows for an earlier preview."""
    before = _message_state(conn, session_id, row_id)
    yield
    after = _message_state(conn, session_id, row_id)
    if after == before:
        return
    if isinstance(before, tuple) and isinstance(after, tuple) and before[2] == after[2]:
        state = row_state(conn, session_id)
        branch = not isinstance(state, tuple) or state[0].get("_branched_from")
        if not branch and conn.execute(_EARLIER_SHOWN_SQL, (session_id, row_id)).fetchone() is not None:
            return
    journal_listing_change(conn, session_id)


@contextmanager
def journaled_transcript(conn, session_id: str) -> Generator[None, None, None]:
    """Around a write that replaces a chat's messages. It reads none of them, as the chat can be long: a changed
    message or tool-call count is the triggers' own, and a rewrite that leaves both as they were is recorded here."""
    def revision() -> int:
        row = conn.execute("SELECT CAST(value AS INTEGER) FROM state_meta WHERE key = ?", (SESSIONS_LIST_REVISION_KEY,)).fetchone()
        return (row[0] or 0) if row is not None else 0
    before = revision()
    yield
    if conn.execute(f"SELECT 1 FROM {SESSION_CHANGE_JOURNAL} WHERE revision > ? AND session_id = ? LIMIT 1",
                    (before, session_id)).fetchone() is None:
        journal_listing_change(conn, session_id)


def journals_transcript(write):
    """:func:`journaled_transcript` around ``write(holder, conn, session_id, ...)``."""
    @functools.wraps(write)
    def run(holder, conn, session_id, *args, **kwargs):
        with journaled_transcript(conn, session_id):
            return write(holder, conn, session_id, *args, **kwargs)
    return run


def journal_surviving_parents(conn, session_ids: Iterable[str]) -> None:
    """Before *session_ids* are deleted: a conversation that keeps its earlier segment lists as that one now."""
    ids = json.dumps(list(session_ids))
    parents = [row[0] for row in conn.execute(
        "SELECT DISTINCT p.id FROM sessions c JOIN sessions p ON p.id = c.parent_session_id "
        "WHERE c.id IN (SELECT value FROM json_each(?1)) AND p.end_reason = 'compression' "
        "AND instr(COALESCE(c.model_config, ''), '_delegate_from') = 0 "
        "AND p.id NOT IN (SELECT value FROM json_each(?1))", (ids,))]
    for parent in parents:
        journal_listing_change(conn, parent)
