"""Listing changes the revision triggers do not see, journaled by the writer that makes them.

The ``sessions_list_revision`` triggers watch ``SESSION_PROJECTION_FIELDS``. A few other writes also move a
conversation into or out of a listing, or change the row it lists as. Each is rare, so its writer records it in
the same journal, in its own transaction, and a reader of the journal misses none of them.
"""

from __future__ import annotations

import functools
import json
from contextlib import contextmanager
from typing import Any, Callable, Generator, Iterable, Mapping, Optional

from persistence.housekeeping.maintenance import (
    SESSION_CHANGE_JOURNAL, SESSION_CHANGE_JOURNAL_ROWS, SESSIONS_LIST_REVISION_KEY,
)
from persistence.sqlite._state.common import _shape_preview
from persistence.sqlite.conversation._store.portability import _FIRST_BRANCH_MESSAGES_SQL, fork_point
from persistence.sqlite.conversation._store.sql_common import _sql_last_message_at, _sql_preview_raw, _sql_refused_shown

#: ``model_config`` keys a listing's filters, chain walk or rows read.
LISTING_MARKERS = frozenset({"_branched_from", "_delegate_from", "_reset_from", "_chat_adopted", "_voice_chat",
                             "_fork_after_row_id"})
#: Identity cells of a listed row outside ``SESSION_PROJECTION_FIELDS``, each filled in once.
_IDENTITY = ("created_source", "user_id", "chat_id", "chat_type", "thread_id")
_ROW_STATE_SQL = f"SELECT model_config, {', '.join(_IDENTITY)} FROM sessions WHERE id = ?"
_MESSAGE_STATE_SQL = (f"SELECT s.model_config, s.started_at, {_sql_preview_raw()}, {_sql_last_message_at()}, "
                      f"{_sql_refused_shown()} FROM sessions s WHERE s.id = ?")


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


def row_state(conn, session_id: str) -> Optional[tuple]:
    """What a listing reads of the row itself that no trigger watches; None without a row."""
    row = conn.execute(_ROW_STATE_SQL, (session_id,)).fetchone()
    return None if row is None else (_markers(row[0]), *row[1:])


def message_state(conn, session_id: str) -> Optional[tuple]:
    """What a listing reads of the row's messages: preview, first message after the fork, last message, and a
    refused prompt that is still shown."""
    row = conn.execute(_MESSAGE_STATE_SQL, (session_id,)).fetchone()
    if row is None:
        return None
    marks = _markers(row[0])
    branch = None
    if marks.get("_branched_from"):
        forks = json.dumps([fork_point(session_id, marks.get("_fork_after_row_id"), row[1])], default=lambda _blob: None)
        branch = _shape_preview(conn.execute(_FIRST_BRANCH_MESSAGES_SQL, (forks,)).fetchone()[0])
    return _shape_preview(row[2]), branch, row[3], row[4]


def journal_difference(conn, session_id: str, state: Callable[[Any, str], Optional[tuple]], before: Optional[tuple]) -> None:
    """Journal *session_id* when *state* no longer reads *before*. A new or deleted row is the triggers' own."""
    if before is not None and (after := state(conn, session_id)) is not None and after != before:
        (_journal_moved if state is row_state else journal_listing_change)(conn, session_id)


@contextmanager
def journaled(conn, session_id: str, state: Callable[[Any, str], Optional[tuple]]) -> Generator[None, None, None]:
    before = state(conn, session_id)
    yield
    journal_difference(conn, session_id, state, before)


def journals_messages(write):
    """``write(holder, conn, session_id, ...)`` changes stored messages in place, which no trigger reports."""
    @functools.wraps(write)
    def run(holder, conn, session_id, *args, **kwargs):
        with journaled(conn, session_id, message_state):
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
