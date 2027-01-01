"""Listing changes the revision triggers do not see, journaled by the writer that makes them.

The ``sessions_list_revision`` triggers watch ``SESSION_PROJECTION_FIELDS``. A few other writes also move a
conversation into or out of a listing, or change the row it lists as. Each is rare, so its writer records it in
the same journal, in its own transaction, and a reader of the journal misses none of them.
"""

from __future__ import annotations

import json
from typing import Any, Iterable, Mapping

from persistence.housekeeping.maintenance import (
    SESSION_CHANGE_JOURNAL, SESSION_CHANGE_JOURNAL_ROWS, SESSIONS_LIST_REVISION_KEY,
)

#: ``model_config`` keys a listing's filters or chain walk read.
LISTING_MARKERS = frozenset({"_branched_from", "_delegate_from", "_reset_from", "_chat_adopted", "_voice_chat"})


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


def journal_generation(conn, session_id: str) -> None:
    """After ``runtime_generation`` moved by one: a one-shot run lists once it has had a second turn
    (``_NOT_A_BARE_ONESHOT_SQL``), so only the steps around that edge can change a listing."""
    if conn.execute("SELECT 1 FROM sessions WHERE id = ? AND source = 'oneshot' AND runtime_generation <= 2",
                    (session_id,)).fetchone() is not None:
        journal_listing_change(conn, session_id)


def journal_marker_patch(conn, session_id: str, before: Mapping[str, Any], patch: Mapping[str, Any]) -> None:
    if any(key in LISTING_MARKERS and before.get(key) != value for key, value in patch.items()):
        journal_listing_change(conn, session_id)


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
