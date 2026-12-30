"""Session-list change detection (``SessionMaintenance.session_projection_revision`` and ``session_projection_digest``
delegate here).

The revision is a counter in ``state_meta`` under :data:`SESSION_PROJECTION_REVISION_KEY`: every write transaction that
changes a table behind ``SESSION_PROJECTION_FIELDS`` (sessions, session_origins, session_views, links, messages,
handoffs, prefixes) calls :func:`bump_session_projection_revision` inside that same transaction, so the
counter moves in the commit that changes a listed value; an activity heartbeat (``session_runtime``) never bumps it.
``session_projection_revision`` serves that counter with the file's schema cookie read in one snapshot (the pair the
contract asks for, ``persistence/housekeeping/maintenance.py``), so the change watcher reads one row per poll instead of
the digest. The digest is the cheap form VERBS.md describes, kept for callers that ask for it: one pass over the
sessions in id order joined by primary key to the columns a listing shows (origin, owner view, link, handoff) with each
session's newest seq and rollup row in place of its counts, and the store's log and usage heads plus the rollup's
fold watermark: a message, usage entry, prefix change, transcript clear or fold moves the
digest, an activity heartbeat (``session_runtime``) does not.
"""

from __future__ import annotations

import hashlib
from typing import Any, Iterable, Optional

from persistence.housekeeping.maintenance import (
    SESSION_PROJECTION_FIELDS, SessionChangeWindow, SessionFingerprint, session_fingerprints,
)

from .. import sql_registry
from ..conversation._session_rows import build_record, listed_digests, live_counts, read_rows

__all__ = [
    "SESSION_PROJECTION_REVISION_KEY", "bump_if_first_usage_model", "bump_session_projection_revision",
    "session_change_window", "session_projection_digest", "session_projection_revision",
]

#: The ``state_meta`` key of the session-list revision counter.
SESSION_PROJECTION_REVISION_KEY = "session_projection_revision"

_BUMP = sql_registry.declare(
    "maintenance.projection_revision.bump", "hot write",
    """INSERT INTO state_meta(key, value) VALUES ('session_projection_revision', '1')
    ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1""",
)
# A usage row can name a session's listed model: the listing falls back to the session's first untasked usage row
# with a model when no prefix entry pins one. This bump runs only when the row just written (id ?2) is that first row.
_BUMP_FIRST_USAGE_MODEL = sql_registry.declare(
    "maintenance.projection_revision.bump_first_usage_model", "hot write",
    """INSERT INTO state_meta(key, value) SELECT 'session_projection_revision', '1'
    WHERE NOT EXISTS (SELECT 1 FROM usage u INDEXED BY usage_session
                      WHERE u.session_id = ?1 AND u.id < ?2 AND u.task = '' AND u.model IS NOT NULL)
    ON CONFLICT(key) DO UPDATE SET value = CAST(value AS INTEGER) + 1""",
)
_REVISION = sql_registry.declare(
    "maintenance.projection_revision.read", "hot read",
    """SELECT COALESCE((SELECT CAST(value AS INTEGER) FROM state_meta WHERE key = 'session_projection_revision'), 0)""",
)

_SESSIONS = sql_registry.declare(
    "maintenance.projection_digest.sessions", "analytics",
    """SELECT s.id, s.owner_principal_id, s.created_at, s.ended_at, s.end_reason, s.title, s.title_source,
           o.source, o.session_key, o.display_name, o.profile_name,
           v.pinned, v.archived, v.hidden, v.last_read_at, v.project_id,
           k.kind, k.from_session_id, NULL, h.state,
           (SELECT MAX(m.seq) FROM messages m WHERE m.session_id = s.id), ru.head_seq, ru.live_count, ru.tool_call_count
    FROM sessions s
    LEFT JOIN session_origins o ON o.session_id = s.id
    LEFT JOIN session_views v ON v.session_id = s.id AND v.principal_id = s.owner_principal_id
    LEFT JOIN links k ON k.session_id = s.id
    LEFT JOIN handoffs h ON h.session_id = s.id
    LEFT JOIN pj.session_rollup ru ON ru.session_id = s.id
    ORDER BY s.id""",
    reason="the change watcher's poll is O(sessions) by contract: one pass over sessions in primary-key order, each "
           "row's origin, owner view, link, handoff and rollup row by primary key and its newest seq by the "
           "(session_id, seq) autoindex",
    expect="SCAN s",
)
_MARKS = sql_registry.declare(
    "maintenance.projection_digest.marks", "analytics",
    """SELECT (SELECT COALESCE(MAX(id), 0) FROM messages), (SELECT COALESCE(MAX(id), 0) FROM usage),
           (SELECT msg_through FROM pj.rollup_state WHERE singleton = 1)""",
)

_WINDOW_OVERFLOWS = sql_registry.declare(
    "maintenance.change_window.overflows", "analytics", "SELECT 1 FROM sessions LIMIT 1 OFFSET ?1",
    reason="the change watcher's size probe: an index-only walk that stops at the window's size",
    expect="SCAN sessions",
)
_WINDOW_ALL = sql_registry.declare(
    "maintenance.change_window.all", "analytics", "SELECT s.id FROM sessions s",
    reason="a store within the change watcher's window: every session id, index only", expect="SCAN s",
)
# Legacy's last_activity_at is the runtime row's activity_at, its started_at the session's created_at.
_WINDOW_NEWEST = sql_registry.declare(
    "maintenance.change_window.newest", "analytics",
    """SELECT s.id FROM sessions s LEFT JOIN session_runtime r ON r.session_id = s.id
    ORDER BY COALESCE(r.activity_at, s.created_at) DESC, s.created_at DESC LIMIT ?1 + 0""",
    reason="a store past the change watcher's window: one pass over sessions, each runtime row by primary key; the "
           "sort keeps the window's rows only",
    expect="SCAN s",
)


def bump_session_projection_revision(conn: Any) -> None:
    """Advance the session-list revision on ``conn``, a ``state.db`` write transaction that changed (or may have
    changed) a table behind ``SESSION_PROJECTION_FIELDS``; the bump commits or rolls back with that write."""
    conn.execute(_BUMP)


def bump_if_first_usage_model(conn: Any, session_id: str, usage_id: int) -> None:
    """Advance the session-list revision when usage row ``usage_id`` of ``session_id`` (just written on ``conn``,
    untasked, with a model) is the session's first such row: the row the listing's model falls back to."""
    conn.execute(_BUMP_FIRST_USAGE_MODEL, (session_id, int(usage_id)))


def session_projection_revision(holder: Any, *, busy_timeout_s: float = 0.05) -> tuple[int, int]:
    """``(revision, generation)``: the session-list counter and ``state.db``'s schema cookie, read in one snapshot (a
    restored or rebuilt file changes the cookie even when its counter ties); a read connection not lent within
    ``busy_timeout_s`` raises the lock error (``StoreContention`` once translated)."""
    with holder.read(snapshot=True, patience_s=busy_timeout_s) as conn:
        revision = int(conn.execute(_REVISION).fetchone()[0])
        cookie = int(conn.execute("PRAGMA main.schema_version").fetchone()[0])
    return revision, cookie


def _fingerprints(conn: Any, ids: list[str]) -> dict[str, SessionFingerprint]:
    """The fingerprints of the sessions ``ids`` names that exist, over the ``SESSION_PROJECTION_FIELDS`` values each
    session's record serves (the session row a listing reads, counts from the rollup)."""
    rows = read_rows(conn, ids, texts=False)
    counts = live_counts(conn, rows)
    values = []
    for row in rows:
        record = build_record(row, resolve_pin=False, known=counts.get(row["id"]), digests=listed_digests(row))
        cells = record.as_session_row()
        values.append((*(cells[field] for field in SESSION_PROJECTION_FIELDS), record.branched_from is not None))
    return session_fingerprints(values, SESSION_PROJECTION_FIELDS, branch_idx=len(SESSION_PROJECTION_FIELDS))


def session_change_window(holder: Any, *, max_rows: int, named_ids: Iterable[str], max_outside: int,
                          busy_timeout_s: float) -> SessionChangeWindow:
    """What the change watcher diffs, in one snapshot (main 2bc632ed552, 017e6b9d58a, 6f223058af7): every session's
    fingerprint, or past ``max_rows`` the newest ``max_rows`` by activity then start, with the named sessions outside
    them (None past ``max_outside``). The store keeps no change journal, so ``revision`` and ``touched`` are None."""
    if max_rows < 0 or max_outside < 0:
        raise ValueError("max_rows and max_outside must be non-negative")
    with holder.read(snapshot=True, patience_s=busy_timeout_s) as conn:
        if conn.execute(_WINDOW_OVERFLOWS, (max_rows,)).fetchone() is None:
            ids = [row[0] for row in conn.execute(_WINDOW_ALL)]
            return SessionChangeWindow(_fingerprints(conn, ids), {}, False)
        rows = _fingerprints(conn, [row[0] for row in conn.execute(_WINDOW_NEWEST, (max_rows,))])
        missing = sorted({sid for sid in named_ids if sid and sid not in rows})
        if len(missing) > max_outside:
            return SessionChangeWindow(rows, None, True)
        return SessionChangeWindow(rows, _fingerprints(conn, missing), True)


def session_projection_digest(holder: Any, *, busy_timeout_s: float = 0.05) -> Optional[tuple[tuple[str, ...], bytes]]:
    """The ``SESSION_PROJECTION_FIELDS`` the store serves and a 16-byte digest over every session ordered by id, read in
    one snapshot; a read connection not lent within ``busy_timeout_s`` raises the lock error (``StoreContention`` once
    translated)."""
    digest = hashlib.blake2b(digest_size=16)
    with holder.read(snapshot=True, patience_s=busy_timeout_s) as conn:
        # A store's digest stays the one it had before folded segments were removed: each session row keeps a NULL
        # where its link's segment parent was read, and the separator of the (always empty) segment pass stays.
        for statement in (_SESSIONS, None, _MARKS):
            for row in conn.execute(statement) if statement else ():
                digest.update(repr(tuple(row)).encode("utf-8", "backslashreplace"))
                digest.update(b"\0")
            digest.update(b"\1")
    return SESSION_PROJECTION_FIELDS, digest.digest()
