"""``HostedRoomPolicyRepository`` on sqlite-v2: the bounded room policy checkpoint in the hosted-room tables of either
file.

The append-only room log stays the source of truth; the checkpoint materializes only what the next active discussion
needs, by durable cursor. ``snapshot`` runs a fixed sequence: the cursor write, the cursor bound read, then per log
page one read of the page and one write applying it, then the snapshot read. The first checkpoint verb on a file in a
process records the caller's active-event budget as the file's replay capacity in its own transaction, again when a
larger budget arrives; the capacity never shrinks. Replay pages after the first wait the maintenance gap.
"""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable

from persistence import JsonValue
from persistence.gateway.hosted_rooms import HostedPlacement, PolicyProjectionError, PolicySnapshot, RoomNotFoundError
from session_rules.hosted_rooms import MAX_LOG_LIMIT, compact_json
from session_rules.hosted_tasks import seen_through, validate_task_input

from .. import sql_registry
from .._backend import SQLiteV2Store, register_repository, translated
from ._hosted_common import (
    EVENT_COLUMNS, MAINTENANCE_GAP_S, ROOM_DELETE, ROOM_EXISTS, SELECT_EVENT, SELECT_EVENT_AT, event_from_row,
    fenced_update,
)
from ._hosted_store import HostedConnection, HostedFiles
from .hosted_rooms import read_events_page

__all__ = ["SQLiteV2HostedRoomPolicyRepository"]

# The projection bounds; a caller's active-event budget can raise the first, never lower it.
MAX_ACTIVE_POLICY_EVENTS = 64
# ``turn.deferred`` receipts come from explicit user retries, not from the configured reply budget, so they are
# bounded on their own: sizing the reply budget exactly must leave room.
MAX_ACTIVE_RETRY_RECEIPTS = 64
MAX_THREAD_TRANSCRIPT_EVENTS = 24
_TRANSCRIPT_SCHEMA_VERSION = 5  # 5: rebuild threads an old settle closed under a newer message
_TERMINAL_KINDS = frozenset({"turn.settled", "turn.failed", "turn.cancelled", "turn.deferred"})
# What a Continue restores into a reopened discussion's active projection (the cap's activity is not one).
_REOPENED_KINDS = (*sorted(_TERMINAL_KINDS), "message.member", "room.assignment", "room.routed", "room.continued")

_THREAD_BOUND = "bounded by one thread's transcript: at most MAX_THREAD_TRANSCRIPT_EVENTS messages and their settles"


def _q(name: str, cls: str, sql: str, **bound: str) -> str:
    return sql_registry.declare(f"hosted.policy.{name}", cls, sql, **bound)


_CAPACITY = _q("capacity.record", "maintenance", """INSERT INTO hosted_room_policy_capacity(singleton,
    max_active_events) VALUES (1, ?) ON CONFLICT(singleton) DO UPDATE SET
    max_active_events=MAX(max_active_events, excluded.max_active_events)""")
_CAPACITY_READ = _q("capacity", "hot read",
                    "SELECT max_active_events FROM hosted_room_policy_capacity WHERE singleton=1")
_DELETE_ACTIVE_EVENTS = _q("active.delete", "hot write",
                           "DELETE FROM hosted_room_policy_events WHERE room_id=? AND discussion_event_id=?")
# The transcript's references are materialized first, so each one seeks its event by key (never a walk of the log).
_TRANSCRIPT_EVENTS = _q("transcript.events", "hot read", f"""WITH transcript_events(seq) AS MATERIALIZED (
        SELECT seq FROM hosted_room_policy_transcript WHERE room_id=? AND thread_id=?
        UNION ALL
        SELECT settled_seq FROM hosted_room_policy_transcript
         WHERE room_id=? AND thread_id=? AND settled_seq IS NOT NULL)
    SELECT {", ".join("events." + column for column in EVENT_COLUMNS.split(", "))}
    FROM transcript_events
    CROSS JOIN hosted_room_events AS events ON events.room_id=? AND events.seq=transcript_events.seq
    ORDER BY events.seq LIMIT ? + 0""", reason=_THREAD_BOUND,
                        expect="SEARCH events USING INDEX sqlite_autoindex_hosted_room_events_1 (room_id=? AND seq=?)")
_ACTIVE_EVENTS = _q("active.events", "hot read", """SELECT event_json FROM hosted_room_policy_events
    WHERE room_id=? AND discussion_event_id=?
      AND (json_extract(event_json, '$.kind') = 'turn.deferred') = ?
    ORDER BY seq LIMIT ? + 0""")
_SOURCE_USERS = _q("source_users", "hot read", f"""SELECT {EVENT_COLUMNS} FROM hosted_room_events
    INDEXED BY sqlite_autoindex_hosted_room_events_2
    WHERE room_id=? AND event_id IN (SELECT value FROM json_each(?)) AND kind='message.user'
      AND json_extract(payload_json, '$.thread_id')=?""",
                   reason="the event ids the retained settlements of one thread name, each a key seek",
                   expect="SEARCH hosted_room_events USING INDEX sqlite_autoindex_hosted_room_events_2 (room_id=? AND "
                          "event_id=?)")
_EVENTS_AT = _q("events_at", "hot read", f"""SELECT {EVENT_COLUMNS} FROM hosted_room_events
    WHERE room_id=? AND seq IN (SELECT value FROM json_each(?)) ORDER BY seq""",
                reason="the sequences a task admitted as its input, each a key seek",
                expect="SEARCH hosted_room_events USING INDEX sqlite_autoindex_hosted_room_events_1 (room_id=? AND "
                       "seq=?)")
_STORE_ACTIVE = _q("active.store", "hot write", """INSERT OR IGNORE INTO hosted_room_policy_events(
    room_id, thread_id, discussion_event_id, seq, event_json) VALUES (?, ?, ?, ?, ?)""")
_STORE_TRANSCRIPT = _q("transcript.store", "hot write", """INSERT INTO hosted_room_policy_transcript(
    room_id, thread_id, seq, kind, settled_seq) VALUES (?, ?, ?, ?, ?)
    ON CONFLICT(room_id, thread_id, seq) DO UPDATE SET
        settled_seq=COALESCE(excluded.settled_seq, hosted_room_policy_transcript.settled_seq)""")
_TRANSCRIPT_CUTOFF = _q("transcript.cutoff", "hot read", """SELECT seq FROM hosted_room_policy_transcript
    WHERE room_id=? AND thread_id=? AND kind IN ('message.user', 'message.member')
    ORDER BY seq DESC LIMIT 1 OFFSET ? + 0""")
_TRANSCRIPT_TRIM = _q("transcript.trim", "hot write",
                      "DELETE FROM hosted_room_policy_transcript WHERE room_id=? AND thread_id=? AND seq<?")
_ROSTER_CHANGES = _q("rosters", "hot read", """SELECT seq, payload_json FROM hosted_room_events
    WHERE room_id=? AND kind='room.members_changed' AND seq>? ORDER BY seq""")
_OPEN_THREAD = _q("thread.open", "hot write", """INSERT INTO hosted_room_policy_threads(
    room_id, thread_id, discussion_event_id, latest_user_seq, completed) VALUES (?, ?, ?, ?, 0)
    ON CONFLICT(room_id, thread_id) DO UPDATE SET
        discussion_event_id=excluded.discussion_event_id, latest_user_seq=excluded.latest_user_seq, completed=0""")
_DISCUSSION_ACTIVE = _q("active.exists", "hot read",
                        "SELECT 1 FROM hosted_room_policy_events WHERE room_id=? AND discussion_event_id=? LIMIT 1")
_PUBLISH = _q("publication.store", "hot write", """INSERT OR IGNORE INTO hosted_room_policy_publications(
    room_id, task_id, kind, execution_generation, seq) VALUES (?, ?, ?, ?, ?)""")
_WATERMARK = _q("watermark.store", "hot write", """INSERT INTO hosted_room_policy_watermarks(
    room_id, thread_id, member_id, seen_through_seq) VALUES (?, ?, ?, ?)
    ON CONFLICT(room_id, thread_id, member_id) DO UPDATE SET
        seen_through_seq=MAX(hosted_room_policy_watermarks.seen_through_seq, excluded.seen_through_seq)""")
_CLOSE_THREAD = _q("thread.close", "hot write",
                   "DELETE FROM hosted_room_policy_threads WHERE room_id=? AND thread_id=? AND discussion_event_id=?")
_NEWER_USER = _q("newer_user", "hot read", """SELECT 1 FROM hosted_room_events
    WHERE room_id=? AND seq>? AND seq<=? AND kind='message.user' AND json_extract(payload_json, '$.thread_id')=?
    LIMIT 1""", reason="bounded by the room log between the source message and its Continue",
                 expect="SEARCH hosted_room_events")
_REOPENED = _q("reopened", "hot read", f"""SELECT {EVENT_COLUMNS} FROM hosted_room_events
    WHERE room_id=? AND seq>? AND seq<=? AND kind IN ({",".join("?" * len(_REOPENED_KINDS))})
      AND json_extract(payload_json, '$.discussion_event_id')=? ORDER BY seq""",
               reason="bounded by the room log between the source message and its Continue",
               expect="SEARCH hosted_room_events")
_STOP = _q("stop", "hot write", """UPDATE hosted_room_policy_cursors
    SET stopped_through_seq=MAX(stopped_through_seq, ?) WHERE room_id=?""")
_CURSOR_INIT = _q("cursor.init", "hot write", """INSERT OR IGNORE INTO hosted_room_policy_cursors(
    room_id, through_seq, stopped_through_seq, updated_at) VALUES (?, 0, 0, 0)""")
_CURSOR_THROUGH = _q("cursor.through", "hot read",
                     "SELECT through_seq FROM hosted_room_policy_cursors WHERE room_id=?")
_CURSOR_READ = _q("cursor.read", "hot read",
                  "SELECT through_seq, stopped_through_seq FROM hosted_room_policy_cursors WHERE room_id=?")
_CURSOR_RESET = _q("cursor.reset", "hot write",
                   "UPDATE hosted_room_policy_cursors SET through_seq=0, stopped_through_seq=0 WHERE room_id=?")
_CURSOR_ADVANCE = _q("cursor.advance", "hot write",
                     "UPDATE hosted_room_policy_cursors SET through_seq=?, updated_at=? WHERE room_id=?")
_TRANSCRIPT_VERSION = _q("transcript.version", "hot read",
                         "SELECT schema_version FROM hosted_room_policy_transcript_state WHERE room_id=?")
# The sync's read-first check, one statement: whether the room exists, its cursor (NULL before the first sync) and the
# transcript schema version (NULL before the first sync).
_SYNC_STATE = _q("sync.state", "hot read", """SELECT EXISTS (SELECT 1 FROM hosted_rooms WHERE room_id=?1),
    (SELECT through_seq FROM hosted_room_policy_cursors WHERE room_id=?1),
    (SELECT schema_version FROM hosted_room_policy_transcript_state WHERE room_id=?1)""")
_TRANSCRIPT_STAMP = _q("transcript.stamp", "hot write", """INSERT INTO hosted_room_policy_transcript_state(
    room_id, schema_version) VALUES (?, ?)
    ON CONFLICT(room_id) DO UPDATE SET schema_version=excluded.schema_version""")
# The derived history a transcript schema change rebuilds by replay; the room log and admissions stay.
_REBUILD = tuple(ROOM_DELETE[table] for table in (
    "hosted_room_policy_events", "hosted_room_policy_threads", "hosted_room_policy_watermarks",
    "hosted_room_policy_transcript"))
_ROOM_NEXT_SEQ = _q("room.next_seq", "hot read", "SELECT next_seq FROM hosted_rooms WHERE room_id=?")
_OLDEST_THREAD = _q("thread.oldest", "hot read", """SELECT thread_id, discussion_event_id
    FROM hosted_room_policy_threads WHERE room_id=? AND completed=0 AND latest_user_seq>?
    ORDER BY latest_user_seq, thread_id LIMIT 1""")
_WATERMARKS = _q("watermarks", "hot read", """SELECT member_id, seen_through_seq FROM hosted_room_policy_watermarks
    WHERE room_id=? AND thread_id=?""")
_PUBLISHED_DEFERRED = _q("published.deferred", "hot read", """SELECT 1 FROM hosted_room_policy_publications
    WHERE room_id=? AND task_id=? AND kind=? AND execution_generation=?""")
_PUBLISHED_TERMINAL = _q("published.terminal", "hot read", """SELECT 1 FROM hosted_room_policy_publications
    WHERE room_id=? AND task_id=? AND kind IN ('turn.settled', 'turn.failed', 'turn.cancelled')""")
_TASK_EVENTS = _q("task_events", "hot read", f"""SELECT {EVENT_COLUMNS} FROM hosted_room_events
    WHERE room_id=? AND event_id IN (?, ?) ORDER BY seq""",
                  reason="at most the two events a task publishes (its message and its terminal), by event id",
                  expect="SEARCH hosted_room_events USING INDEX sqlite_autoindex_hosted_room_events_2 (room_id=? AND "
                         "event_id=?)")
_LATEST_USER = _q("latest_user", "hot read", f"""SELECT {EVENT_COLUMNS} FROM hosted_room_events
    WHERE room_id=? AND kind='message.user' AND json_extract(payload_json, '$.thread_id')=?
      AND seq>=? ORDER BY seq DESC LIMIT ? + 0""")
_COMPLETED = _q("completed", "maintenance",
                "SELECT discussion_event_id FROM hosted_room_policy_threads WHERE room_id=? AND completed=1")
_DROP_COMPLETED = _q("completed.drop", "maintenance",
                     "DELETE FROM hosted_room_policy_threads WHERE room_id=? AND completed=1")

# Identities of the files whose replay capacity this process recorded, with each file's capacity.
_PREPARED: dict[tuple[str, int, int] | None, int] = {}
_PREPARED_LOCK = threading.Lock()


def _file_identity(path: Path) -> tuple[str, int, int] | None:
    """Identity of the database file, so a recreated file records its capacity again; None while it is absent."""
    try:
        info = path.stat()
    except OSError:
        return None
    return str(path.resolve()), info.st_dev, info.st_ino


def _record_capacity(conn: HostedConnection, capacity: int) -> int:
    """Record ``capacity`` unless the file holds a larger one; return the file's replay capacity."""
    conn.execute(_CAPACITY, (capacity,))
    return int(conn.execute(_CAPACITY_READ).fetchone()[0])


def _text(mapping: Mapping[str, Any], key: str) -> str:
    return str(mapping.get(key) or "")


def _require_room(conn: HostedConnection, room_id: str) -> None:
    if conn.execute(ROOM_EXISTS, (room_id,)).fetchone() is None:
        raise RoomNotFoundError("hosted room not found")


def _settled_message(conn: HostedConnection, room_id: str, discussion_event_id: str,
                     message_event_id: Any) -> dict[str, Any] | None:
    """The committed message even after its active discussion was compacted."""
    row = conn.execute(SELECT_EVENT, (room_id, message_event_id)).fetchone()
    if row is None:
        return None
    event = event_from_row(row)
    if event["kind"] != "message.member" or _text(event["payload"], "discussion_event_id") != discussion_event_id:
        return None
    return event


def _settled_source_users(conn: HostedConnection, *, room_id: str, thread_id: str,
                          events: Mapping[int, Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The canonical user sources the retained non-pass settlements need, in one read."""
    source_ids = {_text(event["payload"], "discussion_event_id") for event in events.values()
                  if event["kind"] == "turn.settled" and not event["payload"].get("passed")}
    source_ids.difference_update(_text(event, "event_id") for event in events.values())
    if not source_ids:
        return []
    rows = conn.execute(_SOURCE_USERS, (room_id, json.dumps(sorted(source_ids)), thread_id)).fetchall()
    return [event_from_row(row) for row in rows]


def _store_active_event(conn: HostedConnection, *, event: Mapping[str, Any], thread_id: str,
                        discussion_event_id: str) -> None:
    conn.execute(_STORE_ACTIVE, (event["room_id"], thread_id, discussion_event_id, int(event["seq"]),
                                 compact_json(dict(event))))


def _store_transcript_event(conn: HostedConnection, *, event: Mapping[str, Any], thread_id: str,
                            settled_seq: int | None = None) -> None:
    conn.execute(_STORE_TRANSCRIPT, (event["room_id"], thread_id, int(event["seq"]), str(event["kind"]), settled_seq))
    if event["kind"] in {"message.user", "message.member"}:
        cutoff = conn.execute(_TRANSCRIPT_CUTOFF, (event["room_id"], thread_id,
                                                   MAX_THREAD_TRANSCRIPT_EVENTS - 1)).fetchone()
        if cutoff is not None:
            conn.execute(_TRANSCRIPT_TRIM, (event["room_id"], thread_id, int(cutoff["seq"])))


def _with_historical_rosters(conn: HostedConnection, room_id: str,
                             events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Give policy replay the roster each event was written under; wire events stay unchanged."""
    if not events:
        return events
    changes = iter(conn.execute(_ROSTER_CHANGES, (room_id, events[0]["seq"])).fetchall())
    change = next(changes, None)
    previous = json.loads(change["payload_json"])["previous_members"] if change is not None else None
    result = []
    for event in events:
        while change is not None and change["seq"] <= event["seq"]:
            change = next(changes, None)
            previous = json.loads(change["payload_json"])["previous_members"] if change is not None else None
        result.append({**event, "_historical_members": previous} if previous is not None else event)
    return result


def _discussion_events(conn: HostedConnection, *, room_id: str, thread_id: str, discussion_event_id: str,
                       bound_error: str, max_active_events: int) -> list[dict[str, Any]]:
    """Merge the thread transcript with the active projection, ordered by seq."""
    active_rows = []
    for receipts, bound in ((0, max_active_events), (1, MAX_ACTIVE_RETRY_RECEIPTS)):
        rows = conn.execute(_ACTIVE_EVENTS, (room_id, discussion_event_id, receipts, bound + 1)).fetchall()
        if len(rows) > bound:
            raise PolicyProjectionError(bound_error)
        active_rows.extend(rows)
    # LIMIT also reads one overflow sentinel; keep its parameter inside SQLite's integer range.
    max_transcript_events = min(
        2**63 - 2, MAX_THREAD_TRANSCRIPT_EVENTS * (max_active_events + MAX_ACTIVE_RETRY_RECEIPTS + 2))
    rows = conn.execute(_TRANSCRIPT_EVENTS, (room_id, thread_id, room_id, thread_id, room_id,
                                             max_transcript_events + 1)).fetchall()
    if len(rows) > max_transcript_events:
        raise PolicyProjectionError("thread policy transcript exceeded its bound")
    events_by_seq = {
        int(event["seq"]): event
        for event in (*map(event_from_row, rows), *(json.loads(row["event_json"]) for row in active_rows))}
    for event in _settled_source_users(conn, room_id=room_id, thread_id=thread_id, events=events_by_seq):
        events_by_seq[int(event["seq"])] = event
    return _with_historical_rosters(conn, room_id, [events_by_seq[seq] for seq in sorted(events_by_seq)])


# -- per-kind projection handlers (dispatched by _apply_event) -----------

def _apply_user_message(conn: HostedConnection, event: Mapping[str, Any], payload: Mapping[str, Any]) -> None:
    thread_id, event_id = _text(payload, "thread_id"), _text(event, "event_id")
    if not thread_id or not event_id:
        return
    conn.execute(_OPEN_THREAD, (str(event["room_id"]), thread_id, event_id, int(event["seq"])))
    _store_active_event(conn, event=event, thread_id=thread_id, discussion_event_id=event_id)
    _store_transcript_event(conn, event=event, thread_id=thread_id)


def _apply_discussion_event(conn: HostedConnection, event: Mapping[str, Any], payload: Mapping[str, Any]) -> None:
    """Index member messages and terminal turn outcomes of a known discussion."""
    room_id, seq, kind = str(event["room_id"]), int(event["seq"]), _text(event, "kind")
    thread_id, discussion_event_id = _text(payload, "thread_id"), _text(payload, "discussion_event_id")
    if conn.execute(_DISCUSSION_ACTIVE, (room_id, discussion_event_id)).fetchone() is not None:
        _store_active_event(conn, event=event, thread_id=thread_id, discussion_event_id=discussion_event_id)
    # Late outcomes still need publication receipts and transcript commits, but must not resurrect a completed
    # discussion's active projection.
    if kind not in _TERMINAL_KINDS:
        return
    task_id = _text(payload, "task_id")
    execution_generation = int(payload.get("execution_generation") or 0) if kind == "turn.deferred" else 0
    if task_id:
        conn.execute(_PUBLISH, (room_id, task_id, kind, execution_generation, seq))
    member_id = _text(payload, "member_id")
    seen_through_seq = seen_through(str(kind), payload)
    if kind == "turn.settled" and payload.get("message_event_id"):
        committed = _settled_message(conn, room_id, discussion_event_id, payload["message_event_id"])
        if committed is not None:
            seen_through_seq = max(seen_through_seq, int(committed["seq"]))
            _store_transcript_event(conn, event=committed, thread_id=thread_id, settled_seq=seq)
    else:
        # Non-visible receipts still supply historical reconstruction watermarks.
        _store_transcript_event(conn, event=event, thread_id=thread_id)
    if member_id and seen_through_seq > 0:
        conn.execute(_WATERMARK, (room_id, thread_id, member_id, seen_through_seq))


def _apply_room_activity(conn: HostedConnection, event: Mapping[str, Any], payload: Mapping[str, Any]) -> None:
    room_id, thread_id = str(event["room_id"]), _text(payload, "thread_id")
    discussion_event_id = _text(payload, "discussion_event_id")
    conn.execute(_DELETE_ACTIVE_EVENTS, (room_id, discussion_event_id))
    # A newer message on this thread may already have reopened it under its own discussion: the old discussion's
    # completion (planned before that message) must not close the new one.
    conn.execute(_CLOSE_THREAD, (room_id, thread_id, discussion_event_id))


def _apply_continued(conn: HostedConnection, event: Mapping[str, Any], payload: Mapping[str, Any]) -> None:
    """Continue reopens a discussion its cap completed: restore its thread row and active projection from the room
    log (the cap's ``room.activity`` dropped both)."""
    room_id, discussion_event_id = str(event["room_id"]), _text(payload, "discussion_event_id")
    source = conn.execute(SELECT_EVENT, (room_id, discussion_event_id)).fetchone()
    if source is None or source["kind"] != "message.user":
        return
    source_event = event_from_row(source)
    thread_id = _text(source_event["payload"], "thread_id")
    # A Continue an older build wrote after a newer message on the thread must not hand the thread back: the newer
    # discussion owns it.
    if conn.execute(_NEWER_USER, (room_id, int(source_event["seq"]), int(event["seq"]), thread_id)).fetchone():
        return
    conn.execute(_OPEN_THREAD, (room_id, thread_id, discussion_event_id, int(source_event["seq"])))
    _store_active_event(conn, event=source_event, thread_id=thread_id, discussion_event_id=discussion_event_id)
    for row in conn.execute(_REOPENED, (room_id, int(source_event["seq"]), int(event["seq"]), *_REOPENED_KINDS,
                                        discussion_event_id)).fetchall():
        _store_active_event(conn, event=event_from_row(row), thread_id=thread_id,
                            discussion_event_id=discussion_event_id)


def _apply_stop_requested(conn: HostedConnection, event: Mapping[str, Any], payload: Mapping[str, Any]) -> None:
    conn.execute(_STOP, (int(event["seq"]), str(event["room_id"])))


_APPLY_BY_KIND: dict[str, Callable[..., None]] = {
    "message.user": _apply_user_message, "message.member": _apply_discussion_event,
    **dict.fromkeys(_TERMINAL_KINDS, _apply_discussion_event), "room.activity": _apply_room_activity,
    # The lead's assignment joins its discussion's projection so the planner sees who takes round 0.
    "room.assignment": _apply_discussion_event,
    "room.routed": _apply_discussion_event, "room.continued": _apply_continued,
    "room.stop_requested": _apply_stop_requested}


def _apply_event(conn: HostedConnection, event: Mapping[str, Any]) -> None:
    handler = _APPLY_BY_KIND.get(_text(event, "kind"))
    if handler is not None:
        payload = event.get("payload")
        handler(conn, event, payload if isinstance(payload, Mapping) else {})


def _ensure_cursor_and_transcript(conn: HostedConnection, room_id: str) -> int:
    """Create the cursor and migrate derived policy caches by bounded replay."""
    _require_room(conn, room_id)
    conn.execute(_CURSOR_INIT, (room_id,))
    cursor = int(conn.execute(_CURSOR_THROUGH, (room_id,)).fetchone()["through_seq"])
    transcript_state = conn.execute(_TRANSCRIPT_VERSION, (room_id,)).fetchone()
    if transcript_state is None or int(transcript_state["schema_version"]) < _TRANSCRIPT_SCHEMA_VERSION:
        # Rebuild derived history without rewriting admissions or the room log.
        for statement in _REBUILD:
            conn.execute(statement, (room_id,))
        conn.execute(_CURSOR_RESET, (room_id,))
        cursor = 0
        conn.execute(_TRANSCRIPT_STAMP, (room_id, _TRANSCRIPT_SCHEMA_VERSION))
    return cursor


def _published_task_events(conn: HostedConnection, *, room_id: str, task_id: str | None) -> list[dict[str, Any]]:
    """The message and terminal events published for ``task_id``; refuses one whose payload names another task."""
    if not task_id:
        return []
    digest = task_id.removeprefix("dtask:")
    events = [event_from_row(row) for row in conn.execute(
        _TASK_EVENTS, (room_id, f"dmessage:{digest}", f"dterminal:{digest}")).fetchall()]
    if any(event["payload"].get("task_id") != task_id for event in events):
        raise PolicyProjectionError("published task receipt identity changed")
    return events


class SQLiteV2HostedRoomPolicyRepository:
    """The room policy checkpoint on either hosted-room file."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._files = HostedFiles(store)

    def _prepare(self, placement: HostedPlacement, max_active_events: int) -> int:
        """Check the budget, then record its capacity once per file per process, again when a larger budget
        arrives; return the file's replay capacity as read then."""
        if isinstance(max_active_events, bool) or not isinstance(max_active_events, int) or max_active_events < 1:
            raise ValueError("max_active_events must be a positive integer")
        # LIMIT also reads one overflow sentinel; keep its parameter inside SQLite's integer range.
        budget = min(2**63 - 2, max(MAX_ACTIVE_POLICY_EVENTS, max_active_events))
        path = self._files.path(placement)
        with _PREPARED_LOCK:
            capacity = _PREPARED.get(_file_identity(path))
            if capacity is None or capacity < budget:
                capacity = self._files.write(placement, lambda conn: _record_capacity(conn, budget), immediate=False)
                _PREPARED[_file_identity(path)] = capacity
            return capacity

    def _current_cursor(self, placement: HostedPlacement, room_id: str) -> int | None:
        """The room's cursor when it exists over a current transcript, read without a write transaction; None when
        the cursor or the transcript migration is still to be written. A missing room is refused here."""
        exists, through, version = self._files.read(
            placement, lambda conn: tuple(conn.execute(_SYNC_STATE, (room_id,)).fetchone()), snapshot=False)
        if not exists:
            raise RoomNotFoundError("hosted room not found")
        if through is None or version is None or int(version) < _TRANSCRIPT_SCHEMA_VERSION:
            return None
        return int(through)

    def _sync(self, placement: HostedPlacement, *, room_id: str, latest_seq: int) -> int:
        """Materialize each unseen event exactly once by durable cursor."""
        cursor = self._current_cursor(placement, room_id)
        if cursor is None:
            cursor = self._files.write(placement, lambda conn: _ensure_cursor_and_transcript(conn, room_id))
        if cursor > latest_seq:
            def bound(conn: HostedConnection) -> None:
                room = conn.execute(_ROOM_NEXT_SEQ, (room_id,)).fetchone()
                if room is None:
                    raise RoomNotFoundError("hosted room not found")
                if cursor >= int(room["next_seq"]):
                    raise PolicyProjectionError("room policy cursor is ahead of the durable log")
            self._files.read(placement, bound, snapshot=False)
        replayed = False
        while cursor < latest_seq:
            if replayed:
                time.sleep(MAINTENANCE_GAP_S)
            replayed = True
            page = self._files.read(placement, lambda conn: read_events_page(
                conn, room_id=room_id, since_seq=cursor, limit=MAX_LOG_LIMIT))
            rows = [event for event in page.get("events", []) if isinstance(event, Mapping)]
            next_cursor = int(page.get("cursor") or cursor)
            if not rows or next_cursor <= cursor:
                raise PolicyProjectionError("hosted room policy cursor did not advance")

            def apply(conn: HostedConnection) -> int | None:
                _require_room(conn, room_id)
                current = conn.execute(_CURSOR_THROUGH, (room_id,)).fetchone()
                if current is None:
                    raise PolicyProjectionError("room policy cursor disappeared during replay")
                if int(current["through_seq"]) != cursor:
                    # Another worker applied the page: reload before any projection effects.
                    return int(current["through_seq"])
                for event in rows:
                    _apply_event(conn, event)
                fenced_update(conn, _CURSOR_ADVANCE, (next_cursor, float(rows[-1].get("created_at") or 0), room_id),
                              PolicyProjectionError("room policy cursor disappeared during replay"))
                return None
            moved = self._files.write(placement, apply)
            cursor = next_cursor if moved is None else moved
        return cursor

    def snapshot(self, *, placement: HostedPlacement, room_id: str, latest_seq: int,
                 max_active_events: int = MAX_ACTIVE_POLICY_EVENTS) -> PolicySnapshot:
        """Return only the oldest active discussion and its watermark set."""
        def read(conn: HostedConnection) -> PolicySnapshot:
            cursor = conn.execute(_CURSOR_READ, (room_id,)).fetchone()
            if cursor is None:
                raise RoomNotFoundError("hosted room checkpoint not found")
            through_seq = int(cursor["through_seq"])
            stopped_through_seq = int(cursor["stopped_through_seq"])
            thread = conn.execute(_OLDEST_THREAD, (room_id, stopped_through_seq)).fetchone()
            if thread is None:
                return PolicySnapshot(
                    through_seq=through_seq, stopped_through_seq=stopped_through_seq, events=(), watermarks={})
            thread_id = str(thread["thread_id"])
            events = _discussion_events(
                conn, room_id=room_id, thread_id=thread_id, discussion_event_id=str(thread["discussion_event_id"]),
                bound_error="active room policy projection exceeded its bound", max_active_events=capacity)
            watermark_rows = conn.execute(_WATERMARKS, (room_id, thread_id)).fetchall()
            return PolicySnapshot(
                through_seq=through_seq, stopped_through_seq=stopped_through_seq, events=tuple(events),
                watermarks={(thread_id, str(row["member_id"])): int(row["seen_through_seq"])
                            for row in watermark_rows})
        with translated():
            capacity = self._prepare(placement, max_active_events)
            self._sync(placement, room_id=room_id, latest_seq=latest_seq)
            return self._files.read(placement, read)

    def publication_exists(self, *, placement: HostedPlacement, room_id: str, task_id: str, status: str,
                           execution_generation: int, max_active_events: int = MAX_ACTIVE_POLICY_EVENTS) -> bool:
        """Whether one exact driver outcome is already in the room log."""
        sql, params = ((_PUBLISHED_DEFERRED, (room_id, task_id, f"turn.{status}", execution_generation))
                       if status == "deferred" else (_PUBLISHED_TERMINAL, (room_id, task_id)))
        with translated():
            self._prepare(placement, max_active_events)
            return self._files.read(placement, lambda conn: conn.execute(sql, params).fetchone() is not None,
                                    snapshot=False)

    def events_for_task(self, *, placement: HostedPlacement, room_id: str, source_event_seq: int,
                        input_context: Mapping[str, JsonValue] | None = None, task_id: str | None = None,
                        max_active_events: int = MAX_ACTIVE_POLICY_EVENTS) -> tuple[Mapping[str, JsonValue], ...]:
        """Load one bounded discussion projection for terminal reconstruction."""
        def read(conn: HostedConnection) -> list[dict[str, Any]]:
            published = _published_task_events(conn, room_id=room_id, task_id=task_id)
            if input_context is not None:
                context = validate_task_input(input_context)
                seqs = sorted({source_event_seq, *context["event_seqs"]})
                rows = conn.execute(_EVENTS_AT, (room_id, json.dumps(seqs))).fetchall()
                if len(rows) != len(seqs):
                    raise PolicyProjectionError("admitted task input event is missing")
                events = {int(row["seq"]): event_from_row(row) for row in rows}
                source_event = events[source_event_seq]
                thread_id = _text(source_event["payload"], "thread_id")
                if source_event["kind"] != "message.user" or not thread_id:
                    raise PolicyProjectionError("admitted task source is not a user discussion")
                # Supersession remains authoritative after the display projection compacts.
                for later in conn.execute(_LATEST_USER, (room_id, thread_id, source_event_seq, capacity)):
                    events[int(later["seq"])] = event_from_row(later)
                for event in published:
                    events[int(event["seq"])] = event
                return _with_historical_rosters(conn, room_id, [events[seq] for seq in sorted(events)])
            row = conn.execute(SELECT_EVENT_AT, (room_id, source_event_seq)).fetchone()
            if row is None or row["kind"] != "message.user":
                return published
            source = event_from_row(row)
            events_list = _discussion_events(
                conn, room_id=room_id, thread_id=_text(source["payload"], "thread_id"),
                discussion_event_id=str(source["event_id"]), bound_error="task policy projection exceeded its bound",
                max_active_events=capacity)
            # The source can age out of BOTH bounded projections while a deferred task remains retryable. Its frozen
            # prompt lives in the task.
            by_seq = {event["seq"]: event for event in (*events_list, *published)}
            by_seq[source_event_seq] = source
            return [by_seq[seq] for seq in sorted(by_seq)]
        with translated():
            capacity = self._prepare(placement, max_active_events)
            return tuple(self._files.read(placement, read))

    def compact_completed(self, *, placement: HostedPlacement, room_id: str,
                          max_active_events: int = MAX_ACTIVE_POLICY_EVENTS) -> None:
        """Drop any completed projections left by an interrupted sync."""
        def txn(conn: HostedConnection) -> None:
            for row in conn.execute(_COMPLETED, (room_id,)).fetchall():
                conn.execute(_DELETE_ACTIVE_EVENTS, (room_id, str(row["discussion_event_id"])))
            conn.execute(_DROP_COMPLETED, (room_id,))
        with translated():
            self._prepare(placement, max_active_events)
            self._files.write(placement, txn, immediate=False)


register_repository("hosted_room_policy", SQLiteV2HostedRoomPolicyRepository)
