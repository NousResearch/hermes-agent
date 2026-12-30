"""``HostedRoomRepository`` on sqlite-v2: room owners, transport bindings, member homes and member sessions in the
bound profile's ``state.db``, and the rooms with their event log in the file ``placement`` names, each write one
transaction.

Owners, bindings and member homes are ``state_meta`` keys under main's prefixes, read by key or by key range. A room
member's session is a ``sessions`` row owned by the profile's own principal (the newest session's owner, else the
store's local principal), created via ``bot_room`` with its ``session_origins`` source and hidden in the owner's
``session_views``.

Purging disbanded rooms is maintenance: one room per transaction with a gap between rooms, after the candidates are
read on their own. A write that finds the file's event bytes full rolls back, purges that way, and runs once more.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Collection, Mapping, Sequence
from contextlib import closing
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Callable, TypeVar

from persistence import AuthorityRefusal, JsonValue, PermanentStoreError, SessionId
from persistence.authority.vocabulary import OwnerRule
from persistence.conversation.sessions import TitleConflict, sanitize_title
from persistence.gateway.hosted_rooms import (
    AuthorityConflictError, AuthoritySupersededError, EventConflictError, GroupChatRoom, GroupChatRooms, EventCursorConflictError, HostedMemberGuard, HostedOwnerClaim,
    HostedPlacement, HostedRoomError, HostedRoomRefusal, RoomConflictError, RoomHeldGrantsPendingError,
    RoomHistoryExpiredError, RoomMembershipBusyError, RoomMembershipConflictError, RoomNotFoundError,
)
from session_rules.hosted_rooms import (
    CONTEXT_EVENT_KIND, CONTROL_EVENT_BYTE_RESERVE, CONTROL_EVENT_COUNT_RESERVE, DISBANDED_ROOM_RETENTION_SECONDS,
    IDENTIFIER_RE, MAX_ACTIVE_ROOMS, MAX_DISBANDED_ROOM_TOMBSTONES, MAX_EVENTS_PER_ROOM, MAX_GATEWAY_EVENT_BYTES,
    MAX_LOG_PAGE_BYTES, MAX_ROOM_EVENT_BYTES, _CONTEXT_ACTOR, _CONTROL_EVENT_KINDS, _EMPTY_CONTEXT, _actor_id,
    _actor_json, _claim_payload_json, _control_event, _legacy_members_match, _payload_json, _room_id,
    _system_actor_json, _validate_members, _validate_room_name, check_member_edit, clock as _now, context_from_payload,
    retry_fields, utf8_len, validate_context,
)
from session_rules.legacy_local import same_owner
from .. import sql_registry
from .._backend import SQLiteV2Store, register_repository, translated
from ..housekeeping.projections_maint import bump_session_projection_revision
from ._hosted_common import (
    EVENT_COLUMNS, INSERT_EVENT, INSERT_RETIRED, INSERT_ROW, IS_RETIRED, MAINTENANCE_GAP_S, ROOM_DELETE, ROOM_EXISTS,
    SELECT_EVENT, SELECT_EVENT_AT, check_epoch, event_from_row, fenced_update, retain_message_attachments,
    room_from_row, task_from_row,
)
from ._hosted_schema import HOSTED_PATIENCE_S, TABLE_COLUMNS
from ._hosted_store import HostedConnection, HostedFiles, HostedRow, open_read_only, probe
from .hosted_room_attachments import copy_handoff_blobs

T = TypeVar("T")

__all__ = ["SQLiteV2HostedRoomRepository", "read_events_page"]

# The ``state_meta`` key prefixes of room owners, transport bindings and member homes, as main's gateway writes them.
OWNER_PREFIX = "gateway.hosted.owner.v1:"
TRANSPORT_PREFIX = "gateway.hosted.transport.v1:"
MEMBER_HOMES_PREFIX = "gateway.hosted.member_homes.v1:"

#: The principal owning a member session when the profile has no session yet.
LOCAL_PRINCIPAL = "hermes:local"

_ROOM_SESSION_CONFLICT = "room session identity conflicts with existing data"
_ROOM_TITLE_CONFLICT = (
    "Another group already uses this room title on the target gateway. Rename or migrate that group before retrying.")

_ROOMS_BOUND = "bounded by the file's rooms: MAX_ACTIVE_ROOMS live plus the disbanded tombstones retention keeps"


def _q(name: str, cls: str, sql: str, **bound: str) -> str:
    return sql_registry.declare(f"hosted.rooms.{name}", cls, sql, **bound)


# ------------------------------------------------------------------ statements

_ROOM_COLUMNS = ("room_id, name, members_json, authority_gateway_id, authority_epoch, next_seq, revision,"
                 " created_at, updated_at, disbanded_at")
_ROOM_COLUMNS_WITH_BYTES = ("room_id, name, members_json, authority_gateway_id, authority_epoch, next_seq,"
                            " event_bytes, revision, created_at, updated_at, disbanded_at")
_SELECT_ROOM = _q("select", "hot read", f"SELECT {_ROOM_COLUMNS} FROM hosted_rooms WHERE room_id=?")
_SELECT_ROOM_WITH_BYTES = _q(
    "select_with_bytes", "hot read", f"SELECT {_ROOM_COLUMNS_WITH_BYTES} FROM hosted_rooms WHERE room_id=?")
_SELECT_ROOM_STAR = _q("select_all", "hot read", "SELECT * FROM hosted_rooms WHERE room_id=?")
_SUM_EVENT_BYTES = _q("event_bytes", "hot read", "SELECT COALESCE(SUM(event_bytes), 0) FROM hosted_rooms",
                      reason=_ROOMS_BOUND, expect="SCAN hosted_rooms")
_COUNT_ACTIVE = _q("count_active", "hot read", "SELECT COUNT(*) FROM hosted_rooms WHERE disbanded_at IS NULL",
                   reason=_ROOMS_BOUND, expect="SCAN hosted_rooms")
_INSERT_ROOM = _q("insert", "hot write", f"""INSERT INTO hosted_rooms ({_ROOM_COLUMNS_WITH_BYTES})
                    VALUES (?, ?, ?, ?, 1, 1, 0, 1, ?, ?, NULL)""")
_CREATED_ROOM = _q("created", "hot read", """SELECT room_id, name, members_json, authority_gateway_id,
                    authority_epoch, revision, created_at, updated_at FROM hosted_rooms WHERE room_id=?""")
_APPEND_ROOM = _q("append_room", "hot read", """SELECT next_seq, event_bytes, authority_gateway_id, authority_epoch
            FROM hosted_rooms WHERE room_id=? AND disbanded_at IS NULL""")
_ADVANCE = _q("advance", "hot write", """UPDATE hosted_rooms SET next_seq=?, event_bytes=event_bytes+?, updated_at=?
            WHERE room_id=? AND next_seq=?""")
_ADOPT = _q("adopt", "hot write", """UPDATE hosted_rooms
            SET members_json=?, authority_gateway_id=?, authority_epoch=?,
                next_seq=next_seq+1, revision=revision+1, event_bytes=event_bytes+?, updated_at=?
            WHERE room_id=? AND authority_gateway_id='legacy' AND authority_epoch=? AND next_seq=?
            AND disbanded_at IS NULL""")
_RENAME = _q("rename", "hot write", """UPDATE hosted_rooms
                    SET name=?, next_seq=?, event_bytes=event_bytes+?, revision=revision+1, updated_at=?
                    WHERE room_id=?""")
_SET_MEMBERS = _q("set_members", "hot write",
                  "UPDATE hosted_rooms SET members_json=?, revision=revision+1 WHERE room_id=?")
_FORMER_ROSTERS = _q("former_rosters", "hot read", """SELECT payload_json FROM hosted_room_events
                   WHERE room_id=? AND kind='room.members_changed' ORDER BY seq DESC""")
_LATEST_PAYLOAD = _q("latest_payload", "hot read", """SELECT payload_json FROM hosted_room_events
                   WHERE room_id=? AND kind=+? ORDER BY seq DESC LIMIT 1""")
_LATEST_PAYLOAD_BEFORE = _q("latest_payload_before", "hot read", """SELECT payload_json FROM hosted_room_events
                   WHERE room_id=? AND kind=+? AND seq<? ORDER BY seq DESC LIMIT 1""")
_DISBAND_ROOM = _q("disband_room", "hot read", """SELECT authority_gateway_id, authority_epoch, next_seq,
                    event_bytes, disbanded_at FROM hosted_rooms WHERE room_id=?""")
_RETIRED_AT = _q("retired_at", "hot read", "SELECT retired_at FROM hosted_room_retired_ids WHERE room_id=?")
_HELD_GRANT = _q("held_grant", "hot read", """SELECT 1 FROM hosted_room_owed_revokes
                    WHERE room_id=? AND held=1 AND expires_at>? LIMIT 1""")
_DROP_EXPIRED_HELD = _q("drop_expired_held", "hot write",
                        "DELETE FROM hosted_room_owed_revokes WHERE room_id=? AND held=1 AND expires_at<=?")
_DISBAND = _q("disband", "hot write", """UPDATE hosted_rooms
                    SET disbanded_at=?, updated_at=?, revision=revision+1,
                        next_seq=next_seq+1, event_bytes=event_bytes+?
                    WHERE room_id=? AND disbanded_at IS NULL AND authority_gateway_id=?
                    AND authority_epoch=?""")
_CLAIM_ROUTER = _q("router_claim", "hot write", """INSERT INTO hosted_room_router_claims(room_id,
                   discussion_event_id, owner, expires_at)
                   VALUES (?, ?, ?, ?) ON CONFLICT(room_id, discussion_event_id) DO UPDATE SET
                   owner=excluded.owner, expires_at=excluded.expires_at WHERE expires_at<=?
                   RETURNING owner""")
_RELEASE_ROUTER = _q("router_release", "hot write",
                     "DELETE FROM hosted_room_router_claims WHERE room_id=? AND discussion_event_id=? AND owner=?")
_LIST_ROOMS = _q("list", "user read", f"""SELECT {_ROOM_COLUMNS} FROM hosted_rooms WHERE disbanded_at IS NULL OR ?
                    ORDER BY updated_at DESC, room_id ASC LIMIT ? + 0 OFFSET ? + 0""",
                 reason=_ROOMS_BOUND, expect="SCAN hosted_rooms")
_ROOM_STATE = _q("state", "user read", f"""SELECT {_ROOM_COLUMNS} FROM hosted_rooms WHERE room_id=? AND
                    (disbanded_at IS NULL OR ?)""")
_CLAIM_AUTHORITY = _q("claim_authority", "hot write", """UPDATE hosted_rooms SET authority_gateway_id=?,
                    authority_epoch=authority_epoch+1, next_seq=next_seq+1, event_bytes=event_bytes+?,
                    revision=revision+1, updated_at=? WHERE room_id=? AND disbanded_at IS NULL
                    AND authority_gateway_id=? AND authority_epoch=?""")
# Every room a store drives, with its per-room flags at :since; rooms handed to the gateway are its to count.
_GROUP_CHAT_ROOMS = _q("group_chat_rooms", "user read", """SELECT r.room_id, r.disbanded_at IS NOT NULL,
                    EXISTS (SELECT 1 FROM hosted_room_events e WHERE e.room_id = r.room_id
                            AND e.kind = 'message.user' AND e.created_at >= :since),
                    r.created_at >= :since, EXISTS (SELECT 1 FROM hosted_room_links l WHERE l.room_id = r.room_id)
                    FROM hosted_rooms r WHERE r.authority_gateway_id NOT LIKE '%:gateway-store'""",
                       reason=_ROOMS_BOUND, expect="SCAN r")
_RETIRED_IDS = _q("retired_ids", "user read", "SELECT room_id FROM hosted_room_retired_ids",
                  reason="every retired id is wanted: one row per room ever disbanded, kept for good",
                  expect="SCAN hosted_room_retired_ids")
_ROOM_TABLES = _q("group_chat_tables", "user read", """SELECT name FROM sqlite_master WHERE type='table'
                    AND name IN ('hosted_rooms', 'hosted_room_events', 'hosted_room_links', 'hosted_room_retired_ids')""",
                  reason="admin: the schema table of one file, tens of rows, has no index", expect="SCAN sqlite_master")
_NO_GROUP_CHATS = GroupChatRooms((), frozenset())
_CLAIM_EVENT = _q("claim_event", "user read", f"""SELECT {EVENT_COLUMNS} FROM hosted_room_events WHERE room_id=?
                    AND kind='authority.claimed' AND authority_epoch=? ORDER BY seq DESC LIMIT 1""")
_PAGE_ROOM = _q("page_room", "user read", """SELECT next_seq, authority_gateway_id, authority_epoch FROM hosted_rooms
            WHERE room_id=? AND (disbanded_at IS NULL OR ?)""")
_PAGE = _q("page", "user read", f"""WITH candidates AS (
               SELECT {EVENT_COLUMNS},
                      SUM(
                          LENGTH(CAST(event_id AS BLOB)) +
                          LENGTH(CAST(kind AS BLOB)) +
                          LENGTH(CAST(actor_json AS BLOB)) +
                          LENGTH(CAST(payload_json AS BLOB))
                      ) OVER (ORDER BY seq ASC) AS cumulative_bytes
                 FROM hosted_room_events
                WHERE room_id=? AND seq>?
                ORDER BY seq ASC LIMIT ? + 0
           )
           SELECT {EVENT_COLUMNS}
             FROM candidates
            WHERE cumulative_bytes<=?
            ORDER BY seq ASC""",
           reason="the candidates CTE holds at most the page's LIMIT rows of one room's log, read in seq order",
           expect="SEARCH hosted_room_events USING INDEX sqlite_autoindex_hosted_room_events_1 (room_id=? AND seq>?)")
_PROBE_ROOM = _q("probe", "hot read", "SELECT 1 FROM hosted_rooms WHERE room_id=? AND disbanded_at IS NULL LIMIT 1")

# Retention: the disbanded rooms past retention, beyond the tombstone cap, or oldest first while bytes run over.
# The rooms past retention (none when ``:cutoff`` is NULL) united with those beyond the tombstone cap, ordered by
# room_id (TEXT and the primary key: binary order is Python's ``sorted`` of the ids, and UNION leaves no tie) (V2GC-N4).
_PURGE_DUE = _q("prune.due", "maintenance", """SELECT room_id FROM hosted_rooms
                WHERE disbanded_at IS NOT NULL AND disbanded_at<=:cutoff
                UNION SELECT room_id FROM (SELECT room_id FROM hosted_rooms WHERE disbanded_at IS NOT NULL
                    ORDER BY disbanded_at DESC, room_id ASC LIMIT -1 OFFSET :cap + 0)
                ORDER BY room_id""",
                reason=_ROOMS_BOUND, expect="SCAN hosted_rooms")
_OLDEST = _q("prune.oldest", "maintenance", """SELECT room_id, event_bytes FROM hosted_rooms
                    WHERE disbanded_at IS NOT NULL ORDER BY disbanded_at ASC, room_id ASC""",
             reason=_ROOMS_BOUND, expect="SCAN hosted_rooms")
_IS_DISBANDED = _q("prune.disbanded", "maintenance",
                   "SELECT 1 FROM hosted_rooms WHERE room_id=? AND disbanded_at IS NOT NULL")
_RETIRE_ROOM = _q("prune.retire", "maintenance", """INSERT OR IGNORE INTO hosted_room_retired_ids (room_id, retired_at)
    SELECT room_id, disbanded_at FROM hosted_rooms WHERE room_id=? AND disbanded_at IS NOT NULL""")
# Deleted in this order when a disbanded room's payload is purged, the room row last.
_DEPENDENT_TABLES = (
    "hosted_room_policy_transcript_state", "hosted_room_policy_transcript", "hosted_room_policy_publications",
    "hosted_room_policy_watermarks", "hosted_room_policy_events", "hosted_room_policy_threads",
    "hosted_room_policy_cursors", "hosted_room_driver_tasks", "hosted_room_driver_leases", "hosted_room_remote_runs",
    "hosted_room_links", "hosted_room_peer_reservations", "hosted_room_events")
_PURGE = tuple(ROOM_DELETE[table] for table in (*_DEPENDENT_TABLES, "hosted_rooms"))

# Owners, bindings and member homes on state.db.
_META = _q("meta.get", "hot read", "SELECT value FROM state_meta WHERE key=?")
_META_INSERT = _q("meta.insert", "hot write", "INSERT INTO state_meta(key, value) VALUES (?, ?)")
_META_INSERT_IGNORE = _q("meta.insert_ignore", "hot write", "INSERT OR IGNORE INTO state_meta(key, value) VALUES (?, ?)")
_META_UPSERT = _q("meta.upsert", "hot write", """INSERT INTO state_meta(key, value) VALUES (?, ?)
    ON CONFLICT(key) DO UPDATE SET value=excluded.value""")
_META_DELETE = _q("meta.delete", "hot write", "DELETE FROM state_meta WHERE key=?")
# A key prefix is a range of the unique key index; named, so a small analyzed table never turns it into a scan.
_META_RANGE = _q("meta.range", "hot read",
                 "SELECT key, value FROM state_meta INDEXED BY sqlite_autoindex_state_meta_1 WHERE key>=? AND key<?")
_META_RANGE_DELETE = _q("meta.range_delete", "hot write",
                        "DELETE FROM state_meta INDEXED BY sqlite_autoindex_state_meta_1 WHERE key>=? AND key<?")
_HISTORICAL = _q("historical", "hot read", """SELECT 1 FROM hosted_rooms WHERE room_id=? UNION ALL
    SELECT 1 FROM hosted_room_retired_ids WHERE room_id=?""")
_TASK = _q("task", "hot read", "SELECT * FROM hosted_room_driver_tasks WHERE room_id=? AND task_id=?")
_TASK_GENERATION = _q("task_generation", "hot read", """SELECT status, execution_generation
    FROM hosted_room_driver_tasks WHERE room_id=? AND task_id=?""")

# Member sessions on state.db.
_PROFILE_OWNER = _q("session.profile_owner", "hot read", """SELECT owner_principal_id FROM sessions
    INDEXED BY sessions_created ORDER BY created_at DESC LIMIT 1""",
                    reason="the newest entry of the sessions_created index: a one-row reverse walk",
                    expect="SCAN sessions USING INDEX sessions_created")
_PRINCIPAL = _q("session.principal", "hot write",
                "INSERT INTO principals(id, kind, created_at) VALUES (?, 'system', ?) ON CONFLICT(id) DO NOTHING")
_MEMBER_SESSION = _q("session.get", "hot read", """SELECT s.id, s.title, o.source FROM sessions AS s
    LEFT JOIN session_origins AS o ON o.session_id = s.id WHERE s.id=?""")
_TITLE_TAKEN = _q("session.title_taken", "hot read", "SELECT 1 FROM sessions WHERE title=? AND id!=?")
_INSERT_SESSION = _q("session.insert", "hot write", """INSERT INTO sessions(id, owner_principal_id, created_via,
    created_at, title, title_source) VALUES (?, ?, 'bot_room', ?, ?, 'user')""")
_INSERT_ORIGIN = _q("session.origin", "hot write",
                    "INSERT INTO session_origins(session_id, source, updated_at) VALUES (?, 'bot_room', ?)")
_HIDE = _q("session.hide", "hot write", """INSERT INTO session_views(principal_id, session_id, hidden, updated_at)
    SELECT owner_principal_id, id, 1, ? FROM sessions WHERE id=?
    ON CONFLICT(session_id, principal_id) DO UPDATE SET hidden=1, updated_at=excluded.updated_at""")
_LABEL = _q("session.label", "hot write", "UPDATE sessions SET title=?, title_source='user' WHERE id=?")
_TITLE_HOLDER = _q("session.title_holder", "hot read", "SELECT id FROM sessions WHERE title=? AND id!=?")

# The hand-off: shared-state.db reads, and the copy into state.db.
_FENCED = _q("handoff.fenced", "admin", """SELECT room_id FROM hosted_rooms
    WHERE authority_gateway_id=? AND disbanded_at IS NULL
    AND room_id NOT IN (SELECT room_id FROM hosted_room_gateway_handoffs)""",
             reason=_ROOMS_BOUND, expect="SCAN hosted_rooms")
_RECORD_HANDOFF = _q("handoff.record", "admin",
                     "INSERT OR IGNORE INTO hosted_room_gateway_handoffs (room_id, handed_at) VALUES (?, ?)")
_HANDED = _q("handoff.handed", "admin", "SELECT room_id FROM hosted_rooms WHERE authority_gateway_id=?",
             reason=_ROOMS_BOUND, expect="SCAN hosted_rooms")
_CLAIM_ROOM = _q("handoff.claim_room", "admin", "SELECT authority_epoch, next_seq FROM hosted_rooms WHERE room_id=?")
_CLAIM = _q("handoff.claim", "admin", """UPDATE hosted_rooms SET authority_gateway_id=?, authority_epoch=?,
    next_seq=next_seq+1, revision=revision+1, updated_at=? WHERE room_id=?""")
# The room-scoped tables an import copies, parents first; liveness state (driver leases, router claims) never.
_COPY_TABLES = ("hosted_rooms", *sorted(
    name for name, columns in TABLE_COLUMNS.items()
    if "room_id" in columns and name not in {"hosted_rooms", "hosted_room_driver_leases", "hosted_room_router_claims"}))


def _room_rows_select(table: str) -> str:
    """Every column of ``table``'s rows of one room (a text another statement already declared is reused)."""
    sql = f"SELECT {', '.join(TABLE_COLUMNS[table])} FROM {table} WHERE room_id=?"
    return sql if sql_registry.is_registered(sql) else _q(f"handoff.select.{table}", "admin", sql)


_COPY_SELECT = {table: _room_rows_select(table) for table in _COPY_TABLES}
_TABLES_PRESENT = _q("handoff.tables", "admin", "SELECT name FROM sqlite_master WHERE type='table'",
                     reason="the schema table: one row per declared table, index and trigger",
                     expect="SCAN sqlite_master")


# ------------------------------------------------------------------ rooms and events

def _is_retired(conn: HostedConnection, room_id: str) -> bool:
    return conn.execute(IS_RETIRED, (room_id,)).fetchone() is not None


def _room_row(conn: HostedConnection, sql: str, params: tuple[Any, ...], room_id: str) -> HostedRow:
    """Fetch one room row or raise the precise not-found / history-expired error."""
    row = conn.execute(sql, params).fetchone()
    if row is not None:
        return row
    # A retained disband tombstone still has replayable history; the caller did not opt into disbanded rooms.
    if conn.execute(ROOM_EXISTS, (room_id,)).fetchone() is None and _is_retired(conn, room_id):
        raise RoomHistoryExpiredError("Group Chat history expired; room_id remains permanently retired")
    raise RoomNotFoundError("hosted room not found")


def _require_authority(room: HostedRow, gateway_id: str, epoch: int, message: str) -> None:
    if str(room["authority_gateway_id"]) != gateway_id or int(room["authority_epoch"]) != epoch:
        raise AuthorityConflictError(message)


def _reload(conn: HostedConnection, sql: str, params: tuple[Any, ...], missing: str) -> HostedRow:
    """Re-read a row this transaction just wrote; a miss is an invariant violation."""
    row = conn.execute(sql, params).fetchone()
    if row is None:  # pragma: no cover - guarded by the write above
        raise RuntimeError(missing)
    return row


def _load_event(conn: HostedConnection, room_id: str, event_id: str) -> HostedRow | None:
    return conn.execute(SELECT_EVENT, (room_id, event_id)).fetchone()


def _latest_payload(conn: HostedConnection, room_id: str, kind: str, before_seq: int | None) -> Any:
    """The payload of the room's newest event of ``kind`` (below ``before_seq`` when given), or None."""
    row = (conn.execute(_LATEST_PAYLOAD, (room_id, kind)) if before_seq is None
           else conn.execute(_LATEST_PAYLOAD_BEFORE, (room_id, kind, int(before_seq)))).fetchone()
    return None if row is None else json.loads(row["payload_json"])


def _event_content(row: HostedRow) -> tuple[Any, Any, Any, Any]:
    """The immutable (kind, actor_json, authority_epoch, payload_json) an event id is bound to."""
    return row["kind"], row["actor_json"], row["authority_epoch"], row["payload_json"]


def _gateway_event_bytes(conn: HostedConnection) -> int:
    return int(conn.execute(_SUM_EVENT_BYTES).one()[0])


def _insert_event(conn: HostedConnection, room: HostedRow, room_id: str, seq: int, event_id: str, kind: str,
                  actor_json: str, epoch: int, payload_json: str, now: float, *, allow_control: bool = False) -> int:
    """Capacity-check then insert one event at ``seq``; returns its accounted bytes."""
    event_bytes = _prepare_event(conn, room, event_id, kind, actor_json, payload_json, allow_control=allow_control)
    conn.execute(INSERT_EVENT, (room_id, seq, event_id, kind, actor_json, epoch, payload_json, now))
    return event_bytes


def _append_locked(conn: HostedConnection, *, room_id: str, event_id: str, kind: str, actor: dict[str, Any],
                   actor_json: str, payload_json: str, authority_gateway_id: str, authority_epoch: int,
                   expected_latest_seq: int | None, control_reserve: bool, now: float) -> dict[str, Any]:
    """Append one event in the caller's write: a stored ``event_id`` replays or conflicts, then the room, authority,
    cursor, attachment and capacity checks, the insert and the sequence advance."""
    existing = _load_event(conn, room_id, event_id)
    if existing is not None:
        if _event_content(existing) != (kind, actor_json, authority_epoch, payload_json):
            raise EventConflictError("event_id already exists with different content")
        return event_from_row(existing, idempotent=True)
    room = _room_row(conn, _APPEND_ROOM, (room_id,), room_id)
    _require_authority(room, authority_gateway_id, authority_epoch, "stale hosted room authority")
    seq = int(room["next_seq"])
    if expected_latest_seq is not None and seq - 1 != expected_latest_seq:
        raise EventCursorConflictError("room changed before event publication")
    if kind in {"message.user", "message.member"}:
        retain_message_attachments(conn, room_id=room_id, event_id=event_id,
                                   manifest=json.loads(payload_json).get("attachments", []), now=now)
    event_bytes = _insert_event(
        conn, room, room_id, seq, event_id, kind, actor_json, authority_epoch, payload_json, now,
        allow_control=kind in _CONTROL_EVENT_KINDS or (control_reserve and actor["kind"] == "gateway"))
    fenced_update(conn, _ADVANCE, (seq + 1, event_bytes, now, room_id, seq),
                  RuntimeError("hosted room sequence advance lost its write fence"))
    row = _reload(conn, SELECT_EVENT_AT, (room_id, seq), "appended event could not be reloaded")
    return {**event_from_row(row), "actor": actor}


def _prepare_event(conn: HostedConnection, room: HostedRow, event_id: str, kind: str, actor_json: str,
                   payload_json: str, *, allow_control: bool = False) -> int:
    """Size one pending event and enforce the per-room and file capacity; returns its bytes."""
    additional_bytes = utf8_len(event_id, kind, actor_json, payload_json)
    count_reserve, byte_reserve = (CONTROL_EVENT_COUNT_RESERVE, CONTROL_EVENT_BYTE_RESERVE) if allow_control else (0, 0)
    gateway_byte_limit = MAX_GATEWAY_EVENT_BYTES + byte_reserve
    if int(room["next_seq"]) - 1 >= MAX_EVENTS_PER_ROOM + count_reserve:
        raise HostedRoomError("This Group Chat reached its history limit. Start a new Group Chat to continue.")
    if int(room["event_bytes"]) + additional_bytes > MAX_ROOM_EVENT_BYTES + byte_reserve:
        raise HostedRoomError("This Group Chat reached its storage limit. Start a new Group Chat to continue.")
    if _gateway_event_bytes(conn) + additional_bytes > gateway_byte_limit:
        if not _RECLAIMED.get():
            raise _NeedsRoom(max(0, gateway_byte_limit - additional_bytes))
        raise HostedRoomError("Group Chat storage is full on this host. Delete an old Group Chat and try again.")
    return additional_bytes


class _NeedsRoom(Exception):
    """The file's event bytes are full: purge disbanded rooms down to ``max_bytes``, then run the write once more."""

    def __init__(self, max_bytes: int) -> None:
        super().__init__(max_bytes)
        self.max_bytes = max_bytes


# Set while a write runs again after its purge: a second full file is refused, not purged again.
_RECLAIMED: ContextVar[bool] = ContextVar("hosted_rooms_reclaimed", default=False)


def _purge_candidates(conn: HostedConnection, *, now: float | None,
                      max_gateway_event_bytes: int | None = None) -> list[str]:
    """The disbanded rooms past retention or beyond the tombstone cap, then the oldest while the file's event bytes
    exceed ``max_gateway_event_bytes``."""
    cutoff = None if now is None else now - DISBANDED_ROOM_RETENTION_SECONDS
    due = [str(row[0]) for row in conn.execute(_PURGE_DUE, {"cutoff": cutoff, "cap": MAX_DISBANDED_ROOM_TOMBSTONES})]
    if max_gateway_event_bytes is None:
        return due
    retained_bytes = _gateway_event_bytes(conn)
    if retained_bytes <= max_gateway_event_bytes:
        return due
    candidates = set(due)
    for row in conn.execute(_OLDEST).fetchall():
        candidates.add(str(row["room_id"]))
        retained_bytes -= int(row["event_bytes"])
        if retained_bytes <= max_gateway_event_bytes:
            return sorted(candidates)
    # Purging every disbanded room would not make room for the waiting write: it will be refused, so they stay.
    return due if now is None else sorted(candidates)


def _purge_room(conn: HostedConnection, room_id: str) -> bool:
    """Purge one disbanded room's payload, keeping its id retired; False when it is no longer a disbanded room."""
    if conn.execute(_IS_DISBANDED, (room_id,)).fetchone() is None:
        return False
    conn.execute(_RETIRE_ROOM, (room_id,))
    for statement in _PURGE:
        conn.execute(statement, (room_id,))
    return True


def _adopt_legacy_room(conn: HostedConnection, existing: HostedRow, *, room_id: str, members_json: str,
                       authority_gateway_id: str, now: float) -> dict[str, Any]:
    """Claim a 'legacy'-authority room for a real gateway with a fenced claim event."""
    target_epoch = int(existing["authority_epoch"]) + 1
    seq = int(existing["next_seq"])
    claim_bytes = _insert_event(
        conn, existing, room_id, seq, "system:authority-adopted", "authority.claimed",
        _system_actor_json("authority-control"), target_epoch,
        _claim_payload_json("legacy", authority_gateway_id, target_epoch), now, allow_control=True)
    fenced_update(conn, _ADOPT, (members_json, authority_gateway_id, target_epoch, claim_bytes, now, room_id,
                                 int(existing["authority_epoch"]), seq),
                  AuthorityConflictError("legacy room adoption lost its fence"))
    existing = _reload(conn, _SELECT_ROOM, (room_id,), "adopted room could not be reloaded")
    claim_event = _reload(conn, SELECT_EVENT, (room_id, "system:authority-adopted"),
                          "legacy adoption event could not be reloaded")
    return {**room_from_row(existing, idempotent=True), "adopted": True, "claim_event": event_from_row(claim_event)}


def _disband_replay(conn: HostedConnection, room_id: str, room: HostedRow | None) -> dict[str, Any] | None:
    """Idempotent replay for a retired or already-disbanded room; None when the room is live."""
    if room is None:
        retired = conn.execute(_RETIRED_AT, (room_id,)).fetchone()
        if retired is None:
            raise RoomNotFoundError("hosted room not found")
        return {"room_id": room_id, "disbanded_at": float(retired["retired_at"]), "idempotent": True,
                "history_expired": True}
    if room["disbanded_at"] is None:
        return None
    conn.execute(INSERT_RETIRED, (room_id, float(room["disbanded_at"])))
    event = _load_event(conn, room_id, "system:room-disbanded")
    return {"room_id": room_id, "disbanded_at": float(room["disbanded_at"]), "idempotent": True,
            **({"event": event_from_row(event, idempotent=True)} if event is not None else {})}


def read_events_page(conn: HostedConnection, *, room_id: str, since_seq: int, limit: int,
                     include_disbanded: bool = False) -> dict[str, Any]:
    """A monotonic room-log delta after ``since_seq`` on the caller's connection: the largest prefix whose serialized
    page fits the page budget. The caller validates the arguments first."""
    room = _room_row(conn, _PAGE_ROOM, (room_id, int(include_disbanded)), room_id)
    latest_seq = int(room["next_seq"]) - 1
    authority = {"gateway_id": str(room["authority_gateway_id"]), "epoch": int(room["authority_epoch"])}
    if since_seq > latest_seq:
        raise HostedRoomError("since_seq is ahead of the hosted room log")
    events = [event_from_row(row) for row in conn.execute(_PAGE, (room_id, since_seq, limit, MAX_LOG_PAGE_BYTES))]

    def build_page(page_events: list[dict[str, Any]]) -> dict[str, Any]:
        cursor = page_events[-1]["seq"] if page_events else since_seq
        return {"events": page_events, "cursor": cursor, "latest_seq": latest_seq, "has_more": cursor < latest_seq,
                "authority": authority}

    def fits(page_events: list[dict[str, Any]]) -> bool:
        page_json = json.dumps(build_page(page_events), ensure_ascii=False, separators=(",", ":"))
        return utf8_len(page_json) <= MAX_LOG_PAGE_BYTES

    if events and not fits(events):
        # Binary-search the largest prefix whose serialized page fits the budget.
        low, high = 1, len(events)
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if fits(events[:middle]) else (low, middle - 1)
        events = events[:low]
        if not fits(events):
            raise HostedRoomError("hosted room event exceeds replay page limit")
    return build_page(events)


# ------------------------------------------------------------------ owners, member homes, the member check

def _key_range(prefix: str) -> tuple[str, str]:
    """The ``[low, high)`` key range holding every key that starts with ``prefix`` (BINARY order)."""
    return prefix, prefix[:-1] + chr(ord(prefix[-1]) + 1)


def _claim_owner_locked(conn: HostedConnection, epoch: int, room_id: str, actor: str, rule: OwnerRule | None, *,
                        create: bool) -> None:
    """Check (or, with ``create``, claim) room ownership inside the caller's write on ``state.db``."""
    if (not isinstance(actor, str) or not actor or not isinstance(room_id, str) or len(room_id) > 128
            or not IDENTIFIER_RE.fullmatch(room_id)):
        raise AuthorityRefusal("invalid_params")
    check_epoch(conn, epoch)
    key = OWNER_PREFIX + room_id
    row = conn.execute(_META, (key,)).fetchone()
    if row is None and create and conn.execute(_HISTORICAL, (room_id, room_id)).fetchone() is None:
        conn.execute(_META_INSERT, (key, actor))
        return
    if row is None or not same_owner(row[0], actor, rule):
        raise AuthorityRefusal("permission_denied")


def _member_homes_key(room_id: str, member_id: str) -> str:
    return MEMBER_HOMES_PREFIX + json.dumps([room_id, member_id], separators=(",", ":"))


def _attempt_home_key(room_id: str, member_id: str, task_id: str, generation: int) -> str:
    return MEMBER_HOMES_PREFIX + json.dumps([room_id, member_id, task_id, int(generation)], separators=(",", ":"))


_LIVE_ATTEMPT = frozenset({"running", "stopping", "deferred", "indeterminate"})
_STOPPING = frozenset({"stopping", "deferred"})


def _attempt_homes(conn: HostedConnection, room_id: str, member_id: str,
                   statuses: frozenset[str] = _LIVE_ATTEMPT) -> dict[str, tuple[str, bool]]:
    """``{key: (home, live)}`` for every attempt home recorded for this member; live while its task row is still that
    attempt (same generation) in one of ``statuses``."""
    prefix = MEMBER_HOMES_PREFIX + json.dumps([room_id, member_id], separators=(",", ":"))[:-1] + ","
    found: dict[str, tuple[str, bool]] = {}
    for key, home in conn.execute(_META_RANGE, _key_range(prefix)).fetchall():
        task_id, generation = json.loads(key[len(MEMBER_HOMES_PREFIX):])[2:]
        row = conn.execute(_TASK_GENERATION, (room_id, task_id)).fetchone()
        found[key] = (home, row is not None and row[0] in statuses and row[1] == generation)
    return found


def _forget_room_member_homes_locked(conn: HostedConnection, room_id: str) -> None:
    """Drop a disbanded room's recorded member homes in its tombstone's transaction (only ``state.db`` holds them)."""
    if conn.placement == "profile":
        prefix = MEMBER_HOMES_PREFIX + json.dumps([room_id], separators=(",", ":"))[:-1] + ","
        conn.execute(_META_RANGE_DELETE, _key_range(prefix))


def _member_authorized_locked(conn: HostedConnection, guard: HostedMemberGuard, *, operation: str) -> bool:
    """The hosted member check on the caller's ``state.db`` connection, after the epoch fence; False on any
    mismatch."""
    owned = conn.execute(_META, (OWNER_PREFIX + guard.room_id,)).fetchone()
    if owned is None or owned[0] != guard.owner:
        return False
    stored = conn.execute(_SELECT_ROOM_STAR, (guard.room_id,)).fetchone()
    if stored is None or stored["disbanded_at"] is not None:
        return False
    room = room_from_row(stored)
    if (room["authority_gateway_id"], room["authority_epoch"]) != (guard.gateway_id, guard.authority_epoch):
        return False
    if not any(member.get("member_id") == guard.member_id and member.get("profile") == guard.profile
               and (member.get("target") is None or (
                   isinstance(member.get("target"), dict) and member["target"].get("kind", "local") == "local"))
               for member in room["members"]):
        return False
    if not guard.home_current:
        return False
    if guard.task is not None:
        task_row = conn.execute(_TASK, (guard.room_id, guard.task.task_id)).fetchone()
        if task_row is None:
            return False
        current = task_from_row(task_row)
        return (current["identity"] == guard.task and current["execution_generation"] == guard.generation
                and current["payload"].get("target_profile") == guard.profile
                and current["payload"].get("target_member_id", guard.profile) == guard.member_id
                and current["status"] in ({"running"} if operation in {"submit", "execute"}
                                          else {"running", "stopping"}))
    return True


# ------------------------------------------------------------------ the hand-off of a standalone backend's rooms

def _copy_rooms(conn: HostedConnection, source: Path, room_ids: Collection[str], *,
                blob_roots: tuple[Path, Path]) -> int:
    """Copy ``room_ids`` with every room-scoped child row from the shared file at ``source`` (read ``mode=ro``) into
    ``state.db``, and the blobs their attachments name from the ``(shared, profile)`` ``blob_roots``; returns the rooms
    copied. Plain inserts: a row the profile already holds fails the whole copy."""
    wanted = sorted(room_ids)
    rows: dict[str, list[tuple[Any, ...]]] = {}
    with closing(open_read_only(source, HOSTED_PATIENCE_S)) as shared:
        present = {row[0] for row in shared.execute(_TABLES_PRESENT)}
        for table in _COPY_TABLES:
            if table in present:
                rows[table] = [tuple(row) for room_id in wanted
                               for row in shared.execute(_COPY_SELECT[table], (room_id,))]
        if rows.get("hosted_room_attachments"):
            rows["hosted_room_attachments"] = copy_handoff_blobs(
                conn, shared, rows["hosted_room_attachments"], source_root=blob_roots[0], target_root=blob_roots[1])
    for table in _COPY_TABLES:
        if rows.get(table):
            conn.executemany(INSERT_ROW[table], rows[table])
    return len(rows.get("hosted_rooms", ()))


def _claim(conn: HostedConnection, room_id: str, local_id: str, handoff_id: str, owner: str, now: float) -> None:
    """Claim a copied room for ``local_id`` at the next epoch and own it; an id that was not copied is left alone."""
    row = conn.execute(_CLAIM_ROOM, (room_id,)).fetchone()
    if row is None:
        return
    epoch = int(row["authority_epoch"]) + 1
    event_id, kind, actor_json, payload_json = _control_event("claimed", epoch, {
        "previous_gateway_id": handoff_id, "authority_gateway_id": local_id, "authority_epoch": epoch})
    conn.execute(INSERT_EVENT, (room_id, int(row["next_seq"]), event_id, kind, actor_json, epoch, payload_json, now))
    conn.execute(_CLAIM, (local_id, epoch, now, room_id))
    conn.execute(_META_INSERT_IGNORE, (OWNER_PREFIX + room_id, owner))


# ------------------------------------------------------------------ the repository

class SQLiteV2HostedRoomRepository:
    """Hosted room owners, transport bindings, member sessions, rooms and the room event log."""

    def __init__(self, store: SQLiteV2Store) -> None:
        self._store = store
        self._files = HostedFiles(store)

    def _state_write(self, fn: Any) -> Any:
        return self._files.write("profile", fn)

    def _state_read(self, fn: Any, *, snapshot: bool = True) -> Any:
        return self._files.read("profile", fn, snapshot=snapshot)

    def _purge(self, placement: HostedPlacement, *, now: float | None, max_gateway_event_bytes: int | None) -> int:
        """Purge the disbanded rooms ``_purge_candidates`` names: one room per transaction, a gap between rooms."""
        room_ids = self._files.read(placement, lambda conn: _purge_candidates(
            conn, now=now, max_gateway_event_bytes=max_gateway_event_bytes))
        purged = 0
        for index, room_id in enumerate(room_ids):
            if index:
                time.sleep(MAINTENANCE_GAP_S)
            purged += self._files.write(placement, lambda conn, room_id=room_id: _purge_room(conn, room_id))
        return purged

    def _room_write(self, placement: HostedPlacement, fn: Callable[[HostedConnection], T]) -> T:
        """``fn`` in one write; when it finds the file's event bytes full, purge disbanded rooms and run it once
        more."""
        try:
            return self._files.write(placement, fn)
        except _NeedsRoom as full:
            self._purge(placement, now=None, max_gateway_event_bytes=full.max_bytes)
        token = _RECLAIMED.set(True)
        try:
            return self._files.write(placement, fn)
        finally:
            _RECLAIMED.reset(token)

    # ── writes on state.db ──────────────────────────────────────────────────

    def claim_owner(self, *, epoch: int, room_id: str, actor: str, owner: OwnerRule | None) -> None:
        with translated():
            self._state_read(lambda conn: _claim_owner_locked(conn, epoch, room_id, actor, owner, create=False),
                             snapshot=False)

    def bind_transport(self, *, epoch: int, session_id: str, binding: str) -> None:
        """Bind the session's transport once; a different binding for the same session is refused."""
        key = TRANSPORT_PREFIX + session_id

        def bound(conn: HostedConnection) -> bool:
            check_epoch(conn, epoch)
            old = conn.execute(_META, (key,)).fetchone()
            if old is not None and old[0] != binding:
                raise AuthorityRefusal("permission_denied")
            return old is not None

        def persist(conn: HostedConnection) -> None:
            if not bound(conn):
                conn.execute(_META_INSERT_IGNORE, (key, binding))
        with translated():
            if self._state_read(bound, snapshot=False):
                return
            self._state_write(persist)

    def label_room_session(self, *, epoch: int, session_id: str, title: str) -> None:
        """Title and hide a room session; a title another session holds raises ``TitleConflict``."""
        def label(conn: HostedConnection) -> None:
            check_epoch(conn, epoch)
            try:
                conn.execute(_LABEL, (title, session_id))
            except sqlite3.IntegrityError as exc:
                holder = conn.execute(_TITLE_HOLDER, (title, session_id)).fetchone()
                if holder is None:
                    raise
                raise TitleConflict(title, SessionId(holder[0])) from exc
            conn.execute(_HIDE, (time.time(), session_id))
            bump_session_projection_revision(conn)
        with translated():
            self._state_write(label)

    def ensure_room_member_session(self, *, session_id: str, title: str) -> str:
        """Create the hidden ``bot_room`` session of a room member, or accept the one there with the same title."""
        def atomic(conn: HostedConnection) -> str:
            row = conn.execute(_MEMBER_SESSION, (session_id,)).fetchone()
            if row is not None:
                if row["title"] != title or row["source"] != "bot_room":
                    raise HostedRoomRefusal(_ROOM_SESSION_CONFLICT)
                return session_id
            clean_title = sanitize_title(title)
            if conn.execute(_TITLE_TAKEN, (clean_title, session_id)).fetchone() is not None:
                raise HostedRoomRefusal(_ROOM_TITLE_CONFLICT)
            now = time.time()
            newest = conn.execute(_PROFILE_OWNER).fetchone()
            owner = newest[0] if newest is not None else LOCAL_PRINCIPAL
            conn.execute(_PRINCIPAL, (owner, now))
            conn.execute(_INSERT_SESSION, (session_id, owner, now, clean_title))
            conn.execute(_INSERT_ORIGIN, (session_id, now))
            conn.execute(_HIDE, (now, session_id))
            bump_session_projection_revision(conn)
            return session_id
        with translated():
            return self._state_write(atomic)

    def record_member_home(self, *, room_id: str, member_id: str, home: str) -> None:
        """Append ``home`` to the member's recorded homes unless it is there."""
        key = _member_homes_key(room_id, member_id)

        def write(conn: HostedConnection) -> None:
            row = conn.execute(_META, (key,)).fetchone()
            homes = json.loads(row[0]) if row is not None else []
            if home not in homes:
                conn.execute(_META_UPSERT, (key, json.dumps([*homes, home])))
        with translated():
            self._state_write(write)

    def record_attempt_home(self, *, room_id: str, member_id: str, task_id: str, generation: int, home: str) -> None:
        """Drop this member's attempt homes whose attempt is over, then record ``home`` unless one is (first wins)."""
        key = _attempt_home_key(room_id, member_id, task_id, generation)

        def write(conn: HostedConnection) -> None:
            for old, (_home, live) in _attempt_homes(conn, room_id, member_id).items():
                if not live and old != key:
                    conn.execute(_META_DELETE, (old,))
            conn.execute(_META_INSERT_IGNORE, (key, home))
        with translated():
            self._state_write(write)

    # ── writes on the placement's file ──────────────────────────────────────

    def create_room(self, *, placement: HostedPlacement, room_id: str, name: str,
                    members: Sequence[Mapping[str, JsonValue]], authority_gateway_id: str,
                    owner: HostedOwnerClaim | None = None, now: float | None = None) -> Mapping[str, JsonValue]:
        """Create a room or replay an identical one, adopting a room whose authority is ``legacy``; with ``owner``,
        the owner claim commits in the same transaction."""
        room_id = _room_id(room_id)
        name = _validate_room_name(name)
        normalized_members, members_json = _validate_members(members)
        authority_gateway_id = _actor_id(authority_gateway_id, "authority_gateway_id")
        now = _now(now)
        if owner is not None and placement != "profile":
            raise ValueError("an owner claim requires placement='profile'")

        def write(conn: HostedConnection) -> dict[str, Any]:
            if owner is not None:
                _claim_owner_locked(conn, owner.epoch, room_id, owner.actor, owner.rule, create=True)
            if _is_retired(conn, room_id):
                raise RoomConflictError("room_id belongs to a disbanded room")
            existing = conn.execute(_SELECT_ROOM_WITH_BYTES, (room_id,)).fetchone()
            if existing is not None:
                if existing["disbanded_at"] is not None:
                    raise RoomConflictError("room_id belongs to a disbanded room")
                legacy_adoption = existing["authority_gateway_id"] == "legacy" and authority_gateway_id != "legacy"
                members_match = existing["members_json"] == members_json or (
                    legacy_adoption and _legacy_members_match(existing["members_json"], normalized_members))
                if existing["name"] != name or not members_match:
                    raise RoomConflictError("room_id already exists with different state")
                if legacy_adoption:
                    return _adopt_legacy_room(conn, existing, room_id=room_id, members_json=members_json,
                                              authority_gateway_id=authority_gateway_id, now=now)
                if existing["authority_gateway_id"] != authority_gateway_id:
                    raise RoomConflictError("room_id already belongs to a different authority")
                return room_from_row(existing, idempotent=True)
            if int(conn.execute(_COUNT_ACTIVE).one()[0]) >= MAX_ACTIVE_ROOMS:
                raise HostedRoomError("This host has too many active Group Chats. Delete one and try again.")
            conn.execute(_INSERT_ROOM, (room_id, name, members_json, authority_gateway_id, now, now))
            row = _reload(conn, _CREATED_ROOM, (room_id,), "created room could not be reloaded")
            return {**room_from_row(row), "members": normalized_members}
        with translated():
            return self._room_write(placement, write)

    def rename_room(self, *, placement: HostedPlacement, room_id: str, event_id: str, name: str,
                    now: float | None = None) -> Mapping[str, JsonValue]:
        """Rename the room and log ``room.renamed``; the same event id with the same name replays."""
        now = _now(now)
        actor_json = _system_actor_json("room-control")
        payload_json = _payload_json({"name": name})

        def write(conn: HostedConnection) -> dict[str, Any]:
            room = _room_row(conn, _SELECT_ROOM_WITH_BYTES, (room_id,), room_id)
            if room["disbanded_at"] is not None:
                raise RoomNotFoundError("hosted room not found")
            existing = _load_event(conn, room_id, event_id)
            if existing is not None:
                if existing["kind"] != "room.renamed" or existing["payload_json"] != payload_json:
                    raise EventConflictError("event_id already exists with different immutable content")
                return {**room_from_row(room, idempotent=True), "event": event_from_row(existing, idempotent=True)}
            seq = int(room["next_seq"])
            event_bytes = _prepare_event(conn, room, event_id, "room.renamed", actor_json, payload_json)
            # Rename updates the room row before inserting its event (order is load-bearing).
            conn.execute(_RENAME, (name, seq + 1, event_bytes, now, room_id))
            conn.execute(INSERT_EVENT, (
                room_id, seq, event_id, "room.renamed", actor_json, int(room["authority_epoch"]), payload_json, now))
            updated = conn.execute(_SELECT_ROOM, (room_id,)).one()
            renamed_event = _load_event(conn, room_id, event_id)
            if renamed_event is None:
                raise RuntimeError(f"renamed event {event_id} missing right after insert")
            return {**room_from_row(updated), "event": event_from_row(renamed_event)}
        with translated():
            return self._room_write(placement, write)

    def replace_members(self, *, placement: HostedPlacement, room_id: str, event_id: str,
                        members: list[dict[str, JsonValue]], expected_revision: int, expected_latest_seq: int,
                        authority_gateway_id: str, authority_epoch: int, ready: bool) -> Mapping[str, JsonValue]:
        """Swap the roster under the room's authority, revision and cursor, logging ``room.members_changed``; the
        same event id with the same roster replays."""
        members, members_json = _validate_members(members)
        now = _now(None)
        kind = "room.members_changed"
        actor = {"kind": "system", "id": "room-control"}
        actor_json = _actor_json(actor)

        def write(conn: HostedConnection) -> dict[str, Any]:
            room = _room_row(conn, _SELECT_ROOM, (room_id,), room_id)
            if room["disbanded_at"] is not None:
                raise RoomNotFoundError("hosted room not found")
            _require_authority(room, authority_gateway_id, authority_epoch, "stale hosted room authority")
            if (existing := _load_event(conn, room_id, event_id)) is not None:
                payload = json.loads(existing["payload_json"])
                if existing["kind"] != kind or payload.get("members") != members or (
                        payload.get("expected_revision") != expected_revision):
                    raise EventConflictError("event_id already exists with different immutable content")
                return room_from_row(room, idempotent=True)
            if room["revision"] != expected_revision or room["next_seq"] - 1 != expected_latest_seq:
                raise RoomMembershipConflictError("This Group Chat changed. Reopen Manage members and try again.")
            previous = json.loads(room["members_json"])
            if previous == members:
                # An unchanged roster must not fence Continue on a paused discussion.
                return room_from_row(room)
            if not ready:
                raise RoomMembershipBusyError("Finish the current Group Chat work before editing members.")
            former = (json.loads(row["payload_json"])["previous_members"]
                      for row in conn.execute(_FORMER_ROSTERS, (room_id,)))
            check_member_edit(members, previous, former,
                              context_from_payload(_latest_payload(conn, room_id, CONTEXT_EVENT_KIND, None)))
            _append_locked(
                conn, room_id=room_id, event_id=event_id, kind=kind, actor=actor, actor_json=actor_json,
                payload_json=_payload_json({"previous_members": previous, "members": members,
                                            "expected_revision": expected_revision}),
                authority_gateway_id=authority_gateway_id, authority_epoch=authority_epoch,
                expected_latest_seq=expected_latest_seq, control_reserve=False, now=now)
            conn.execute(_SET_MEMBERS, (members_json, room_id))
            return room_from_row(_reload(conn, _SELECT_ROOM, (room_id,), "updated room could not be reloaded"))
        with translated():
            return self._room_write(placement, write)

    def append_event(self, *, placement: HostedPlacement, room_id: str, event_id: str, kind: str,
                     actor: Mapping[str, str], payload: Mapping[str, JsonValue], authority_gateway_id: str,
                     authority_epoch: int, expected_latest_seq: int | None = None, control_reserve: bool = False,
                     now: float | None = None) -> Mapping[str, JsonValue]:
        """Append a validated event under the room's authority; the same id and content replays."""
        normalized_actor = dict(actor)
        actor_json = _actor_json(normalized_actor)
        payload_json = _payload_json(dict(payload))
        now = _now(now)
        with translated():
            return self._room_write(placement, lambda conn: _append_locked(
                conn, room_id=room_id, event_id=event_id, kind=kind, actor=normalized_actor, actor_json=actor_json,
                payload_json=payload_json, authority_gateway_id=authority_gateway_id, authority_epoch=authority_epoch,
                expected_latest_seq=expected_latest_seq, control_reserve=control_reserve, now=now))

    def save_room_settings(self, *, placement: HostedPlacement, room_id: str, event_id: str, purpose: str, notes: str,
                           routing: str | None, lead_member_id: str | None, seated_member_ids: Collection[str],
                           authority_gateway_id: str, authority_epoch: int,
                           now: float | None = None) -> Mapping[str, JsonValue]:
        """Log the room's settings; the omitted routing, the record's rules, the lead check and the retry comparison
        all resolve inside the append's write."""
        actor = dict(_CONTEXT_ACTOR)
        actor_json = _actor_json(actor)
        seated = frozenset(seated_member_ids)
        now = _now(now)

        def write(conn: HostedConnection) -> dict[str, Any]:
            first = _load_event(conn, room_id, event_id)
            original = (json.loads(first["payload_json"])
                        if first is not None and first["kind"] == CONTEXT_EVENT_KIND else None)
            current = ({**_EMPTY_CONTEXT, **original} if original is not None
                       else context_from_payload(_latest_payload(conn, room_id, CONTEXT_EVENT_KIND, None)))
            context = validate_context(
                purpose, notes, current["routing"] if routing is None else routing,
                current["lead_member_id"] if lead_member_id is None else lead_member_id)
            if first is None and context["routing"] == "lead":
                room = _room_row(conn, _SELECT_ROOM, (room_id,), room_id)
                active = {member["member_id"] for member in json.loads(room["members_json"])}
                if context["lead_member_id"] not in seated & active:
                    raise HostedRoomError("the lead must be a member of this Group Chat")
            payload = context if original is None else retry_fields(context, original)
            event = _append_locked(
                conn, room_id=room_id, event_id=event_id, kind=CONTEXT_EVENT_KIND, actor=actor, actor_json=actor_json,
                payload_json=_payload_json(payload), authority_gateway_id=authority_gateway_id,
                authority_epoch=authority_epoch, expected_latest_seq=None, control_reserve=False, now=now)
            return {"context": context, "event": event}
        with translated():
            return self._room_write(placement, write)

    def disband_room(self, *, placement: HostedPlacement, room_id: str, expected_gateway_id: str,
                     expected_epoch: int, now: float | None = None) -> Mapping[str, JsonValue]:
        """Disband the room under its authority once no unexpired held grant remains, retire its id and forget its
        member homes, then purge what retention allows; a room already disbanded or retired replays."""
        now = _now(now)

        def write(conn: HostedConnection) -> dict[str, Any]:
            room = conn.execute(_DISBAND_ROOM, (room_id,)).fetchone()
            if (replay := _disband_replay(conn, room_id, room)) is not None:
                return replay
            assert room is not None, "a missing room replays or is refused above"
            _require_authority(room, expected_gateway_id, expected_epoch, "stale hosted room authority")
            if conn.execute(_HELD_GRANT, (room_id, now)).fetchone():
                raise RoomHeldGrantsPendingError("Group chat grants still need revoking; retry Disband.")
            conn.execute(_DROP_EXPIRED_HELD, (room_id, now))
            disband_bytes = _insert_event(
                conn, room, room_id, int(room["next_seq"]), "system:room-disbanded", "room.disbanded",
                _system_actor_json("room-control"), int(room["authority_epoch"]), _payload_json({"room_id": room_id}),
                now, allow_control=True)
            fenced_update(conn, _DISBAND, (now, now, disband_bytes, room_id, expected_gateway_id, expected_epoch),
                          RoomConflictError("hosted room disband lost its fence"))
            conn.execute(INSERT_RETIRED, (room_id, now))
            _forget_room_member_homes_locked(conn, room_id)
            event = _reload(conn, SELECT_EVENT, (room_id, "system:room-disbanded"),
                            "room disband event could not be reloaded")
            return {"room_id": room_id, "disbanded_at": now, "idempotent": False, "event": event_from_row(event)}
        with translated():
            result = self._room_write(placement, write)
            if not result["idempotent"]:
                self._purge(placement, now=now, max_gateway_event_bytes=MAX_GATEWAY_EVENT_BYTES)
            return result

    def claim_authority(self, *, placement: HostedPlacement, room_id: str, expected_gateway_id: str,
                        expected_epoch: int, new_gateway_id: str, event_id: str,
                        now: float | None = None) -> Mapping[str, JsonValue]:
        """Fence a verified authority transfer behind a compare-and-swap epoch; an identical ``event_id`` replays
        until superseded (main b5a7f00a3da)."""
        now = _now(now)
        target_epoch = expected_epoch + 1
        claim_actor_json = _system_actor_json("authority-control")
        claim_payload_json = _claim_payload_json(expected_gateway_id, new_gateway_id, target_epoch)

        def write(conn: HostedConnection) -> dict[str, Any]:
            room = _room_row(conn, _APPEND_ROOM, (room_id,), room_id)
            event = _load_event(conn, room_id, event_id)
            idempotent = event is not None
            if event is not None:
                if _event_content(event) != ("authority.claimed", claim_actor_json, target_epoch, claim_payload_json):
                    raise EventConflictError("event_id already exists with different content")
                if str(room["authority_gateway_id"]) != new_gateway_id or int(room["authority_epoch"]) != target_epoch:
                    raise AuthoritySupersededError("authority claim succeeded but was later superseded")
            else:
                _require_authority(room, expected_gateway_id, expected_epoch, "hosted room authority changed")
                claim_bytes = _insert_event(conn, room, room_id, int(room["next_seq"]), event_id, "authority.claimed",
                                            claim_actor_json, target_epoch, claim_payload_json, now,
                                            allow_control=True)
                fenced_update(conn, _CLAIM_AUTHORITY, (new_gateway_id, claim_bytes, now, room_id, expected_gateway_id,
                                                       expected_epoch),
                              AuthorityConflictError("hosted room authority changed"))
                event = _load_event(conn, room_id, event_id)
            state = _reload(conn, _SELECT_ROOM, (room_id,), "claimed room could not be reloaded")
            if event is None:  # pragma: no cover - both claim paths set it
                raise RuntimeError("authority claim event could not be reloaded")
            return {**room_from_row(state, idempotent=idempotent),
                    "claim_event": event_from_row(event, idempotent=idempotent)}
        with translated():
            return self._room_write(placement, write)

    def group_chat_rooms(self, *, placement: HostedPlacement, since: float) -> GroupChatRooms:
        """Every room the placement's file drives with its flags at ``since``, and the retired ids, in one read on a
        ``mode=ro`` connection that runs no hosted-room setup (main ea9d94a1217)."""
        path = self._files.path(placement)
        if not path.is_file():
            return _NO_GROUP_CHATS
        with translated(), closing(open_read_only(path, HOSTED_PATIENCE_S)) as conn:
            conn.execute("BEGIN")
            tables = {row[0] for row in conn.execute(_ROOM_TABLES)}
            if "hosted_rooms" not in tables:
                return _NO_GROUP_CHATS
            missing = [name for name in ("hosted_room_events", "hosted_room_links") if name not in tables]
            if missing:
                raise PermanentStoreError(f"the store has hosted_rooms but no {' or '.join(missing)} table")
            rooms = tuple(GroupChatRoom(room_id, bool(disbanded), bool(active), bool(created), bool(linked))
                          for room_id, disbanded, active, created, linked
                          in conn.execute(_GROUP_CHAT_ROOMS, {"since": since}))
            retired = (frozenset(row[0] for row in conn.execute(_RETIRED_IDS))
                       if "hosted_room_retired_ids" in tables else frozenset())
        return GroupChatRooms(rooms, retired)

    def claim_router_call(self, *, placement: HostedPlacement, room_id: str, discussion_event_id: str, owner: str,
                          expires_at: float, now: float | None = None) -> bool:
        """Insert the claim, or take over an expired one; true when ``owner`` holds it after the write."""
        timestamp = _now(now)

        def write(conn: HostedConnection) -> bool:
            row = conn.execute(_CLAIM_ROUTER, (room_id, discussion_event_id, owner, float(expires_at),
                                               timestamp)).fetchone()
            return row is not None and row[0] == owner
        with translated():
            return self._files.write(placement, write)

    def release_router_call(self, *, placement: HostedPlacement, room_id: str, discussion_event_id: str,
                            owner: str) -> None:
        """Delete the claim while ``owner`` holds it."""
        with translated():
            self._files.write(placement, lambda conn: conn.execute(
                _RELEASE_ROUTER, (room_id, discussion_event_id, owner)))

    def prune_disbanded_rooms(self, *, placement: HostedPlacement, now: float | None = None) -> int:
        """Purge disbanded rooms past retention or beyond the tombstone cap."""
        timestamp = _now(now)
        with translated():
            return self._purge(placement, now=timestamp, max_gateway_event_bytes=None)

    # ── reads on state.db ───────────────────────────────────────────────────

    def _meta(self, key: str) -> str | None:
        with translated():
            row = self._state_read(lambda conn: conn.execute(_META, (key,)).fetchone(), snapshot=False)
        return None if row is None else row[0]

    def owner(self, room_id: str) -> str | None:
        """The room's recorded owner, or None."""
        return self._meta(OWNER_PREFIX + room_id)

    def owned_rooms(self) -> frozenset[str]:
        """The ids of every room with a recorded owner."""
        with translated():
            rows = self._state_read(lambda conn: conn.execute(_META_RANGE, _key_range(OWNER_PREFIX)).fetchall(),
                                    snapshot=False)
        return frozenset(row[0][len(OWNER_PREFIX):] for row in rows)

    def probe_room_owner(self, room_id: str) -> bool:
        """Probe the owner key with a short lock wait and no schema step."""
        return probe(self._files.path("profile"), "state_meta", _META, (OWNER_PREFIX + room_id,),
                     "native room ownership is temporarily unavailable")

    def member_homes(self, *, room_id: str, member_id: str) -> tuple[str, ...]:
        """The member's recorded homes in the order they were first recorded."""
        value = self._meta(_member_homes_key(room_id, member_id))
        return tuple(json.loads(value)) if value is not None else ()

    def attempt_home(self, *, room_id: str, member_id: str, task_id: str, generation: int) -> str | None:
        """The home recorded for one attempt, or None."""
        return self._meta(_attempt_home_key(room_id, member_id, task_id, generation))

    def stopping_attempt_homes(self, *, room_id: str, member_id: str) -> tuple[str, ...]:
        """The homes of this member's attempts still stopping or deferred."""
        with translated():
            found = self._state_read(lambda conn: _attempt_homes(conn, room_id, member_id, _STOPPING))
        return tuple(dict.fromkeys(home for home, live in found.values() if live))

    def transport_binding(self, session_id: str) -> str | None:
        """The session's transport binding, or None."""
        return self._meta(TRANSPORT_PREFIX + session_id)

    def member_authorized(self, guard: HostedMemberGuard, *, epoch: int, operation: str) -> bool:
        """The member check after the epoch fence, on one read of ``state.db``."""
        def read(conn: HostedConnection) -> bool:
            check_epoch(conn, epoch)
            return _member_authorized_locked(conn, guard, operation=operation)
        with translated():
            return self._state_read(read)

    # ── reads on the placement's file ───────────────────────────────────────

    def list_rooms(self, *, placement: HostedPlacement, include_disbanded: bool = False, limit: int = 500,
                   offset: int = 0) -> list[Mapping[str, JsonValue]]:
        """Rooms by most recent update; the caller validates the arguments first."""
        with translated():
            rows = self._files.read(placement, lambda conn: conn.execute(
                _LIST_ROOMS, (int(include_disbanded), limit, offset)).fetchall(), snapshot=False)
        return [room_from_row(row) for row in rows]

    def room_state(self, *, placement: HostedPlacement, room_id: str,
                   include_disbanded: bool = False) -> Mapping[str, JsonValue]:
        """The room view with the claim event of its current epoch, if any."""
        def read(conn: HostedConnection) -> tuple[HostedRow, HostedRow | None]:
            row = _room_row(conn, _ROOM_STATE, (room_id, int(include_disbanded)), room_id)
            return row, conn.execute(_CLAIM_EVENT, (room_id, int(row["authority_epoch"]))).fetchone()
        with translated():
            row, claim_row = self._files.read(placement, read)
        return {**room_from_row(row), **({"authority_claim": event_from_row(claim_row)} if claim_row is not None
                                         else {})}

    def read_events(self, *, placement: HostedPlacement, room_id: str, since_seq: int = 0, limit: int = 100,
                    include_disbanded: bool = False) -> Mapping[str, JsonValue]:
        with translated():
            return self._files.read(placement, lambda conn: read_events_page(
                conn, room_id=room_id, since_seq=since_seq, limit=limit, include_disbanded=include_disbanded))

    def probe_hosted_room(self, *, placement: HostedPlacement, room_id: str) -> bool:
        """Probe for a live room with a short lock wait and no schema step."""
        return probe(self._files.path(placement), "hosted_rooms", _PROBE_ROOM, (room_id,),
                     "hosted room ownership is temporarily unavailable")

    def latest_event_payload(self, *, placement: HostedPlacement, room_id: str, kind: str,
                             before_seq: int | None = None) -> Mapping[str, JsonValue] | None:
        """One read of the log on the kind index."""
        with translated():
            return self._files.read(placement, lambda conn: _latest_payload(conn, room_id, kind, before_seq))

    def event_by_id(self, *, placement: HostedPlacement, room_id: str,
                    event_id: str) -> Mapping[str, JsonValue] | None:
        """The stored event, or None."""
        with translated():
            row = self._files.read(placement, lambda conn: _load_event(conn, room_id, event_id))
        return None if row is None else event_from_row(row)

    # ── the hand-off: shared-state.db, and the copy into state.db ──────────────

    def fenced_room_ids(self, *, handoff_gateway_id: str) -> frozenset[str]:
        """The live rooms fenced to the hand-off authority and not yet recorded as handed (a write, as main's)."""
        with translated():
            return self._files.write("shared", lambda conn: frozenset(
                str(row[0]) for row in conn.execute(_FENCED, (handoff_gateway_id,))))

    def record_room_handoff(self, *, room_ids: Collection[str], now: float | None = None) -> None:
        timestamp = _now(now)
        with translated():
            self._files.write("shared", lambda conn: conn.executemany(
                _RECORD_HANDOFF, [(room_id, timestamp) for room_id in sorted(room_ids)]))

    def handed_room_ids(self, *, handoff_gateway_id: str) -> frozenset[str]:
        """Every room handed to the gateway store, recorded or still only fenced."""
        with translated():
            return self._files.read("shared", lambda conn: frozenset(
                str(row[0]) for row in conn.execute(_HANDED, (handoff_gateway_id,))))

    def import_fenced_rooms(self, *, epoch: int | None, room_ids: Collection[str], owner: str, local_gateway_id: str,
                            handoff_gateway_id: str, now: float | None = None) -> int:
        """In one ``state.db`` write: copy the named rooms this profile has never known from ``shared-state.db``,
        then claim and own each; returns rooms copied."""
        timestamp = _now(now)
        source = self._files.path("shared")
        blob_roots = (self._files.attachment_root("shared") / "blobs", self._files.attachment_root("profile") / "blobs")
        with translated():
            if source.is_file():
                self._files.read("shared", lambda conn: None)       # a shared file of an older layout refuses here

            def write(conn: HostedConnection) -> int:
                if epoch is not None:
                    check_epoch(conn, epoch)
                # Every id this store has ever known: a disbanded room's row is pruned later, its id stays.
                missing = [room_id for room_id in sorted(set(room_ids))
                           if conn.execute(_HISTORICAL, (room_id, room_id)).fetchone() is None]
                copied = (_copy_rooms(conn, source, missing, blob_roots=blob_roots)
                          if missing and source.is_file() else 0)
                for room_id in missing:
                    _claim(conn, room_id, local_gateway_id, handoff_gateway_id, owner, timestamp)
                return copied
            return self._files.write("profile", write)


register_repository("hosted_rooms", SQLiteV2HostedRoomRepository)
