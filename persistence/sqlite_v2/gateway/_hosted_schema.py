"""The hosted-room tables of the sqlite-v2 provider, in both files that hold them.

``placement='profile'`` keeps the hosted-room tables beside the record in the profile's ``state.db``: STRICT tables,
created by the holder's open hook (``register_open_hook``) in one write transaction on the holder's writer, which
creates nothing once they exist. A holder whose hook could not run (it failed, or the store opened before this module
loaded) gets the same transaction from :func:`ensure_profile` before its first hosted-room verb.

``placement='shared'`` is the install's ``shared-state.db``, a file every provider of the install shares. It keeps the
plain (non-STRICT) tables main's provider creates, byte for byte, so either provider can open it after the other:
:func:`ensure_shared` creates any table or index that is missing and adds a room link's ``connection_id``, as main does
on a file of an earlier release, then refuses a file whose existing tables lack another column of this layout (an older
draft main migrates on its own open) instead of migrating it.

Every hosted table, index and the marker statements are declared with ``sql_registry``; the room, replica, policy,
driver and attachment repositories all run on these tables.
"""

from __future__ import annotations

import re
import sqlite3
import weakref
from typing import Any

from persistence import PermanentStoreError

from .. import sql_registry
from .._holder import StoreHolder, register_open_hook

__all__ = [
    "HOSTED_PATIENCE_S", "LEGACY_IMPORT_TABLE", "TABLE_COLUMNS", "TABLE_PRESENT", "ensure_profile", "ensure_shared",
    "shared_ready",
]

#: Every hosted-room connection waits up to 10 s for its file's locks (main's hosted-room patience).
HOSTED_PATIENCE_S = 10.0

# (name, body): each table body as main's provider declares it, carried by both files. The remote-run key is the whole
# authority lineage, as main's migration leaves it.
_TABLES: tuple[tuple[str, str], ...] = (
    ("hosted_rooms", """
            room_id TEXT PRIMARY KEY,
            name TEXT NOT NULL,
            members_json TEXT NOT NULL,
            authority_gateway_id TEXT NOT NULL,
            authority_epoch INTEGER NOT NULL DEFAULT 1 CHECK (authority_epoch >= 1),
            next_seq INTEGER NOT NULL DEFAULT 1 CHECK (next_seq >= 1),
            event_bytes INTEGER NOT NULL DEFAULT 0 CHECK (event_bytes >= 0),
            revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            disbanded_at REAL
        """),
    ("hosted_room_events", """
            room_id TEXT NOT NULL,
            seq INTEGER NOT NULL CHECK (seq >= 1),
            event_id TEXT NOT NULL,
            kind TEXT NOT NULL,
            actor_json TEXT NOT NULL,
            authority_epoch INTEGER CHECK (authority_epoch IS NULL OR authority_epoch >= 1),
            payload_json TEXT NOT NULL,
            created_at REAL NOT NULL,
            PRIMARY KEY (room_id, seq),
            UNIQUE (room_id, event_id),
            FOREIGN KEY (room_id) REFERENCES hosted_rooms(room_id)
        """),
    ("hosted_room_retired_ids", """
            room_id TEXT PRIMARY KEY,
            retired_at REAL NOT NULL
        """),
    ("hosted_room_links", """
            room_id TEXT NOT NULL,
            member_id TEXT NOT NULL,
            target_url TEXT NOT NULL,
            target_profile TEXT NOT NULL,
            grant TEXT NOT NULL,
            catalog_json TEXT NOT NULL,
            cancellation_scope_id TEXT NOT NULL,
            trace_id TEXT NOT NULL,
            transport_security TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'ready',
            updated_at REAL NOT NULL,
            connection_id TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (room_id, member_id)
        """),
    ("hosted_room_remote_runs", """
            room_id TEXT NOT NULL,
            home_install_id TEXT NOT NULL,
            authority_gateway_id TEXT NOT NULL,
            authority_epoch INTEGER NOT NULL CHECK (authority_epoch >= 1),
            member_id TEXT NOT NULL,
            task_id TEXT NOT NULL,
            execution_generation INTEGER NOT NULL CHECK (execution_generation >= 1),
            target_install_id TEXT NOT NULL,
            target_profile TEXT NOT NULL,
            run_id TEXT NOT NULL,
            session_id TEXT NOT NULL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            PRIMARY KEY (
                room_id, home_install_id, authority_gateway_id, authority_epoch,
                member_id, target_install_id, target_profile, task_id,
                execution_generation
            )
        """),
    ("hosted_room_revoked_grants", """
            scope_key TEXT PRIMARY KEY,
            expires_at REAL NOT NULL,
            revoked_before REAL NOT NULL
        """),
    ("hosted_room_peer_reservations", """
            room_id TEXT NOT NULL,
            member_id TEXT NOT NULL,
            target_profile TEXT NOT NULL,
            authority_gateway_id TEXT NOT NULL,
            authority_epoch INTEGER NOT NULL CHECK (authority_epoch >= 1),
            expires_at REAL NOT NULL,
            revoked_at REAL,
            created_at REAL NOT NULL,
            updated_at REAL NOT NULL,
            PRIMARY KEY (room_id, member_id, target_profile)
        """),
    # A revoke the home still owes a member's gateway for a grant whose route it dropped: it outlives the room's
    # purge and goes once revoked or past the grant's expiry; a held row waits for the room's end (Disband).
    ("hosted_room_owed_revokes", """
            room_id TEXT NOT NULL,
            member_id TEXT NOT NULL,
            grant_digest TEXT NOT NULL,
            target_url TEXT NOT NULL,
            grant TEXT NOT NULL,
            expires_at REAL NOT NULL,
            attempts INTEGER NOT NULL DEFAULT 0,
            next_attempt_at REAL NOT NULL,
            created_at REAL NOT NULL,
            held INTEGER NOT NULL DEFAULT 0,
            PRIMARY KEY (room_id, member_id, grant_digest)
        """),
    # A router call's claim; one a crashed worker left expires, and the next preparation asks again.
    ("hosted_room_router_claims", """
    room_id TEXT NOT NULL, discussion_event_id TEXT NOT NULL, owner TEXT NOT NULL, expires_at REAL NOT NULL,
    PRIMARY KEY(room_id, discussion_event_id)"""),
    # The rooms a shared-state.db handed to the gateway store: never offered again.
    ("hosted_room_gateway_handoffs", "room_id TEXT PRIMARY KEY, handed_at REAL NOT NULL"),
    ("hosted_room_replicas", """
            room_id TEXT PRIMARY KEY, name TEXT NOT NULL, members_json TEXT NOT NULL,
            authority_gateway_id TEXT NOT NULL,
            authority_epoch INTEGER NOT NULL CHECK (authority_epoch >= 1),
            last_seq INTEGER NOT NULL DEFAULT 0 CHECK (last_seq >= 0),
            latest_seq INTEGER NOT NULL DEFAULT 0, event_bytes INTEGER NOT NULL DEFAULT 0,
            created_at REAL NOT NULL, updated_at REAL NOT NULL
        """),
    ("hosted_room_replica_events", """
            room_id TEXT NOT NULL, seq INTEGER NOT NULL CHECK (seq >= 1), event_id TEXT NOT NULL,
            kind TEXT NOT NULL, actor_json TEXT NOT NULL, authority_epoch INTEGER,
            payload_json TEXT NOT NULL, created_at REAL NOT NULL,
            PRIMARY KEY (room_id, seq)
        """),
    ("hosted_room_policy_capacity", """
        singleton INTEGER PRIMARY KEY CHECK(singleton=1), max_active_events INTEGER NOT NULL"""),
    ("hosted_room_policy_cursors", """
        room_id TEXT PRIMARY KEY, through_seq INTEGER NOT NULL DEFAULT 0,
        stopped_through_seq INTEGER NOT NULL DEFAULT 0, updated_at REAL NOT NULL DEFAULT 0"""),
    ("hosted_room_policy_threads", """
        room_id TEXT NOT NULL, thread_id TEXT NOT NULL, discussion_event_id TEXT NOT NULL,
        latest_user_seq INTEGER NOT NULL, completed INTEGER NOT NULL DEFAULT 0,
        PRIMARY KEY(room_id, thread_id)"""),
    ("hosted_room_policy_events", """
        room_id TEXT NOT NULL, thread_id TEXT NOT NULL, discussion_event_id TEXT NOT NULL,
        seq INTEGER NOT NULL, event_json TEXT NOT NULL, PRIMARY KEY(room_id, seq)"""),
    ("hosted_room_policy_watermarks", """
        room_id TEXT NOT NULL, thread_id TEXT NOT NULL, member_id TEXT NOT NULL,
        seen_through_seq INTEGER NOT NULL, PRIMARY KEY(room_id, thread_id, member_id)"""),
    ("hosted_room_policy_publications", """
        room_id TEXT NOT NULL, task_id TEXT NOT NULL, kind TEXT NOT NULL,
        execution_generation INTEGER NOT NULL DEFAULT 0, seq INTEGER NOT NULL,
        PRIMARY KEY(room_id, task_id, kind, execution_generation)"""),
    # References into the bounded room log only, so prompt payloads are never duplicated outside its byte limits.
    ("hosted_room_policy_transcript", """
        room_id TEXT NOT NULL, thread_id TEXT NOT NULL, seq INTEGER NOT NULL,
        kind TEXT NOT NULL, settled_seq INTEGER, PRIMARY KEY(room_id, thread_id, seq)"""),
    ("hosted_room_policy_transcript_state", """
        room_id TEXT PRIMARY KEY, schema_version INTEGER NOT NULL"""),
    ("hosted_room_driver_leases", """
            room_id TEXT PRIMARY KEY, gateway_id TEXT NOT NULL,
            authority_epoch INTEGER NOT NULL CHECK (authority_epoch >= 1), process_generation TEXT NOT NULL,
            lease_generation INTEGER NOT NULL CHECK (lease_generation >= 1),
            expires_at REAL NOT NULL, acquired_at REAL NOT NULL, updated_at REAL NOT NULL, released_at REAL,
            FOREIGN KEY (room_id) REFERENCES hosted_rooms(room_id)"""),
    ("hosted_room_driver_tasks", """
            room_id TEXT NOT NULL, task_id TEXT NOT NULL, thread_id TEXT NOT NULL, turn_id TEXT NOT NULL,
            source_event_seq INTEGER NOT NULL CHECK (source_event_seq >= 1),
            payload_json TEXT NOT NULL, payload_digest TEXT NOT NULL,
            status TEXT NOT NULL CHECK (status IN (
                'queued', 'running', 'settled', 'failed', 'cancelled', 'indeterminate', 'deferred', 'stopping')),
            execution_generation INTEGER NOT NULL DEFAULT 0 CHECK (execution_generation >= 0),
            cancel_generation INTEGER NOT NULL DEFAULT 0 CHECK (cancel_generation >= 0),
            run_gateway_id TEXT, run_process_generation TEXT, run_lease_generation INTEGER, cancel_id TEXT,
            settlement_id TEXT, settlement_status TEXT, result_json TEXT, created_at REAL NOT NULL,
            updated_at REAL NOT NULL, started_at REAL, terminal_at REAL, indeterminate_at REAL,
            PRIMARY KEY (room_id, task_id), UNIQUE (room_id, thread_id, turn_id),
            FOREIGN KEY (room_id) REFERENCES hosted_rooms(room_id)"""),
    ("hosted_room_attachment_blobs", """
                blob_id TEXT PRIMARY KEY,
                sha256 TEXT NOT NULL UNIQUE,
                size INTEGER NOT NULL CHECK (size > 0),
                ref_count INTEGER NOT NULL CHECK (ref_count > 0),
                created_at REAL NOT NULL
            """),
    ("hosted_room_attachments", """
                attachment_id TEXT PRIMARY KEY,
                upload_id TEXT NOT NULL,
                room_id TEXT NOT NULL,
                event_id TEXT,
                kind TEXT NOT NULL,
                name TEXT NOT NULL,
                size INTEGER NOT NULL CHECK (size > 0),
                mime TEXT NOT NULL,
                sha256 TEXT NOT NULL,
                blob_id TEXT NOT NULL,
                recipient_member_ids_json TEXT NOT NULL DEFAULT '[]',
                viewer_access INTEGER NOT NULL DEFAULT 0 CHECK (viewer_access IN (0, 1)),
                state TEXT NOT NULL CHECK (state IN ('uploaded', 'committed', 'disbanded')),
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL,
                expires_at REAL,
                catalog_name TEXT,
                UNIQUE (room_id, upload_id),
                FOREIGN KEY (blob_id) REFERENCES hosted_room_attachment_blobs(blob_id)
            """),
    # The marker of main's one-shot pre-isolation import into a shared file (empty in state.db).
    ("hosted_room_legacy_imports", "source TEXT PRIMARY KEY, imported_at REAL NOT NULL, rooms INTEGER NOT NULL"),
)

# (name, definition, in_state): every index; main's redundant event cursor index lives in the shared file only (the
# events primary key is the same order), and the blob index exists in state.db so a blob delete checks attachments by
# index.
_INDEXES: tuple[tuple[str, str, bool], ...] = (
    ("idx_hosted_room_events_cursor", "hosted_room_events(room_id, seq)", False),
    ("idx_hosted_room_events_kind", "hosted_room_events(room_id, kind, seq)", True),
    ("idx_hosted_room_policy_pending", "hosted_room_policy_threads(room_id, completed, latest_user_seq, thread_id)",
     True),
    ("idx_hosted_room_policy_events_active", "hosted_room_policy_events(room_id, discussion_event_id, seq)", True),
    ("idx_hosted_room_user_thread",
     "hosted_room_events(room_id, json_extract(payload_json, '$.thread_id'), seq)\n       WHERE kind='message.user'",
     True),
    ("idx_hosted_room_driver_tasks_status",
     "hosted_room_driver_tasks(room_id, status, source_event_seq, created_at, task_id)", True),
    ("idx_hosted_room_attachments_room_state", "hosted_room_attachments(room_id, state, created_at)", True),
    ("idx_hosted_room_attachments_expiry", "hosted_room_attachments(expires_at)", True),
    ("idx_hosted_room_attachments_event", "hosted_room_attachments(room_id, event_id)", True),
    ("idx_hosted_room_attachments_blob", "hosted_room_attachments(blob_id)", True),
)

#: The marker table of main's one-shot pre-isolation import into a shared file.
LEGACY_IMPORT_TABLE = "hosted_room_legacy_imports"


def _table_columns(body: str) -> tuple[str, ...]:
    """The column names of one table body, in declaration order."""
    names: list[str] = []
    for part in re.split(r",\s*(?![^()]*\))", body):
        match = re.match(r"\s*(\w+)\s+(?:TEXT|INTEGER|REAL)\b", part)
        if match and match.group(1).upper() not in {"PRIMARY", "UNIQUE", "FOREIGN", "CHECK"}:
            names.append(match.group(1))
    return tuple(names)


#: Every hosted table's columns in declaration order (the copy of ``import_fenced_rooms`` and the shared-file check).
TABLE_COLUMNS: dict[str, tuple[str, ...]] = {name: _table_columns(body) for name, body in _TABLES}

_STATE_DDL: tuple[str, ...] = tuple(
    sql_registry.declare(f"hosted.ddl.{name}", "admin", f"CREATE TABLE IF NOT EXISTS {name} ({body}) STRICT")
    for name, body in _TABLES
) + tuple(
    sql_registry.declare(f"hosted.ddl.{name}", "admin", f"CREATE INDEX IF NOT EXISTS {name}\n    ON {definition}")
    for name, definition, in_state in _INDEXES if in_state
)
_SHARED_DDL: tuple[str, ...] = tuple(
    sql_registry.declare(f"hosted.shared_ddl.{name}", "admin", f"CREATE TABLE IF NOT EXISTS {name} ({body})")
    for name, body in _TABLES
) + tuple(
    sql_registry.declare(f"hosted.shared_ddl.{name}", "admin", f"CREATE INDEX IF NOT EXISTS {name} ON {definition}")
    for name, definition, _ in _INDEXES
)

# The tables are created in one transaction, the last index last: its presence says they all are.
_LAST_INDEX = [name for name, _, in_state in _INDEXES if in_state][-1]
_PRESENT = sql_registry.declare(
    "hosted.schema.present", "admin", f"SELECT 1 FROM sqlite_master WHERE type='index' AND name='{_LAST_INDEX}'",
    reason="the schema table of state.db: one row per declared table, index and trigger, read once per holder",
    expect="SCAN sqlite_master")

#: Whether a table exists: the probes' and the shared file's setup check.
TABLE_PRESENT = sql_registry.declare(
    "hosted.schema.table_present", "admin", "SELECT 1 FROM sqlite_master WHERE type='table' AND name=? LIMIT 1",
    reason="the schema table: one row per declared table, index and trigger", expect="SCAN sqlite_master")
_SHARED_OBJECTS = sql_registry.declare(
    "hosted.schema.shared_objects", "admin",
    "SELECT name FROM sqlite_master WHERE type IN ('table', 'index') "
    "AND (name != 'hosted_room_links' OR instr(sql, 'connection_id') > 0)",
    reason="the schema table: one row per declared table, index and trigger; a room link table without connection_id "
           "(main 1b2d8e679a) reads as missing", expect="SCAN sqlite_master")
# Run by ``ensure_shared`` alone, on a shared file whose link table lacks the column. Not registered: every registered
# statement prepares against the current schema, where this one names a column that exists.
_ADD_CONNECTION_ID = "ALTER TABLE hosted_room_links ADD COLUMN connection_id TEXT NOT NULL DEFAULT ''"

_ready: weakref.WeakSet[StoreHolder] = weakref.WeakSet()


def _create_profile_tables(conn: Any) -> None:
    if conn.execute(_PRESENT).fetchone() is None:
        for statement in _STATE_DDL:
            conn.execute(statement)


def ensure_profile(holder: StoreHolder) -> None:
    """Create the hosted-room tables of ``holder``'s ``state.db`` unless they exist: one write on the holder's
    writer, once per holder (a read-only holder creates nothing, so a store opened read-only before any writable open
    answers ``no such table``)."""
    if holder in _ready or holder.read_only:
        return
    holder.write(_create_profile_tables, patience_s=HOSTED_PATIENCE_S)
    _ready.add(holder)


def _on_open(holder: StoreHolder) -> None:
    ensure_profile(holder)


register_open_hook(_on_open)


# ------------------------------------------------------------------ the shared file

def shared_ready(conn: sqlite3.Connection) -> bool:
    """Whether every hosted table and index of this layout exists in the shared file on ``conn``."""
    names = {row[0] for row in conn.execute(_SHARED_OBJECTS)}
    return ({name for name, _ in _TABLES} | {name for name, _, _ in _INDEXES}) <= names


def ensure_shared(conn: sqlite3.Connection) -> None:
    """Inside the caller's ``BEGIN IMMEDIATE`` on the shared file: create every missing table and index of this layout,
    add a room link's ``connection_id``, then refuse a file whose existing tables lack one of its columns."""
    for statement in _SHARED_DDL:
        conn.execute(statement)
    for name, columns in TABLE_COLUMNS.items():
        present = {row[1] for row in conn.execute(f"PRAGMA table_info({name})")}
        if name == "hosted_room_links" and "connection_id" not in present:
            conn.execute(_ADD_CONNECTION_ID)
            present.add("connection_id")
        missing = sorted(set(columns) - present)
        if missing:
            raise PermanentStoreError(
                f"shared-state.db holds an older {name} layout (missing {', '.join(missing)}); open it once with the "
                "sqlite provider, which migrates it")
