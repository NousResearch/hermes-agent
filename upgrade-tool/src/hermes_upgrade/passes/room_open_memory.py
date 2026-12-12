"""One placement per open; the root state reader is used only by the forward import."""

import re
import sqlite3
from contextlib import suppress
from dataclasses import dataclass

import yaml
from ruamel.yaml.error import YAMLError

from hermes_upgrade.engine.api import HomeView, UpgradeError
from hermes_upgrade.lib.writers import config, since
from hermes_upgrade.passes.api import PassState
from hermes_upgrade.passes.machine import Machine

STATE_DB = "state.db"
SHARED_DB = "shared-state.db"
IMPORT_TABLE = "hosted_room_legacy_imports"


@dataclass(slots=True)
class Memory:
    import_pending: bool = False
    unreadable: bool = False
    journal_pending: bool = False
    existing: bool = True
    journal_after: str = "inherit"


type State = PassState[Memory]


# Copied from hermes-agent v2026.9.21 gateway/hosted_rooms_common.py:136-142; changes: keep column order.
def column_names(db: sqlite3.Connection, table: str) -> tuple[str, ...]:
    return tuple(row[1] for row in db.execute(f"PRAGMA table_info({table})"))


# Copied from hermes-agent v2026.9.21 gateway/hosted_rooms_common.py:136-138; changes: accept object type.
def has_object(db: sqlite3.Connection, kind: str, name: str) -> bool:
    return db.execute(
        "SELECT 1 FROM sqlite_master WHERE type=? AND name=?", (kind, name)
    ).fetchone() is not None


# Copied from hermes-agent v2026.9.21 gateway/hosted_rooms_legacy_import.py:21-22,32-47;
# changes: overlay key, and damage is scoped to the current pass rather than a process-global cache.
def needs_import(db: sqlite3.Connection, key: str, target: str) -> bool:
    return key == SHARED_DB and since(target, "0.21.4") and not (
        has_object(db, "table", IMPORT_TABLE)
        and db.execute(f"SELECT 1 FROM {IMPORT_TABLE} WHERE source=?", (STATE_DB,)).fetchone()
    )


# Original: read through the release-specific config writer, not the live Hermes config backend.
def read_config(home: HomeView, target: str) -> dict:
    return config.load(target, home.read_bytes("config.yaml")) if home.is_file("config.yaml") else {}


# Copied from hermes-agent v2026.8.31 hermes_cli/sqlite_runtime.py:18-37 and
# v1.0.2 sqlite_support.py:801-808; changes: take the tool SQLite version, no live probing.
def _wal_reset_fixed(version: tuple[int, ...]) -> bool:
    info = (*version, 0, 0, 0)[:3]
    return (
        info < (3, 7, 0) or info >= (3, 51, 3)
        or (3, 50, 7) <= info < (3, 51, 0)
        or (3, 44, 6) <= info < (3, 45, 0)
    )


# Copied from hermes-agent v0.23.1 hermes_state_wal.py:157-184,301-340 and
# v0.23.2 hermes_state_wal.py:199-231; changes: use installation mount and overlay config;
# omit transient lock guards, diagnostics and nonpersistent companion PRAGMAs.
def journal_action(
    home: HomeView, key: str, config_home: HomeView, target: str, machine: Machine, *,
    cross_vm: bool, network: bool,
) -> str:
    try:
        database = read_config(config_home, target).get("database")
    except (OSError, ValueError, YAMLError, yaml.YAMLError):
        # Raw config failure counts as explicitly configured in the network-FS gate.
        database = {"journal_mode": "wal"}
    explicit = database.get("journal_mode") if isinstance(database, dict) else None
    if isinstance(explicit, str) and explicit.strip().lower() == "delete":
        return "delete"
    if not _wal_reset_fixed(machine.sqlite_version):
        return "reset-delete"
    if machine.family != "linux" or not cross_vm:
        return "wal"
    mount = machine.mount_type(home.location(key))
    if mount in {"virtiofs", "fuse.virtiofs", "9p", "9p2000", "9p2000.l", "9p2000.u"}:
        return "cross-vm"
    if (
        network and not isinstance(explicit, str)
        and mount in {"nfs", "nfs4", "cifs", "smb", "smb2", "smb3", "sshfs", "fuse.sshfs"}
    ):
        return "inherit"
    return "wal"


# Copied from hermes-agent v2026.8.31 gateway/hosted_rooms.py:49,1122-1135 and
# v1.0.2 hermes_cli/sqlite_util.py:49-57; changes: inject waits.
def apply_journal(db: sqlite3.Connection, machine: Machine, action: str) -> None:
    if action == "inherit":
        return
    for attempt in range(8):
        try:
            mode = _probe_mode(db, machine)
            if mode == "wal":
                return
            if action == "delete" and mode is None:
                raise sqlite3.OperationalError("could not verify journal mode before configured DELETE")
            if action == "wal":
                if mode is not None:
                    _enable_wal(db, machine)
            elif mode is not None:
                if action == "reset-delete":
                    # v0.23.1:hermes_state_wal.py:450-485: best effort unless DELETE was explicit.
                    with suppress(sqlite3.OperationalError):
                        _set_delete(db)
                    return
                actual = _set_delete(db)
                if action == "delete" and actual != "delete":
                    raise sqlite3.OperationalError("SQLite refused configured journal_mode=DELETE")
            return
        except sqlite3.OperationalError as exc:
            if str(exc).lower() != "database is locked" or attempt == 7:
                raise
            machine.pause(0.01 * (2**attempt))


# Copied from hermes-agent v0.23.1 hermes_state_wal.py:62-83; changes: inject waits.
def _probe_mode(db: sqlite3.Connection, machine: Machine) -> str | None:
    for _ in range(4):
        try:
            row = db.execute("PRAGMA journal_mode").fetchone()
        except sqlite3.OperationalError as exc:
            if "disk i/o error" not in str(exc).lower():
                return None
            machine.pause(0.05)
            continue
        mode = row[0] if row else None
        if isinstance(mode, bytes):
            try:
                mode = mode.decode("ascii")
            except UnicodeDecodeError:
                return None
        return str(mode).strip().lower() if mode is not None else None
    return None


# Copied from hermes-agent v0.23.1 hermes_state_wal.py:419-437; changes: DELETE-only caller.
def _set_delete(db: sqlite3.Connection) -> str:
    try:
        row = db.execute("PRAGMA busy_timeout").fetchone()
        timeout = int(row[0]) if row and row[0] is not None else 0
    except (sqlite3.OperationalError, TypeError, ValueError):
        timeout = 0
    db.execute("PRAGMA busy_timeout=0")
    try:
        row = db.execute("PRAGMA journal_mode=DELETE").fetchone()
        return str(row[0]).strip().lower() if row and row[0] is not None else ""
    finally:
        with suppress(sqlite3.OperationalError):
            db.execute(f"PRAGMA busy_timeout={timeout}")


# Copied from hermes-agent v0.23.1 hermes_state_wal.py:29,355-415; changes: inject waits;
# omit diagnostics and connection-local companions.
def _enable_wal(db: sqlite3.Connection, machine: Machine) -> None:
    try:
        db.execute("PRAGMA journal_mode=WAL").fetchone()
        return  # Silent refusal already leaves the current mode in place.
    except sqlite3.OperationalError as exc:
        error = str(exc).lower()
        if not any(marker in error for marker in ("disk i/o error", "locking protocol", "not authorized")):
            raise
        if "disk i/o error" in error:
            for _ in range(2):
                machine.pause(0.05)
                try:
                    row = db.execute("PRAGMA journal_mode=WAL").fetchone()
                except sqlite3.OperationalError as retry:
                    if "disk i/o error" not in str(retry).lower():
                        raise
                    continue
                if row and row[0] == "wal":
                    return
                break
        if _probe_mode(db, machine) in {"wal", None}:
            raise
        # Both mode pragmas failed; the connection keeps its current mode.
        with suppress(sqlite3.OperationalError):
            _set_delete(db)


# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/_hosted_rooms_schema.py:25-126;
# changes: omit the owed-revokes tail for releases before 0.23.1.
_REMOTE_RUN_IDENTITY_COLUMNS = (
    "room_id", "home_install_id", "authority_gateway_id", "authority_epoch", "member_id", "target_install_id",
    "target_profile", "task_id", "execution_generation")
_REMOTE_RUNS_BODY = """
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
        """
# Executed in this exact order on first open / migration.
_SCHEMA_DDL = (
    """CREATE TABLE IF NOT EXISTS hosted_rooms (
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
        )""",
    """CREATE TABLE IF NOT EXISTS hosted_room_events (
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
        )""",
    """CREATE TABLE IF NOT EXISTS hosted_room_retired_ids (
            room_id TEXT PRIMARY KEY,
            retired_at REAL NOT NULL
        )""",
    """CREATE TABLE IF NOT EXISTS hosted_room_links (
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
            PRIMARY KEY (room_id, member_id)
        )""", f"CREATE TABLE IF NOT EXISTS hosted_room_remote_runs ({_REMOTE_RUNS_BODY})",
    """CREATE TABLE IF NOT EXISTS hosted_room_revoked_grants (
            scope_key TEXT PRIMARY KEY,
            expires_at REAL NOT NULL,
            revoked_before REAL NOT NULL
        )""",
    """CREATE TABLE IF NOT EXISTS hosted_room_peer_reservations (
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
        )""",
    # A revoke the home still owes a member's gateway for a grant whose route it dropped. Not a room
    # dependent: it outlives the room's purge, and goes once revoked or past the grant's expiry. A held
    # row is a longer-lived grant a later one replaced: it waits for the room's end (Disband).
    """CREATE TABLE IF NOT EXISTS hosted_room_owed_revokes (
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
        )""")


# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/_hosted_rooms_schema.py:184-200
# and v2026.8.31 gateway/hosted_rooms.py:553-568; changes: inline constant actor serialization.
_LEGACY_ACTOR_JSON = '{"id":"legacy","kind":"system"}'
_LEGACY_COLUMNS = (
    ("hosted_rooms", "authority_gateway_id", "TEXT NOT NULL", "'legacy'"),
    ("hosted_rooms", "authority_epoch", "INTEGER NOT NULL", "1"),
    ("hosted_rooms", "event_bytes", "INTEGER NOT NULL", "0"),
    ("hosted_room_events", "actor_json", "TEXT NOT NULL", f"'{_LEGACY_ACTOR_JSON}'"),
    ("hosted_room_events", "authority_epoch", "INTEGER", None))
_EVENT_BYTES_BACKFILL = """UPDATE hosted_rooms
                  SET event_bytes=COALESCE((
                      SELECT SUM(
                          length(CAST(event_id AS BLOB)) +
                          length(CAST(kind AS BLOB)) +
                          length(CAST(actor_json AS BLOB)) +
                          length(CAST(payload_json AS BLOB))
                      )
                      FROM hosted_room_events
                      WHERE hosted_room_events.room_id=hosted_rooms.room_id
                  ), 0) WHERE {where}"""

LEGACY_DEFAULTS = {(t, c): value for t, c, _, value in _LEGACY_COLUMNS if value is not None}


# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/_hosted_rooms_schema.py:127-151;
# changes: one required-column tuple for each schema era.
def _parse_ddl_columns(ddl: str) -> tuple[str, frozenset[str]]:
    match = re.search(r"EXISTS (\w+)", ddl)
    if match is None:
        raise ValueError(f"hosted rooms DDL missing table name: {ddl!r}")
    return (
        match.group(1),
        frozenset(re.findall(r"^\s*(\w+) (?:TEXT|INTEGER|REAL)\b", ddl.split("(", 1)[1], re.MULTILINE)),
    )


_REQUIRED_COLUMNS = tuple(_parse_ddl_columns(ddl) for ddl in _SCHEMA_DDL)
_REMOTE_RUN_SCHEMA_COLUMNS = _REQUIRED_COLUMNS[4][1]

_RETIRE_FROM_ROOMS = (
    "INSERT OR IGNORE INTO hosted_room_retired_ids (room_id, retired_at)"
    " SELECT room_id, disbanded_at FROM hosted_rooms WHERE {where}")


# Current when the table has every column and its primary key is the whole receipt key.
def _remote_run_schema_current(conn: sqlite3.Connection, columns: tuple[str, ...]) -> bool:
    if not _REMOTE_RUN_SCHEMA_COLUMNS.issubset(columns):
        return False
    pk_rows = [row for row in conn.execute("PRAGMA table_info(hosted_room_remote_runs)") if row[5]]
    ordered = tuple(str(row[1]) for row in sorted(pk_rows, key=lambda row: int(row[5])))
    return ordered == _REMOTE_RUN_IDENTITY_COLUMNS


# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/_hosted_rooms_schema.py:154-176;
# changes: none to statements/order; use pass-local table_info helper.
def _migrate_remote_run_schema(conn: sqlite3.Connection) -> None:
    """Fence legacy receipts behind a complete authority-lineage key."""
    columns = column_names(conn, "hosted_room_remote_runs")
    if _remote_run_schema_current(conn, columns):
        return
    conn.execute("DROP TABLE IF EXISTS hosted_room_remote_runs_migrating")
    conn.execute(f"CREATE TABLE hosted_room_remote_runs_migrating ({_REMOTE_RUNS_BODY})")
    if columns:
        fallbacks = (("home_install_id", "'legacy'"), ("authority_gateway_id", "'legacy'"),
                     ("authority_epoch", "1"))
        home, gateway, epoch = (column if column in columns else default for column, default in fallbacks)
        conn.execute(
            f"""INSERT OR IGNORE INTO hosted_room_remote_runs_migrating(
                    room_id, home_install_id, authority_gateway_id,
                    authority_epoch, member_id, task_id,
                    execution_generation, target_install_id, target_profile,
                    run_id, session_id, created_at, updated_at
                )
                SELECT room_id, {home}, {gateway}, {epoch}, member_id, task_id,
                       execution_generation, target_install_id, target_profile,
                       run_id, session_id, created_at, updated_at
                  FROM hosted_room_remote_runs""")
    conn.execute("DROP TABLE hosted_room_remote_runs")
    conn.execute("ALTER TABLE hosted_room_remote_runs_migrating RENAME TO hosted_room_remote_runs")


# Copied from hermes-agent v1.0.2 persistence/sqlite/gateway/_hosted_rooms_schema.py:203-213;
# changes: render early backfill without WHERE 1 (v2026.8.31:gateway/hosted_rooms.py:574-587).
def _migrate_legacy_columns(conn: sqlite3.Connection, *, backfill_where: bool) -> None:
    """Add columns draft schemas lacked; backfill event_bytes when first introduced."""
    columns: dict[str, tuple[str, ...]] = {}
    for table, column, declaration, default in _LEGACY_COLUMNS:
        if table not in columns:
            columns[table] = column_names(conn, table)
        if column not in columns[table]:
            conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {declaration}"
                         + (f" DEFAULT {default}" if default is not None else ""))
    if "event_bytes" not in columns["hosted_rooms"]:
        conn.execute(_EVENT_BYTES_BACKFILL.format(where="1") if backfill_where
                     else _EVENT_BYTES_BACKFILL.removesuffix(" WHERE {where}"))


# Copied from hermes-agent v2026.8.31 gateway/hosted_rooms.py:53-131,195-202,606-653,
# v0.22.7 gateway/hosted_rooms.py:398-407 and v0.23.1 gateway/hosted_rooms.py:423-432;
# changes: derive the equal required columns from declarations and parameterize the two additions.
def schema_current(db: sqlite3.Connection, *, kind_index: bool, owed_revokes: bool) -> bool:
    required = _REQUIRED_COLUMNS if owed_revokes else _REQUIRED_COLUMNS[:-1]
    actual = [column_names(db, table) for table, _ in required]
    return (
        all(
            columns.issubset(present)
            and (table != "hosted_room_remote_runs" or _remote_run_schema_current(db, present))
            for (table, columns), present in zip(required, actual, strict=True)
        )
        and has_object(db, "index", "idx_hosted_room_events_cursor")
        and (not kind_index or has_object(db, "index", "idx_hosted_room_events_kind"))
    )


# Copied from hermes-agent v2026.8.31 gateway/hosted_rooms.py:440-603,
# v2026.9.21 gateway/hosted_rooms.py:373-384 and v0.23.1 gateway/hosted_rooms.py:407-420;
# changes: use shared statement constants, preserve the first era's index SQL and parameterize additions.
def initialize(
    db: sqlite3.Connection, *, early_index: bool, backfill_where: bool, kind_index: bool, owed_revokes: bool
) -> None:
    for statement in _SCHEMA_DDL if owed_revokes else _SCHEMA_DDL[:-1]:
        db.execute(statement)
    _migrate_legacy_columns(db, backfill_where=backfill_where)
    db.execute(_RETIRE_FROM_ROOMS.format(where="disbanded_at IS NOT NULL"))
    _migrate_remote_run_schema(db)
    cursor = "CREATE INDEX IF NOT EXISTS idx_hosted_room_events_cursor"
    db.execute(cursor + ("\n           " if early_index else " ") + "ON hosted_room_events(room_id, seq)")
    if kind_index:
        db.execute(
            "CREATE INDEX IF NOT EXISTS idx_hosted_room_events_kind ON hosted_room_events(room_id, kind, seq)"
        )
    if not schema_current(db, kind_index=kind_index, owed_revokes=owed_revokes):
        raise sqlite3.DatabaseError("hosted room schema migration did not complete")


def open_pending(state: State) -> bool:
    return state.extra.unreadable or state.extra.import_pending or state.extra.journal_pending


# Original: the release raises out of this open; roll back the bound atomic group and report damage.
def prepare(
    db: sqlite3.Connection, state: State, *, kind_index: bool = False, owed_revokes: bool = False,
    early_index: bool = False, backfill_where: bool = True,
) -> None:
    if state.extra.unreadable:
        state.stop("room-open", "Cannot read hosted-room placement schema.")
    try:
        current = schema_current(db, kind_index=kind_index, owed_revokes=owed_revokes)
        if state.extra.import_pending or not current:
            initialize(db, early_index=early_index, backfill_where=backfill_where,
                       kind_index=kind_index, owed_revokes=owed_revokes)
    except sqlite3.Error:
        state.stop("room-open", "Hosted-room schema initialization failed; original data retained.")


# Copied from hermes-agent v2026.9.21 gateway/hosted_rooms_legacy_import.py:50-112 and
# v0.23.0 gateway/hosted_rooms_legacy_import.py:21-29; changes: accept owned reader from overlay.
def copy_legacy_rooms(target: sqlite3.Connection, legacy: sqlite3.Connection, *, skip_claims: bool) -> int:
    copied_rooms = []
    existing = {str(row[0]) for row in target.execute("SELECT room_id FROM hosted_rooms")}
    names = [str(row[0]) for row in legacy.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name GLOB 'hosted_room*'")]
    for name in sorted(names, key=lambda name: (name != "hosted_rooms", name)):
        if name in ("hosted_room_driver_leases", IMPORT_TABLE) or name.endswith(("_next", "_migrating")):
            continue
        if skip_claims and name == "hosted_room_router_claims":
            continue
        copied = _copy_table(target, legacy, name, existing)
        if name == "hosted_rooms":
            copied_rooms = copied
    if copied_rooms and "event_bytes" not in column_names(legacy, "hosted_rooms"):
        where = f"room_id IN ({', '.join('?' * len(copied_rooms))})"
        target.execute(_EVENT_BYTES_BACKFILL.format(where=where), copied_rooms)
    return len(copied_rooms)


# Copied from hermes-agent v2026.9.21 gateway/hosted_rooms_legacy_import.py:50-66,90-108;
# changes: extract per-table logic; return only copied parent IDs; preserve SQL and iteration.
def _copy_table(
    target: sqlite3.Connection, legacy: sqlite3.Connection, name: str, existing: set[str]
) -> list[str]:
    if not has_object(target, "table", name):
        target.execute(str(legacy.execute(
            "SELECT sql FROM sqlite_master WHERE type='table' AND name=?", (name,)).fetchone()[0]))
    source_columns = column_names(legacy, name)
    target_columns = column_names(target, name)
    pairs = [(column, column) for column in source_columns if column in target_columns]
    pairs.extend((column, default) for (table, column), default in LEGACY_DEFAULTS.items()
                 if table == name and column in target_columns and column not in source_columns)
    if not pairs:
        return []
    columns = [column for column, _ in pairs]
    rows = legacy.execute(f"SELECT {', '.join(expr for _, expr in pairs)} FROM {name}")
    if "room_id" in columns:
        room_index = columns.index("room_id")
        selected = (row for row in rows if str(row[room_index]) not in existing)
        verb = "INSERT"
    else:
        selected = iter(rows)
        verb = "INSERT OR IGNORE"
    copied_rooms = []
    if name == "hosted_rooms":
        parent_rows = list(selected)
        copied_rooms = [str(row[columns.index("room_id")]) for row in parent_rows]
        selected = iter(parent_rows)
    target.executemany(
        f"{verb} INTO {name} ({', '.join(columns)}) VALUES ({', '.join('?' * len(columns))})", selected)
    return copied_rooms


# Copied from hermes-agent v2026.9.21 gateway/hosted_rooms_legacy_import.py:115-143;
# changes: overlay reader and clock; report failed copy rather than caching it as settled (G11).
def import_rooms(db: sqlite3.Connection, state: State, *, skip_claims: bool) -> None:
    if not state.extra.import_pending:
        return
    try:
        db.execute("SAVEPOINT legacy_import")
        try:
            copied = _read_legacy(db, state.home, skip_claims=skip_claims)
        except (OSError, sqlite3.Error, UpgradeError):
            db.execute("ROLLBACK TO legacy_import")
            db.execute("RELEASE legacy_import")
            state.hold("G11", "The pre-isolation room source could not be imported; no receipt was recorded.")
            return
        db.execute(
            f"CREATE TABLE IF NOT EXISTS {IMPORT_TABLE} "
            "(source TEXT PRIMARY KEY, imported_at REAL NOT NULL, rooms INTEGER NOT NULL)"
        )
        db.execute(
            f"INSERT OR IGNORE INTO {IMPORT_TABLE} (source, imported_at, rooms) VALUES (?, ?, ?)",
            (STATE_DB, state.machine.now().timestamp(), copied),
        )
        db.execute("RELEASE legacy_import")
    except sqlite3.Error:
        state.stop("G11", "The pre-isolation room import could not restore its copy or record its receipt.")


# Original: a zero-row receipt requires established absence, not an inaccessible database family.
def _read_legacy(target: sqlite3.Connection, home: HomeView, *, skip_claims: bool) -> int:
    entry = home.info(STATE_DB, follow_symlinks=False)
    if entry is None and not any(
        home.info(STATE_DB + suffix, follow_symlinks=False) for suffix in ("-wal", "-shm", "-journal")
    ):
        return 0
    if not home.store_exists(STATE_DB):
        raise OSError("Legacy room source is not readable as a file")
    if home.location(STATE_DB) == home.location(SHARED_DB):
        raise OSError("Legacy room source aliases its destination")
    legacy = home.store_reader(STATE_DB)
    return copy_legacy_rooms(target, legacy, skip_claims=skip_claims)
