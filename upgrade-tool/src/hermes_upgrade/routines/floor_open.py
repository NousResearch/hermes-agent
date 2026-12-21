"""Schema 25 writable-open units shared by the earliest dated releases."""

import json
from contextlib import closing
from datetime import UTC
from functools import cache, partial
from sqlite3 import Connection, Error, OperationalError, connect

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.lib.writers.jsonfiles import build_schema_columns
from hermes_upgrade.passes.api import Variant
from hermes_upgrade.passes.state_open_memory import (
    State,
    cache_pending,
    ladder_version,
    save_cache,
    stamp_at_entry,
    version,
)

from .floor_ddl import COPY_SQL, DEFERRED_INDEX_SQL, HEAL_DDL, INDEX_SQL
from .floor_ddl import SCHEMA_SQL as FLOOR_SCHEMA

# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:809-814; changes: fold string.
PLATFORM_INDEX = (
    "CREATE INDEX IF NOT EXISTS idx_messages_platform_msg_id ON messages(session_id, "
    "platform_message_id) WHERE platform_message_id IS NOT NULL"
)


# Original: immutable early reference, without deferred DDL from later releases.
@cache
def _reference(recipe: str, platform, extra: str) -> tuple[dict, set[str], dict[str, str]]:
    image = build_schema_columns("0.20.1", recipe, platform=platform)
    with closing(connect(":memory:")) as db:
        for statement in sqlitex.statements(recipe + extra + PLATFORM_INDEX + ";"):
            db.execute(statement)
        indexes = {
            r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='index' AND sql IS NOT NULL")
        }
        triggers = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type='trigger'"))
    return json.loads(image.data)["tables"], indexes, triggers


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:785-785; changes: scoped stop.
def base(db: Connection, state: State, *, recipe: str) -> None:
    try:
        for statement in sqlitex.statements(recipe):
            db.execute(statement)
    except Error:
        state.stop("Q01", "Base state declaration failed; open stopped.")


# Original: immutable probe for early declarations, with no later deferred objects.
def declaration_pending(db: Connection, state: State, *, recipe: str, extra: str) -> bool:
    if cache_pending(state):
        return True
    base, indexes, triggers = _reference(recipe, state.machine.platform, extra)
    tables = state.extra.schema_cache if state.extra.schema_cache is not None else base
    if any(not sqlitex.table_exists(db, table) for table in base):
        return True
    if any(
        (live := sqlitex.columns(db, table)) and not cols.keys() <= live.keys()
        for table, cols in tables.items()
    ):
        return True
    live_indexes = {r[0] for r in db.execute("SELECT name FROM sqlite_master WHERE type='index'")}
    live_triggers = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type='trigger'"))
    if state.target in ("0.21.2", "0.21.3"):
        return not indexes <= live_indexes or any(
            live_triggers.get(name) != sql for name, sql in triggers.items()
        )
    return not (indexes <= live_indexes and triggers.keys() <= live_triggers.keys())


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:533-575; changes: overlay cache writer.
def columns(db: Connection, state: State, *, recipe: str) -> None:
    tables = state.extra.schema_cache
    if tables is None:
        image = build_schema_columns(state.target, recipe, platform=state.machine.platform)

        tables = json.loads(image.data)["tables"]
        save_cache(state, image)
    for table, cols in tables.items():
        try:
            live = sqlitex.columns(db, table)
        except OperationalError:
            continue
        for name, kind in cols.items():
            if live and name not in live:
                try:
                    db.execute(f"ALTER TABLE {sqlitex.q(table)} ADD COLUMN {sqlitex.q(name)} {kind}")
                except OperationalError:
                    continue


# Copied from hermes-agent v2026.9.11 hermes_state_schema.py:287-319; changes: shared statement splitter.
def _deferred_statements(db: Connection, extra: str, *, skip_identical: bool):
    if not skip_identical:
        yield from sqlitex.statements(extra)
        return
    live = dict(db.execute("SELECT name,sql FROM sqlite_master WHERE type='trigger'"))
    drop = None
    for stmt in sqlitex.statements(extra):
        if stmt.upper().startswith("DROP TRIGGER IF EXISTS "):
            drop = stmt
            continue
        if stmt.upper().startswith("CREATE TRIGGER IF NOT EXISTS "):
            desired = stmt.replace("IF NOT EXISTS ", "", 1).rstrip(";")
            if live.get(desired.split(None, 3)[2]) == desired:
                drop = None
                continue
        if drop:
            yield drop
            drop = None
        yield stmt


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:809-820; changes: staged stop.
def deferred(db: Connection, state: State, *, extra: str = DEFERRED_INDEX_SQL) -> None:
    with state.suppressed(OperationalError, source="v2026.8.13:hermes_state_schema.py:809-816"):
        db.execute(PLATFORM_INDEX)
    for statement in _deferred_statements(db, extra, skip_identical=state.target in ("0.21.2", "0.21.3")):
        try:
            db.execute(statement)
        except Error:
            state.stop("Q01", "Deferred schema statement failed; schema open stopped.")


# Original: bind an exact DDL unit to each phase.
def declaration(
    since: str = "0.20.1", recipe: str = FLOOR_SCHEMA, extra: str = DEFERRED_INDEX_SQL
) -> Variant:
    return Variant(
        "state-declared-schema",
        since,
        partial(declaration_pending, recipe=recipe, extra=extra),
        phases={
            "base": partial(base, recipe=recipe),
            "columns": partial(columns, recipe=recipe),
            "deferred": partial(deferred, extra=extra),
        },
    )


# Copied from hermes-agent v2026.8.13 hermes_state.py:731-765; changes: inject pause.
def _probe(db: Connection, pause) -> str:
    for _ in range(4):
        try:
            return _mode(db, "PRAGMA journal_mode")
        except UnicodeDecodeError:
            return ""
        except OperationalError as error:
            if "disk i/o error" not in str(error).lower():
                return ""
            pause(0.05)
    return ""


# Original: normalize a PRAGMA result cell.
def _mode(db: Connection, statement: str) -> str:
    row = db.execute(statement).fetchone()
    if row is None or row[0] is None:
        return ""
    value = row[0]
    return (value.decode("ascii") if isinstance(value, bytes) else str(value)).strip().lower()


# Copied from hermes-agent v2026.8.13 hermes_state.py:1126-1140; changes: fixed DELETE argument.
def _delete(db: Connection) -> str:
    timeout = db.execute("PRAGMA busy_timeout").fetchone()[0]
    db.execute("PRAGMA busy_timeout=0")
    try:
        return _mode(db, "PRAGMA journal_mode=DELETE")
    finally:
        db.execute(f"PRAGMA busy_timeout={timeout}")


# Original: immutable header says whether default WAL work is needed.
def journal_pending(db: Connection, state: State) -> bool:
    return state.extra.enable_wal


# Copied from hermes-agent v2026.8.13 hermes_state.py:1000-1123; changes: staged diagnostics.
def journal(db: Connection, state: State, *, verified_wal: bool = False) -> None:
    if not journal_pending(db, state) and state.extra.journal_policy == "wal":
        return
    pause = state.machine.pause
    current = _probe(db, pause)
    if current == "wal":
        return
    try:
        if state.extra.journal_policy == "delete":
            if not current or _delete(db) != "delete":
                raise OperationalError("cannot verify configured DELETE mode")
        elif state.extra.journal_policy == "vulnerable":
            if current:
                with state.suppressed(OperationalError, source="v2026.8.13:hermes_state.py:1140-1201"):
                    _delete(db)
        elif current or not verified_wal:
            _early_wal(db, state, best_effort_delete=verified_wal)
    except OperationalError:
        state.stop("Q04", "SQLite refused journal-mode setup; open stopped.")


# Copied from hermes-agent v2026.8.13 hermes_state.py:1045-1123; changes: inject pause, omit logging.
def _early_wal(db: Connection, state: State, *, best_effort_delete: bool = False) -> None:
    try:
        _mode(db, "PRAGMA journal_mode=WAL")
    except OperationalError as error:
        text = str(error).lower()
        if not any(marker in text for marker in ("disk i/o error", "locking protocol", "not authorized")):
            raise
        if "disk i/o error" in text:
            for _ in range(2):
                state.machine.pause(0.05)
                try:
                    if _mode(db, "PRAGMA journal_mode=WAL") == "wal":
                        return
                    break
                except OperationalError as retry:
                    if "disk i/o error" not in str(retry).lower():
                        raise
        if _probe(db, state.machine.pause) in ("wal", ""):
            raise
        # v2026.9.11:hermes_state_wal.py:299-305 reads back if DELETE also fails.
        if best_effort_delete:
            try:
                _delete(db)
            except OperationalError:
                _probe(db, state.machine.pause)
        else:
            _delete(db)


# Original: admission probe without transactions.
def routing_pending(db: Connection, state: State) -> bool:
    pk = sqlitex.state_primary_key(db, "gateway_routing")
    return pk is not None and pk != ("scope", "session_key")


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:600-648; changes: scoped stop.
def routing(db: Connection, state: State) -> None:
    if not routing_pending(db, state):
        return
    try:
        db.execute("ALTER TABLE gateway_routing RENAME TO gateway_routing_legacy_pk")
        db.execute("""CREATE TABLE gateway_routing (
    scope TEXT NOT NULL DEFAULT '',
    session_key TEXT NOT NULL,
    entry_json TEXT NOT NULL,
    updated_at REAL NOT NULL,
    PRIMARY KEY (scope, session_key)
)""")
        db.execute(
            "INSERT OR REPLACE INTO gateway_routing (scope, session_key, entry_json, updated_at) "
            "SELECT COALESCE(scope,''),session_key,entry_json,updated_at "
            "FROM gateway_routing_legacy_pk ORDER BY updated_at ASC"
        )
        db.execute("DROP TABLE gateway_routing_legacy_pk")
    except Error:
        state.stop("Q01", "Routing primary key rebuild failed; schema open stopped.")


# Original: distinguish absent and task-keyed stores.
def usage_pending(db: Connection, state: State) -> bool:
    pk = sqlitex.state_primary_key(db, "session_model_usage")
    return pk is not None and "task" not in pk


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:669-768; changes: settings own FK window.
def usage(db: Connection, state: State) -> None:
    if usage_pending(db, state):
        with state.suppressed(OperationalError, source="v2026.8.13:hermes_state_schema.py:704-768"):
            db.execute("ALTER TABLE session_model_usage RENAME TO session_model_usage_legacy_pk")
            db.execute(HEAL_DDL)
            db.execute(COPY_SQL)
            db.execute("DROP TABLE session_model_usage_legacy_pk")
            for statement in INDEX_SQL:
                db.execute(statement)


# Original: distinguish an existing version row from an empty version table.
def fresh_pending(db: Connection, state: State) -> bool:
    return sqlitex.has_column(db, "schema_version", "version") and version(db) is None


# Original: separate SQLite stamp/seed publication preserves earlier autocommitted work on failure.
def _seed(db: Connection, state: State, stamp: int, *, provenance: bool = False) -> None:
    state.extra.floor_fresh = True
    try:
        db.execute("INSERT INTO schema_version(version) VALUES(?)", (stamp,))
        if provenance:
            db.executemany(
                "INSERT OR IGNORE INTO state_meta(key,value) VALUES (?,?)",
                (
                    ("store_instance_id", state.machine.new_uuid()),
                    ("store_created_at_utc", state.machine.now().astimezone(UTC).isoformat()),
                ),
            )
    except Error:
        state.stop("Q01", "Fresh state.db version or provenance could not be published; open stopped.")


# Copied from hermes-agent v2026.8.13 hermes_state_schema.py:860-866; changes: scoped stop.
def fresh(db: Connection, state: State) -> None:
    if fresh_pending(db, state):
        _seed(db, state, 25)


# Copied from hermes-agent v2026.8.16 hermes_state_schema.py:883-891; changes: scoped stop.
def fresh_26(db: Connection, state: State) -> None:
    stamp_at_entry(db, state)
    if state.extra.ladder_version is None and sqlitex.has_column(db, "schema_version", "version"):
        _seed(db, state, 26)


# Copied from hermes-agent v2026.8.31 hermes_state_schema.py:1051-1070; changes: inject time and UUID.
def fresh_26_with_provenance(db: Connection, state: State, *, stamp: int = 26) -> None:
    stamp_at_entry(db, state)
    if state.extra.ladder_version is None and sqlitex.has_column(db, "schema_version", "version"):
        _seed(db, state, stamp, provenance=True)


# Original: the existing-store stamp is conditioned on a usable FTS5 runtime.
def advance_26_pending(db: Connection, state: State) -> bool:
    return state.extra.fts5 and ladder_version(db, state) == 25


# Copied from hermes-agent v2026.8.16 hermes_state_schema.py:1155-1163; changes: admitted floor only.
def advance_26(db: Connection, state: State) -> None:
    if not state.extra.search_blocked and advance_26_pending(db, state):
        try:
            db.execute("UPDATE schema_version SET version=26")
        except Error:
            state.stop("Q01", "Schema version could not be published; open stopped.")


# Original: the floor has no supported pre-25 input; native CJK cannot run offline.
def never_pending(db: Connection, state: State) -> bool:
    return False


# Original: unreachable on supported floor inputs, or deferred by the native CJK notice.
def no_work(db: Connection, state: State) -> None:
    return None
