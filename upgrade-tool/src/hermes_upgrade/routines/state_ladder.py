"""Versioned open helpers shared by later schema ladder rungs."""

from sqlite3 import Connection, Error, OperationalError

from hermes_upgrade.lib import sqlitex
from hermes_upgrade.passes.state_open_memory import State, ladder_version, stamp_at_entry, version


# Original: the release takes its fresh branch only if no stamp row exists.
def fresh_pending(db: Connection, state: State) -> bool:
    return sqlitex.has_column(db, "schema_version", "version") and version(db) is None


# Copied from hermes-agent v0.23.6 persistence/sqlite/_schema.py:1143-1156; changes: inject writers.
def fresh(db: Connection, state: State, *, stamp: int) -> None:
    try:
        stamp_at_entry(db, state)
        if state.extra.ladder_version is None and sqlitex.has_column(db, "schema_version", "version"):
            db.execute("INSERT INTO schema_version(version) VALUES(?)", (stamp,))
            db.executemany(
                "INSERT OR IGNORE INTO state_meta(key,value) VALUES(?,?)",
                [
                    ("store_instance_id", state.machine.new_uuid()),
                    ("store_created_at_utc", state.machine.now().isoformat()),
                    ("message_uid_backfill", "1"),
                    ("legacy_refusal_repair", "1"),
                ],
            )
    except Error:
        state.stop("Q01", "Fresh state.db version or provenance could not be published; open stopped.")


# Original: the supported existing ladder, separate from the no-row branch.
def advance_pending(db: Connection, state: State, *, stamp: int) -> bool:
    return state.extra.fts5 and 25 <= ladder_version(db, state) < stamp


# Copied from hermes-agent v0.23.6 persistence/sqlite/_schema.py:1335-1336; changes: scoped stop.
def advance(db: Connection, state: State, *, stamp: int) -> None:
    if advance_pending(db, state, stamp=stamp):
        try:
            db.execute("UPDATE schema_version SET version=?", (stamp,))
        except Error:
            state.stop("S11", "Schema version could not be published; open stopped.")


# Copied from hermes-agent v0.23.6 persistence/sqlite/_schema.py:1193-1204; changes: scoped stop.
def best_effort(db: Connection, state: State, sql: str, *, source: str) -> None:
    try:
        with state.suppressed(OperationalError, source=source):
            try:
                db.execute(sql)
            except OperationalError as error:
                if state.extra.fts5 and sqlitex.is_lock_error(error):
                    state.stop("S11", "Ladder write hit a SQLite lock; open stopped before publishing.")
                raise
    except Error:
        state.stop("state-open", "Numbered schema rung failed; open stopped.")


# Original: S11 damage policy for structurally eligible rows, without treating malformed data as JSON.
def damaged(db: Connection, state: State, edge: str) -> None:
    if db.execute(
        f"SELECT 1 FROM sessions WHERE ({edge}) AND model_config IS NOT NULL AND "
        "CASE WHEN json_valid(model_config) THEN json_type(model_config) <> 'object' ELSE 1 END LIMIT 1"
    ).fetchone():
        state.extra.ladder_json_unsettled = True
        state.hold("S11", "An eligible session has malformed or non-object model configuration; retained it.")
