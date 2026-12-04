"""The declared key of the ``messages`` table: the one-time rebuild that installs it where the table has none.

``SCHEMA_SQL`` declares ``id INTEGER PRIMARY KEY AUTOINCREMENT``, so the rowid alias names every appended row and
``_INSERT_MESSAGE_SQL`` binds no ``id``. A table created before that declaration, or left by conversion tooling,
keeps a keyless ``id``: ``CREATE TABLE IF NOT EXISTS`` and ``ALTER TABLE ADD COLUMN`` never re-declare a column, and
SQLite cannot ALTER a primary key. Every row appended on such a store was therefore stored with a NULL id, and each
read that names rows by id (``MessageId(int(row["id"]))`` on the transcript read, the coverage matcher in a compaction
commit) raised ``TypeError``; a compaction commit that raises discards the summary the provider had already paid for
(#143402). The search triggers index by ``new.id``: NULL is an auto-assigned rowid on the inline layout, an orphan
no delete matches and a later id collides with, and no index entry at all on the external-content layout.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import time
from typing import TYPE_CHECKING, Optional

from hermes_startup_watchdog import report_startup_progress
from storage_errors import is_sqlite_lock_error

from .._schema_ddl import MESSAGE_UID_BACKFILL_CURSOR, MESSAGE_UID_BACKFILL_DONE, _q
from .fts_tables import _db_has_legacy_inline_fts, _fts_table_probe, _is_fts5_unavailable_error, _rebuild_fts_indexes

if TYPE_CHECKING:
    from .._holder import StoreHolder

# Pre-split logger identity so log filtering/capture is unchanged.
logger = logging.getLogger("hermes_state")

_ID_DECLARATION = "id INTEGER PRIMARY KEY AUTOINCREMENT"
# The rebuild declares the startup watchdog's lease, and re-declares it from inside its long statements: a
# multi-gigabyte store's takes longer than any single lease, and a startup whose lease lapses is respawned.
_STARTUP_PHASE = "state_db_messages_id_pk"
_STARTUP_LEASE_S = 600.0
_LEASE_EVERY_VM_STEPS = 10_000
_REBUILT_TABLE = "messages_rebuilt"
_ID_IS_KEYED_SQL = "SELECT 1 FROM pragma_table_info('messages') WHERE name = 'id' AND pk > 0"
_STORED_DDL_SQL = "SELECT sql FROM sqlite_master WHERE type = 'table' AND name = 'messages'"
# Indexes and triggers: automatic indexes (``sql IS NULL``) follow the new table's constraints on their own.
_ATTACHED_SQL = ("SELECT sql FROM sqlite_master WHERE tbl_name = 'messages' AND type IN ('index', 'trigger') "
                 "AND sql IS NOT NULL")
_RESET_UID_WALK_SQL = (f"DELETE FROM state_meta WHERE key = '{MESSAGE_UID_BACKFILL_CURSOR}' "
                       f"AND NOT EXISTS (SELECT 1 FROM state_meta WHERE key = '{MESSAGE_UID_BACKFILL_DONE}')")
# The head of a stored ``CREATE TABLE messages`` whose first column is the keyless ``id``: either name quoting, any
# plain type and constraint words (``id INTEGER NOT NULL``), up to the comma that ends the declaration. A first column
# carrying a parenthesised clause is not matched; the rebuild then leaves the table as it is.
_KEYLESS_HEAD = re.compile(
    r"""\A\s*CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(?:"messages"|messages|\[messages]|`messages`)\s*\(\s*"?id"?"""
    r"""(?:\s+[A-Za-z_][A-Za-z0-9_]*)*\s*,""",
    re.IGNORECASE,
)


def _id_is_keyed(cursor: sqlite3.Cursor) -> bool:
    return cursor.execute(_ID_IS_KEYED_SQL).fetchone() is not None


def _lease() -> None:
    """The startup lease; also the connection's progress handler while the rebuild runs (it must return None)."""
    report_startup_progress(_STARTUP_LEASE_S, phase=_STARTUP_PHASE)


def _foreign_key_violations(cursor: sqlite3.Cursor) -> int:
    return len(cursor.execute('PRAGMA foreign_key_check("messages")').fetchall())


def _swap_table(cursor: sqlite3.Cursor, check_foreign_keys: bool) -> tuple[int, list[str]]:
    """Create the keyed table from the stored DDL, copy every row, drop the keyless one and rename the new one into
    place. Returns the row count and the DDL of the indexes and triggers the dropped table carried."""
    ddl = cursor.execute(_STORED_DDL_SQL).fetchone()[0]
    attached = [row[0] for row in cursor.execute(_ATTACHED_SQL)]
    violations = _foreign_key_violations(cursor) if check_foreign_keys else 0
    data_columns = ", ".join(_q(row[1]) for row in cursor.execute('PRAGMA table_info("messages")') if row[1] != "id")
    head = _KEYLESS_HEAD.match(ddl)  # matched before the lock was taken; a peer's rebuild makes the key check above

    cursor.execute(f"CREATE TABLE {_REBUILT_TABLE} ({_ID_DECLARATION},{ddl[head.end():]}")
    # The key is the rowid alias, so a NULL id takes the row's number (the number the append path hands its caller)
    # and a row whose stored id differs from its rowid is renumbered to that id: the id is what rows are addressed by.
    cursor.execute(f"INSERT INTO {_REBUILT_TABLE} (id, {data_columns}) "
                   f"SELECT COALESCE(id, rowid), {data_columns} FROM messages")
    rows = cursor.execute(f"SELECT COUNT(*) FROM {_REBUILT_TABLE}").fetchone()[0]
    if rows != cursor.execute("SELECT COUNT(*) FROM messages").fetchone()[0]:
        raise RuntimeError("the messages rebuild did not copy every row")
    cursor.execute("DROP TABLE messages")  # its indexes and triggers go with it
    # The modern rename re-parses the whole schema, where the search views name a ``messages`` that does not exist
    # until the rename; nothing refers to the rebuilt table by its old name, so the rename has nothing to rewrite.
    cursor.execute("PRAGMA legacy_alter_table=ON")
    try:
        cursor.execute(f"ALTER TABLE {_REBUILT_TABLE} RENAME TO messages")
    finally:
        cursor.execute("PRAGMA legacy_alter_table=OFF")
    # Checked while enforcement is off (the copy could not have added one; rows orphaned before are kept).
    if check_foreign_keys and _foreign_key_violations(cursor) != violations:
        raise RuntimeError("the messages rebuild changed the table's foreign-key violations")
    # The message_uid backfill walks by rowid, so a walk already under way would skip rows renumbered behind it.
    cursor.execute(_RESET_UID_WALK_SQL)
    return rows, attached


def _create_attached(cursor: sqlite3.Cursor, sql: str) -> None:
    """Re-create an index or trigger dropped with the old table. A trigger this runtime's FTS5 cannot serve (a
    missing tokenizer) stays dropped, as on a runtime without FTS5; ``_init_fts`` restores the family when it can."""
    try:
        cursor.execute(sql)
    except sqlite3.OperationalError as exc:
        if not _is_fts5_unavailable_error(exc):
            raise


def _rebuild(cursor: sqlite3.Cursor, *, base_index: bool, trigram_index: bool,
             check_foreign_keys: bool) -> Optional[int]:
    """The rebuild as ONE write transaction, decided again under the lock: None when a peer process installed the key
    while this opener waited for it. Any failure rolls back to the keyless table."""
    cursor.execute("BEGIN IMMEDIATE")
    try:
        if _id_is_keyed(cursor):
            cursor.execute("ROLLBACK")
            return None
        rows, attached = _swap_table(cursor, check_foreign_keys)
        if base_index:
            _rebuild_fts_indexes(cursor, legacy=_db_has_legacy_inline_fts(cursor), include_trigram=trigram_index)
        for sql in attached:
            _create_attached(cursor, sql)
        cursor.execute("COMMIT")
    except BaseException:
        if cursor.connection.in_transaction:  # a failed COMMIT may have dropped it already
            cursor.execute("ROLLBACK")
        raise
    return rows


def heal_messages_id_pk(holder: StoreHolder, cursor: sqlite3.Cursor) -> bool:
    """Rebuild ``messages`` with ``id INTEGER PRIMARY KEY AUTOINCREMENT`` when ``id`` carries no key; True when the
    table was rebuilt. Runs on every writable open, like the other table-shape repairs.

    The replacement keeps the table's stored DDL apart from the ``id`` declaration, every row and every index and
    trigger, and both search indexes are regenerated from it (their sync triggers index by ``new.id``). A table the
    rebuild cannot copy (an id that is no integer, two rows with one id) is left as it is and the open proceeds on it,
    as it did before. A busy store raises its lock error for the open's lock patience to retry. Downgrading to a
    release without this rebuild is unsupported.
    """
    if _id_is_keyed(cursor):
        return False
    if _KEYLESS_HEAD.match(cursor.execute(_STORED_DDL_SQL).fetchone()[0]) is None:
        logger.warning("%s declares messages.id without a PRIMARY KEY, but not as the table's first column; the "
                       "table is left as it is, so rows appended without an id stay unreadable.", holder.db_path)
        return False
    # Probed outside the transaction: a probe that raises (a malformed vtable) fails the open where the FTS setup
    # would have. A detached family is left to the stale-index recovery path, which rebuilds it whole.
    base_index = not holder._fts_stale and _fts_table_probe(holder, cursor, "messages_fts") is True
    trigram_index = base_index and _fts_table_probe(holder, cursor, "messages_fts_trigram") is True
    foreign_keys = cursor.execute("PRAGMA foreign_keys").fetchone()[0]

    logger.info("%s declares messages.id without a PRIMARY KEY; rebuilding the table with the declared key",
                holder.db_path)
    # A whole table and both search indexes are rewritten, so the lease is renewed from inside the statements.
    _lease()
    conn = cursor.connection
    conn.set_progress_handler(_lease, _LEASE_EVERY_VM_STEPS)
    started = time.monotonic()
    cursor.execute("PRAGMA foreign_keys=OFF")  # a no-op inside a transaction, so taken first
    try:
        rows = _rebuild(cursor, base_index=base_index, trigram_index=trigram_index,
                        check_foreign_keys=bool(foreign_keys))
    except (sqlite3.OperationalError, sqlite3.IntegrityError) as exc:
        if isinstance(exc, sqlite3.OperationalError) and is_sqlite_lock_error(exc):
            raise
        logger.warning("%s declares messages.id without a PRIMARY KEY and could not be rebuilt (%s); the table is "
                       "left as it is, so rows appended without an id stay unreadable until an open rebuilds it.",
                       holder.db_path, exc)
        return False
    finally:
        conn.set_progress_handler(None, 0)
        cursor.execute(f"PRAGMA foreign_keys={'ON' if foreign_keys else 'OFF'}")
    if rows is None:
        return False
    indexes = " and regenerated its search indexes" if base_index else ""
    logger.warning("%s declared messages.id without a PRIMARY KEY, so every appended message was stored with a NULL "
                   "id; rebuilt the table with %s (%d rows in %.1fs)%s. Downgrading is unsupported.",
                   holder.db_path, _ID_DECLARATION, rows, time.monotonic() - started, indexes)
    return True
