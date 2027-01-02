"""The three files of a sqlite-v2 store and their schema.

``ddl/<file>.py`` holds each file's merged schema (``SQL``). ``initialize`` gives a blank file its schema on the
connection that will write it: page size and incremental auto-vacuum before the first table, WAL, then the schema, its
singleton rows and the file stamp (``application_id``, ``user_version``) in one transaction, so a stamped file always
carries its whole schema. ``check_stamp`` refuses a file of another kind or version before anything reads it.

A SQLite build without FTS5 or its trigram tokenizer leaves out the search indexes it cannot create, as the current store
does; ``restore_indexes`` adds them on a build that can.
"""

from __future__ import annotations

import functools
import importlib
import logging
import re
import sqlite3
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import sqlite_support

__all__ = [
    "FILES",
    "SCHEMA_VERSION",
    "STAMPS",
    "FtsDetailError",
    "Stamp",
    "StoreFileMissing",
    "StoreKindMismatch",
    "check_stamp",
    "enable_wal",
    "fts5_options",
    "guard_fts_ddl",
    "holds_data",
    "initialize",
    "is_blank",
    "refuse_unsafe_wal",
    "restore_indexes",
    "schema_drift",
    "statements",
    "tables",
    "version_refusal",
]

logger = logging.getLogger("hermes_state")

#: The schema version every file carries (``PRAGMA user_version``); 34..99 stay free for the legacy ladder. No upgrade
#: ladder exists between sqlite-v2 versions: a store at any other version is refused (``version_refusal``) and is
#: rebuilt from its legacy store by ``migrate-store``. 102 is the first revision that ships, so no store at an earlier
#: version exists outside development; the next revision needs an in-place upgrade.
SCHEMA_VERSION = 102

#: In creation order: state.db last, so a stamped state.db means its siblings were created before it.
FILES: tuple[str, ...] = ("payloads.db", "projections.db", "state.db")


@dataclass(frozen=True, slots=True)
class Stamp:
    """What a file of one kind carries in its header."""

    application_id: int
    user_version: int


#: 'HST1', 'HPJ1', 'HPL1' as big-endian ints.
STAMPS: dict[str, Stamp] = {
    "state.db": Stamp(1213420593, SCHEMA_VERSION),
    "projections.db": Stamp(1213221425, SCHEMA_VERSION),
    "payloads.db": Stamp(1213221937, SCHEMA_VERSION),
}


class StoreKindMismatch(sqlite3.DatabaseError):
    """A file at a sqlite-v2 path is not the kind, version or store the holder expects there (a legacy store, another
    file kind, a newer schema, another store's projections). Nothing was read or written."""


class StoreFileMissing(sqlite3.DatabaseError):
    """An existing store lacks a file that cannot be rebuilt (``payloads.db``); nothing was created in its place."""


class FtsDetailError(ValueError):
    """A contentless FTS5 table declared without ``detail=full``."""


_OPT_RE = re.compile(r"(\w+)\s*=\s*('(?:[^']|'')*'|\"[^\"]*\"|[^,\s)]+)")


def fts5_options(ddl: str) -> dict[str, str]:
    """Option map of a ``CREATE VIRTUAL TABLE ... USING fts5(...)`` statement (lower-cased keys, unquoted values)."""
    match = re.search(r"using\s+fts5\s*\((.*)\)\s*;?\s*$", ddl, re.IGNORECASE | re.DOTALL)
    if not match:
        return {}
    out: dict[str, str] = {}
    for key, value in _OPT_RE.findall(match.group(1)):
        if value[:1] in "'\"":
            value = value[1:-1].replace("''", "'")
        out[key.lower()] = value
    return out


def guard_fts_ddl(ddl: str) -> str:
    """``ddl`` unchanged, or ``FtsDetailError`` when it declares a contentless FTS5 table with ``detail`` other than
    ``full`` (a contentless table without full detail cannot serve snippets, phrase queries or deletes)."""
    options = fts5_options(ddl)
    if options.get("content", None) == "" and options.get("detail", "full").lower() != "full":
        raise FtsDetailError(f"contentless FTS5 table must keep detail=full (got detail={options['detail']})")
    return ddl


@functools.cache
def statements(file: str) -> tuple[str, ...]:
    """The schema statements of ``file`` (one of :data:`FILES`), in order, each FTS5 statement guarded."""
    text = importlib.import_module(f"{__package__}.ddl.{Path(file).stem}").SQL
    out: list[str] = []
    current = ""
    for line in text.splitlines(keepends=True):
        if not current and (not line.strip() or line.lstrip().startswith("--")):
            continue
        current += line
        if sqlite3.complete_statement(current):
            statement = current.strip()
            out.append(guard_fts_ddl(statement) if "fts5" in statement.lower() else statement)
            current = ""
    if current.strip():
        raise ValueError(f"ddl/{file}: trailing incomplete statement")
    return tuple(out)


_CREATE_TABLE = re.compile(r"CREATE\s+(?:VIRTUAL\s+)?TABLE\s+(\w+)", re.IGNORECASE)


@functools.cache
def tables(file: str) -> frozenset[str]:
    """The tables (virtual ones included) the schema of ``file`` declares."""
    return frozenset(m.group(1) for s in statements(file) if (m := _CREATE_TABLE.match(s)))


_CREATE_INDEX = re.compile(r"CREATE\s+VIRTUAL\s+TABLE\s+(\w+)", re.IGNORECASE)


@functools.cache
def _indexes(file: str) -> Mapping[str, str]:
    """The search indexes (FTS5 tables) the schema of ``file`` declares: name to ``CREATE`` statement."""
    return {m.group(1): s for s in statements(file) if (m := _CREATE_INDEX.match(s))}


@functools.cache
def _unsupported(file: str) -> frozenset[str]:
    """The ``CREATE`` statements of ``file``'s search indexes this SQLite build cannot run: it has no FTS5 module, or no
    trigram tokenizer. Logged once per process; any other error raises."""
    refused = set()
    conn = sqlite3.connect(":memory:")
    try:
        for name, statement in _indexes(file).items():
            try:
                conn.execute(statement)
            except sqlite3.OperationalError as exc:
                text = str(exc).lower()
                if not ("no such module" in text and "fts5" in text) and "no such tokenizer: trigram" not in text:
                    raise
                logger.warning("SQLite %s cannot create the search index %s; the store opens without it: %s",
                               sqlite3.sqlite_version, name, exc)
                refused.add(statement)
    finally:
        conn.close()
    return frozenset(refused)


def _table_names(conn: sqlite3.Connection, schema: str = "main") -> set[str]:
    return {row[0] for row in conn.execute(f"SELECT name FROM {schema}.sqlite_master WHERE type = 'table'")}


def _singletons(file: str, store_id: str, now: float, file_generation: str) -> list[tuple[str, tuple]]:
    if file == "state.db":
        return [("INSERT INTO store(singleton, store_id, created_at, file_generation) VALUES (1, ?, ?, ?)",
                 (store_id, now, file_generation))]
    if file == "projections.db":
        return [("INSERT INTO projection_state(singleton, store_id, layout_version) VALUES (1, ?, 1)", (store_id,)),
                ("INSERT INTO rollup_state(singleton) VALUES (1)", ()),
                ("INSERT INTO search_state(singleton) VALUES (1)", ())]
    return []


def is_blank(conn: sqlite3.Connection, schema: str = "main") -> bool:
    """Whether ``schema`` on ``conn`` has neither a stamp nor a schema yet."""
    return (conn.execute(f"PRAGMA {schema}.application_id").fetchone()[0] == 0
            and conn.execute(f"SELECT COUNT(*) FROM {schema}.sqlite_master").fetchone()[0] == 0)


def _wal_avoided_because(path: str) -> Optional[str]:
    """Why the current store would keep the file at ``path``, not in WAL yet, out of it, or None: the checks of
    ``sqlite_support.apply_wal_with_fallback``."""
    if sqlite_support.resolve_journal_mode() == "delete":
        return "database.journal_mode is delete in config.yaml"
    if sqlite_support.is_sqlite_wal_reset_vulnerable():
        return f"SQLite {sqlite3.sqlite_version} has the WAL-reset bug ({sqlite_support.wal_reset_repair_hint()})"
    if sqlite_support.path_on_cross_vm_fs(path):
        return ("its folder is shared from the host into a virtual machine (virtiofs/9p), where WAL can silently damage "
                "a database (move it to a native volume)")
    if sqlite_support._path_on_network_fs(path) and not sqlite_support._journal_mode_explicitly_configured():
        return ("its folder is on a network filesystem, where WAL can stall for tens of seconds (set "
                "database.journal_mode: wal in config.yaml to use it anyway)")
    return None


def refuse_unsafe_wal(path: str | Path) -> None:
    """Raise ``WalUnsupportedError`` when the current store would not put the file at ``path`` into WAL. sqlite-v2 has
    no rollback-journal mode to fall back to, so it does not open there."""
    reason = _wal_avoided_because(str(path))
    if reason is not None:
        raise sqlite_support.WalUnsupportedError(
            f"{path} was not opened: a sqlite-v2 store runs only in SQLite's WAL mode, and {reason}. A new store can "
            "use persistence.provider: sqlite, which also runs without WAL")


def enable_wal(conn: sqlite3.Connection) -> None:
    """Put the database on ``conn`` into WAL, or raise ``WalUnsupportedError``. One already in WAL is left as it is,
    whatever the configuration says: leaving WAL while another process has the file open can lose its commits."""
    if conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal":
        return
    path = conn.execute("PRAGMA database_list").fetchone()[2]
    refuse_unsafe_wal(path)
    # Some filesystems (NFS and SMB on macOS) refuse WAL without an error: only the returned mode tells.
    mode = conn.execute("PRAGMA journal_mode = WAL").fetchone()[0].lower()
    if mode != "wal":
        raise sqlite_support.WalUnsupportedError(
            f"{path} was not opened: a sqlite-v2 store runs only in SQLite's WAL mode, and the file stayed in journal "
            f"mode {mode}")


def initialize(conn: sqlite3.Connection, file: str, *, store_id: str, now: float, file_generation: str,
               begin: Callable[[], None], retry: Optional[Callable[[Callable[[], Any]], Any]] = None) -> bool:
    """Give the blank database on ``conn`` (autocommit, the file's configured writer) ``file``'s schema; True when it
    did. ``begin`` opens the write transaction (``BEGIN IMMEDIATE`` with the caller's busy handling); ``retry`` wraps
    the pre-BEGIN probes and pragmas so concurrent first opens never fail with ``database is locked``. A database a
    peer initialized meanwhile is left alone (False); ``check_stamp`` judges it."""
    run = (lambda fn: fn()) if retry is None else retry
    if not run(lambda: is_blank(conn)):
        return False

    def _configure_blank() -> bool:
        if not is_blank(conn):
            return False
        conn.execute("PRAGMA page_size = 4096")
        conn.execute("PRAGMA auto_vacuum = INCREMENTAL")
        enable_wal(conn)
        return True

    if not run(_configure_blank):
        return False
    begin()
    try:
        if not is_blank(conn):
            conn.execute("ROLLBACK")
            return False
        for statement in statements(file):
            if statement not in _unsupported(file):
                conn.execute(statement)
        for sql, params in _singletons(file, store_id, now, file_generation):
            conn.execute(sql, params)
        stamp = STAMPS[file]
        conn.execute(f"PRAGMA application_id = {int(stamp.application_id)}")
        conn.execute(f"PRAGMA user_version = {int(stamp.user_version)}")
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise
    return True


def restore_indexes(conn: sqlite3.Connection, *, begin: Callable[[], None],
                    retry: Callable[[Callable[[], Any]], Any]) -> None:
    """Create the search indexes the projections.db on ``conn`` lacks and this SQLite build supports. Entries fed while
    one was missing are in no index of its kind, so a rebuild is then marked deferred. A file with every index, or a
    build that can add none, takes no write lock."""
    def absent() -> list[str]:
        present = _table_names(conn)
        missing = [statement for name, statement in _indexes("projections.db").items() if name not in present]
        return [statement for statement in missing if statement not in _unsupported("projections.db")]

    if not retry(absent):
        return
    begin()
    try:
        created = absent()                                     # a peer may have added them meanwhile
        for statement in created:
            conn.execute(statement)
        if created:
            conn.execute("UPDATE projection_state SET deferred_indexed = 0, "
                         "deferred_total = (SELECT indexed_through_msg FROM search_state WHERE singleton = 1) "
                         "WHERE (SELECT indexed_through_msg FROM search_state WHERE singleton = 1) > 0")
        conn.execute("COMMIT")
    except BaseException:
        if conn.in_transaction:
            conn.execute("ROLLBACK")
        raise


def version_refusal(file: str, found: Optional[int]) -> str:
    """What to tell the operator about a sqlite-v2 ``file`` stamped at schema version ``found`` (None: unreadable)
    rather than :data:`SCHEMA_VERSION`."""
    at = ("has no readable sqlite-v2 schema version" if found is None
          else f"is a sqlite-v2 store at schema version {found}")
    return (f"{file} {at}; this Hermes reads schema version {SCHEMA_VERSION} and has no "
            "in-place upgrade between sqlite-v2 versions. Nothing has been changed: the three sqlite-v2 files "
            "(state.db, projections.db, payloads.db) are intact. To keep the sessions written since the migration, go "
            "back to the Hermes version that wrote this store, run its `hermes sessions migrate-store --rollback "
            "reverse` to rebuild the legacy store from it, then migrate again with this version. Only if those "
            "sessions are not wanted, run `hermes sessions migrate-store --rollback restore`, which puts back the legacy "
            "backup migrate-store kept in state.db.pre-v2-<UTC>/ and keeps the three sqlite-v2 files in "
            "state.db.v2-retired-<UTC>/, then run `hermes sessions migrate-store` again")


def check_stamp(conn: sqlite3.Connection, file: str, schema: str = "main") -> None:
    """Raise ``StoreKindMismatch`` unless ``schema`` on ``conn`` carries ``file``'s stamp; a sqlite-v2 file at
    another schema version is told so (``version_refusal``)."""
    stamp = STAMPS[file]
    app = conn.execute(f"PRAGMA {schema}.application_id").fetchone()[0]
    version = conn.execute(f"PRAGMA {schema}.user_version").fetchone()[0]
    if app == stamp.application_id and version != stamp.user_version:
        raise StoreKindMismatch(version_refusal(file, version))
    if app != stamp.application_id or version != stamp.user_version:
        raise StoreKindMismatch(
            f"{file}: not a sqlite-v2 {file} (application_id={app}, user_version={version}; expected "
            f"{stamp.application_id}/{stamp.user_version}); a legacy store must be migrated with "
            f"`hermes sessions migrate-store`")


def _table_columns(conn: sqlite3.Connection, table: str, schema: str = "main") -> frozenset[str]:
    return frozenset(row[1] for row in conn.execute(f"PRAGMA {schema}.table_xinfo({table})"))


@functools.cache
def _reference(file: str) -> tuple[dict[str, frozenset[str]], dict[str, frozenset[tuple]]]:
    """``file``'s schema built in memory: each declared table's columns, and what a freshly initialized file holds
    table by table (the store id left out): its singleton rows and no row anywhere else, an FTS5 table read through
    its ``_docsize`` shadow (one row per indexed doc). A search index this SQLite build cannot create is left out."""
    conn = sqlite3.connect(":memory:")
    try:
        for statement in statements(file):
            if statement not in _unsupported(file):
                conn.execute(statement)
        for sql, params in _singletons(file, "", 0.0, ""):
            conn.execute(sql, params)
        built = tables(file) & _table_names(conn)
        columns = {name: _table_columns(conn, name) for name in built}
        pristine = {}
        for name in built:
            table = f"{name}_docsize" if name in _indexes(file) else name
            pristine[table] = frozenset(conn.execute(_rows_sql(conn, table)).fetchall())
        return columns, pristine
    finally:
        conn.close()


def _rows_sql(conn: sqlite3.Connection, table: str, schema: str = "main") -> str:
    columns = sorted(c for c in _table_columns(conn, table, schema) if c != "store_id")
    return f"SELECT {', '.join(columns)} FROM {schema}.{table}"


def holds_data(conn: sqlite3.Connection, file: str, schema: str = "main") -> bool:
    """Whether ``file`` on ``conn`` differs from a freshly initialized one: a row in any table, or a singleton row
    (watermark, lease, totals, purge debt) away from its initial values. A search index ``file`` lacks holds nothing."""
    present = _table_names(conn, schema)
    absent = {f"{name}_docsize" for name in _indexes(file) if name not in present}
    for table, rows in _reference(file)[1].items():
        if table in absent:
            continue
        if not rows:
            if conn.execute(f"SELECT EXISTS (SELECT 1 FROM {schema}.{table})").fetchone()[0]:
                return True
        elif frozenset(conn.execute(_rows_sql(conn, table, schema)).fetchall()) != rows:
            return True
    return False


def schema_drift(conn: sqlite3.Connection, file: str, schema: str = "main") -> Optional[str]:
    """The first declared table or column of ``file`` absent from ``schema`` on ``conn`` (``"table t"`` or
    ``"column t.c"``), or None (the drift probe). A missing search index is no drift, as in the current store: the next
    writable open on a build that supports it adds it."""
    present = _table_names(conn, schema)
    for name, columns in sorted(_reference(file)[0].items()):
        if name not in present:
            if name in _indexes(file):
                continue
            return f"table {name}"
        missing = sorted(columns - _table_columns(conn, name, schema))
        if missing:
            return f"column {name}.{missing[0]}"
    return None
