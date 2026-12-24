"""SQLite inspection and transactional changes on a caller-owned connection (main schema)."""

import re
import sqlite3
from collections.abc import Callable, Iterable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from sqlite3 import Connection
from typing import Any
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class ColumnInfo:
    name: str
    declared_type: str
    notnull: bool
    default: str | None
    pk: int


@dataclass(frozen=True, slots=True)
class SchemaObject:
    type: str
    name: str
    tbl_name: str
    sql: str


# Copied from hermes-agent v0.23.1 hermes_state_errors.py:37-56; changes: typed SQLite exception.
def is_lock_error(error: sqlite3.Error) -> bool:
    code = getattr(error, 'sqlite_errorcode', None)
    if isinstance(code, int):
        return code & 0xFF in (sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED)
    text = str(error).lower()
    return 'locked' in text or 'busy' in text


def q(ident: str) -> str:
    return '"' + ident.replace('"', '""') + '"'


def _exists(conn: Connection, kind: str, name: str) -> bool:
    return conn.execute('SELECT 1 FROM main.sqlite_schema WHERE type=? AND name=? COLLATE NOCASE',
                        (kind, name)).fetchone() is not None


def table_exists(conn: Connection, name: str) -> bool:
    return _exists(conn, 'table', name)


def view_exists(conn: Connection, name: str) -> bool:
    return _exists(conn, 'view', name)


def index_exists(conn: Connection, name: str) -> bool:
    return _exists(conn, 'index', name)


def trigger_exists(conn: Connection, name: str) -> bool:
    return _exists(conn, 'trigger', name)


def columns(conn: Connection, table: str) -> dict[str, ColumnInfo]:
    return {name: ColumnInfo(name, typ, bool(nn), default, pk) for _, name, typ, nn, default, pk, _
            in conn.execute(f'PRAGMA main.table_xinfo({q(table)})')}


def has_column(conn: Connection, table: str, column: str) -> bool:
    return conn.execute("SELECT 1 FROM pragma_table_xinfo(?, 'main') WHERE name=? COLLATE NOCASE",
                        (table, column)).fetchone() is not None


_IDENTIFIER = r'''"(?:[^"]|"")*"|`(?:[^`]|``)*`|\[[^\]]+\]|'(?:[^']|'')*'|[^\s"'`\[;]+'''


def add_column_if_missing(conn: Connection, table: str, column_ddl: str) -> bool:
    """Accept a trusted column definition, including a quoted column name."""
    m = re.match(_IDENTIFIER, column_ddl.lstrip())
    if not m:
        raise ValueError('Missing column name')
    name = m[0]
    if name.startswith(('"', "'", '`', '[')):
        name = name[1:-1].replace(name[0] * 2, name[0])
    if has_column(conn, table, name):
        return False
    conn.execute(f'ALTER TABLE main.{q(table)} ADD COLUMN {column_ddl}')
    return True


def user_version(conn: Connection) -> int:
    return conn.execute('PRAGMA main.user_version').fetchone()[0]


def set_user_version(conn: Connection, n: int) -> None:
    if type(n) is not int or not -(2**31) <= n < 2**31:
        raise ValueError('user_version requires a signed 32-bit integer')
    conn.execute(f'PRAGMA main.user_version={n}')


def journal_mode(conn: Connection) -> str:
    return conn.execute('PRAGMA main.journal_mode').fetchone()[0]


@contextmanager
def transaction(conn: Connection, *, on_boundary_error=None) -> Iterator[None]:
    """Run an immediate transaction; optionally route only BEGIN/COMMIT failures.

    Call the boundary handler after cleanup with the original SQLite exception. A
    failed rollback or an exception from the body is never sent to this handler.
    """
    if conn.in_transaction:
        raise RuntimeError('A transaction is already active')
    try:
        conn.execute('BEGIN IMMEDIATE')
    except sqlite3.Error as error:
        if on_boundary_error is not None:
            on_boundary_error(error)
        raise  # a context manager cannot suppress an error before it yields
    try:
        yield
    except BaseException:
        if conn.in_transaction:
            conn.execute('ROLLBACK')
        raise
    try:
        conn.execute('COMMIT')
    except sqlite3.Error as error:
        if conn.in_transaction:
            conn.execute('ROLLBACK')
        if on_boundary_error is not None:
            on_boundary_error(error)
        raise


@contextmanager
def savepoint(conn: Connection) -> Iterator[None]:
    """One routine-local rollback unit, including a batch in autocommit mode."""
    conn.execute('SAVEPOINT routine_local')
    try:
        yield
        conn.execute('RELEASE routine_local')
    except BaseException:
        if conn.in_transaction:
            conn.execute('ROLLBACK TO routine_local')
            conn.execute('RELEASE routine_local')
        raise


def statements(script: str) -> Iterator[str]:
    """Split trusted DDL (one statement end per line), retaining trigger bodies."""
    buffer = ''
    for line in script.splitlines(keepends=True):
        buffer += line
        if sqlite3.complete_statement(buffer):
            yield buffer.strip()
            buffer = ''
    if buffer.strip():
        raise ValueError('incomplete DDL')


def primary_key(conn: Connection, table: str) -> tuple[str, ...]:
    """Column names in key order, not declaration order."""
    return tuple(c.name for c in sorted(columns(conn, table).values(), key=lambda c: c.pk) if c.pk)


# Copied from hermes-agent v0.23.1 hermes_state_schema.py:765-775; changes: return immutable keys.
def state_primary_key(conn: Connection, table: str) -> tuple[str, ...] | None:
    try:
        rows = list(conn.execute(f'PRAGMA main.table_info({q(table)})'))
    except sqlite3.OperationalError:
        return None
    if not rows:
        return None
    return tuple(row[1] for row in sorted((row for row in rows if row[5]), key=lambda row: row[5]))


def rebuild_renaming_old(conn: Connection, table: str, legacy: str, ddl: str, copy: str,
                         indexes: Iterable[str] = ()) -> None:
    """Rename the old table first, retaining the exact new CREATE text and only supplied indexes.

    Unlike rebuild_table, the caller controls foreign keys and may already own the transaction.
    A stranded legacy table makes the first ALTER fail rather than overwriting it.
    """
    conn.execute('SAVEPOINT rebuild_old')
    try:
        conn.execute(f'ALTER TABLE {q(table)} RENAME TO {q(legacy)}')
        conn.execute(ddl)
        conn.execute(copy)
        conn.execute(f'DROP TABLE {q(legacy)}')
        for statement in indexes:
            conn.execute(statement)
    except BaseException:
        conn.execute('ROLLBACK TO rebuild_old')
        raise
    finally:
        conn.execute('RELEASE rebuild_old')


def foreign_key_errors(conn: Connection) -> list[tuple[Any, ...]]:
    return list(map(tuple, conn.execute('PRAGMA main.foreign_key_check')))


def integrity_errors(conn: Connection) -> list[str]:
    return [row[0] for row in conn.execute('PRAGMA main.integrity_check') if row[0] != 'ok']


def rebuild_table(conn: Connection, table: str, new_ddl: str, copy_sql: str, *,
                  indexes: Iterable[str] = (), triggers: Iterable[str] = ()) -> None:
    """Use trusted single-statement templates with {new} and {old} as quoted identifiers.

    new_ddl creates {new}; copy_sql inserts into {new} from {old}. Nonempty indexes/triggers
    replace the corresponding set; otherwise existing definitions are replayed. Dependent views
    must remain valid with the new schema. This helper owns its transaction.
    """
    if conn.in_transaction:
        raise RuntimeError('Table rebuild must own its transaction')
    if '{new}' not in new_ddl or '{new}' not in copy_sql:
        raise ValueError('Expected {new} in both table-rebuild SQL templates')
    new = '__upgrade_' + uuid4().hex
    old_q, new_q = q(table), q(new)
    def expand(sql: str) -> str:
        names = {'{new}': new_q, '{old}': 'main.' + old_q}
        return _TEMPLATE.sub(lambda m: names.get(m[0], m[0]), sql)
    fk = conn.execute('PRAGMA foreign_keys').fetchone()[0]
    legacy = conn.execute('PRAGMA legacy_alter_table').fetchone()[0]
    try:
        conn.execute('PRAGMA foreign_keys=OFF')
        conn.execute('PRAGMA legacy_alter_table=ON')
        with transaction(conn):
            saved: list[str] = []
            for kind, supplied in [('index', indexes), ('trigger', triggers)]:
                saved.extend(tuple(supplied) or (r[0] for r in conn.execute(
                    'SELECT sql FROM main.sqlite_schema WHERE tbl_name=? COLLATE NOCASE '
                    'AND type=? AND sql IS NOT NULL ORDER BY rowid', (table, kind))))
            seq = conn.execute('SELECT seq FROM main.sqlite_sequence WHERE name=? COLLATE NOCASE',
                               (table,)).fetchone() if table_exists(conn, 'sqlite_sequence') else None
            conn.execute(expand(new_ddl))
            conn.execute(expand(copy_sql))
            conn.execute(f'DROP TABLE main.{old_q}')
            conn.execute(f'ALTER TABLE main.{new_q} RENAME TO {old_q}')
            if seq:
                conn.execute('UPDATE main.sqlite_sequence SET seq=max(seq,?) WHERE name=?', (seq[0], table))
            for sql in saved:
                conn.execute(sql)
            if errors := foreign_key_errors(conn):
                raise sqlite3.IntegrityError(f'Foreign key check failed: {errors!r}')
            for (view,) in conn.execute("SELECT name FROM main.sqlite_schema WHERE type='view'"):
                conn.execute(f'SELECT * FROM main.{q(view)} LIMIT 0')
    finally:
        conn.execute(f'PRAGMA legacy_alter_table={legacy}')
        conn.execute(f'PRAGMA foreign_keys={fk}')


_SQL_PART = re.compile(
    r'''--[^\n]*\n?|/\*.*?\*/|'(?:''|[^'])*'|"(?:""|[^"])*"|`(?:``|[^`])*`|\[[^\]]*\]|\s+''',
    re.DOTALL,
)


_TEMPLATE = re.compile(_SQL_PART.pattern + r'|\{(?:old|new)\}', re.DOTALL)


def schema_snapshot(conn: Connection) -> list[SchemaObject]:
    tables = {name: kind for _, name, kind, *_ in conn.execute('PRAGMA main.table_list')}
    objects = conn.execute(
        'SELECT type,name,tbl_name,sql FROM main.sqlite_schema ORDER BY type,name').fetchall()
    suffixes = ('data', 'idx', 'content', 'docsize', 'config')
    shadow = {f'{name}_{suffix}' for _, name, _, sql in objects if tables.get(name) == 'virtual'
              and re.search(r'''\busing\s+["'`\[]?fts5\b''', sql, re.I) for suffix in suffixes}
    return [SchemaObject(kind, name, tbl, _SQL_PART.sub(lambda m: ' ' if m[0].isspace() else m[0],
                                                        sql).strip()) for kind, name, tbl, sql in objects
            if sql and not name.startswith('sqlite_') and not (tbl in shadow and tables.get(tbl) == 'shadow')]


def row_dump(conn: Connection, table: str,
             order_by: str | Sequence[str] | None = None) -> list[tuple[Any, ...]]:
    cols = columns(conn, table)
    if order_by is None:
        order = [c.name for c in sorted(cols.values(), key=lambda c: c.pk) if c.pk]
        if not order:
            names = {name.lower() for name in cols}
            order = [next((n for n in ('rowid', '_rowid_', 'oid') if n not in names), '')]
            if not order[0]:
                raise ValueError('rowid is shadowed; specify order_by')
    else:
        order = [order_by] if isinstance(order_by, str) else list(order_by)
        if not order or not all(has_column(conn, table, col) for col in order):
            raise ValueError('order_by must contain column names')
    return list(map(tuple, conn.execute(f'SELECT * FROM main.{q(table)} ORDER BY {",".join(map(q, order))}')))


def _fts(conn: Connection, tokenizer: str) -> bool:
    name = q('__probe_' + uuid4().hex)
    try:
        conn.execute(f'CREATE VIRTUAL TABLE temp.{name} USING fts5(x, tokenize={tokenizer})')
    except sqlite3.OperationalError as exc:
        if 'no such module' in str(exc) or 'no such tokenizer' in str(exc):
            return False
        raise
    conn.execute(f'DROP TABLE temp.{name}')
    return True


def fts5_available(conn: Connection) -> bool:
    return _fts(conn, 'unicode61')


def trigram_available(conn: Connection) -> bool:
    return _fts(conn, 'trigram')


def install_progress(conn: Connection, callback: Callable[[], int], every: int = 1000) -> None:
    if every <= 0:
        raise ValueError('every must be positive')
    conn.set_progress_handler(callback, every)


def remove_progress(conn: Connection) -> None:
    conn.set_progress_handler(None, 0)
