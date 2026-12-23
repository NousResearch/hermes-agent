"""Compare SQLite orphan multisets before publication, without relying on rowids."""

import sqlite3
import struct
from collections.abc import Iterator
from contextlib import closing
from dataclasses import dataclass

from hermes_upgrade.engine.api import StoreLineage, VerificationError

_ASCII_LOWER = str.maketrans('ABCDEFGHIJKLMNOPQRSTUVWXYZ', 'abcdefghijklmnopqrstuvwxyz')


def identifier(name: str) -> str:
    """Use SQLite identifier equality, not Unicode case folding."""
    return name.translate(_ASCII_LOWER)


def _quote(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _table_columns(db: sqlite3.Connection, table: str) -> sqlite3.Cursor:
    # Direct PRAGMAs cannot be shadowed by a table called pragma_table_xinfo.
    return db.execute(f'PRAGMA main.table_xinfo({_quote(table)})')


def _columns(db: sqlite3.Connection, table: str) -> dict[str, str]:
    return {identifier(row[1]): row[1] for row in _table_columns(db, table)}


def _indexes(db: sqlite3.Connection, table: str) -> sqlite3.Cursor:
    return db.execute(f'PRAGMA main.index_list({_quote(table)})')


def _index_key(db: sqlite3.Connection, index: str) -> tuple[tuple[str | None, str], ...]:
    return tuple((row[2], row[4])
                 for row in db.execute(f'PRAGMA main.index_xinfo({_quote(index)})') if row[5])


def _tables(db: sqlite3.Connection) -> dict[str, str]:
    rows = db.execute("SELECT name FROM main.sqlite_schema WHERE type='table'")
    return {identifier(name): name for (name,) in rows}


@dataclass(frozen=True, slots=True)
class ForeignKey:
    child: str
    parent: str
    columns: tuple[str, ...]
    targets: tuple[str, ...]
    ordinal: int = 0
    implicit: bool = False

    def unmatched(self, db: sqlite3.Connection) -> str:
        columns = ['c.' + _quote(name) for name in self.columns]
        conditions = [f'{col} IS NOT NULL' for col in columns]
        if self.targets:
            pairs, index = _parent_key(db, self)
            match = ' AND '.join(f'p.{_quote(p)} COLLATE {_quote(coll)} = +{columns[i]}'
                                 for p, i, coll in pairs)
            indexed = f' INDEXED BY {_quote(index)}' if index is not None else ''
            conditions.append(f'NOT EXISTS (SELECT 1 FROM main.{_quote(self.parent)} '
                              f'AS p{indexed} WHERE {match})')
        return ' AND '.join(conditions)

    def orphans(self, db: sqlite3.Connection, *conditions: str) -> sqlite3.Cursor:
        columns = ['c.' + _quote(name) for name in self.columns]
        # Preserve text bytes even when SQLite stores text that Python cannot decode.
        fields = ', '.join(f"typeof({col}), CASE typeof({col}) WHEN 'text' THEN CAST({col} AS BLOB) "
                           f'ELSE {col} END' for col in columns)
        where = ' AND '.join(conditions) if conditions else self.unmatched(db)
        return db.execute(f'SELECT {fields} FROM main.{_quote(self.child)} AS c WHERE {where}')


def _primary_key(db: sqlite3.Connection, parent: str) -> tuple[str, ...]:
    for _, index, _, origin, _ in _indexes(db, parent):
        if origin == 'pk':
            return tuple(name for name, _ in _index_key(db, index) if name is not None)
    # A rowid alias has no backing index.
    return tuple(name for _, name, _, _, _, pk, _ in _table_columns(db, parent) if pk)


def _declarations(db: sqlite3.Connection, child: str) -> dict[int, ForeignKey]:
    groups: dict[int, list[tuple[int, str, str, str | None]]] = {}
    for i, seq, parent, source, target, *_ in db.execute(
        f'PRAGMA main.foreign_key_list({_quote(child)})'
    ):
        groups.setdefault(i, []).append((seq, parent, source, target))
    declarations = {}
    tables = _tables(db)
    for i, group in sorted(groups.items()):
        _, parents, sources, targets = zip(*sorted(group), strict=True)
        names = tuple(name for name in targets if name is not None)
        implicit = not names
        if implicit:
            names = _primary_key(db, parents[0])
        parent = tables.get(identifier(parents[0]), parents[0])
        declarations[i] = ForeignKey(child, parent, sources, names, i, implicit)
    return declarations


def schema_error(label: str, message: str, table: str | None = None,
                 constraint: int | None = None) -> VerificationError:
    return VerificationError(f'{label}: {message}', reason='invalid-foreign-key-schema',
                             store=label, table=table, constraint=constraint)


def _unprojectable(key: ForeignKey, label: str, detail: str) -> VerificationError:
    message = f'{label}: cannot project foreign key ({_quote(key.child)} -> {_quote(key.parent)}): {detail}'
    return VerificationError(message, reason='unprojectable-foreign-key',
                             store=label, table=key.child, constraint=key.ordinal)


def new_violation(key: ForeignKey, label: str, *, missing_parent: bool) -> VerificationError:
    message = f'{label}: new foreign key violation ({_quote(key.child)} -> {_quote(key.parent)})'
    if missing_parent:
        message += ': referenced table absent from final schema'
    reason = 'absent-referenced-table' if missing_parent else 'new-foreign-key-violation'
    return VerificationError(message, reason=reason, store=label, table=key.child, constraint=key.ordinal)


def violations(db: sqlite3.Connection, label: str) -> tuple[ForeignKey, ...]:
    tables = _tables(db)
    declarations: dict[str, dict[int, ForeignKey]] = {}
    found: dict[tuple[str, int], ForeignKey] = {}
    try:
        for table, _, parent, ordinal in db.execute('PRAGMA foreign_key_check'):
            name = identifier(table)
            if name not in declarations:
                declarations[name] = _declarations(db, tables[name]) if name in tables else {}
            key = declarations[name].get(ordinal)
            if key is None or identifier(key.parent) != identifier(parent):
                raise schema_error(label, f'unresolved SQLite foreign key finding: {_quote(table)} '
                                   f'constraint {ordinal}', table, ordinal)
            found[name, ordinal] = key
    except sqlite3.DatabaseError as exc:
        raise schema_error(label, f'cannot check SQLite foreign key schema: {exc}') from exc
    return tuple(found.values())


def refuse_new_store(db: sqlite3.Connection, found: tuple[ForeignKey, ...],
                     entries: tuple[StoreLineage, ...], label: str) -> None:
    if entries:
        raise schema_error(label, 'new store has no before-schema lineage', entries[0].after)
    key = found[0]
    raise new_violation(key, label, missing_parent=identifier(key.parent) not in _tables(db))


def _collation(db: sqlite3.Connection, table: str, column: str) -> str:
    # SQLite exposes the column's declared collation in the equality opcode,
    # even with no parent rows and with multiple indexes on the same columns.
    for _, code, _, _, _, operand, _, _ in db.execute(
        f'EXPLAIN SELECT {_quote(column)} = +? FROM main.{_quote(table)}', (None,)
    ):
        if code == 'Eq':
            return operand.rsplit('-', 1)[0] if operand else 'BINARY'
    raise sqlite3.OperationalError(f'cannot determine SQLite collation: {_quote(table)}.{_quote(column)}')


class _InvalidParentKey(sqlite3.OperationalError):
    """The lookup cannot use a parent key that SQLite recognizes."""


def _parent_key(db: sqlite3.Connection, key: ForeignKey) -> tuple[
    tuple[tuple[str, int, str], ...], str | None
]:
    """Return index slots as (parent name, child position, collation)."""
    want = tuple(identifier(t) for t in key.targets)
    available = _columns(db, key.parent)
    if not all(name in available for name in want):
        raise _InvalidParentKey('unknown referenced column')
    has_pk_index = False
    positions: dict[str, int] = {}
    for i, name in enumerate(want):
        positions.setdefault(name, i)
    collations = {} if key.implicit else {
        name: _collation(db, key.parent, available[name]) for name in positions
    }
    for _, index, unique, origin, partial in _indexes(db, key.parent):
        has_pk_index |= origin == 'pk'
        if not unique or partial or (key.implicit and origin != 'pk'):
            continue
        columns = _index_key(db, index)
        if len(columns) != len(want):
            continue
        pairs = []
        for i, (name, coll) in enumerate(columns):
            if name is None:
                break
            folded = identifier(name)
            if key.implicit:
                if folded != want[i]:
                    break
                pairs.append((name, i, coll))
            else:
                # SQLite matches each explicit index slot to the first child
                # position with that referenced name, even for repeated columns.
                if folded not in positions or identifier(collations[folded]) != identifier(coll):
                    break
                pairs.append((name, positions[folded], coll))
        else:
            return tuple(pairs), index
    if not has_pk_index and len(want) == 1:
        for _, name, kind, _, _, pk, _ in _table_columns(db, key.parent):
            if pk == 1 and identifier(name) == want[0] and identifier(kind) == 'integer':
                return ((name, 0, 'BINARY'),), None
    raise _InvalidParentKey('no legal SQLite parent key')


def _weighted_rows(rows: sqlite3.Cursor, delta: int) -> Iterator[tuple]:
    for row in rows:
        # SQLite groups +0.0 and -0.0 together; preserve the stored IEEE-754 value.
        values = (struct.pack('>d', v) if isinstance(v, float) else v for v in row)
        yield (*values, delta)


def _excess(old: sqlite3.Cursor, new: sqlite3.Cursor, width: int) -> bool:
    cols = [field for i in range(width) for field in (f't{i}', f'k{i}')]
    defs = ', '.join(f'{name} COLLATE BINARY' for name in cols)
    params = ','.join('?' for _ in range(len(cols) + 1))
    with closing(sqlite3.connect(':memory:', autocommit=False)) as weights:
        # Untyped columns apply no affinity. The typeof tag separates classes even when
        # SQL would compare the payloads equal; BINARY compares the payload bytes exactly.
        weights.execute(f'CREATE TABLE keys({defs}, delta INTEGER)')
        for rows, delta in ((old, -1), (new, 1)):
            weights.executemany(f'INSERT INTO keys VALUES({params})', _weighted_rows(rows, delta))
        group = ', '.join(cols)
        query = f'SELECT 1 FROM keys GROUP BY {group} HAVING SUM(delta)>0 LIMIT 1'
        return weights.execute(query).fetchone() is not None


class Lineage:
    def __init__(self, before: sqlite3.Connection, after: sqlite3.Connection,
                 entries: tuple[StoreLineage, ...], label: str) -> None:
        self.before = before
        self.label = label
        self.old_tables = _tables(before)
        self.new_tables = _tables(after)
        self.tables: dict[str, str] = {}
        self.columns: dict[str, dict[str, str]] = {}
        for entry in entries:
            a, b = identifier(entry.before), identifier(entry.after)
            if (a not in self.old_tables or b not in self.new_tables
                    or b in self.tables or a in self.tables.values()):
                raise schema_error(label, 'invalid or ambiguous SQLite table lineage: '
                                   f'{_quote(entry.before)} -> {_quote(entry.after)}', entry.after)
            self.tables[b] = a
            prior, current = _columns(before, self.old_tables[a]), _columns(after, self.new_tables[b])
            mapping: dict[str, str] = {}
            for old, final in entry.columns:
                x, y = identifier(old), identifier(final)
                if (x not in prior or y not in current or y in mapping or x in mapping.values()):
                    raise schema_error(label, 'invalid SQLite column lineage: '
                                       f'{_quote(entry.before)}.{_quote(old)} '
                                       f'-> {_quote(entry.after)}.{_quote(final)}', entry.after)
                mapping[y] = x
            self.columns[b] = mapping

    @staticmethod
    def _previous(mapping: dict[str, str], name: str) -> str | None:
        if name in mapping:
            return mapping[name]
        return None if name in mapping.values() else name

    def old_table(self, table: str) -> str | None:
        previous = self._previous(self.tables, identifier(table))
        return self.old_tables.get(previous) if previous is not None else None

    def translate(self, table: str, columns: tuple[str, ...], key: ForeignKey) -> tuple[str, tuple[str, ...]]:
        name = identifier(table)
        literal = self.old_table(table)
        if literal is None:
            raise schema_error(self.label, f'{_quote(table)} has no before-schema counterpart; '
                               'declare SQLite lineage', key.child, key.ordinal)
        available = _columns(self.before, literal)
        mapping = self.columns.get(name, {})
        result = []
        for col in columns:
            folded = identifier(col)
            old = self._previous(mapping, folded)
            if old is None or old not in available:
                raise schema_error(self.label, f'{_quote(table)}.{_quote(col)} '
                                   'has no before-schema counterpart; '
                                   'declare SQLite lineage', key.child, key.ordinal)
            result.append(available[old])
        return literal, tuple(result)


def compare(before: sqlite3.Connection, after: sqlite3.Connection, found: tuple[ForeignKey, ...],
            entries: tuple[StoreLineage, ...], label: str) -> None:
    lineage = Lineage(before, after, entries, label)
    declarations: dict[str, dict[int, ForeignKey]] = {}
    for key in found:
        child, columns = lineage.translate(key.child, key.columns, key)
        name = identifier(key.parent)
        old_parent = lineage.old_table(key.parent)
        new_parent = lineage.new_tables.get(name)
        targets = key.targets
        if old_parent is not None:
            if not targets:
                targets = _primary_key(before, old_parent)
            if len(targets) != len(columns):
                raise _unprojectable(key, label, 'referenced key has the wrong number of columns')
            _, targets = lineage.translate(key.parent, targets, key)
        parent = old_parent if old_parent is not None else key.parent
        # A resolved projection is normally explicit, but the same ordered PK
        # retains implicit key semantics (including the PK index's collations).
        old_pk = _primary_key(before, old_parent) if old_parent is not None and key.implicit else ()
        implicit = bool(old_pk) and tuple(map(identifier, old_pk)) == tuple(map(identifier, targets))
        previous = ForeignKey(child, parent, columns, targets if old_parent is not None else (),
                              implicit=implicit)
        if child not in declarations:
            declarations[child] = _declarations(before, child)
        child_columns = {identifier(col) for col in columns}
        protection = []
        for original in declarations[child].values():
            if not {identifier(col) for col in original.columns} <= child_columns:
                continue
            if identifier(original.parent) not in lineage.old_tables:
                original = ForeignKey(original.child, original.parent, original.columns, ())
            elif len(original.targets) != len(original.columns):
                raise schema_error(label, f'invalid original SQLite referenced key: '
                                   f'{_quote(original.child)} -> {_quote(original.parent)}',
                                   original.child, original.ordinal)
            protection.append(original)
        try:
            projected = previous.unmatched(before)
        except _InvalidParentKey as exc:
            raise _unprojectable(key, label, str(exc)) from exc
        except sqlite3.DatabaseError as exc:
            raise schema_error(label, str(exc), key.child, key.ordinal) from exc
        try:
            # All predicates qualify the same row in a single before-child scan.
            checks = (original.unmatched(before) for original in protection)
            old = previous.orphans(before, projected, *checks)
            final = key if new_parent is not None else ForeignKey(key.child, key.parent, key.columns, ())
            new = final.orphans(after)
            excess = _excess(old, new, len(columns))
        except sqlite3.DatabaseError as exc:
            raise schema_error(label, 'cannot project SQLite foreign key '
                               f'{_quote(key.child)} -> {_quote(key.parent)}: {exc}',
                               key.child, key.ordinal) from exc
        if excess:
            raise new_violation(key, label, missing_parent=new_parent is None)
