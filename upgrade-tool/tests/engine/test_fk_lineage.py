import sqlite3
from contextlib import closing

import pytest
from driver import rolled_back
from test_datum_verification import apply_to

from hermes_upgrade.engine.api import StoreLineage, VerificationError


def seed(root, sql):
    p = root / 'store'
    with closing(sqlite3.connect(p, autocommit=True)) as db:
        db.executescript(sql)
    return p


@pytest.mark.parametrize('orphan', ['', 'INSERT INTO c VALUES(10);'])
def test_declared_renamed_parent_does_not_credit_formerly_valid_child(tmp_path, orphan):
    p = seed(tmp_path, 'CREATE TABLE p(id INTEGER PRIMARY KEY); CREATE TABLE c(k REFERENCES p); '
             'INSERT INTO p VALUES(9); INSERT INTO c VALUES(9); ' + orphan)
    before = p.read_bytes()
    sql = 'ALTER TABLE p RENAME TO q; DELETE FROM q'
    with rolled_back(VerificationError, match='"c" -> "q"'):
        apply_to(tmp_path, lambda c: c.home.store('store', lineage=(StoreLineage('p', 'q'),))
                 .executescript(sql))
    assert p.read_bytes() == before


def test_constraint_does_not_borrow_credit_from_different_columns(tmp_path):
    p = seed(tmp_path, 'CREATE TABLE p(id INT PRIMARY KEY, alt INT UNIQUE); INSERT INTO p VALUES(1,9); '
             'CREATE TABLE c(a INT REFERENCES p(id),b INT); INSERT INTO c VALUES(9,9)')
    before = p.read_bytes()
    with rolled_back(VerificationError, match='"c" -> "p"'):
        apply_to(tmp_path, lambda c: c.home.store('store').executescript(
            'ALTER TABLE c RENAME TO old; CREATE TABLE c(a INT,b INT REFERENCES p(alt)); '
            'INSERT INTO c SELECT * FROM old; DROP TABLE old; DELETE FROM p'))
    assert p.read_bytes() == before


@pytest.mark.parametrize(('parent', 'old', 'new', 'allowed'), [
    ('TEXT', '9', '9.0', False), ('INTEGER', "'009'", '9', False),
    ('TEXT COLLATE NOCASE', "'AbC'", "'abc'", False), ('TEXT COLLATE RTRIM', "'a '", "'a'", False),
    ('TEXT COLLATE NOCASE', "'AbC'", "'AbC'", True),
    ('NUMERIC', "'0x10'", '16', False),
    ('REAL', '9007199254740992', '9007199254740993', False),
])
def test_effective_sqlite_key_equality(tmp_path, parent, old, new, allowed):
    p = seed(tmp_path, f'CREATE TABLE p(id {parent} PRIMARY KEY); CREATE TABLE c(k REFERENCES p); '
             f'INSERT INTO c VALUES({old})')
    before = p.read_bytes()

    def apply(c):
        c.home.store('store').execute(f'UPDATE c SET k={new}')

    if allowed:
        apply_to(tmp_path, apply)
        with closing(sqlite3.connect(p)) as db:
            assert db.execute('SELECT k FROM c').fetchone() == db.execute(f'SELECT {new}').fetchone()
    else:
        with rolled_back(VerificationError, match='"c" -> "p"'):
            apply_to(tmp_path, apply)
        assert p.read_bytes() == before


@pytest.mark.parametrize(('sql', 'schema', 'lineage', 'missing', 'query'), [
    ('CREATE TABLE c(k REFERENCES p); INSERT INTO c VALUES(9)', 'ALTER TABLE c RENAME TO d',
     (('c', 'd', ()),), '"d"', 'SELECT k FROM d'),
    ('CREATE TABLE c(k); INSERT INTO c VALUES(9)',
     'ALTER TABLE c RENAME TO old; CREATE TABLE c(ref REFERENCES p); '
     'INSERT INTO c SELECT k FROM old; DROP TABLE old',
     (('c', 'c', (('k', 'ref'),)),), '"c"."ref"', 'SELECT ref FROM c'),
    ('CREATE TABLE c(k REFERENCES p); INSERT INTO c VALUES(9)', 'ALTER TABLE p RENAME TO q',
     (('p', 'q', ()),), None, 'SELECT k FROM c'),
])
def test_declared_lineage_only(tmp_path, sql, schema, lineage, missing, query):
    p = seed(tmp_path, 'CREATE TABLE p(id INTEGER PRIMARY KEY); ' + sql)
    before = p.read_bytes()
    if missing:
        with rolled_back(VerificationError, match=missing.replace('.', r'\.') + r'.*counterpart'):
            apply_to(tmp_path, lambda c: c.home.store('store').executescript(schema))
        assert p.read_bytes() == before

    def apply(c):
        sql_lineage = tuple(StoreLineage(a, b, columns) for a, b, columns in lineage)
        c.home.store('store', lineage=sql_lineage).executescript(schema)

    apply_to(tmp_path, apply)
    with closing(sqlite3.connect(p)) as db:
        assert db.execute(query).fetchall() == [(9,)]


def test_new_parent_without_missing_before_tables_allows_projection(tmp_path):
    p = seed(tmp_path, 'CREATE TABLE c(k); INSERT INTO c VALUES(9)')
    sql = ('CREATE TABLE p(id INTEGER PRIMARY KEY); ALTER TABLE c RENAME TO old; '
           'CREATE TABLE c(k REFERENCES p); INSERT INTO c SELECT k FROM old; DROP TABLE old')
    apply_to(tmp_path, lambda c: c.home.store('store').executescript(sql))
    with closing(sqlite3.connect(p)) as db:
        assert db.execute('PRAGMA foreign_key_check').fetchall() == [('c', 1, 'p', 0)]


def test_parent_text_affinity_not_old_child_integer_affinity(tmp_path):
    p = seed(tmp_path, "CREATE TABLE p(id TEXT PRIMARY KEY); INSERT INTO p VALUES('01'); "
             'CREATE TABLE c(k INTEGER REFERENCES p); INSERT INTO c VALUES(1)')
    sql = ('ALTER TABLE c RENAME TO old; CREATE TABLE c(k REFERENCES p); '
           'INSERT INTO c SELECT k FROM old; DROP TABLE old')
    apply_to(tmp_path, lambda c: c.home.store('store').executescript(sql))
    with closing(sqlite3.connect(p)) as db:
        assert db.execute('PRAGMA foreign_key_check').fetchall() == [('c', 1, 'p', 0)]


def test_null_component_does_not_count_with_other_violation(tmp_path):
    p = seed(tmp_path, 'CREATE TABLE p(a,b,PRIMARY KEY(a,b)); '
             'CREATE TABLE c(a,b,FOREIGN KEY(a,b) REFERENCES p); INSERT INTO c VALUES(3,4)')
    apply_to(tmp_path, lambda c: c.home.store('store').execute('INSERT INTO c VALUES(8,NULL)'))
    with closing(sqlite3.connect(p)) as db:
        assert db.execute('PRAGMA foreign_key_check').fetchall() == [('c', 1, 'p', 0)]


@pytest.mark.parametrize('mode', ['WAL', 'DELETE'])
@pytest.mark.parametrize(('ddl', 'entries', 'expected'), [
    ('ALTER TABLE c RENAME TO temp_c; ALTER TABLE d RENAME TO c; ALTER TABLE temp_c RENAME TO d;',
     (StoreLineage('c', 'd'), StoreLineage('d', 'c')), [('c', 8), ('d', 9)]),
    ('DROP TABLE d; ALTER TABLE c RENAME TO d;',
     (StoreLineage('c', 'd'),), [('d', 9)]),
    ('DROP TABLE d; ALTER TABLE c RENAME TO d; CREATE TABLE c(k REFERENCES p); INSERT INTO c VALUES(9);',
     (StoreLineage('c', 'd'),), None),
])
def test_table_lineage_claims_before_and_after_names(tmp_path, mode, ddl, entries, expected):
    path = tmp_path / 'store'
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=' + mode)
        db.executescript('CREATE TABLE p(id INTEGER PRIMARY KEY); CREATE TABLE c(k REFERENCES p); '
                         'CREATE TABLE d(k REFERENCES p); INSERT INTO c VALUES(9); INSERT INTO d VALUES(8);')

    def apply(ctx):
        ctx.home.store('store', lineage=entries).executescript(ddl)

    if expected is None:
        with rolled_back(VerificationError):
            apply_to(tmp_path, apply)
    else:
        apply_to(tmp_path, apply)
        with closing(sqlite3.connect(path)) as db:
            assert [(t, db.execute(f'SELECT k FROM {t}').fetchone()[0]) for t, _ in expected] == expected


@pytest.mark.parametrize('mode', ['WAL', 'DELETE'])
@pytest.mark.parametrize(('columns', 'ddl', 'allowed'), [
    ((('a', 'b'), ('b', 'a')),
     'ALTER TABLE c RENAME COLUMN a TO scratch; ALTER TABLE c RENAME COLUMN b TO a; '
     'ALTER TABLE c RENAME COLUMN scratch TO b;', True),
    ((('a', 'b'),), 'ALTER TABLE c DROP COLUMN b; ALTER TABLE c RENAME COLUMN a TO b;', True),
    ((('a', 'b'),), 'ALTER TABLE c DROP COLUMN b; ALTER TABLE c RENAME COLUMN a TO b; '
     'ALTER TABLE c ADD COLUMN a REFERENCES p; UPDATE c SET a=9;', False),
    ((('a', 'a'), ('a', 'b')), 'UPDATE c SET b=7;', False),
    ((('a', 'b'), ('b', 'b')), 'UPDATE c SET b=7;', False),
])
def test_column_lineage_claims_before_and_after_names(tmp_path, mode, columns, ddl, allowed):
    path = tmp_path / 'store'
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=' + mode)
        db.executescript('CREATE TABLE p(id INTEGER PRIMARY KEY); CREATE TABLE c(a REFERENCES p,b); '
                         'INSERT INTO c VALUES(9,8);')

    def apply(ctx):
        ctx.home.store('store', lineage=(StoreLineage('c', 'c', columns),)).executescript(ddl)

    if allowed:
        apply_to(tmp_path, apply)
        with closing(sqlite3.connect(path)) as db:
            assert db.execute('SELECT b FROM c').fetchone() == (9,)
    else:
        with rolled_back(VerificationError):
            apply_to(tmp_path, apply)
