import sqlite3
from collections.abc import Iterator
from pathlib import Path

import pytest

from hermes_upgrade.lib import sqlitex as s


@pytest.fixture
def db() -> Iterator[sqlite3.Connection]:
    c = sqlite3.connect(":memory:", autocommit=True)
    try:
        yield c
    finally:
        c.close()


def test_catalog(db: sqlite3.Connection) -> None:
    db.executescript('''CREATE TABLE "odd""name"(b PRIMARY KEY, a TEXT DEFAULT 'two  words');
        CREATE VIEW v AS SELECT * FROM "odd""name"; CREATE INDEX i ON "odd""name"(a);
        CREATE TRIGGER t AFTER INSERT ON "odd""name" BEGIN SELECT 1; END;''')
    tab = 'odd"name'
    assert s.table_exists(db, tab) and s.view_exists(db, 'v') and s.index_exists(db, 'i')
    assert s.trigger_exists(db, 't') and not s.table_exists(db, 'v')
    assert s.columns(db, tab)['a'] == s.ColumnInfo('a', 'TEXT', False, "'two  words'", 0)
    assert s.add_column_if_missing(db, tab, '"odd column" INT NOT NULL DEFAULT 0')
    assert not s.add_column_if_missing(db, tab, '"Odd Column" int')
    assert s.has_column(db, tab, 'odd column')
    for key in (2, 1):
        db.execute(f'INSERT INTO {s.q(tab)}(b) VALUES (?)', (key,))
    assert [r[0] for r in s.row_dump(db, tab)] == [1, 2]
    assert s.row_dump(db, tab, ['b']) == s.row_dump(db, tab)
    snap = s.schema_snapshot(db)
    assert {r.name for r in snap} == {tab, 'v', 'i', 't'}
    assert "'two  words'" in next(r.sql for r in snap if r.name == tab)
    assert s.user_version(db) == 0
    s.set_user_version(db, 33)
    assert s.user_version(db) == 33 and s.journal_mode(db) == 'memory'
    with pytest.raises(ValueError):
        s.set_user_version(db, 2**31)


def test_atomic_rebuild(db: sqlite3.Connection) -> None:
    db.executescript('''PRAGMA foreign_keys=ON; CREATE TABLE p(id INTEGER PRIMARY KEY, name TEXT);
        CREATE INDEX ix ON p(name); CREATE VIEW v AS SELECT name FROM p;
        CREATE TRIGGER tr AFTER INSERT ON p BEGIN SELECT 1; END;
        CREATE TABLE child(pid REFERENCES p ON DELETE CASCADE); INSERT INTO p VALUES(1,'x');
        INSERT INTO child VALUES(1);''')
    ddl = 'CREATE TABLE {new}(id INTEGER PRIMARY KEY, name TEXT NOT NULL)'
    copy = 'INSERT INTO {new} SELECT id, name FROM {old}'
    with pytest.raises(sqlite3.IntegrityError):
        s.rebuild_table(db, 'p', ddl, 'INSERT INTO {new} SELECT id+1,name FROM {old}')
    assert s.row_dump(db, 'p') == [(1, 'x')] and s.row_dump(db, 'child') == [(1,)]
    s.rebuild_table(db, 'p', ddl, copy)
    assert s.columns(db, 'p')['name'].notnull and s.index_exists(db, 'ix') and s.trigger_exists(db, 'tr')
    assert db.execute('SELECT * FROM v').fetchall() == [('x',)]
    assert db.execute('PRAGMA foreign_keys').fetchone()[0] == 1
    assert not s.foreign_key_errors(db) and not s.integrity_errors(db)


def test_rebuild_preserves_sequence_and_main_schema(db: sqlite3.Connection) -> None:
    db.executescript('''CREATE TABLE p(id INTEGER PRIMARY KEY AUTOINCREMENT, v);
        INSERT INTO p(v) VALUES('keep'),('deleted'); DELETE FROM p WHERE id=2;
        CREATE TEMP TABLE p(id,v); INSERT INTO temp.p VALUES(42,'wrong');''')
    s.rebuild_table(db, 'p', 'CREATE TABLE {new}(id INTEGER PRIMARY KEY AUTOINCREMENT,v)',
                    'INSERT INTO {new} SELECT * FROM {old}', indexes=['CREATE INDEX main.ix ON p(v)'])
    db.execute("INSERT INTO main.p(v) VALUES('after')")
    assert s.row_dump(db, 'p') == [(1, 'keep'), (3, 'after')] and s.index_exists(db, 'ix')
    with pytest.raises(ValueError):
        s.row_dump(db, 'p', 'missing')
    with pytest.raises(ValueError):
        s.add_column_if_missing(db, 'p', '')
    with pytest.raises(ValueError):
        s.rebuild_table(db, 'p', '', '')


def test_rebuild_sql_literals_are_not_templates(db: sqlite3.Connection) -> None:
    db.execute('CREATE TABLE data(x)')
    db.execute('INSERT INTO data VALUES(1)')
    s.rebuild_table(db, 'data', "CREATE TABLE {new}(x, extra DEFAULT '{old}')",
                    "INSERT INTO {new} SELECT x,'{new}' FROM {old}")
    assert s.row_dump(db, 'data') == [(1, '{new}')]
    assert s.columns(db, 'data')['extra'].default == "'{old}'"


def test_tx_and_progress(db: sqlite3.Connection) -> None:
    with s.transaction(db):
        db.execute('CREATE TABLE data(x)')
    with pytest.raises(RuntimeError), s.transaction(db):
        db.execute('INSERT INTO data VALUES(1)')
        with s.transaction(db):
            pass
    assert not s.row_dump(db, 'data')
    s.install_progress(db, lambda: 1, every=1)
    with pytest.raises(sqlite3.OperationalError, match='interrupted'):
        db.execute('SELECT * FROM data').fetchall()
    s.remove_progress(db)
    assert not s.row_dump(db, 'data')


def test_fts(tmp_path: Path) -> None:
    db = sqlite3.connect(tmp_path / 'store.sqlite', autocommit=True)
    try:
        fts, tri = s.fts5_available(db), s.trigram_available(db)
        assert not tri or fts
        if fts:
            db.execute('CREATE VIRTUAL TABLE docs USING fts5(text)')
            db.execute('CREATE TABLE unrelated_data(x)')
            assert {r.name for r in s.schema_snapshot(db)} == {'docs', 'unrelated_data'}
    finally:
        db.close()
