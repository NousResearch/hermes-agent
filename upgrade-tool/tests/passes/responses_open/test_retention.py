import shutil
import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime

import pytest
from test_responses_open import _launch, execute

from hermes_upgrade.passes.machine import Machine


@pytest.mark.parametrize('case', ['c04', 'c21', 'c23', 'c34', 'c48'])
def test_constructor_retention_review_cases(tmp_path, monkeypatch, case):
    path = tmp_path / 'response_store.db'
    path.touch()
    assert execute(tmp_path, '0.22.1', dependency=None) == (False, ())
    count = 101 if case in {'c04', 'c48'} else 0
    with closing(sqlite3.connect(path)) as db, db:
        db.executemany('INSERT INTO responses VALUES (?,?,?)', [(str(i), '{}', i) for i in range(count)])
        if case in {'c23', 'c34', 'c21'}:
            keys = ('one', 'two') if case == 'c23' else ('one',)
            db.executemany('INSERT INTO response_keys(request_key,fingerprint,created_at,response_id) '
                           'VALUES (?,?,?,?)', [(k, '', 1, 'kept') for k in keys])
            db.executemany('INSERT INTO response_admissions VALUES (?,?)', [(k, 'common') for k in keys])
        if case == 'c23':
            db.executemany('INSERT INTO response_keys(request_key,fingerprint,created_at,settled_at) '
                           'VALUES (?,?,?,?)', [(str(i), '', i, 50) for i in range(999)])
        if case == 'c48':
            db.execute("INSERT INTO response_output_order VALUES ('orphan','item',0)")
            db.execute("INSERT INTO response_admissions VALUES ('orphan','missing')")
    if case in {'c21', 'c23', 'c34'}:
        with closing(sqlite3.connect(tmp_path / 'state.db')) as db, db:
            db.execute('CREATE TABLE session_admissions(admission_id TEXT,status TEXT)')
            db.execute("INSERT INTO session_admissions VALUES ('common','terminal')")
            if case != 'c34':
                db.execute('CREATE TABLE state_meta(key TEXT PRIMARY KEY)')
    expected = tmp_path / 'oracle.db'
    shutil.copyfile(path, expected)
    samples = iter((100, 200))
    machine = replace(Machine.current(), now=lambda: datetime.fromtimestamp(next(samples), UTC))
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: machine))
    with closing(sqlite3.connect(expected)) as db, db:
        # With one terminal ID, the tagged dict selects the last matching key on each read.
        for stamp in (None, 200):
            if case in {'c21', 'c23'}:
                pending = dict(db.execute('SELECT a.admission_id,k.request_key FROM response_keys k '
                                          'JOIN response_admissions a ON k.request_key=a.request_key '
                                          'WHERE k.settled_at IS NULL'))
                if 'common' in pending:
                    db.execute('UPDATE response_keys SET settled_at=COALESCE(?,created_at) '
                               'WHERE request_key=?',
                               (stamp, pending['common']))
        oracle(db)
    assert execute(tmp_path, '0.22.1', dependency=None) == (case == 'c34', ())
    assert contents(path) == contents(expected)


# v0.22.1 gateway/platforms/api_server_response_store.py:182-212, stock bounds.
def oracle(db):
    count = db.execute('SELECT COUNT(*) FROM responses').fetchone()[0]
    if count > 100:
        ids = [row[0] for row in db.execute(
            'SELECT response_id FROM responses ORDER BY accessed_at ASC LIMIT ?', (count - 100,))]
        marks = ','.join('?' for _ in ids)
        db.execute(f'DELETE FROM conversations WHERE response_id IN ({marks})', ids)
        db.execute(f'DELETE FROM responses WHERE response_id IN ({marks})', ids)
    excess = db.execute('SELECT COUNT(*) FROM response_keys WHERE settled_at IS NOT NULL').fetchone()[0]
    excess -= 1000
    if excess > 0:
        keys = ('SELECT request_key FROM response_keys WHERE settled_at IS NOT NULL '
                'AND 1 ORDER BY settled_at, rowid LIMIT ?')
        for table, column in [
            ('response_output_order', 'request_key'), ('response_admissions', 'request_key'),
            ('responses', 'response_id'), ('response_keys', 'request_key'),
        ]:
            db.execute(f'DELETE FROM {table} WHERE {column} IN ({keys})', (excess,))
        for table in ('response_output_order', 'response_admissions'):
            db.execute(f'DELETE FROM {table} WHERE request_key NOT IN '
                       '(SELECT request_key FROM response_keys)')


def contents(path):
    with closing(sqlite3.connect(path.as_uri() + '?immutable=1', uri=True)) as db:
        return {t: db.execute(f'SELECT * FROM {t} ORDER BY rowid').fetchall() for t in (
            'responses', 'conversations', 'response_keys', 'response_admissions', 'response_output_order',
        )}


@pytest.mark.parametrize('target', ['0.22.1', '0.23.1', '1.0.2'])
@pytest.mark.parametrize('tied', [False, True])
def test_constructor_bounds_match_sqlite_oracle(tmp_path, target, tied):
    path = tmp_path / 'response_store.db'
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('PRAGMA user_version=0')
    assert execute(tmp_path, target, dependency=None) == (False, ())
    with closing(sqlite3.connect(path)) as db, db:
        db.executemany('INSERT INTO responses VALUES (?, ?, ?)',
                       [(f'body-{n:03}', '{}', 0 if tied else n) for n in reversed(range(101))])
        db.executemany('INSERT INTO conversations VALUES (?, ?)',
                       [(str(n), f'body-{n:03}') for n in range(101)])
        db.executemany(
            'INSERT INTO response_keys(request_key,fingerprint,created_at,settled_at) VALUES (?, ?, ?, ?)',
            [(f'key-{n:04}', 'f', 0, None if n == 1001 else 1) for n in reversed(range(1002))],
        )
        db.execute("UPDATE responses SET response_id='key-1000' WHERE response_id='body-050'")
        for table in ('response_admissions', 'response_output_order'):
            columns = ',0' if table == 'response_output_order' else ''
            db.execute(f"INSERT INTO {table} SELECT request_key,'item'{columns} FROM response_keys")
            db.execute(f"INSERT INTO {table} VALUES ('orphan','item'{columns})")
    expected = tmp_path / 'oracle.db'
    shutil.copyfile(path, expected)
    with closing(sqlite3.connect(expected, isolation_level=None)) as db:
        oracle(db)
    assert execute(tmp_path, target, dependency=None) == (False, ())
    assert contents(path) == contents(expected)
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    assert execute(tmp_path, target, dependency=None) == (True, ())
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before


def test_inline_0222_constructor_does_not_prune(tmp_path):
    _launch(tmp_path)
    (tmp_path / '.env').write_text('API_SERVER_KEY=synthetic-fixture-only\n')
    assert execute(tmp_path, '0.22.2') == (False, ())
    path = tmp_path / 'response_store.db'
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.executemany('INSERT INTO responses VALUES (?, ?, ?)', [(str(i), '{}', i) for i in range(101)])
    before = path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns
    assert execute(tmp_path, '0.22.2') == (True, ())
    assert (path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns) == before


def test_refused_eviction_keeps_body_and_mapping(tmp_path):
    path = tmp_path / 'response_store.db'
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE responses(response_id TEXT PRIMARY KEY, data TEXT NOT NULL, '
                   'accessed_at REAL)')
        db.execute('CREATE TABLE conversations(name TEXT PRIMARY KEY, response_id TEXT NOT NULL)')
        db.execute('CREATE TABLE response_keys(request_key TEXT PRIMARY KEY, fingerprint TEXT, '
                   'created_at INTEGER)')
        db.execute("INSERT INTO response_keys VALUES ('0','f',1)")
        db.executemany('INSERT INTO responses VALUES (?, ?, ?)', [(str(i), '{}', i) for i in range(101)])
        db.execute("UPDATE responses SET data = '{\"response\":{}}' WHERE response_id='0'")
        db.execute("INSERT INTO conversations VALUES ('mapped','0')")
        db.execute("CREATE TRIGGER refuse BEFORE DELETE ON responses BEGIN SELECT raise(ABORT,'no'); END")
    expected = tmp_path / 'oracle.db'
    shutil.copyfile(path, expected)
    with closing(sqlite3.connect(expected)) as db:
        # v1.0.2:R:77-91: DDL autocommits before the replay's implicit transaction.
        for ddl in ('model_json TEXT', 'settled_at REAL', 'response_id TEXT'):
            db.execute(f'ALTER TABLE response_keys ADD COLUMN {ddl}')
        db.execute("UPDATE response_keys SET settled_at=42 WHERE request_key='0'")
        with pytest.raises(sqlite3.IntegrityError, match='no'):
            oracle(db)
        db.rollback()
        expected_key = db.execute('SELECT * FROM response_keys').fetchall()
        expected_mapping = db.execute('SELECT * FROM conversations').fetchall()
    _, owed = execute(tmp_path, '1.0.2', dependency=None)
    assert [entry.kind for entry in owed] == ['damaged']
    assert 'response-constructor-retention' in owed[0].message
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT * FROM response_keys').fetchall() == expected_key
        assert db.execute('SELECT * FROM conversations').fetchall() == expected_mapping
        assert db.execute('SELECT count(*) FROM responses').fetchone() == (101,)


@pytest.mark.parametrize('dependency', [False, None])
def test_absent_store_still_requires_dependency(tmp_path, dependency):
    _launch(tmp_path)
    (tmp_path / '.env').write_text('API_SERVER_KEY=synthetic-fixture-only\n')
    assert execute(tmp_path, '1.0.2', dependency=dependency) == (True, ())
    assert not (tmp_path / 'response_store.db').exists()


@pytest.mark.parametrize('stamp', [99, 101])
def test_migration_clock_decides_replay_eviction(tmp_path, monkeypatch, stamp):
    path = tmp_path / 'response_store.db'
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('PRAGMA user_version=0')
    assert execute(tmp_path, '1.0.2', dependency=None) == (False, ())
    with closing(sqlite3.connect(path)) as db, db:
        db.executemany('INSERT INTO response_keys(request_key,fingerprint,created_at,settled_at) '
                       'VALUES (?,?,?,?)',
                       [(str(i), 'f', 1, 100) for i in range(1000)] + [('replay', 'f', 1, None)])
        db.execute('INSERT INTO responses VALUES (?, ?, ?)', ('replay', '{"response":{"id":"real"}}', 4))
    expected = tmp_path / 'oracle.db'
    shutil.copyfile(path, expected)
    with closing(sqlite3.connect(expected, isolation_level=None)) as db:
        db.execute('UPDATE response_keys SET settled_at=?, response_id=? '
                   'WHERE request_key=? AND settled_at IS NULL',
                   (stamp, 'real', 'replay'))
        oracle(db)
    samples = iter((stamp, 200))
    machine = replace(Machine.current(), now=lambda: datetime.fromtimestamp(next(samples), UTC))
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: machine))
    assert execute(tmp_path, '1.0.2', dependency=None) == (False, ())
    assert list(samples) == []
    assert contents(path) == contents(expected)
    assert execute(tmp_path, '1.0.2', dependency=None) == (True, ())


def test_constructor_reads_duplicate_terminal_admissions_twice_not_until_exhausted(tmp_path, monkeypatch):
    path = tmp_path / 'response_store.db'
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('PRAGMA user_version=0')
    execute(tmp_path, '1.0.2', dependency=None)
    with closing(sqlite3.connect(tmp_path / 'state.db', isolation_level=None)) as db:
        db.execute('CREATE TABLE state_meta(key TEXT PRIMARY KEY)')
        db.execute('CREATE TABLE session_admissions(admission_id TEXT, status TEXT)')
        db.execute("INSERT INTO session_admissions VALUES ('done', 'terminal')")
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        for key in ('one', 'two', 'three'):
            db.execute('INSERT INTO response_keys(request_key,fingerprint,created_at) VALUES (?,?,?)',
                       (key, 'f', 1))
            db.execute('INSERT INTO response_admissions VALUES (?, ?)', (key, 'done'))
    expected = tmp_path / 'oracle.db'
    shutil.copyfile(path, expected)
    with closing(sqlite3.connect(expected, isolation_level=None)) as db:
        for at in (None, 200):
            pending = dict(db.execute('SELECT a.admission_id,k.request_key FROM response_keys k '
                                      'JOIN response_admissions a ON a.request_key=k.request_key '
                                      'WHERE k.settled_at IS NULL'))
            db.execute('UPDATE response_keys SET settled_at=COALESCE(?,created_at) WHERE request_key=?',
                       (at, pending['done']))
        stamps = [r[0] for r in db.execute('SELECT settled_at FROM response_keys ORDER BY rowid')]
    samples = iter((100, 200))
    machine = replace(Machine.current(), now=lambda: datetime.fromtimestamp(next(samples), UTC))
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: machine))
    assert execute(tmp_path, '1.0.2', dependency=None) == (False, ())
    with closing(sqlite3.connect(path)) as db:
        assert [r[0] for r in db.execute('SELECT settled_at FROM response_keys ORDER BY rowid')] == stamps


def test_unknown_physical_owner_leaves_whole_unit_unwritten(tmp_path):
    elsewhere = tmp_path / 'elsewhere'
    elsewhere.mkdir()
    actual = elsewhere / 'response_store.db'
    with closing(sqlite3.connect(actual)) as db, db:
        db.execute('CREATE TABLE responses(response_id TEXT PRIMARY KEY, data TEXT, accessed_at REAL)')
        db.execute("INSERT INTO responses VALUES ('retained','{}',0)")
    path = tmp_path / 'response_store.db'
    try:
        path.symlink_to(actual)
    except OSError:
        pytest.skip('symlink creation unavailable')
    before = actual.read_bytes(), actual.stat().st_ino, actual.stat().st_mtime_ns
    skipped, owed = execute(tmp_path, '1.0.2', dependency=None)
    assert not skipped
    assert len(owed) == 1 and 'physical owner of response_store.db' in owed[0].message
    assert (actual.read_bytes(), actual.stat().st_ino, actual.stat().st_mtime_ns) == before
