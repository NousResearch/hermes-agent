import sqlite3
from contextlib import closing
from dataclasses import replace
from datetime import UTC, datetime
from pathlib import Path

import pytest
from test_store_boundaries import execute

from hermes_upgrade.engine.runner import MigrationRolledBackError
from hermes_upgrade.passes.machine import Machine

FIXTURE = Path(__file__).with_name('tagged_ddl')


def schema(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute('SELECT type,name,tbl_name,sql FROM sqlite_master ORDER BY type,name').fetchall()


@pytest.mark.parametrize('name,target,key,setup,fixture', [
    ('projects-open', '1.0.2', 'projects.db', 'CREATE VIEW project_folders AS SELECT 1', 'projects'),
    ('discord-open', '1.0.2', 'gateway/discord_message_recovery.db',
     'CREATE TABLE custom(x); CREATE INDEX discord_recovery_cursors ON custom(x)', 'discord-late'),
    ('holographic-open', '0.21.6', 'memory_store.db',
     'CREATE TABLE facts(fact_id INTEGER PRIMARY KEY,trust_score REAL)', 'holographic'),
])
def test_failed_declaration_preserves_tagged_committed_prefix(tmp_path, name, target, key, setup, fixture):
    path, expected = tmp_path / key, tmp_path / 'oracle.db'
    path.parent.mkdir(parents=True, exist_ok=True)
    for member in (path, expected):
        with closing(sqlite3.connect(member)) as db:
            db.executescript(setup)
    with closing(sqlite3.connect(expected)) as db, pytest.raises(sqlite3.Error):
        db.executescript((FIXTURE / (fixture + '.sql')).read_text())
    owed = execute(tmp_path, name, target)
    assert len(owed) == 1 and owed[0].kind == 'damaged' and key in owed[0].message
    assert schema(path) == schema(expected)


@pytest.mark.parametrize('name,target,key,fixture', [
    ('retain-open', '0.21.0', 'retaindb_queue.db', 'retain-early'),
    ('retain-open', '0.21.1', 'retaindb_queue.db', 'retain-late'),
    ('holographic-open', '0.20.1', 'memory_store.db', 'holographic'),
    ('holographic-open', '0.21.6', 'memory_store.db', 'holographic'),
    ('discord-open', '0.21.0', 'gateway/discord_message_recovery.db', 'discord-early'),
])
def test_empty_store_matches_tagged_sqlite_master(tmp_path, name, target, key, fixture):
    path, expected = tmp_path / key, tmp_path / 'oracle.db'
    path.parent.mkdir(parents=True, exist_ok=True)
    path.touch()
    with closing(sqlite3.connect(expected)) as db:
        db.executescript((FIXTURE / (fixture + '.sql')).read_text())
    assert not execute(tmp_path, name, target)
    assert schema(path) == schema(expected)


@pytest.mark.parametrize('target,blocked', [('0.23.2', False), ('0.23.3', True), ('1.0.2', True)])
@pytest.mark.parametrize('config', ['persistence: {provider: synthetic-unknown}', 'persistence: ['])
def test_persistence_reader_provider_boundary(tmp_path, target, blocked, config):
    (tmp_path / 'config.yaml').write_text(config)
    path = tmp_path / 'response_store.db'
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE unrelated(n)')
    before = path.read_bytes(), path.stat().st_ino
    assert not execute(tmp_path, 'responses-open', target)
    assert ((path.read_bytes(), path.stat().st_ino) == before) is blocked


@pytest.mark.parametrize('bad_role', ['request_key', 'admission_id'])
def test_invalid_canonical_id_is_store_local(tmp_path, bad_role):
    db_path = tmp_path / 'response_store.db'
    db_path.touch()
    assert not execute(tmp_path, 'responses-open', '1.0.2')
    key = b'fixture' if bad_role == 'request_key' else 'fixture'
    admission = b'admission' if bad_role == 'admission_id' else 'admission'
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute('INSERT INTO response_keys(request_key,fingerprint,created_at) VALUES (?,?,?)',
                   (key, '', 1))
        db.execute('INSERT INTO response_admissions VALUES (?,?)', (key, admission))
    with closing(sqlite3.connect(tmp_path / 'state.db')) as db, db:
        db.execute('CREATE TABLE state_meta(key TEXT PRIMARY KEY)')
        db.execute('CREATE TABLE session_admissions(admission_id TEXT,status TEXT)')
        db.execute('INSERT INTO session_admissions VALUES (?,?)', (admission, 'terminal'))
    before = db_path.read_bytes(), db_path.stat().st_ino
    owed = execute(tmp_path, 'responses-open', '1.0.2')
    assert len(owed) == 1 and owed[0].kind == 'damaged' and db_path.name in owed[0].message
    assert (db_path.read_bytes(), db_path.stat().st_ino) == before


def test_tolerated_admissions_view_runs_constructor_once(tmp_path, monkeypatch):
    path = tmp_path / 'response_store.db'
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE VIEW response_admissions AS SELECT NULL AS request_key,NULL AS admission_id')
    samples = iter((1, 2))
    machine = replace(Machine.current(), now=lambda: datetime.fromtimestamp(next(samples), UTC))
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: machine))
    assert not execute(tmp_path, 'responses-open', '1.0.2')
    assert list(samples) == []


def test_tool_type_error_is_fatal_with_its_cause(tmp_path, monkeypatch):
    (tmp_path / 'response_store.db').touch()

    def broken(db):
        raise TypeError('synthetic tool fault')

    monkeypatch.setattr('hermes_upgrade.routines.response_constructor_retention._prune_bodies', broken)
    with pytest.raises(MigrationRolledBackError) as failure:
        execute(tmp_path, 'responses-open', '1.0.2')
    assert isinstance(failure.value.__cause__, TypeError)


def test_holographic_tolerates_view_and_casefolded_column(tmp_path):
    path = tmp_path / 'memory_store.db'
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE VIEW memory_banks AS SELECT 1')
        db.execute('CREATE TABLE facts(fact_id INTEGER PRIMARY KEY, content TEXT, tags TEXT, '
                   'category TEXT, trust_score REAL, HRR_VECTOR BLOB)')
    assert not execute(tmp_path, 'holographic-open', '0.21.6')
    before = path.read_bytes(), path.stat().st_ino
    assert not execute(tmp_path, 'holographic-open', '0.21.6')
    assert (path.read_bytes(), path.stat().st_ino) == before


def test_projects_partial_shape_matches_tagged_adds_and_index(tmp_path):
    actual, oracle = tmp_path / 'projects.db', tmp_path / 'oracle.db'
    for path in (actual, oracle):
        with closing(sqlite3.connect(path)) as db:
            db.execute('CREATE TABLE projects(id TEXT PRIMARY KEY, extra TEXT)')
    with closing(sqlite3.connect(oracle)) as db:
        db.executescript((FIXTURE / 'projects.sql').read_text())
        for column in ('board_slug', 'primary_path', 'icon', 'color'):
            db.execute(f'ALTER TABLE projects ADD COLUMN {column} TEXT')
    assert not execute(tmp_path, 'projects-open', '1.0.2')
    assert schema(actual) == schema(oracle)
