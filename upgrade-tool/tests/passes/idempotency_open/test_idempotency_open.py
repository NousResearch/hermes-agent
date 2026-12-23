import json
import os
import shutil
import sqlite3
import stat
from contextlib import closing
from unittest.mock import Mock

import harness
import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.lib import envfile
from hermes_upgrade.passes import launch, plan, registry

PASS = "idempotency-open"
DATUM = "runs_idempotency.db"
TARGETS = tuple(t for t, passes in plan.PLANS.items() if PASS in passes)


def execute(root, target):
    s = RELEASES[RELEASES.index(target) - 1]
    (step,) = [step for step in registry.migration(s, target).steps if step.id == PASS]
    installation = discover(root)
    reporter = Mock(spec=Reporter)
    result = run(installation, [Migration(s, target, (step,))], reporter=reporter,
                 evidence=detect(installation))
    return reporter.step_finished.call_args.kwargs["skipped"], result.owed


def image(path):
    return path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns


def mirror(root):
    # Gateway-authored routing mirror: positive launch evidence for the shared reader.
    (root / 'sessions').mkdir(exist_ok=True)
    (root / 'sessions/sessions.json').write_text(json.dumps({'route': {
        'session_key': 'route', 'session_id': 's',
        'created_at': '2026-01-01T00:00:00', 'updated_at': '2026-01-01T00:00:00'}}))


def authored_environment(home, target, machine):
    # The shared launch reader decides the start (gateway.md "Launch premise"). From 1.0.1 its listener
    # veto needs the launch home's authored environment, which production still leaves unknown; read
    # the fixture's .env layer exactly as tests/passes/test_launch.py does (child processes too).
    if not home.is_file('.env'):
        return {}
    return {entry.name: entry.resolved for entry in envfile.bindings(home.read_bytes('.env'), target)
            if entry.resolved is not None}


@pytest.fixture(autouse=True)
def authored_env(monkeypatch):
    monkeypatch.setattr(launch, '_authored_env', authored_environment)


SEED = """
CREATE TABLE run_idempotency(scope TEXT NOT NULL,idempotency_key TEXT NOT NULL,fingerprint TEXT NOT
NULL,run_id TEXT NOT NULL,status_json TEXT NOT NULL,created_at REAL NOT NULL,updated_at REAL NOT
NULL,extra BLOB,PRIMARY KEY(scope,idempotency_key)); INSERT INTO run_idempotency VALUES
('s','k','f','r','{}',1,2,x'42');
"""


def seed(root):
    p = root / DATUM
    p.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(p, isolation_level=None)) as db:
        db.executescript(SEED)
    return p


@pytest.mark.parametrize("target", ['0.21.0', "0.22.2", "1.0.2"])
def test_existing_oldest_shape_gets_only_declarations(tmp_path, target):
    path = seed(tmp_path)
    assert execute(tmp_path, target) == (False, ())
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT extra FROM run_idempotency").fetchall() == [(b'B',)]
        names = {r[0] for r in db.execute("SELECT name FROM pragma_table_info('run_idempotency')")}
        names.update(r[0] for r in db.execute("SELECT name FROM sqlite_schema"))
        assert 'owner_pid' in names
    before = image(path)
    assert execute(tmp_path, target) == (True, ())
    assert image(path) == before


@pytest.mark.parametrize("target", ['0.21.0', "0.22.2", "1.0.2"])
def test_idle_home_does_not_create_store(tmp_path, target):
    assert execute(tmp_path, target) == (True, ())
    assert not (tmp_path / DATUM).exists()


def test_constructor_requires_both_launch_and_installed_dependency(tmp_path, monkeypatch):
    path = tmp_path / DATUM
    (tmp_path / 'config.yaml').write_text('platforms: {api_server: {enabled: true}}\n')
    (tmp_path / 'gateway_state.json').write_text('{"desired_state":"running"}')
    assert execute(tmp_path, '1.0.2') == (True, ())
    assert not path.exists()
    monkeypatch.setattr('hermes_upgrade.passes.responses_open_memory.api_dependency_available',
                        lambda target, home, machine: True)
    assert execute(tmp_path, '1.0.2') == (True, ())
    with closing(sqlite3.connect(tmp_path / 'state.db', isolation_level=None)) as db:
        db.execute('CREATE TABLE delivery_obligations(id TEXT)')
    # A ledger table is producible by recovery: it is not this gateway's boot.
    assert execute(tmp_path, '1.0.2') == (True, ())
    assert not path.exists()
    mirror(tmp_path)
    assert execute(tmp_path, '1.0.2') == (False, ())
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT count(*) FROM run_idempotency').fetchone() == (0,)
    assert execute(tmp_path, '1.0.2') == (True, ())


def test_refused_index_preserves_committed_columns(tmp_path):
    path = seed(tmp_path)
    with (closing(sqlite3.connect(path, isolation_level=None)) as db,
          closing(sqlite3.connect(':memory:', isolation_level=None)) as oracle):
        db.execute("INSERT INTO run_idempotency VALUES ('s','other','f','r','{}',1,2,NULL)")
        db.backup(oracle)
        # v1.0.2:gateway/platforms/api_server_run_idempotency.py:54-59,106-113.
        for ddl in ('owner_pid INTEGER NOT NULL DEFAULT 0', 'owner_started INTEGER NOT NULL DEFAULT 0',
                    'retention_until REAL NOT NULL DEFAULT 0', 'acknowledged_at REAL'):
            oracle.execute(f'ALTER TABLE run_idempotency ADD COLUMN {ddl}')
        with pytest.raises(sqlite3.IntegrityError):
            oracle.execute('CREATE UNIQUE INDEX IF NOT EXISTS run_idempotency_run_id '
                           'ON run_idempotency(run_id)')
        expected = oracle.execute("SELECT sql FROM sqlite_master WHERE name='run_idempotency'").fetchone()
    _, owed = execute(tmp_path, "1.0.2")
    assert len(owed) == 1 and owed[0].kind == "damaged"
    assert owed[0].message.startswith('O18:') and 'run_idempotency_run_id' in owed[0].message
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT sql FROM sqlite_master WHERE name='run_idempotency'").fetchone() == expected
        assert db.execute('SELECT owner_pid,owner_started,retention_until,acknowledged_at '
                          'FROM run_idempotency ORDER BY idempotency_key').fetchall() == [(0, 0, 0, None)] * 2
        index = db.execute("SELECT 1 FROM sqlite_schema WHERE name='run_idempotency_run_id'")
        assert index.fetchone() is None


@pytest.mark.skipif(os.name == 'nt', reason='POSIX mode comparison')
@pytest.mark.parametrize('dependency', [True, False, None])
def test_complete_ledger_chmod_requires_constructor(tmp_path, monkeypatch, dependency):
    path = seed(tmp_path)
    execute(tmp_path, '1.0.2')
    path.chmod(0o640)
    mirror(tmp_path)
    (tmp_path / 'config.yaml').write_text('platforms: {api_server: {enabled: true}}\n')
    if dependency is not None:
        monkeypatch.setattr('hermes_upgrade.passes.responses_open_memory.api_dependency_available',
                            lambda target, home, machine: dependency)
    assert execute(tmp_path, '1.0.2') == (dependency is not True, ())
    assert stat.S_IMODE(path.stat().st_mode) == (0o600 if dependency is True else 0o640)


@pytest.mark.skipif(os.name == 'nt', reason='POSIX mode comparison')
def test_complete_constructor_keeps_and_tightens_surviving_family(tmp_path, monkeypatch):
    path = seed(tmp_path)
    execute(tmp_path, '1.0.2')
    suffixes = ('', '-wal', '-shm')
    with closing(sqlite3.connect(path, isolation_level=None)) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('PRAGMA wal_autocheckpoint=0')
        db.execute("UPDATE run_idempotency SET status_json='[1]'")
        for suffix in suffixes:
            shutil.copyfile(path.with_name(path.name + suffix), path.with_name('pending' + suffix))
    family = [path.with_name(path.name + suffix) for suffix in suffixes]
    for suffix, member in zip(suffixes, family, strict=True):
        path.with_name('pending' + suffix).replace(member)
        member.chmod(0o640)
    before = [image(member) for member in family]
    mirror(tmp_path)
    (tmp_path / 'config.yaml').write_text('platforms: {api_server: {enabled: true}}\n')
    monkeypatch.setattr('hermes_upgrade.passes.responses_open_memory.api_dependency_available',
                        lambda target, home, machine: True)
    assert execute(tmp_path, '1.0.2') == (False, ())
    assert [stat.S_IMODE(member.stat().st_mode) for member in family] == [0o600, 0o600, 0o600]
    assert [image(member) for member in family] == before
    assert execute(tmp_path, '1.0.2') == (True, ())


@pytest.mark.parametrize('pair', [p for t in TARGETS for p in harness.pass_pairs(PASS, t)])
def test_golden(pair, tmp_path):
    root = harness.stage(pair.lineage, pair.from_release, tmp_path)
    assert not execute(root, pair.to_release)[1]
    actual = harness.snapshot(root)
    source = harness.expected(pair.lineage, pair.from_release)
    target = harness.expected(pair.lineage, pair.to_release)
    for key in actual.keys() | source.keys() | target.keys():
        if key == DATUM or (key.startswith('profiles/') and key.endswith('/' + DATUM)):
            # A request or connected adapter used by DRIVER is not replayed offline.
            reference = target.get(key) if key in source else None
            if key not in actual and reference is None:
                continue
            differences = harness.changes(key, actual.get(key), reference, pair.to_release, expand=True)
            assert not [d.format() for d in differences if d.kind != 'catalog']
    owned = [harness.Owned(DATUM), harness.Owned(f'profiles/*/{DATUM}')]
    harness.assert_rest_untouched(root, pair.lineage, pair.from_release,
                                  owned=[*owned, harness.Owned('.upgrade'), harness.Owned('.upgrade/**')])
    harness.expected.cache_clear()
