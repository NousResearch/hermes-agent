"""EM-06 on Windows, where no mode exists: the refusal at the switch to WAL is the ACL's own answer."""

import os
import sqlite3
from contextlib import closing, suppress
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_opener_writable import denied_write

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import metrics_open, registry
from hermes_upgrade.passes.machine import Machine

pytestmark = pytest.mark.skipif(os.name != 'nt', reason='Windows access control lists')
KEY = 'cron/executions.db'


def store(root, suffix=None, *, wal=True):
    path = root / KEY
    path.parent.mkdir(parents=True)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute('CREATE TABLE kept(x)')
    if not wal:
        (root / 'config.yaml').write_text('database: {journal_mode: DELETE}\n')
    if suffix is None:
        return path, None
    side = Path(f'{path}{suffix}')
    side.write_bytes(b'old index' if suffix == '-shm' else b'')
    return path, side


def opens(path, *, wal):
    try:
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            if wal:
                db.execute('PRAGMA journal_mode=WAL')
            db.execute('CREATE TABLE added(x)')
    except sqlite3.OperationalError:
        return False
    return True


@pytest.mark.parametrize('wal', [True, False], ids=['to-wal', 'stay'])
@pytest.mark.parametrize('suffix', ['-wal', '-shm', '-journal'])
def test_acl_denied_companion_refuses_exactly_when_sqlite_does(tmp_path, monkeypatch, suffix, wal):
    machine = replace(Machine.current(), sqlite_version=(3, 54, 1))
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: machine))
    control, denied = store(tmp_path / 'control', suffix)
    with denied_write(denied):
        accepted = opens(control, wal=wal)
        if not denied.exists():
            denied.touch()  # SQLite unlinked it while failing; the ACL cleanup needs the entry
    assert accepted == (not wal and suffix != '-journal')
    root = tmp_path / 'home'
    path, side = store(root, suffix, wal=wal)
    healthy, _ = store(root / 'profiles/healthy', wal=wal)
    before = path.read_bytes(), side.read_bytes(), side.stat().st_ino
    (step,) = [s for s in registry.migration('1.0.1', '1.0.2').steps if s.id == 'executions-open']
    installation = discover(root)
    with denied_write(side):
        result = run(installation, [Migration('1.0.1', '1.0.2', (step,))], reporter=Mock(spec=Reporter),
                     evidence=detect(installation))
    assert result.completed == 1
    assert (side.read_bytes(), side.stat().st_ino) == before[1:]
    assert [o.home for o in result.owed] == ([] if accepted else ['root'])
    assert (path.read_bytes() == before[0]) == (not accepted)
    assert healthy.read_bytes()[18:20] == (b'\x02\x02' if wal else b'\x01\x01')
    with closing(sqlite3.connect(healthy)) as db:
        assert db.execute("SELECT 1 FROM sqlite_schema WHERE name='executions'").fetchone()


@pytest.mark.parametrize('present', [False, True], ids=['missing-outbox', 'existing-outbox'])
def test_acl_denied_outbox_directory_ends_the_metrics_constructor(tmp_path, monkeypatch, present):
    """EM-07: mkdir(outbox) needs the right to add a directory; an existing outbox needs nothing."""
    monkeypatch.setattr(metrics_open, 'reached_boot', lambda ctx, home, machine: home.is_root)
    path = tmp_path / 'telemetry/shared_metrics/metrics.sqlite3'
    path.parent.mkdir(parents=True)
    outbox = path.parent / 'outbox'
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE telemetry_state(key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    if present:
        outbox.mkdir()
    before = path.read_bytes(), path.stat().st_ino
    (step,) = [s for s in registry.migration('1.0.1', '1.0.2').steps if s.id == 'metrics-open']
    installation = discover(tmp_path)
    with denied_write(path.parent):
        if not present:
            # An elevated token with SeRestorePrivilege enabled creates a directory past the ACL. The
            # tool counts stored permissions only, never a privilege, so its answer is the same.
            with suppress(PermissionError):
                outbox.mkdir(mode=0o700)
                outbox.rmdir()
        result = run(installation, [Migration('1.0.1', '1.0.2', (step,))], reporter=Mock(spec=Reporter),
                     evidence=detect(installation))
    (owed,) = result.owed
    where = ('metrics.sqlite3: stored permissions prevent opening for write' if present else
             'outbox: stored permissions prevent using this directory')
    assert result.completed == 1 and f'telemetry/shared_metrics/{where}' in owed.message
    assert (path.read_bytes(), path.stat().st_ino) == before and outbox.exists() == present
