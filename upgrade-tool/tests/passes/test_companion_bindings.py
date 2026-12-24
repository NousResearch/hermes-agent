"""EM-06: every binding behind the shared write predicate, with companions its opener cannot use.

The store keeps its whole family, its own pass reports it once, and a healthy sibling home upgrades.
test_store_refusals.py compares the predicate itself with SQLite for every combination.
"""

import os
import sqlite3
import stat
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import rollback, run
from hermes_upgrade.passes import registry
from hermes_upgrade.passes.machine import Machine

METRICS = 'telemetry/shared_metrics/metrics.sqlite3'
STAMP = 'CREATE TABLE telemetry_state(key TEXT PRIMARY KEY, value TEXT NOT NULL)'
LATCH = """INSERT INTO telemetry_state VALUES (
    'daily_once:hermes.desktop.feature_use:{"area":"terminal_pane"}', '2020-01-01')"""
# pass -> (store, a target that has it, statements that leave work pending)
BINDINGS = {
    'deliveries-open': ('cron/deliveries.db', '1.0.2', ()),
    'executions-open': ('cron/executions.db', '1.0.2', ()),
    'notepad-open': ('cron/notepad.db', '1.0.2', ()),
    'discord-open': ('gateway/discord_message_recovery.db', '1.0.2', ()),
    'holographic-open': ('memory_store.db', '0.21.6', ()),
    'idempotency-open': ('runs_idempotency.db', '1.0.2', ()),
    'metrics-latch': (METRICS, '1.0.2', (STAMP, LATCH)),
    'metrics-open': (METRICS, '1.0.2', (STAMP,)),
    'projects-open': ('projects.db', '1.0.2', ()),
    'responses-open': ('response_store.db', '1.0.2', ()),
    'retain-open': ('retaindb_queue.db', '0.23.5', ()),
}
MODES = pytest.mark.skipif(os.name != 'nt' and os.geteuid() == 0, reason='root ignores stored modes')


@pytest.fixture(autouse=True)
def local_disk(monkeypatch):
    # A filesystem and a SQLite build on which the tagged openers use WAL.
    machine = replace(Machine.current(), mount_type=lambda path: 'ext4', sqlite_version=(3, 54, 1))
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: machine))


def store(home, name, *, delete=True):
    key, _, statements = BINDINGS[name]
    path = home / key
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        if path.name != 'metrics.sqlite3':  # detection holds an unstamped ledger with foreign tables
            db.execute('CREATE TABLE kept(x)')
        for sql in statements:
            db.execute(sql)
    if delete:
        (home / 'config.yaml').write_text('database: {journal_mode: DELETE}\n')
    return path


def companion(path, suffix, bits, data=b''):
    side = Path(f'{path}{suffix}')
    side.write_bytes(data)
    side.chmod(bits)
    return side


def execute(root, name):
    target = BINDINGS[name][1]
    source = RELEASES[RELEASES.index(target) - 1]
    (step,) = [step for step in registry.migration(source, target).steps if step.id == name]
    installation = discover(root)
    result = run(installation, [Migration(source, target, (step,))], reporter=Mock(spec=Reporter),
                 evidence=detect(installation))
    assert result.completed == 1
    return result.owed


def entry(path):
    st = path.lstat()
    data = None
    if stat.S_ISREG(st.st_mode):
        path.chmod(0o600)
        data = path.read_bytes()
        path.chmod(stat.S_IMODE(st.st_mode))
    return st.st_ino, stat.S_IMODE(st.st_mode), st.st_mtime_ns, data


def family(path):
    return {p.name: entry(p) for p in sorted(path.parent.glob(path.name + '*'))}


def refused_alone(root, name, path, sibling, *, reason='stored permissions prevent opening for write'):
    before, healthy = family(path), sibling.read_bytes()
    owed = execute(root, name)
    assert [(o.home, o.kind) for o in owed] == [('root', 'damaged')]
    assert BINDINGS[name][0] in owed[0].message and reason in owed[0].message
    assert family(path) == before
    assert sibling.read_bytes() != healthy


@MODES
@pytest.mark.parametrize('name', BINDINGS)
def test_empty_journal_without_write_access_refuses_a_rollback_mode_store(tmp_path, name):
    control = store(tmp_path / 'control', name)
    companion(control, '-journal', 0o400)
    with closing(sqlite3.connect(control, autocommit=True)) as db, pytest.raises(sqlite3.OperationalError):
        db.execute('CREATE TABLE added(x)')
    root = tmp_path / 'home'
    path, sibling = store(root, name), store(root / 'profiles/healthy', name)
    companion(path, '-journal', 0o400)
    refused_alone(root, name, path, sibling)


@pytest.mark.parametrize('name', BINDINGS)
def test_empty_journal_with_write_access_is_used(tmp_path, name):
    path = store(tmp_path, name)
    side = companion(path, '-journal', 0o600)
    before = family(path)
    assert execute(tmp_path, name) == () and not side.exists()
    assert family(path) != before
    rollback(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert family(path) == before


@MODES
@pytest.mark.parametrize('modeless', [False, True], ids=['modes', 'no-modes'])
@pytest.mark.parametrize('bits', [0, 0o400], ids=['denied', 'read-only'])
@pytest.mark.parametrize('suffix', ['-wal', '-shm', '-journal'])
def test_executions_switch_to_wal_needs_its_companions(tmp_path, monkeypatch, suffix, bits, modeless):
    if os.name == 'nt' and not bits:
        pytest.skip('Windows keeps only the read-only attribute')
    if modeless:  # what a view shows on a platform without POSIX modes: the opener fact decides alone
        shown = View._entry

        def without_mode(view, logical):
            info = shown(view, logical)
            return info and replace(info, mode=None, owned_by_effective_user=None)

        monkeypatch.setattr(View, '_entry', without_mode)
    data = b'old index' if suffix == '-shm' else b''
    control = store(tmp_path / 'control', 'executions-open', delete=False)
    companion(control, suffix, bits, data)
    with closing(sqlite3.connect(control, autocommit=True)) as db, pytest.raises(sqlite3.OperationalError):
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE added(x)')
    root = tmp_path / 'home'
    path = store(root, 'executions-open', delete=False)
    sibling = store(root / 'profiles/healthy', 'executions-open', delete=False)
    companion(path, suffix, bits, data)
    refused_alone(root, 'executions-open', path, sibling)


@pytest.mark.parametrize('suffix', ['-wal', '-shm'])
def test_executions_switch_uses_and_removes_accessible_companions(tmp_path, suffix):
    path = store(tmp_path, 'executions-open', delete=False)
    side = companion(path, suffix, 0o600, b'old index' if suffix == '-shm' else b'')
    before = family(path)
    assert execute(tmp_path, 'executions-open') == ()
    assert path.read_bytes()[18:20] == b'\x02\x02' and not side.exists()
    rollback(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert family(path) == before


@MODES
@pytest.mark.parametrize('suffix', ['-wal', '-shm'])
def test_configured_delete_store_keeps_companions_it_never_opens(tmp_path, suffix):
    path = store(tmp_path, 'executions-open')
    side = companion(path, suffix, 0o400, b'old index' if suffix == '-shm' else b'')
    before = entry(side)
    assert execute(tmp_path, 'executions-open') == ()
    assert path.read_bytes()[18:20] == b'\x01\x01' and entry(side) == before


@pytest.mark.parametrize('suffix', ['-wal', '-shm'])
def test_directory_companion_at_the_switch_is_refused(tmp_path, suffix):
    path = store(tmp_path, 'executions-open', delete=False)
    sibling = store(tmp_path / 'profiles/healthy', 'executions-open', delete=False)
    side = Path(f'{path}{suffix}')
    side.mkdir()
    if suffix == '-wal':
        # A directory there is present to SQLite's VFS at the first read: the probe's own failure.
        side.rmdir()
        try:
            side.symlink_to('nowhere')
        except (OSError, NotImplementedError):
            pytest.skip('requires symlinks')
    refused_alone(tmp_path, 'executions-open', path, sibling, reason=f'stored {suffix} is not a regular file')


def make_companion(side, kind):
    if kind == 'directory':
        side.mkdir()
        return
    if kind == 'fifo':
        if not hasattr(os, 'mkfifo'):
            pytest.skip('requires named pipes')
        os.mkfifo(side)
        return
    try:
        side.symlink_to(side.parent)
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')


@pytest.mark.parametrize('kind', ['directory', 'link', 'fifo'])
@pytest.mark.parametrize('suffix', ['-journal', '-wal', '-shm'])
@pytest.mark.parametrize('name', BINDINGS)
def test_used_companion_that_is_no_file_is_refused_before_any_reader(
        tmp_path, monkeypatch, name, suffix, kind):
    """EM-06-CRON-JOURNAL-TYPE: decided by the predicate, never by the reader's own failure."""
    root = tmp_path / 'home'
    path, sibling = store(root, name), store(root / 'profiles/healthy', name)
    if suffix != '-journal':
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            db.execute('PRAGMA journal_mode=WAL')
    make_companion(Path(f'{path}{suffix}'), kind)
    original, target = View.store_reader, BINDINGS[name][1]
    source = RELEASES[RELEASES.index(target) - 1]
    (step,) = [step for step in registry.migration(source, target).steps if step.id == name]
    installation = discover(root)
    evidence = detect(installation)

    def reader(view, rel, **options):
        assert not (view.is_root and rel == BINDINGS[name][0]), 'the refused family was opened'
        return original(view, rel, **options)

    monkeypatch.setattr(View, 'store_reader', reader)
    before, healthy = family(path), sibling.read_bytes()
    owed = run(installation, [Migration(source, target, (step,))], reporter=Mock(spec=Reporter),
               evidence=evidence).owed
    assert [(o.home, o.kind) for o in owed] == [('root', 'damaged')]
    assert f'{BINDINGS[name][0]}: stored {suffix} is not a regular file' in owed[0].message
    assert family(path) == before and sibling.read_bytes() != healthy


@pytest.mark.parametrize('name', BINDINGS)
def test_directory_beside_a_store_that_never_uses_it_decides_nothing(tmp_path, name):
    path = store(tmp_path, name)
    side = Path(f'{path}-shm')  # a -wal of any type puts SQLite in WAL mode
    side.mkdir()
    before, main = entry(side), path.read_bytes()
    assert execute(tmp_path, name) == () and entry(side) == before and path.read_bytes() != main


@MODES
@pytest.mark.parametrize('data', [b'', b'\0' * 600], ids=['empty', 'finished'])
def test_wal_store_ignores_a_journal_it_does_not_use(tmp_path, data):
    # A WAL-mode store never opens an empty journal, and only looks at the first byte of a finished one.
    path = store(tmp_path, 'notepad-open')
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=WAL')
    side = companion(path, '-journal', 0o400, data)
    before, main = entry(side), path.read_bytes()
    assert execute(tmp_path, 'notepad-open') == ()
    assert path.read_bytes() != main and entry(side) == before
