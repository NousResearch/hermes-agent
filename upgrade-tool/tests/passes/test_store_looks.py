"""Every opener that asks for a store's journal mode itself: a failed look leaves that member alone.

One report, the original family untouched, siblings converted. The question is asked only when its
answer decides something.
"""

import errno
import os
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import staging
from hermes_upgrade.engine.api import Migration, Reporter, Step
from hermes_upgrade.engine.home import View, discover, readonly_views
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.engine.staging import Overlay
from hermes_upgrade.passes import (
    deliveries_open_memory,
    metrics_open,
    other_store_boundary,
    registry,
    responses_open,
)
from hermes_upgrade.passes.machine import Machine
from hermes_upgrade.passes.store_look import StoreUnobserved, journal_mode

UNKNOWN = 'stored files could not be inspected'


@pytest.fixture(autouse=True)
def wal_machine(monkeypatch):
    machine = replace(Machine.current(), mount_type=lambda path: 'ext4', sqlite_version=(3, 54, 1),
                      managed_file=lambda name: None)
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: machine))


def seed(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE unrelated(n)')


def image(path):
    info = path.stat()
    return path.read_bytes(), info.st_ino, info.st_mode, info.st_mtime_ns


def execute(root, name, target='1.0.2'):
    source = RELEASES[RELEASES.index(target) - 1]
    (step,) = [s for s in registry.migration(source, target).steps if s.id == name]
    installation = discover(root)
    return run(installation, [Migration(source, target, (step,))], reporter=Mock(spec=Reporter),
               evidence=detect(installation)).owed


def fail_header(monkeypatch, key):
    original, hits = View.read_prefix, []

    def fail(view, rel, size):
        if view.is_root and rel == key:
            hits.append(rel)
            raise OSError(errno.EIO, 'injected')
        return original(view, rel, size)

    monkeypatch.setattr(View, 'read_prefix', fail)
    return hits


def pair(root, key):
    bad, good = root / key, root / 'profiles/healthy' / key
    seed(bad)
    seed(good)
    return bad, good


@pytest.mark.parametrize('wal', [False, True])
def test_a_start_that_prefers_wal_needs_the_response_store_header(tmp_path, monkeypatch, wal):
    key = 'response_store.db'
    bad, good = pair(tmp_path, key)
    monkeypatch.setattr(responses_open, 'prefer_wal', lambda *args: wal)
    monkeypatch.setattr(responses_open, 'gateway_launch_selected', lambda *args: True)
    monkeypatch.setattr(responses_open, 'api_startup',
                        lambda *args: SimpleNamespace(constructor=True, usable_key=True))
    before, healthy = image(bad), good.read_bytes()
    hits = fail_header(monkeypatch, key)
    owed = execute(tmp_path, 'responses-open')
    if not wal:
        assert hits == [] and owed == () and image(bad) != before
        return
    assert [(o.home, UNKNOWN in o.message) for o in owed] == [('root', True)]
    assert len(hits) == 1 and image(bad) == before and good.read_bytes() != healthy


@pytest.mark.parametrize('wal', [False, True])
def test_a_ledger_open_that_prefers_wal_needs_the_header(tmp_path, monkeypatch, wal):
    key = 'cron/executions.db'
    bad, good = pair(tmp_path, key)
    if not wal:
        (tmp_path / 'config.yaml').write_text('database: {journal_mode: DELETE}')
    before, healthy = image(bad), good.read_bytes()
    hits = fail_header(monkeypatch, key)
    owed = execute(tmp_path, 'executions-open')
    if not wal:
        assert hits == [] and owed == () and image(bad) != before
        return
    assert [(o.home, f'{key}: {UNKNOWN}' in o.message) for o in owed] == [('root', True)]
    assert len(hits) == 1 and image(bad) == before and good.read_bytes() != healthy


def test_a_modelled_start_needs_the_delivery_queue_header(tmp_path, monkeypatch):
    key = 'cron/deliveries.db'
    bad, good = pair(tmp_path, key)
    monkeypatch.setattr(deliveries_open_memory, 'start_established', lambda home: True)
    before, healthy = image(bad), good.read_bytes()
    hits = fail_header(monkeypatch, key)
    (owed,) = execute(tmp_path, 'deliveries-open')
    assert len(hits) == 1 and f'{key}: {UNKNOWN}' in owed.message
    assert image(bad) == before and good.read_bytes() != healthy


def test_journal_mode_has_three_answers():
    home = Mock(spec=View)
    answers = {b'\x02\x02': 'wal', b'\x01\x01': 'rollback', b'': 'rollback'}
    for versions, mode in answers.items():
        home.read_prefix.return_value = b'x' * 18 + versions if versions else b''
        assert journal_mode(home, 'db') == mode
    error = home.read_prefix.side_effect = OSError(errno.EIO, 'injected')
    home.own_failure.return_value = False
    assert journal_mode(home, 'db') == 'unknown'
    home.own_failure.return_value = True  # the pair's own stage: no answer about the store
    with pytest.raises(OSError, match='injected') as failure:
        journal_mode(home, 'db')
    assert failure.value is error


def failing_stage(patched, name, key):
    """Fail every ``View.<name>`` that reaches this pair's own stage of ``key``; with its error and hits."""
    original, error, hits = getattr(View, name), OSError(errno.EIO, 'injected'), []

    def fail(view, rel, *args, **kwargs):
        if rel == key and view.staged(key):
            hits.append(rel)
            raise error
        return original(view, rel, *args, **kwargs)

    patched.setattr(View, name, fail)
    return error, hits


def causes(exc):
    while exc is not None:
        yield exc
        exc = exc.__cause__


# Every shape of a caller: ``protect``, the cron openers' own refusals, their header, the board's two looks.
@pytest.mark.parametrize(('name', 'key', 'look'), [
    ('projects-open', 'projects.db', 'info'),
    ('projects-open', 'projects.db', 'store_wal_mode'),
    ('notepad-open', 'cron/notepad.db', 'store_reader'),
    ('executions-open', 'cron/executions.db', 'read_prefix'),
    ('board-open', 'kanban.db', 'info'),
    ('board-open', 'kanban.db', 'read_prefix'),
])
def test_a_failed_look_at_the_pairs_own_stage_rolls_back(tmp_path, monkeypatch, name, key, look):
    """The probe after the write asks again; its answer is about the tool's copy, not the original."""
    bad, good = pair(tmp_path, key)
    before = image(bad), image(good)
    with monkeypatch.context() as patched, pytest.raises(MigrationRolledBackError) as failure:
        error, hits = failing_stage(patched, look, key)
        execute(tmp_path, name)
    assert hits and error in causes(failure.value)
    assert (image(bad), image(good)) == before
    assert execute(tmp_path, name) == () and image(bad) != before[0]  # no fault: upgraded, nothing owed


def test_a_failed_look_at_a_directory_this_pair_made_rolls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(metrics_open, 'reached_boot', lambda *args: True)
    with monkeypatch.context() as patched, pytest.raises(MigrationRolledBackError) as failure:
        error, hits = failing_stage(patched, 'info', 'telemetry/shared_metrics')
        execute(tmp_path, 'metrics-open')
    assert hits and failure.value.__cause__ is error and not (tmp_path / 'telemetry').exists()
    assert execute(tmp_path, 'metrics-open') == ()
    assert (tmp_path / 'telemetry/shared_metrics/metrics.sqlite3').is_file()


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX modes')
@pytest.mark.parametrize('step', ['look', 'journal', 'chmod'])
def test_a_failed_read_grant_is_the_tools_own(tmp_path, monkeypatch, step):
    """``store_wal_mode`` starts the grant of a pending repair; only its look at the original is a look."""
    key = 'telemetry/shared_metrics/metrics.sqlite3'
    path, peer = tmp_path / key, tmp_path / 'profiles/healthy' / key
    for store in (path, peer):
        (store.parent / 'outbox').mkdir(parents=True)
        with closing(sqlite3.connect(store)) as db, db:
            db.execute('CREATE TABLE telemetry_state(key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    monkeypatch.setattr(metrics_open, 'reached_boot', lambda *args: True)
    before = image(path), image(peer)
    path.chmod(0o200)
    if os.access(path, os.R_OK):
        pytest.skip('process can read a file without owner read')
    error, hits, wal_mode = OSError(errno.EIO, 'injected'), [], View.store_wal_mode
    append, chmod, due = Journal.append, staging.chmod_durable, Overlay._due_grant
    asking = []

    def asked(view, rel):
        asking.append(rel)
        try:
            return wal_mode(view, rel)
        finally:
            asking.pop()

    def fail(found):
        if asking and found and (step == 'look' or not hits):
            hits.append(True)
            raise error

    def appending(journal, txn, kind, data):
        fail(step == 'journal' and kind == 'READ_GRANT')
        return append(journal, txn, kind, data)

    def changing(target, mode):
        fail(step == 'chmod' and target == path)
        return chmod(target, mode)

    def looking(overlay, physical, logical):
        fail(step == 'look' and physical == path)
        return due(overlay, physical, logical)

    with monkeypatch.context() as patched:
        patched.setattr(View, 'store_wal_mode', asked)
        patched.setattr(Journal, 'append', appending)
        patched.setattr(staging, 'chmod_durable', changing)
        patched.setattr(Overlay, '_due_grant', looking)
        if step == 'look':
            (owed,) = execute(tmp_path, 'metrics-open')
            assert f'{key}: {UNKNOWN}' in owed.message and image(peer) != before[1]
        else:
            with pytest.raises(MigrationRolledBackError) as failure:
                execute(tmp_path, 'metrics-open')
            assert failure.value.__cause__ is error and image(peer) == before[1]
    assert hits and path.stat().st_mode & 0o777 == 0o200
    path.chmod(before[0][2] & 0o777)
    assert image(path) == before[0]


def test_a_store_this_pair_has_staged_is_not_asked_again(tmp_path):
    key = 'cron/notepad.db'
    seed(tmp_path / key)
    answers = []

    def apply(ctx):
        answers.append(other_store_boundary.original_refusal(ctx.home, key))
        ctx.home.store(key).execute('CREATE TABLE more(n)')
        with pytest.MonkeyPatch.context() as patched:
            for look in ('info', 'linked_store_fault', 'store_wal_mode'):
                patched.setattr(View, look, Mock(side_effect=OSError(errno.EIO, 'injected')))
            answers.append(other_store_boundary.original_refusal(ctx.home, key))

    installation = discover(tmp_path)
    step = Step('fixture', 'fixture', 'root', lambda ctx: not answers, apply)
    run(installation, [Migration('1.0.1', '1.0.2', (step,))], reporter=Mock(spec=Reporter),
        evidence=detect(installation))
    assert answers == [None, None]


@pytest.mark.parametrize('target', ['0.20.1', '0.21.2', '0.22.6', '1.0.2'])
@pytest.mark.parametrize('code', [errno.EACCES, errno.EIO])
@pytest.mark.parametrize('home', ['root', 'profile'])
def test_state_db_header_nobody_can_read_is_held(tmp_path, monkeypatch, target, code, home):
    """The Q01 hold owns state.db for every pass: a profile is withheld, the root home stops the pair."""
    profile = tmp_path / 'profiles/p'
    bad = (tmp_path if home == 'root' else profile) / 'state.db'
    sibling = tmp_path / 'projects.db'
    for path in (bad, sibling, profile / 'projects.db'):
        seed(path)
    before, healthy = image(bad), sibling.read_bytes()
    source = RELEASES[RELEASES.index(target) - 1]
    migration = registry.migration(source, target)
    steps = tuple(s for s in migration.steps if s.id in ('state-open', 'projects-open'))
    installation = discover(tmp_path)
    evidence = detect(installation)
    original, hits = Path.open, []

    def fail(self, *args, **kwargs):
        if self == bad:
            hits.append(True)
            raise OSError(code, 'injected')
        return original(self, *args, **kwargs)

    monkeypatch.setattr(Path, 'open', fail)
    pair = [Migration(source, target, steps, holds=migration.holds)]
    if home == 'root':
        with pytest.raises(MigrationRolledBackError, match='cannot upgrade root: Q01'):
            run(installation, pair, reporter=Mock(spec=Reporter), evidence=evidence)
        monkeypatch.undo()
        assert sibling.read_bytes() == healthy
    else:
        owed = run(installation, pair, reporter=Mock(spec=Reporter), evidence=evidence).owed
        monkeypatch.undo()
        assert len([o for o in owed if 'Q01' in o.message]) == 1
        assert (sibling.read_bytes() != healthy) == any(s.id == 'projects-open' for s in steps)
    assert hits and image(bad) == before


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX modes')
def test_a_store_nobody_can_look_at_after_its_mode_repair_keeps_its_mode(tmp_path, monkeypatch):
    """The constructor's chmod comes before the store is judged; an unknown takes it back."""
    key = 'telemetry/shared_metrics/metrics.sqlite3'
    path = tmp_path / key
    (path.parent / 'outbox').mkdir(parents=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE telemetry_state(key TEXT PRIMARY KEY, value TEXT NOT NULL)')
    path.chmod(0o640)
    monkeypatch.setattr(metrics_open, 'reached_boot', lambda *args: True)
    before, judge, repaired = image(path), other_store_boundary._judge, []

    def blind(home, look, name, write, switch):
        if write:
            repaired.append(home.info(name).mode)
            raise StoreUnobserved
        return judge(home, look, name, write, switch)

    monkeypatch.setattr(other_store_boundary, '_judge', blind)
    (owed,) = execute(tmp_path, 'metrics-open')
    assert repaired == [0o600] and f'{key}: {UNKNOWN}' in owed.message
    assert image(path) == before


@pytest.mark.parametrize('code', [errno.EACCES, errno.EIO, errno.ELOOP])
def test_write_refusal_does_not_admit_a_companion_nobody_can_look_at(tmp_path, monkeypatch, code):
    seed(tmp_path / 'db')
    side = tmp_path / 'db-shm'
    side.write_bytes(b'')
    original = Path.lstat

    def fail(self):
        if self == side:
            raise OSError(code, 'injected')
        return original(self)

    with readonly_views(discover(tmp_path)) as (home, *_):
        assert other_store_boundary.write_refusal(home, 'db', switch=True) is None
        monkeypatch.setattr(Path, 'lstat', fail)
        assert other_store_boundary.write_refusal(home, 'db') is None  # not used in rollback mode
        assert other_store_boundary.write_refusal(home, 'db', switch=True) == UNKNOWN
