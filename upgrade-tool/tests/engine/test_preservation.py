"""Metadata is data: no-op stages must not reset relative expiry clocks."""

import os
import shutil
import sqlite3
import stat
from contextlib import closing

import pytest
from driver import Reporter, require
from test_review import crash, upgrade

from hermes_upgrade.engine import runner
from hermes_upgrade.engine.api import Migration, Notice, Owed, ReadOnlyViewError, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import InstallationJournal


def identity(path):
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_mtime_ns, s.st_mode


@pytest.mark.parametrize('mode', ['delete', 'wal'])
def test_unchanged(tmp_path, mode):
    token = tmp_path / 'token.json'
    token.write_bytes(b'{"expiry": 600}')
    os.utime(token, ns=(1234567890123456789,) * 2)
    store = tmp_path / 'store.db'
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.execute(f'pragma journal_mode={mode}')
        db.execute('create table t(x)')
    paths = [store, token]
    before = [(identity(p), p.stat().st_ctime_ns) for p in paths]

    def apply(c):
        h = c.home
        staged = h.writable('token.json')
        staged.write_bytes(staged.read_bytes())
        h.chmod('token.json', stat.S_IMODE(token.stat().st_mode))
        db = h.store('store.db')
        assert db.execute('pragma journal_mode').fetchone() == (mode,)
        db.executescript('begin; commit;')

    reporter = Reporter()
    migration = Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),))
    inst = discover(tmp_path)
    result = runner.run(inst, [migration], reporter=reporter, evidence=None)
    assert runner.status(inst).backup_locations == ()
    assert [(identity(p), p.stat().st_ctime_ns) for p in paths] == before
    assert set(tmp_path.iterdir()) == {*paths, tmp_path / '.upgrade'}
    assert result.completed == 1 and ('committing', (0,), {}) in reporter.events
    assert runner.status(inst).baseline_size == 0
    assert not list((tmp_path / '.upgrade').glob('txn-*'))
    records = InstallationJournal(tmp_path).records
    assert [r['data']['operations'] for r in records if r['type'] == 'COMMIT_INTENT'] == [[]]
    assert records[-1]['data']['written'] == {}


@pytest.mark.parametrize('interrupted', [True, False])
@pytest.mark.parametrize('readonly', [True, False])
def test_original_inode(tmp_path, interrupted, readonly):
    p = tmp_path / 'config.yaml'
    p.write_bytes(b'old: true\n')
    os.utime(p, ns=(1234567890123456789,) * 2)
    if readonly:
        p.chmod(0o400)
    before = identity(p)
    inst = discover(tmp_path)
    if interrupted:
        crash(tmp_path, CRASH_IN_OP=0)
        runner.recover(inst, reporter=Reporter())
    else:
        upgrade(tmp_path)
    assert p.read_bytes() == b'edited: true\n'
    assert p.stat().st_ino != before[1] and p.stat().st_mtime_ns > before[2]
    assert p.stat().st_mode == before[3]
    backup, = (tmp_path / '.upgrade').glob('txn-*/backup/**/config.yaml')
    assert identity(backup) == before
    runner.rollback(inst, reporter=Reporter())
    assert p.read_bytes() == b'old: true\n' and identity(p) == before
    upgrade(tmp_path)
    runner.finalize(inst)
    assert p.stat().st_mode == before[3]
    assert not list((tmp_path / '.upgrade').glob('txn-*'))


def test_readonly_cleanup_refuses_shared_or_live_files(tmp_path):
    from hermes_upgrade.lib.fsx import _retry_readonly

    live = tmp_path / 'live'
    live.touch()
    live.chmod(0o400)
    try:
        with pytest.raises(PermissionError):
            _retry_readonly(live, PermissionError(live))
        require(tmp_path, 'hardlinks')
        backup = tmp_path / '.upgrade/backup'
        backup.parent.mkdir()
        backup.hardlink_to(live)
        with pytest.raises(PermissionError):
            _retry_readonly(backup, PermissionError(backup))
        assert backup.samefile(live) and not live.stat().st_mode & stat.S_IWUSR
    finally:
        live.chmod(0o600)


def test_notice_only(tmp_path):
    root = tmp_path / 'home'
    (root / 'profiles/a').mkdir(parents=True)
    (root / 'profiles/a/flag').touch()
    # A notice may need a disposable WAL probe even on a pristine installation.
    with closing(sqlite3.connect(tmp_path / 'seed', autocommit=True)) as db:
        db.executescript('pragma journal_mode=wal; create table t(x); insert into t values(7)')
        for suffix in ('', '-wal', '-shm'):
            shutil.copyfile(tmp_path / ('seed' + suffix), root / ('db' + suffix))

    def tree():
        return {p: p.read_bytes() if p.is_file() else None for p in root.rglob('*')}

    def rows(c):
        assert c.evidence is evidence
        with pytest.raises(ReadOnlyViewError):
            c.home.create('forbidden')
        with pytest.raises(ReadOnlyViewError):
            c.owe('forbidden', 'forbidden')
        for row in c.root.store_reader('db').execute('select x from t'):
            yield 'row', f'row {row[0]}'

    evidence = object()
    step = Step('s', 's', 'each-home', lambda c: False, lambda c: pytest.fail('must skip'))
    static = Notice('n', 'each-home', 'plugin', 'install', lambda h: h.exists('flag'))
    chain = [Migration('a', 'b', (step,), notices=(static, Notice('r', 'root', entries=rows)))]
    inst = discover(root)
    expected = (Owed('a__b', 'profile:a', 'plugin', 'install'), Owed('a__b', 'root', 'row', 'row 7'))
    before = tree()
    assert runner.evaluate_notices(inst, chain, evidence=evidence) == expected
    assert tree() == before
    assert runner.run(inst, chain, reporter=Reporter(), evidence=evidence).owed == expected

    def idle(c):
        c.home.store('db').executescript('begin;commit;')

    noop = Migration('b', 'c', (Step('s', 's', 'root', lambda c: True, idle),))
    runner.run(inst, [noop], reporter=Reporter(), evidence=None)
    assert {p: v for p, v in tree().items() if '.upgrade' not in p.parts} == before
    before = tree()
    assert runner.evaluate_notices(inst, chain, evidence=evidence) == expected
    assert tree() == before
