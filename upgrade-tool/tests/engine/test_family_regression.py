"""Regression contracts from the independent store-family review."""

import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter, require

from hermes_upgrade.engine import staging
from hermes_upgrade.engine.api import Migration, Step, UpgradeError
from hermes_upgrade.engine.home import SIDECARS, discover
from hermes_upgrade.engine.runner import recover, rollback, run


def seed(root):
    p = root / 'db'
    program = '''
import os, sqlite3, sys
c = sqlite3.connect(sys.argv[1], autocommit=True)
c.execute('create table t(x)')
c.execute('insert into t values(1)')
c.execute('pragma journal_mode=WAL')
c.execute('pragma wal_autocheckpoint=0')
c.execute('insert into t values(2)')
os._exit(73)
'''
    assert subprocess.run([sys.executable, '-c', program, p], check=False).returncode == 73
    return p


def family(p):
    result = {}
    for suffix in ('', *SIDECARS):
        member = p.with_name(p.name + suffix)
        if member.exists():
            info = member.stat()
            result[suffix] = member.read_bytes(), info.st_mode, info.st_ino, info.st_mtime_ns
    return result


def rows(c):
    return c.execute('select x from t order by x').fetchall()


def migrate(root, apply):
    m = Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),))
    run(discover(root), (m,), reporter=Reporter(), evidence=None)


@pytest.mark.parametrize('already_open', [False, True])
def test_failed_promotion_does_not_drop_committed_wal(tmp_path, monkeypatch, already_open):
    p = seed(tmp_path)
    before = family(p)
    replace = Path.replace

    def fail(src, dst):
        if src.name.startswith('.promote-'):
            raise OSError('injected promotion rename failure')
        return replace(src, dst)

    monkeypatch.setattr(Path, 'replace', fail)

    def apply(c):
        h = c.home
        live = h.store('db') if already_open else None
        if live is not None:
            live.execute('insert into t values(4)')
        h.store('candidate').execute('create table t(x)')
        with pytest.raises(OSError, match='injected promotion rename failure'):
            h.promote_store('candidate', 'db')
        if live is not None:
            assert rows(live) == [(1,), (2,), (4,)]
        else:
            assert h.read_bytes('db-wal') == before['-wal'][0]
        h.discard('candidate')
        h.store('db').execute('insert into t values(3)')

    migrate(tmp_path, apply)
    with closing(sqlite3.connect(p)) as db:
        assert rows(db) == ([(1,), (2,), (3,), (4,)] if already_open else [(1,), (2,), (3,)])
    rollback(discover(tmp_path), reporter=Reporter())
    assert family(p) == before


@pytest.mark.parametrize('alias', [False, True])
def test_forensic_copy_reader_and_discard_use_the_real_family(tmp_path, alias):
    if alias:
        require(tmp_path, 'symlinks')
    p = seed(tmp_path)
    before = family(p)
    if alias:
        (tmp_path / 'link').symlink_to('db')

    def apply(c):
        h = c.home
        source = 'link' if alias else 'db'
        h.copy_store(source, 'forensic')
        assert rows(h.store_reader('forensic')) == [(1,), (2,)]
        h.copy_store(source, 'discarded')
        h.discard('discarded')
        assert not any(h.exists('discarded' + s) for s in ('', *SIDECARS))
        assert family(p) == before

    migrate(tmp_path, apply)
    assert family(p) == before
    copied = family(tmp_path / 'forensic')
    assert {s: v[:2] for s, v in copied.items()} == {s: v[:2] for s, v in before.items()}


def test_live_wal_writer_reader_and_refused_forensic_copy(tmp_path):
    p = seed(tmp_path)

    def apply(c):
        h = c.home
        db = h.store('db')
        db.execute('pragma wal_autocheckpoint=0')
        db.execute('insert into t values(3)')
        with pytest.raises(UpgradeError, match='writable store before copying'):
            h.copy_store('db', 'forensic')
        assert not h.exists('forensic')
        assert rows(h.store_reader('db')) == rows(db) == [(1,), (2,), (3,)]

    migrate(tmp_path, apply)
    with closing(sqlite3.connect(p)) as db:
        assert rows(db) == [(1,), (2,), (3,)]


@pytest.mark.parametrize('read', [False, True])
def test_raw_noop_keeps_main_and_live_wal_inode(tmp_path, read):
    p = seed(tmp_path)
    before = family(p)

    def apply(c):
        db = c.home.store('db', raw=True)
        if read:
            assert rows(db) == [(1,), (2,)]

    migrate(tmp_path, apply)
    assert family(p) == before


@pytest.mark.parametrize('wal', [False, True])
@pytest.mark.parametrize('consume', [False, True])
@pytest.mark.parametrize('pending', [False, True])
def test_store_accepts_staged_sidecar_permissions(tmp_path, wal, consume, pending):
    require(tmp_path, 'modes')
    p = tmp_path / 'db'
    with closing(sqlite3.connect(p, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=' + ('WAL' if wal else 'DELETE'))
        db.execute('CREATE TABLE t(x)')
    side = p.with_name('db-shm' if wal else 'db-journal')
    side.touch()
    side.chmod(0o644)
    before = family(p)

    def apply(c):
        if pending:
            c.home.chmod(side.name, 0o600)
        else:
            c.home.writable(side.name).chmod(0o600)
        db = c.home.store('db')
        if consume:
            db.execute('INSERT INTO t VALUES (1)')

    migrate(tmp_path, apply)
    if consume:
        assert not side.exists()
    else:
        assert side.stat().st_mode & 0o777 == 0o600
    rollback(discover(tmp_path), reporter=Reporter())
    assert family(p) == before


@pytest.mark.parametrize('edit', ['write', 'remove', 'create'])
def test_store_refuses_independently_edited_recovery_content(tmp_path, edit):
    p = seed(tmp_path)
    before = family(p)
    target = 'db-journal' if edit == 'create' else 'db-wal'

    def apply(c):
        with pytest.raises(UpgradeError, match='reserved SQLite companion'):
            if edit == 'remove':
                c.home.remove(target)
            elif edit == 'create':
                c.home.create(target)
            else:
                c.home.write_bytes(target, b'not SQLite recovery data')

    migrate(tmp_path, apply)
    assert family(p) == before


@pytest.mark.parametrize('undo', [False, True])
@pytest.mark.parametrize('boundary', [
    'sidecars', 'candidate-copy', 'candidate-rename', 'switch', 'baseline', 'open-wal', 'open-delete',
])
@pytest.mark.parametrize('after', [False, True])
def test_store_family_preintent_crash(tmp_path, undo, boundary, after):
    if boundary.startswith('open-'):
        require(tmp_path, 'modes')
    p = seed(tmp_path)
    if boundary == 'open-delete':
        with closing(sqlite3.connect(p, autocommit=True)) as db:
            db.execute('PRAGMA journal_mode=DELETE')
        p.with_name('db-journal').touch(mode=0o644)
    before = family(p)
    args = [sys.executable, __file__, tmp_path, boundary, str(after)]
    proc = subprocess.run(args, capture_output=True, check=False)
    assert proc.returncode == 70, proc.stderr
    recover(discover(tmp_path), rollback=undo, reporter=Reporter())
    assert family(p) == before
    assert not (tmp_path / 'candidate').exists()
    assert not list((tmp_path / '.upgrade').glob('txn-*'))


def _crash_worker(root, at, after):
    def inject(original, match):
        def wrapped(*args, **kwargs):
            selected = match(*args, **kwargs)
            if selected and not after:
                os._exit(70)
            result = original(*args, **kwargs)
            if selected:
                os._exit(70)
            return result
        return wrapped

    if at in ('sidecars', 'candidate-copy', 'baseline'):
        def match(src, dst, **kwargs):
            return {'sidecars': dst.name == 'db-wal', 'candidate-copy': dst.name.startswith('.promote-'),
                    'baseline': dst.name.endswith('.raw-baseline')}[at]
        staging.copy_file = inject(staging.copy_file, match)
    elif at == 'candidate-rename':
        Path.replace = inject(Path.replace, lambda src, dst: src.name.startswith('.promote-'))
    elif at.startswith('open-'):
        staging.Overlay.store = inject(staging.Overlay.store, lambda *args, **kwargs: True)
    else:
        staging.Overlay.promote_store = inject(staging.Overlay.promote_store, lambda *args: True)

    def apply(c):
        h = c.home
        if at.startswith('open-'):
            h.writable('db-shm' if at == 'open-wal' else 'db-journal').chmod(0o600)
            h.store('db')
        elif at == 'baseline':
            h.store('db', raw=True)
        else:
            h.store('candidate').execute('create table t(x)')
            h.promote_store('candidate', 'db')

    migrate(root, apply)


if __name__ == '__main__':
    _crash_worker(Path(sys.argv[1]), sys.argv[2], sys.argv[3] == 'True')
