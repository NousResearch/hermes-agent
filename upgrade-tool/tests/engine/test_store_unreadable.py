"""An original store that cannot be read has its own error type; the tool's own failures keep theirs."""

import errno
import os
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter, require

from hermes_upgrade.engine import home as engine_home
from hermes_upgrade.engine import staging
from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import StoreUnreadableError, View, discover
from hermes_upgrade.engine.runner import run
from hermes_upgrade.lib import fsx


@pytest.fixture
def store(tmp_path):
    """A store whose committed rows are partly in its -wal: every reader copies the family."""
    root = tmp_path / 'home'
    root.mkdir()
    live, path = tmp_path / 'live.db', root / 's.db'
    with closing(sqlite3.connect(live, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE kept(x)')
        for suffix in ('', '-wal'):
            Path(f'{path}{suffix}').write_bytes(Path(f'{live}{suffix}').read_bytes())
    return path


def opened(store, probe):
    installation = discover(store.parent)
    view = View(installation.homes[0], store.parent / '.upgrade', installation=installation, probe_dir=probe)
    try:
        view.store_reader('s.db').execute('SELECT * FROM kept').fetchall()
    finally:
        view.close()


class Unreadable:
    """A stream whose read fails as a bad sector does: the error names no file."""

    def __init__(self, stream):
        self.stream = stream

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.stream.close()

    def fileno(self):
        return self.stream.fileno()

    def read(self, *_):
        raise OSError(errno.EIO, os.strerror(errno.EIO))


@pytest.mark.parametrize('suffix', ['', '-wal'])
@pytest.mark.parametrize(('where', 'code'), [
    ('open', errno.EACCES), ('open', errno.EIO), ('read', errno.EIO), ('lstat', errno.EIO)])
def test_unreadable_original_has_its_type(store, tmp_path, monkeypatch, suffix, where, code):
    target, name = Path(f'{store}{suffix}'), 'lstat' if where == 'lstat' else 'open'
    original = getattr(Path, name)
    if where == 'read':
        # A reflink would copy the blocks without reading them.
        monkeypatch.setattr(fsx.sys, 'platform', 'other')

    def fail(path, *args, **kwargs):
        if path != target:
            return original(path, *args, **kwargs)
        if where == 'read':
            return Unreadable(original(path, *args, **kwargs))
        raise OSError(code, os.strerror(code), str(path))

    monkeypatch.setattr(Path, name, fail)
    with pytest.raises(StoreUnreadableError) as failure:
        opened(store, tmp_path)
    assert failure.value.errno == code
    assert isinstance(failure.value, PermissionError) == (code == errno.EACCES)
    assert not list(tmp_path.glob('hermes-upgrade-probe-*'))


@pytest.mark.parametrize('where', ['directory', 'copy', 'descriptors', 'sqlite'])
def test_failure_of_the_private_copy_keeps_its_type(store, tmp_path, monkeypatch, where):
    fault = {'directory': OSError(errno.EIO, 'probe', str(tmp_path / 'probe')),
             'copy': OSError(errno.EIO, 'flush'),
             'descriptors': OSError(errno.EMFILE, 'open', str(store)),
             'sqlite': sqlite3.OperationalError('disk I/O error')}[where]

    def fail(*_, **__):
        raise fault

    if where == 'sqlite':
        monkeypatch.setattr(engine_home.sqlite3, 'connect', fail)
    else:
        monkeypatch.setattr(engine_home, 'mkdtemp' if where == 'directory' else 'copy_file', fail)
    with pytest.raises((OSError, sqlite3.Error)) as failure:
        opened(store, tmp_path)
    assert failure.value is fault


def in_step(store, use):
    """Run ``use(home)`` in the write phase of a pair; return the error it raised, if any."""
    raised = []

    def apply(context):
        try:
            use(context.home)
        except (OSError, sqlite3.Error) as exc:
            raised.append(exc)

    run(discover(store.parent), (Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),)),),
        reporter=Reporter(), evidence=None)
    return raised[0] if raised else None


def called_from(name):
    frame = sys._getframe(2)
    while frame is not None and frame.f_code.co_name != name:
        frame = frame.f_back
    return frame is not None


def owner_modes(root):
    require(root, 'modes')
    if os.name == 'nt' or os.geteuid() == 0:
        pytest.skip('owner read checks need a non-root POSIX user')


@pytest.mark.parametrize('suffix', ['', '-wal'])
@pytest.mark.parametrize('where', ['lstat', 'statvfs', 'header'])
def test_look_before_a_read_grant_is_the_originals(store, monkeypatch, suffix, where):
    # EM-06-CRON-GRANT-READ-IO: what grant_family_read only looks at, never what it changes.
    owner_modes(store.parent)
    target = store if where == 'header' else Path(f'{store}{suffix}')
    target.chmod(0o600 if where == 'header' else 0o200)
    owner, name = (os, 'statvfs') if where == 'statvfs' else (Path, 'lstat')
    looked = Path(f'{store}-wal') if where == 'header' else target
    original, hits = getattr(owner, name), []

    def fail(path, *args, **kwargs):
        if path == looked and called_from('grant_family_read'):
            hits.append(path)
            raise OSError(errno.EIO, os.strerror(errno.EIO))
        return original(path, *args, **kwargs)

    def use(home):
        if where != 'header':
            home.chmod(target.name, 0o600)
        monkeypatch.setattr(owner, name, fail)
        home.store_reader('s.db', private=True)

    error = in_step(store, use)
    assert hits and isinstance(error, StoreUnreadableError) and error.errno == errno.EIO


@pytest.mark.parametrize('where', ['journal', 'chmod'])
def test_failure_of_the_read_grant_itself_is_not_the_originals(store, monkeypatch, where):
    owner_modes(store.parent)
    store.chmod(0o200)
    fault = OSError(errno.EIO, 'grant', str(store))

    def fail(*args, **kwargs):
        raise fault

    def use(home):
        home.chmod('s.db', 0o600)
        with monkeypatch.context() as patched:
            patched.setattr(*((home.overlay.journal, 'append') if where == 'journal' else
                              (staging, 'chmod_durable')), fail)
            home.store_reader('s.db', private=True)

    assert in_step(store, use) is fault


def test_refused_main_has_the_originals_type_for_a_private_reader(store):
    owner_modes(store.parent)
    store.chmod(0)
    Path(f'{store}-wal').unlink()
    try:
        assert isinstance(in_step(store, lambda home: home.store_reader('s.db', private=True)),
                          StoreUnreadableError)
        assert type(in_step(store, lambda home: home.store_reader('s.db'))) is sqlite3.OperationalError
    finally:
        store.chmod(0o600)


@pytest.mark.parametrize('staged', [False, True], ids=['view', 'transaction'])
def test_private_reader_reads_every_byte_itself(store, tmp_path, monkeypatch, staged):
    with closing(sqlite3.connect(store, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=DELETE')
    size, read, opened_paths = store.stat().st_size, [], []
    block, connect = fsx._read_block, sqlite3.connect

    def reading(stream, src):
        data = block(stream, src)
        read.append((src, len(data)))
        return data

    def connecting(path, *args, **kwargs):
        opened_paths.append(os.fspath(path))
        return connect(path, *args, **kwargs)

    def use(home):
        monkeypatch.setattr(fsx, '_read_block', reading)
        monkeypatch.setattr(engine_home.sqlite3, 'connect', connecting)
        assert home.store_reader('s.db', private=True).execute('SELECT * FROM kept').fetchall() == []
        monkeypatch.undo()

    if staged:
        assert in_step(store, use) is None
    else:
        installation = discover(store.parent)
        view = View(installation.homes[0], store.parent / '.upgrade', installation=installation,
                    probe_dir=tmp_path)
        use(view)
        view.close()
    assert {src for src, _ in read} == {store} and sum(n for _, n in read) == size
    assert opened_paths and all('hermes-upgrade-probe-' in path for path in opened_paths)
