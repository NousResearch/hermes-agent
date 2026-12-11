"""Platform-specific filesystem semantics at the transaction boundary."""

import os
from pathlib import Path

import pytest
from driver import Reporter, require, rolled_back
from test_datum_verification import apply_to

from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.journal import InstallationJournal, JournalCorruptError
from hermes_upgrade.engine.runner import RecoveryRequiredError, recover, rollback


def test_long_path(tmp_path: Path):
    name = '/'.join(['long-component' * 4] * 5 + ['payload'])
    apply_to(tmp_path, lambda c: c.home.write_bytes(name, b'long'))
    assert (tmp_path / name).read_bytes() == b'long'
    rollback(discover(tmp_path), reporter=Reporter())
    assert list(tmp_path.iterdir()) == [tmp_path / '.upgrade']


def test_open_handle_at_commit(tmp_path: Path):
    p = tmp_path / 'document'
    p.write_bytes(b'old')
    installation = discover(tmp_path)

    def edit(c):
        c.home.write_bytes('document', b'new')

    with p.open('rb') as held:
        if os.name == 'nt':
            # CRT handles deny FILE_SHARE_DELETE. Never unlink to work around it.
            with pytest.raises(RecoveryRequiredError) as failure:
                apply_to(tmp_path, edit)
            assert isinstance(failure.value.__cause__, PermissionError)
            assert p.read_bytes() == b'old'
        else:
            apply_to(tmp_path, edit)
        assert held.read() == b'old'
    recover(installation, reporter=Reporter())
    assert p.read_bytes() == b'new'
    rollback(installation, reporter=Reporter())
    assert p.read_bytes() == b'old'


def test_unreadable_sidecar_is_not_absent(tmp_path: Path, monkeypatch):
    # Path.exists() suppresses access errors too. Exercise both entry points
    # even on filesystems where we cannot deny access via chmod.
    (tmp_path / 'db').touch()
    wal = tmp_path / 'db-wal'
    wal.write_bytes(b'pending')
    stat = Path.stat

    def denied(path, **kwargs):
        if path == wal:
            raise PermissionError(path)
        return stat(path, **kwargs)

    monkeypatch.setattr(Path, 'stat', denied)
    with readonly_views(discover(tmp_path)) as (home,), pytest.raises(PermissionError):
        home.store_reader('db')
    with rolled_back(PermissionError):
        apply_to(tmp_path, lambda c: c.home.store('db'))
    assert wal.read_bytes() == b'pending'


def test_literal_slashes_in_link(tmp_path: Path):
    require(tmp_path, 'symlinks')
    (tmp_path / 'dir').mkdir()
    target = tmp_path / 'dir/file'
    target.write_bytes(b'original')
    link = tmp_path / 'link'
    # Deliberately pass a string: WindowsPath would normalize before symlink creation.
    link.symlink_to('dir/file')
    stored = os.readlink(link)  # noqa: PTH115 -- literal stored target
    with readonly_views(discover(tmp_path)) as (home,):
        assert home.info('link', follow_symlinks=False).link_target == stored
        try:
            link.stat()
        except FileNotFoundError:
            assert not home.exists('link'), stored
            assert home.info('link') is None
            with pytest.raises(FileNotFoundError):
                home.read_bytes('link')
            with rolled_back(FileNotFoundError):
                apply_to(tmp_path, lambda c: c.home.write_bytes('link', b'wrong'))
        except OSError as exc:
            assert_invalid_link(home, tmp_path, exc)
        else:
            assert home.exists('link') and home.read_bytes('link') == link.read_bytes() == b'original'
    assert target.read_bytes() == b'original'


def assert_invalid_link(home, root, error):
    for read in (home.location, home.info, home.exists, home.read_bytes):
        with pytest.raises(OSError) as exc:
            read('link')
        assert exc.value.winerror == error.winerror
    with rolled_back(OSError):
        apply_to(root, lambda c: c.home.write_bytes('link', b'wrong'))


def test_invalid_link_name(tmp_path, monkeypatch):
    from hermes_upgrade.engine import home

    require(tmp_path, 'symlinks')
    link = tmp_path / 'link'
    link.symlink_to('dir/target')
    error = OSError(22, 'invalid name')
    error.winerror = 123
    original = Path.stat
    check = home._link_target

    def invalid(path, *, follow_symlinks=True):
        if path == link and follow_symlinks:
            raise error
        return original(path, follow_symlinks=follow_symlinks)

    monkeypatch.setattr(Path, 'stat', invalid)
    monkeypatch.setattr(home, '_link_target', lambda path, **kw: check(path, windows=True))
    with readonly_views(discover(tmp_path)) as (view,):
        assert view.info('link', follow_symlinks=False).kind == 'symlink'
        assert_invalid_link(view, tmp_path, error)
    assert not (tmp_path / 'dir').exists()


def test_reserved_components(tmp_path: Path):
    with readonly_views(discover(tmp_path)) as (home,):
        assert list(home.glob('**/*.txt')) == []
        for rel in ('folder/NUL.txt', 'folder/config:stream', '.upgrade./lock', 'aux ', 'folder/C:other'):
            if os.name == 'nt':
                with pytest.raises(ValueError):
                    home.location(rel)
                with pytest.raises(JournalCorruptError):
                    InstallationJournal(tmp_path).decode('root/' + rel)
            else:
                assert home.location(rel) == str(tmp_path / rel)
                assert InstallationJournal(tmp_path).decode('root/' + rel) == str(tmp_path / rel)
