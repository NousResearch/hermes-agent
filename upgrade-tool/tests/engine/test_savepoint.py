"""EM-08: a failed best-effort edit puts back the operation an earlier pass staged, not the live file."""

import os
import stat
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter, require, supports

from hermes_upgrade.engine import staging
from hermes_upgrade.engine.api import Migration, Step, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, rollback, run

DATUM = 'sub/datum.txt'


def nothing(home):
    pass


def create(home):
    home.write_bytes(DATUM, b'earlier')
    home.chmod(DATUM, 0o640)


def recreate(home):
    home.remove(DATUM)
    create(home)


def moved_in(home):
    home.write_bytes('other', b'moved')
    home.move('other', DATUM)


# id -> (the file exists before the pair, the earlier pass's edit)
EARLIER = {
    'none-absent': (False, nothing),
    'none-live': (True, nothing),
    'create': (False, create),
    'replace': (True, create),
    'mode-only': (True, lambda home: home.chmod(DATUM, 0o640)),
    'delete': (True, lambda home: home.remove(DATUM)),
    'delete-create': (True, recreate),
    'in-place': (True, lambda home: home.write_in_place(DATUM, b'in place')),
    'move-in': (False, moved_in),
    'copy': (False, lambda home: home.copy('peer', DATUM, preserve_metadata=True)),
}


def seed(root, live):
    root.mkdir()
    peer = root / 'peer'
    peer.write_bytes(b'peer')
    os.utime(peer, ns=(10**18, 10**18))
    if live:
        path = root / DATUM
        path.parent.mkdir()
        path.write_bytes(b'live')
        path.chmod(0o600)


def pair(root, *actions):
    steps = tuple(Step(f's{i}', 'edit', 'root', lambda ctx: True, lambda ctx, act=act: act(ctx.home))
                  for i, act in enumerate(actions))
    return run(discover(root), [Migration('0.22.0', '0.22.1', steps)], reporter=Reporter(), evidence=None)


def image(root):
    """Names, kinds, bytes and modes; the peer's times, which the metadata copy carries."""
    found = {}
    for p in sorted(root.rglob('*')):
        if '.upgrade' in p.relative_to(root).parts:
            continue
        st = p.stat()
        copied = p.is_file() and p.read_bytes() == b'peer'
        found[p.relative_to(root).as_posix()] = (
            stat.S_IMODE(st.st_mode), p.is_file() and p.read_bytes(), st.st_mtime_ns if copied else None)
    return found


@pytest.mark.parametrize('cut', ['before-write', 'after-write', 'after-chmod', 'after-second-write'])
@pytest.mark.parametrize('name', EARLIER)
def test_failed_edit_leaves_exactly_the_earlier_operation(tmp_path, name, cut):
    if name == 'copy' and os.utime not in os.supports_follow_symlinks:
        pytest.skip('the commit of a metadata copy needs utime without following links')
    live, earlier = EARLIER[name]
    for sub in ('control', 'home'):
        seed(tmp_path / sub, live)
    root = tmp_path / 'home'
    before = image(root)

    def edit(home):
        undo = home.savepoint(DATUM)
        try:
            if cut != 'before-write':
                if name == 'in-place':
                    home.write_in_place(DATUM, b'par')
                else:
                    home.write_bytes(DATUM, b'par')
            if cut in ('after-chmod', 'after-second-write'):
                home.chmod(DATUM, 0o600)
            if cut == 'after-second-write' and name != 'in-place':
                home.write_bytes(DATUM, b'partial again')
            raise PermissionError('synthetic failure')
        except PermissionError:
            undo()

    pair(tmp_path / 'control', earlier)
    pair(root, earlier, edit, lambda home: home.write_bytes('later', b'still works'))
    wanted = image(tmp_path / 'control')
    actual = image(root)
    assert actual.pop('later')[1] == b'still works'
    assert actual == wanted
    rollback(discover(root), reporter=Reporter())
    assert image(root) == before


def test_a_later_edit_starts_from_the_restored_stage(tmp_path):
    root = tmp_path / 'home'
    seed(root, False)

    def failed(home):
        undo = home.savepoint(DATUM)
        home.write_bytes(DATUM, b'partial')
        undo()
        assert home.read_bytes(DATUM) == b'earlier'

    pair(root, create, failed, lambda home: home.write_bytes(DATUM, home.read_bytes(DATUM) + b' and later'))
    assert (root / DATUM).read_bytes() == b'earlier and later'
    if supports(tmp_path, 'modes'):
        assert stat.S_IMODE((root / DATUM).stat().st_mode) == 0o640


def test_live_read_grant_of_a_pending_repair_is_settled(tmp_path):
    # The earlier pass repairs an unreadable file; the failed edit's first read grants it live.
    require(tmp_path, 'modes')
    root = tmp_path / 'home'
    seed(root, True)
    path = root / DATUM
    path.chmod(0o200)

    def failed(home):
        undo = home.savepoint(DATUM)
        assert home.read_bytes(DATUM) == b'live'
        home.write_bytes(DATUM, b'partial')
        undo()

    pair(root, lambda home: home.chmod(DATUM, 0o600), failed)
    assert (path.read_bytes(), stat.S_IMODE(path.stat().st_mode)) == (b'live', 0o600)
    rollback(discover(root), reporter=Reporter())
    assert stat.S_IMODE(path.stat().st_mode) == 0o200


def test_undo_refuses_when_another_file_was_staged_since(tmp_path):
    root = tmp_path / 'home'
    seed(root, False)

    def failed(home):
        undo = home.savepoint(DATUM)
        home.write_bytes('other', b'x')
        undo()

    with pytest.raises(MigrationRolledBackError, match='other edits were staged since'):
        pair(root, failed)
    assert not (root / 'other').exists()


def test_undo_that_cannot_write_the_earlier_bytes_refuses_the_pair(tmp_path, monkeypatch):
    root = tmp_path / 'home'
    seed(root, True)
    allocate = staging.create_private_file

    def refuse(path: Path):
        if path.name.startswith('.restore-'):
            raise OSError('synthetic full disk')
        return allocate(path)

    monkeypatch.setattr(staging, 'create_private_file', refuse)

    def failed(home):
        undo = home.savepoint(DATUM)
        home.write_bytes(DATUM, b'partial')
        undo()

    with pytest.raises(MigrationRolledBackError, match='cannot restore the earlier staged state'):
        pair(root, create, failed)
    assert (root / DATUM).read_bytes() == b'live'


def test_no_savepoint_for_an_open_store(tmp_path):
    import sqlite3

    root = tmp_path / 'home'
    seed(root, False)
    with closing(sqlite3.connect(root / 'fixture.db')) as db:
        db.execute('CREATE TABLE kept(x)')

    def attempt(home):
        home.store('fixture.db')
        with pytest.raises(UpgradeError, match='open SQLite store'):
            home.savepoint('fixture.db')

    pair(root, attempt)
