"""Behaviour contracts from engine review 14a (rulings R14a-1, R14a-2).

Crash cells run this file as a subprocess: ``python test_review14a.py <home> <scenario>``.
"""

import os
import socket
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, require, rolled_back

from hermes_upgrade.engine.api import CommitAccessError, Migration, Step, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.runner import recover, rollback, run


def is_root():
    """POSIX root bypasses mode checks; Windows has no effective uid (and no such bypass to skip)."""
    return hasattr(os, 'geteuid') and os.geteuid() == 0


def require_special(kind):
    """Sockets and FIFOs are POSIX facilities: skip the case where the platform lacks them."""
    if kind == 'socket' and not hasattr(socket, 'AF_UNIX'):
        pytest.skip('AF_UNIX sockets unavailable on this platform')
    if kind == 'fifo' and not hasattr(os, 'mkfifo'):
        pytest.skip('FIFOs unavailable on this platform')


def migrate(root, apply, source='a', target='b'):
    m = Migration(source, target, (Step('s', 's', 'root', lambda c: True, apply),))
    run(discover(root), (m,), reporter=Reporter(), evidence=None)


def move_and_rewrite(c):
    c.home.move('D', 'E')
    c.home.write_bytes('other.txt', b'o2')


def build(root):
    (root / 'D').mkdir()
    (root / 'D/f.txt').write_bytes(b'f')
    (root / 'other.txt').write_bytes(b'o1')
    return {p: (root / p).lstat().st_ino for p in ('D', 'D/f.txt')}


def crash_after_move(root):
    """The MOVE is the first operation: exit right after its rename, before acknowledgement."""
    env = dict(os.environ, HERMES_UPGRADE_CRASH_IN_OP='0')
    worker = subprocess.run([sys.executable, __file__, root], env=env, capture_output=True, check=False)
    assert worker.returncode == 70, worker.stderr
    assert (root / 'E').is_dir() and not (root / 'D').exists()


def bind(directory, name='app.sock'):
    """Bind by a relative name: the absolute test path may exceed the AF_UNIX limit."""
    cwd = Path.cwd()
    os.chdir(directory)
    try:
        server = socket.socket(socket.AF_UNIX)
        server.bind(name)
    finally:
        os.chdir(cwd)
    return server


def foreign(kind, directory):
    require_special(kind)
    if kind == 'file':
        (directory / 'new.txt').write_bytes(b'theirs')
        return None
    if kind == 'socket':
        return bind(directory)
    if kind == 'fifo':
        os.mkfifo(directory / 'pipe')
        return None
    sub = directory / 'locked'
    sub.mkdir()
    sub.chmod(0)
    return None


def unlock(root):
    for p in root.rglob('*'):
        if p.is_dir() and not p.is_symlink():
            p.chmod(0o700)


# R14a-1: an interrupted MOVE whose destination another process changed.

@pytest.mark.parametrize('kind', ['file', 'socket', 'fifo', 'directory'])
@pytest.mark.parametrize('direction', ['complete', 'undo'])
def test_crashed_move_recovers_in_both_directions_after_foreign_change(tmp_path, kind, direction):
    require_special(kind)
    if kind == 'directory':
        require(tmp_path, 'modes')
    inodes = build(tmp_path)
    crash_after_move(tmp_path)
    server = foreign(kind, tmp_path / 'E')
    try:
        recover(discover(tmp_path), rollback=direction == 'undo', reporter=Reporter())
        recover(discover(tmp_path), rollback=direction == 'undo', reporter=Reporter())  # idempotent
        final = tmp_path / ('D' if direction == 'undo' else 'E')
        assert not (tmp_path / ('E' if direction == 'undo' else 'D')).exists()
        # The original directory and file come back (L-1), with whatever was added to them.
        assert final.lstat().st_ino == inodes['D']
        assert (final / 'f.txt').lstat().st_ino == inodes['D/f.txt']
        assert (tmp_path / 'other.txt').read_bytes() == (b'o1' if direction == 'undo' else b'o2')
        if kind == 'file':
            assert (final / 'new.txt').read_bytes() == b'theirs'
        history = Journal(tmp_path / '.upgrade/journal.jsonl').records
        assert history[-1]['type'] in ('UNDO_DONE', 'TXN_COMMITTED', 'BACKUP_PRUNED', 'TXN_ROLLED_BACK')
    finally:
        if server:
            server.close()
        unlock(tmp_path)


@pytest.mark.parametrize('kind', ['socket', 'directory'])
def test_rollback_force_finishes_after_unimageable_change(tmp_path, kind):
    if kind == 'directory':
        require(tmp_path, 'modes')
    build(tmp_path)
    migrate(tmp_path, move_and_rewrite)
    server = foreign(kind, tmp_path / 'E')
    try:
        with pytest.raises(ChangedPathError):
            rollback(discover(tmp_path), reporter=Reporter())
        assert (tmp_path / 'E').exists()
        rollback(discover(tmp_path), force=True, reporter=Reporter())
        assert (tmp_path / 'D/f.txt').read_bytes() == b'f'
        assert not (tmp_path / 'E').exists()
        assert (tmp_path / 'other.txt').read_bytes() == b'o1'
        types = [r['type'] for r in Journal(tmp_path / '.upgrade/journal.jsonl').records]
        assert types.count('UNDO_INTENT') == types.count('UNDO_DONE') == 1
    finally:
        if server:
            server.close()
        unlock(tmp_path)


def test_committed_rollback_keeps_original_directory_with_foreign_addition_refused(tmp_path):
    inodes = build(tmp_path)
    migrate(tmp_path, move_and_rewrite)
    (tmp_path / 'E/new.txt').write_bytes(b'theirs')
    with pytest.raises(ChangedPathError):
        rollback(discover(tmp_path), reporter=Reporter())
    assert (tmp_path / 'E/new.txt').read_bytes() == b'theirs'
    (tmp_path / 'E/new.txt').unlink()
    rollback(discover(tmp_path), reporter=Reporter())
    assert (tmp_path / 'D').lstat().st_ino == inodes['D']


# R14a-2: what the publication needs is checked before the intent.

def intents(root):
    return [r for r in Journal(root / '.upgrade/journal.jsonl').records if r['type'] == 'COMMIT_INTENT']


def test_move_of_unreadable_file_refuses_before_intent(tmp_path):
    require(tmp_path, 'modes')
    if is_root():
        pytest.skip('root reads mode-0000 files')
    secret = tmp_path / 'secret.bin'
    secret.write_bytes(b's')
    secret.chmod(0)
    try:
        with rolled_back(CommitAccessError, match='cannot read commit pre-image'):
            migrate(tmp_path, lambda c: c.home.move('secret.bin', 'moved.bin'))
        assert not intents(tmp_path)
        assert secret.exists() and not (tmp_path / 'moved.bin').exists()
    finally:
        secret.chmod(0o600)


@pytest.mark.parametrize('kind', ['socket', 'fifo'])
def test_move_of_tree_with_special_file_refuses_before_intent(tmp_path, kind):
    (tmp_path / 'tree').mkdir()
    (tmp_path / 'tree/f').write_bytes(b'f')
    server = foreign(kind, tmp_path / 'tree')
    try:
        with rolled_back(CommitAccessError, match='special file'):
            migrate(tmp_path, lambda c: c.home.move('tree', 'moved'))
        assert not intents(tmp_path)
        assert (tmp_path / 'tree/f').exists()
    finally:
        if server:
            server.close()


def test_special_file_removed_earlier_in_the_pair_does_not_block_the_move(tmp_path):
    require_special('fifo')
    (tmp_path / 'tree/sub').mkdir(parents=True)
    (tmp_path / 'tree/f').write_bytes(b'f')
    os.mkfifo(tmp_path / 'tree/sub/pipe')

    def step(c):
        c.home.remove('tree/sub')
        c.home.move('tree', 'moved')

    migrate(tmp_path, step)
    assert (tmp_path / 'moved/f').read_bytes() == b'f' and not (tmp_path / 'moved/sub').exists()


def test_special_file_never_opened_by_the_move_copy(tmp_path):
    from hermes_upgrade.engine.txn import save_move

    require_special('fifo')
    (tmp_path / 'tree').mkdir()
    os.mkfifo(tmp_path / 'tree/pipe')
    (tmp_path / 'w').mkdir()
    with pytest.raises(UpgradeError, match='special file'):
        save_move(tmp_path / 'tree', tmp_path / 'w/backup')


@pytest.mark.parametrize('kind', ['socket', 'directory'])
def test_later_pair_publishes_over_foreign_entries_in_an_earlier_destination(tmp_path, kind):
    if kind == 'directory':
        require(tmp_path, 'modes')
    inodes = build(tmp_path)
    migrate(tmp_path, lambda c: c.home.move('D', 'E'))
    server = foreign(kind, tmp_path / 'E')
    try:
        migrate(tmp_path, lambda c: c.home.write_bytes('E/f.txt', b'f2'), 'b', 'c')
        assert (tmp_path / 'E/f.txt').read_bytes() == b'f2'
        rollback(discover(tmp_path), reporter=Reporter())
        assert (tmp_path / 'D').lstat().st_ino == inodes['D']
        assert (tmp_path / 'D/f.txt').lstat().st_ino == inodes['D/f.txt']
    finally:
        if server:
            server.close()
        unlock(tmp_path)


def test_chmod_of_an_entry_owned_by_another_user_refuses_before_intent(tmp_path, monkeypatch):
    from types import SimpleNamespace

    if not hasattr(os, 'geteuid'):
        pytest.skip('POSIX ownership: Windows has no owner check on chmod')
    if is_root():
        pytest.skip('root may chmod any entry')
    target = tmp_path / 'theirs.txt'
    target.write_bytes(b't')
    original = Path.lstat

    def foreign_owner(path):
        info = original(path)
        if path != target:
            return info
        return SimpleNamespace(**{key: getattr(info, key) for key in dir(info)
                                  if key.startswith('st_') and key != 'st_uid'}, st_uid=os.geteuid() + 1)

    def step(c):
        monkeypatch.setattr(Path, 'lstat', foreign_owner)
        c.home.chmod('theirs.txt', 0o600)

    try:
        with rolled_back(CommitAccessError, match='owned by another user'):
            migrate(tmp_path, step)
    finally:
        monkeypatch.undo()
    assert not intents(tmp_path)


def test_changed_history_under_a_new_seal_refuses_before_intent(tmp_path):
    require(tmp_path, 'modes')
    if is_root():
        pytest.skip('mode zero does not restrict root')
    (tmp_path / 'D').mkdir()
    (tmp_path / 'D/x.txt').write_bytes(b'x0')
    migrate(tmp_path, lambda c: c.home.write_bytes('D/x.txt', b'x1'))
    (tmp_path / 'D/x.txt').write_bytes(b'edited by the user')
    try:
        with rolled_back(UpgradeError, match='previously installed image changed'):
            migrate(tmp_path, lambda c: c.home.chmod('D', 0), 'b', 'c')
        assert len(intents(tmp_path)) == 1
        assert (tmp_path / 'D/x.txt').read_bytes() == b'edited by the user'
    finally:
        (tmp_path / 'D').chmod(0o700)


if __name__ == '__main__':
    migrate(Path(sys.argv[1]), move_and_rewrite)
