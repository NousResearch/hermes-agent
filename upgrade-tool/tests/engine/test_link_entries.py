import os
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, require, supports

from hermes_upgrade.engine import recovery, txn
from hermes_upgrade.engine.api import Migration, Step, StepContext
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.runner import recover, rollback, run


def apply(c: StepContext) -> None:
    h = c.home
    h.remove('link')
    h.create('link', follow_symlinks=False).write_bytes(b'replacement')
    h.move('zero-store', 'quarantine')
    assert h.read_bytes('link') == b'replacement'
    info = h.info('quarantine', follow_symlinks=False)
    assert info is not None and info.link_target == './target'


def migrate(root, action=apply):
    m = Migration('a', 'b', (Step('entries', 'entries', 'root', lambda c: True, action),))
    run(discover(root), (m,), reporter=Reporter(), evidence=None)


@pytest.mark.parametrize('undo', [False, True])
@pytest.mark.parametrize('index', [None, 0, 1, 2])
def test_link_replacement_and_rename(tmp_path, index, undo):
    require(tmp_path, 'symlinks')
    target = tmp_path / 'target'
    target.touch()
    if supports(tmp_path, 'modes'):
        target.chmod(0o640)
    os.utime(target, (1_500_000_000, 1_600_000_000))
    old = target.stat()
    link, zero, quarantine = (tmp_path / name for name in ('link', 'zero-store', 'quarantine'))
    link.symlink_to('./target')
    zero.symlink_to('./target')
    old_link, old_zero = link.lstat(), zero.lstat()
    installation = discover(tmp_path)

    if index is None:
        migrate(tmp_path)
        if undo:
            rollback(installation, reporter=Reporter())
    else:
        result = subprocess.run([sys.executable, __file__, tmp_path], capture_output=True, check=False,
                                env=os.environ | {'HERMES_UPGRADE_CRASH_IN_OP': str(index)})
        assert result.returncode == 70, result.stderr
        recover(installation, rollback=undo, reporter=Reporter())

    if undo:
        assert os.readlink(link) == os.readlink(zero) == './target'  # noqa: PTH115 -- literal link spelling
        assert link.lstat().st_mtime_ns == old_link.st_mtime_ns
        assert zero.lstat().st_mtime_ns == old_zero.st_mtime_ns
        assert not quarantine.exists(follow_symlinks=False)
    else:
        assert not link.is_symlink() and link.read_bytes() == b'replacement'
        assert not zero.exists(follow_symlinks=False)
        assert os.readlink(quarantine) == './target'  # noqa: PTH115 -- literal link spelling
    now = target.stat()
    assert (now.st_ino, now.st_mode, now.st_mtime_ns) == (old.st_ino, old.st_mode, old.st_mtime_ns)
    assert target.read_bytes() == b''


def move_link(c):
    c.home.move('link', 'moved')


def consume_link(c):
    move_link(c)
    c.home.remove('moved')
    c.home.create('moved', follow_symlinks=False).write_bytes(b'new')


@pytest.mark.parametrize('wrapped', [False, True])
def test_rollback_detects_link_spelling_change(tmp_path, wrapped):
    require(tmp_path, 'symlinks')
    root = tmp_path / 'container' if wrapped else tmp_path
    root.mkdir(exist_ok=True)
    (root / 'link').symlink_to('./target')
    (root / 'target').touch()
    migrate(tmp_path, (lambda c: c.home.move('container', 'moved')) if wrapped else move_link)
    moved = tmp_path / ('moved/link' if wrapped else 'moved')
    moved.unlink()
    moved.symlink_to('target')
    with pytest.raises(ChangedPathError):
        rollback(discover(tmp_path), reporter=Reporter())
    moved.unlink()
    moved.symlink_to('./target')
    rollback(discover(tmp_path), reporter=Reporter())
    assert os.readlink(root / 'link') == './target'  # noqa: PTH115 -- literal link spelling


@pytest.mark.parametrize('undo', [False, True])
@pytest.mark.parametrize('cut', [None, 0, 1, 2])
def test_move_then_replace_restores_link_inode(tmp_path, undo, cut):
    require(tmp_path, 'symlinks')
    link = tmp_path / 'link'
    link.symlink_to('./target')
    before = link.lstat()
    if cut is None:
        migrate(tmp_path, consume_link)
        undo = False
    else:
        proc = subprocess.run([sys.executable, __file__, tmp_path, 'consume'],
                              env=os.environ | {'HERMES_UPGRADE_CRASH_IN_OP': str(cut)},
                              capture_output=True, check=False)
        assert proc.returncode == 70, proc.stderr
        recover(discover(tmp_path), rollback=undo, reporter=Reporter())
    if not undo:
        assert (tmp_path / 'moved').read_bytes() == b'new'
        rollback(discover(tmp_path), reporter=Reporter())
    assert os.readlink(link) == './target'  # noqa: PTH115 -- literal link spelling
    after = link.lstat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


def test_legacy_link_and_directory_images_allow_rollback(tmp_path):
    require(tmp_path, 'symlinks')
    (tmp_path / 'container').mkdir()
    (tmp_path / 'container/link').symlink_to('./target')
    (tmp_path / 'single').symlink_to('./target')
    proc = subprocess.run([sys.executable, __file__, tmp_path, 'legacy'], capture_output=True, check=False)
    assert proc.returncode == 0, proc.stderr
    rows = Journal(tmp_path / '.upgrade/journal.jsonl').records
    written = next(row['data']['written'] for row in rows if row['type'] == 'TXN_COMMITTED')
    assert written['root/archived']['kind'] == 'link'
    assert 'literal_links' not in written['root/moved']
    rollback(discover(tmp_path), reporter=Reporter())
    for path in ('container/link', 'single'):
        assert os.readlink(tmp_path / path) == './target'  # noqa: PTH115 -- literal link spelling


@pytest.mark.parametrize('undo', [False, True])
def test_recovers_interrupted_old_link_move(tmp_path, undo):
    require(tmp_path, 'symlinks')
    (tmp_path / 'container').mkdir()
    (tmp_path / 'container/link').symlink_to('./target')
    (tmp_path / 'single').symlink_to('./target')
    proc = subprocess.run([sys.executable, __file__, tmp_path, 'legacy'],
                          env=os.environ | {'HERMES_UPGRADE_CRASH_IN_OP': '1'},
                          capture_output=True, check=False)
    assert proc.returncode == 70, proc.stderr
    inst = discover(tmp_path)
    recover(inst, rollback=undo, reporter=Reporter())
    path = tmp_path / ('single' if undo else 'archived')
    assert os.readlink(path) == './target'  # noqa: PTH115 -- literal link spelling
    if not undo:
        rollback(inst, reporter=Reporter())
    assert os.readlink(tmp_path / 'single') == './target'  # noqa: PTH115 -- literal link spelling


def test_forced_rollback_uses_literal_timed_link_copy(tmp_path):
    require(tmp_path, 'symlinks')
    link = tmp_path / 'link'
    link.symlink_to('./target')
    if os.utime in os.supports_follow_symlinks:
        os.utime(link, ns=(1_500_000_000_123_456_789, 1_600_000_000_987_654_321), follow_symlinks=False)
    before = link.lstat()
    migrate(tmp_path, move_link)
    (tmp_path / 'moved').unlink()
    rollback(discover(tmp_path), reporter=Reporter(), force=True)
    assert os.readlink(link) == './target'  # noqa: PTH115 -- literal link spelling
    if os.utime in os.supports_follow_symlinks:
        assert link.lstat().st_mtime_ns == before.st_mtime_ns


def test_link_inode_survives_interrupted_inverse_move(tmp_path):
    require(tmp_path, 'symlinks')
    link = tmp_path / 'link'
    link.symlink_to('./missing')
    before = link.lstat()
    migrate(tmp_path, consume_link)
    proc = subprocess.run([sys.executable, __file__, tmp_path, 'undo'], capture_output=True, check=False)
    assert proc.returncode == 70, proc.stderr
    recover(discover(tmp_path), rollback=True, reporter=Reporter())
    assert (link.lstat().st_ino, link.lstat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


@pytest.mark.parametrize('dangling', [False, True])
def test_standalone_create_obeys_leaf_policy(tmp_path, dangling):
    require(tmp_path, 'symlinks')
    (tmp_path / 'link').symlink_to('target')
    if not dangling:
        (tmp_path / 'target').write_bytes(b'old')

    def apply_policy(c):
        with pytest.raises(FileExistsError, match='link'):
            c.home.create('link', follow_symlinks=False)
        if dangling:
            c.home.create('link').write_bytes(b'new')
        else:
            with pytest.raises(FileExistsError, match='target'):
                c.home.create('link')

    migrate(tmp_path, apply_policy)
    assert (tmp_path / 'link').is_symlink()
    assert (tmp_path / 'target').read_bytes() == (b'new' if dangling else b'old')


def test_move_refuses_occupied_dangling_destination(tmp_path):
    require(tmp_path, 'symlinks')
    (tmp_path / 'source').write_bytes(b'old')
    (tmp_path / 'occupied').symlink_to('missing')

    def apply_move(c):
        with pytest.raises(FileExistsError):
            c.home.move('source', 'occupied')

    migrate(tmp_path, apply_move)
    assert (tmp_path / 'source').read_bytes() == b'old'
    assert (tmp_path / 'occupied').is_symlink()
    assert not (tmp_path / 'missing').exists()


def legacy(root):
    stamp = txn.stamp

    def old_stamp(path, known=None, *, modes=True, literal_links=False, projected=None, unreadable=None,
                  grant=None):
        return stamp(path, known, modes=modes, literal_links=literal_links, projected=projected,
                     unreadable=unreadable, grant=grant)

    txn.stamp = old_stamp

    def move(c):
        c.home.move('container', 'moved')
        c.home.move('single', 'archived')

    migrate(root, move)


if __name__ == '__main__':
    root = Path(sys.argv[1])
    command = sys.argv[2] if len(sys.argv) > 2 else 'apply'
    if command == 'legacy':
        legacy(root)
    elif command == 'undo':
        replace = recovery.replace

        def interrupted(src, dst):
            replace(src, dst)
            if dst == root / 'link':
                os._exit(70)

        recovery.replace = interrupted
        rollback(discover(root), reporter=Reporter())
    else:
        migrate(root, consume_link if command == 'consume' else apply)
