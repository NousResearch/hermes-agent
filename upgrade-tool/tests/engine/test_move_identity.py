import os
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, require, rolled_back
from test_family_regression import migrate

from hermes_upgrade.engine import txn
from hermes_upgrade.engine.api import CommitAccessError, Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.runner import recover, rollback, run


def identity(path):
    info = path.lstat()
    return info.st_ino, info.st_mode, info.st_mtime_ns


def original(path):
    path.write_bytes(b'old')
    os.utime(path, ns=(1_000_000_000_123_456_789, 1_000_000_100_987_654_321))


def moved(root):
    save = txn.save_move

    def cut(path, backup):
        save(path, backup)
        os._exit(70)

    txn.save_move = cut
    migrate(root, lambda c: c.home.move('datum', 'away'))


@pytest.mark.parametrize('kind', ['file', 'directory', 'links'])
def test_interrupted_move_keeps_original_entries(tmp_path, kind):
    datum = tmp_path / 'datum'
    if kind == 'file':
        original(datum)
        entries = [datum]
    else:
        datum.mkdir()
        original(datum / 'item')
        entries = [datum, datum / 'item']
        if kind == 'links':
            require(tmp_path, 'symlinks')
            link = datum / 'link'
            link.symlink_to('./item')
            entries.append(link)
    before = [identity(p) for p in entries]
    worker = subprocess.run([sys.executable, __file__, tmp_path], capture_output=True, check=False)
    assert worker.returncode == 70, worker.stderr
    recover(discover(tmp_path), rollback=True, reporter=Reporter())
    assert [identity(p) for p in entries] == before
    assert not (tmp_path / 'away').exists()


@pytest.mark.parametrize('nested', [False, True])
def test_later_replace_retains_original_rename_inode(tmp_path, nested):
    root = tmp_path / 'datum'
    item = root
    if nested:
        root.mkdir()
        item = root / 'item'
        original(root / 'untouched')
    original(item)
    entries = [root, item, root / 'untouched'] if nested else [item]
    before = [identity(p) for p in entries]
    inst = discover(tmp_path)
    def move(c):
        c.home.move('datum', 'away')

    def edit(c):
        c.home.write_bytes('away/item' if nested else 'away', b'new')

    pairs = (Migration('a', 'b', (Step('move', 'move', 'root', lambda c: True, move),)),
             Migration('b', 'c', (Step('edit', 'edit', 'root', lambda c: True, edit),)))
    run(inst, pairs, reporter=Reporter(), evidence=None)
    rollback(inst, reporter=Reporter())
    actual = [identity(p) for p in entries]
    if nested:
        assert actual[0][:2] == before[0][:2]  # The child renames change their parent's mtime.
    else:
        assert actual == before
    assert actual[1:] == before[1:]


@pytest.mark.parametrize('nested', [False, True])
def test_move_fallback_retains_both_file_times(tmp_path, nested):
    datum = tmp_path / 'datum'
    if nested:
        datum.mkdir()
    item = datum / 'item' if nested else datum
    original(item)
    before = item.stat()
    migrate(tmp_path, lambda c: c.home.move('datum', 'away'))
    (tmp_path / ('away/item' if nested else 'away')).write_bytes(b'foreign edit')
    rollback(discover(tmp_path), force=True, reporter=Reporter())
    after = item.stat()
    assert (after.st_atime_ns, after.st_mtime_ns, after.st_mode) == (
        before.st_atime_ns, before.st_mtime_ns, before.st_mode)
    assert item.read_bytes() == b'old'


@pytest.mark.parametrize('mode', [0o000, 0o100, 0o300, 0o500])
@pytest.mark.parametrize('operation', ['move', 'delete', 'descendant'])
def test_unusable_original_directory_refused_before_intent(tmp_path, mode, operation):
    require(tmp_path, 'modes')
    datum = tmp_path / 'datum'
    datum.mkdir()
    restricted = datum
    if operation == 'descendant':
        restricted = datum / 'child'
        restricted.mkdir()
    original(restricted / 'item')
    restricted.chmod(mode)
    (tmp_path / 'other').mkdir()

    def apply(c):
        c.home.write_bytes('earlier', b'new')
        if operation == 'delete':
            c.home.remove('datum')
        else:
            c.home.move('datum', 'other/away')

    # A writable but unreadable directory may be deleted by rename without
    # inspecting its contents; that operation has no recursive copy.
    if operation == 'delete' and mode == 0o300:
        pytest.skip('no recursive copy and directory is writable')
    if operation == 'descendant' and mode == 0o500:
        pytest.skip('the descendant can be copied without modification')
    try:
        with rolled_back(CommitAccessError, match=str(restricted)):
            migrate(tmp_path, apply)
        assert not (tmp_path / 'earlier').exists()
        assert not (tmp_path / 'other/away').exists()
        log = Journal(tmp_path / '.upgrade/journal.jsonl')
        assert not any(row['type'] == 'COMMIT_INTENT' for row in log.records)
    finally:
        if restricted.exists():
            restricted.chmod(0o700)


def test_cleanup_discards_restricted_backup_only(tmp_path):
    require(tmp_path, 'modes')
    child = tmp_path / 'datum/child'
    child.mkdir(parents=True)
    original(child / 'item')
    child.chmod(0o500)
    before = identity(child)
    try:
        migrate(tmp_path, lambda c: c.home.move('datum', 'away'))
        rollback(discover(tmp_path), reporter=Reporter())
        assert identity(child) == before
        assert not list((tmp_path / '.upgrade').glob('txn-*'))
        migrate(tmp_path, lambda c: None)
    finally:
        if child.exists():
            child.chmod(0o700)


if __name__ == '__main__':
    moved(Path(sys.argv[1]))
