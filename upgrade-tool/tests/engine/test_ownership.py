"""Ownership (Part D) and provenance of the parent directories a publication installs (EF2).

Crash cells run this file as a subprocess: ``python test_ownership.py <home> <crash>``.
"""

import errno
import os
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter

from hermes_upgrade.engine import ownership
from hermes_upgrade.engine.api import Migration, Step, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, rollback, run, status


@pytest.mark.skipif(os.name == 'nt', reason='POSIX ownership')
@pytest.mark.parametrize('privileged', [True, False])
def test_ownership_uses_replaced_entry_or_nearest_existing_parent(tmp_path, monkeypatch, privileged):
    original = tmp_path / 'old'
    original.write_bytes(b'old')
    assigned = []

    def get_owner(path):
        if not privileged:
            return None
        return (21, 22) if path == original else (31, 32)

    monkeypatch.setattr(ownership, 'owner_of', get_owner)
    monkeypatch.setattr(os, 'chown', lambda path, uid, gid: assigned.append((Path(path).name, uid, gid)))

    def apply(c):
        c.home.write_bytes('old', b'new')
        c.home.write_bytes('outer/inner/created', b'new')

    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    run(discover(tmp_path), (m,), reporter=Reporter(), evidence=None)
    assert set(assigned) == ({('old', 21, 22), ('outer', 31, 32), ('inner', 31, 32), ('created', 31, 32)}
                             if privileged else set())


def new_item(c):
    c.home.write_bytes('parent/sub/item', b'new')


def migrate(root, apply=new_item, reporter=None):
    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    run(discover(root), (m,), reporter=reporter or Reporter(), evidence=None)


def image(root):
    return {p.relative_to(root).as_posix(): (p.read_bytes() if p.is_file() else None)
            for p in sorted(root.rglob('*')) if '.upgrade' not in p.relative_to(root).parts}


def foreign_parent(path):
    """Another process creates the directory: a mode and inode the engine must never change."""
    path.mkdir()
    if os.name != 'nt':
        path.chmod(0o755)
    info = path.stat()
    return info.st_ino, info.st_mode & 0o777


def identity(path):
    info = path.stat()
    return info.st_ino, info.st_mode & 0o777


def privileged_owner(monkeypatch, privileged):
    """Exercise the privileged path without root: owner changes are recorded, not made."""
    assigned = []
    if privileged:
        if os.name == 'nt':
            pytest.skip('POSIX ownership')
        monkeypatch.setattr(ownership, 'owner_of', lambda path: (31, 32))
        monkeypatch.setattr(os, 'chown', lambda path, uid, gid: assigned.append(Path(path).name))
    return assigned


@pytest.mark.parametrize('privileged', [True, False])
def test_parent_created_before_publication_is_kept_through_commit_and_rollback(tmp_path, monkeypatch,
                                                                                privileged):
    """Part D: ownership is applied only to directories the engine built, and undo removes only those."""
    assigned = privileged_owner(monkeypatch, privileged)
    foreign = tmp_path / 'parent'
    seen = {}

    class Racing(Reporter):
        def committing(self, operations):
            seen['foreign'] = foreign_parent(foreign)  # appears after planning, before publication

    migrate(tmp_path, reporter=Racing())
    assert (foreign / 'sub/item').read_bytes() == b'new'
    assert identity(foreign) == seen['foreign']
    assert 'parent' not in assigned and ({'sub', 'item'} <= set(assigned) if privileged else not assigned)
    rollback(discover(tmp_path), reporter=Reporter())
    assert identity(foreign) == seen['foreign']  # not removed by the undo: the engine never installed it
    assert image(tmp_path) == {'parent': None}


@pytest.mark.parametrize('privileged', [True, False])
def test_parent_appearing_at_the_rename_is_never_replaced(tmp_path, monkeypatch, privileged):
    """The directory appears after the existence check, immediately before the publishing rename."""
    privileged_owner(monkeypatch, privileged)
    foreign = tmp_path / 'parent'
    real = ownership.rename_noreplace
    seen = {}

    def racing(src, dst):
        if dst == foreign and 'foreign' not in seen:
            seen['foreign'] = foreign_parent(foreign)
        return real(src, dst)

    monkeypatch.setattr(ownership, 'rename_noreplace', racing)
    migrate(tmp_path)
    assert seen and identity(foreign) == seen['foreign']
    assert (foreign / 'sub/item').read_bytes() == b'new'
    rollback(discover(tmp_path), reporter=Reporter())
    assert identity(foreign) == seen['foreign']
    assert image(tmp_path) == {'parent': None}


def test_installed_parent_removed_later_in_the_pair_is_gone_after_rollback(tmp_path):
    """A parent the pair installed and then deleted is recreated by the undo itself and removed again."""
    (tmp_path / 'top.txt').write_bytes(b't')
    (tmp_path / 'empty').mkdir()
    before = image(tmp_path)

    def step(c):
        c.home.move('top.txt', 'c/d5/d6/n7')  # installs c, c/d5, c/d5/d6
        c.home.move('c/d5/d6', 'empty/d8/n9')  # installs empty/d8
        c.home.remove('c/d5')  # deletes a parent this pair installed (its backup is not a baseline)

    migrate(tmp_path, step)
    assert (tmp_path / 'empty/d8/n9/n7').read_bytes() == b't' and not (tmp_path / 'c/d5').exists()
    rollback(discover(tmp_path), reporter=Reporter())
    assert image(tmp_path) == before
    # The undo recreated c/d5 itself (journaled) before renaming d6 back; that is why it may go.
    recreated = [r['data']['directory_ids'] for r in journal_records(tmp_path) if r['type'] == 'UNDO_PARENTS']
    assert [list(ids) for ids in recreated] == [['root/c/d5']]  # wire paths


def seed4_step(c):
    c.home.move('top.txt', 'c/d5/d6/n7')
    c.home.move('c/d5/d6', 'empty/d8/n9')
    c.home.remove('c/d5')


@pytest.mark.parametrize('race', [False, True])
def test_crash_after_the_undo_recorded_a_recreated_parent(tmp_path, race):
    """Interrupted between journaling a recreated parent and publishing it; the resumed undo is exact,
    and a directory another process put there meanwhile is kept."""
    (tmp_path / 'top.txt').write_bytes(b't')
    (tmp_path / 'empty').mkdir()
    before = image(tmp_path)
    migrate(tmp_path, seed4_step)
    crash(tmp_path, 'undo-record')
    assert not (tmp_path / 'c/d5').exists()
    seen = foreign_parent(tmp_path / 'c/d5') if race else None
    recover(discover(tmp_path), rollback=True, reporter=Reporter())
    assert not status(discover(tmp_path)).pending
    if race:
        assert identity(tmp_path / 'c/d5') == seen
        assert image(tmp_path) == {**before, 'c': None, 'c/d5': None}
    else:
        assert image(tmp_path) == before


def test_undo_without_an_exclusive_rename_recreates_with_mkdir(tmp_path, monkeypatch):
    """The undo is never refused for lack of the flag: exclusive mkdir, identities recorded after."""
    if os.name == 'nt':
        pytest.skip('Windows rename never replaces')
    (tmp_path / 'top.txt').write_bytes(b't')
    (tmp_path / 'empty').mkdir()
    before = image(tmp_path)
    migrate(tmp_path, seed4_step)
    monkeypatch.setattr(ownership, '_NOREPLACE', [None])
    rollback(discover(tmp_path), reporter=Reporter())
    assert image(tmp_path) == before
    recorded = []
    foreign = foreign_parent(tmp_path / 'a')
    ownership.restore_parents([str(tmp_path / 'a/b'), str(tmp_path / 'a')], tmp_path / '.upgrade/s',
                              recorded.append)
    assert identity(tmp_path / 'a') == foreign and list(recorded[-1]) == [str(tmp_path / 'a/b')]


def test_no_replacement_rename_refuses_an_existing_empty_directory(tmp_path):
    src, dst = tmp_path / 'src', tmp_path / 'dst'
    src.mkdir()
    dst.mkdir()
    before = dst.stat().st_ino
    with pytest.raises(FileExistsError):
        ownership.rename_noreplace(src, dst)
    assert src.is_dir() and dst.stat().st_ino == before
    moved = src.stat().st_ino
    ownership.rename_noreplace(src, tmp_path / 'new')
    assert (tmp_path / 'new').stat().st_ino == moved and not src.exists()


def _unsupported(code):
    """A kernel or filesystem without the no-replacement flag (no symbol, or the call rejects it)."""
    if code is None:
        return [None]
    import ctypes

    def call(src, dst):
        ctypes.set_errno(code)
        return -1

    return [call]


@pytest.mark.skipif(os.name == 'nt', reason='Windows rename never replaces')
@pytest.mark.parametrize('code', [None, errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP])
def test_without_an_exclusive_rename_publication_is_refused_not_checked(tmp_path, monkeypatch, code):
    """EF2b: never an existence check followed by an ordinary rename, whatever the destination."""
    monkeypatch.setattr(ownership, '_NOREPLACE', _unsupported(code))
    renamed = []
    real = os.rename
    monkeypatch.setattr(os, 'rename', lambda *a, **k: (renamed.append(a), real(*a, **k)))
    src = tmp_path / 'src'
    src.mkdir()
    for dst in (tmp_path / 'absent', tmp_path / 'present'):
        if dst.name == 'present':
            dst.mkdir()
        before = dst.exists() and dst.stat().st_ino
        with pytest.raises(ownership.NoReplaceUnavailable):
            ownership.rename_noreplace(src, dst)
        assert src.is_dir() and (dst.exists() and dst.stat().st_ino) == before
    assert not renamed
    with pytest.raises(ownership.NoReplaceUnavailable, match='no exclusive rename'):
        ownership.check_noreplace(tmp_path / '.upgrade' / 'probe', tmp_path / 'parent/item')
    assert not (tmp_path / '.upgrade' / 'probe').exists()


@pytest.mark.skipif(os.name == 'nt', reason='Windows rename never replaces')
def test_without_an_exclusive_rename_the_pair_is_refused_before_its_intent(tmp_path, monkeypatch):
    """EF2b: refused before anything is published; a directory appearing at a rename is never reached."""
    monkeypatch.setattr(ownership, '_NOREPLACE', [None])
    (tmp_path / 'keep.txt').write_bytes(b'k')
    seen = {}
    real = os.rename

    def rename(src, dst, *args, **kwargs):
        if Path(dst) == tmp_path / 'parent' and 'foreign' not in seen:
            seen['foreign'] = foreign_parent(tmp_path / 'parent')
        return real(src, dst, *args, **kwargs)

    monkeypatch.setattr(os, 'rename', rename)
    with pytest.raises(MigrationRolledBackError, match=r'parent directories of .*parent/sub/item'):
        migrate(tmp_path)
    assert not seen and image(tmp_path) == {'keep.txt': b'k'}
    assert not status(discover(tmp_path)).pending
    assert not any(r['type'] == 'COMMIT_INTENT' for r in Journal(tmp_path / '.upgrade/journal.jsonl').records)


@pytest.mark.skipif(os.name == 'nt', reason='Windows rename never replaces')
@pytest.mark.parametrize('direction', ['undo', 'complete'])
def test_without_an_exclusive_rename_publication_keeps_the_other_directory(tmp_path, monkeypatch, direction):
    """EF2b backstop at publication: the directory another process created stays exactly as it was,
    and recovery can still roll the pair back."""
    monkeypatch.setattr(ownership, 'check_noreplace', lambda probe, target: None)  # pre-intent probe passed
    monkeypatch.setattr(ownership, '_NOREPLACE', [None])  # ... but publication finds no flag
    (tmp_path / 'keep.txt').write_bytes(b'k')
    seen = {}

    class Racing(Reporter):
        def committing(self, operations):
            seen['foreign'] = foreign_parent(tmp_path / 'parent')

    with pytest.raises(UpgradeError, match='no exclusive rename'):
        migrate(tmp_path, reporter=Racing())
    assert identity(tmp_path / 'parent') == seen['foreign'] and not any((tmp_path / 'parent').iterdir())
    assert status(discover(tmp_path)).pending
    if direction == 'complete':
        with pytest.raises(UpgradeError, match='no exclusive rename'):
            recover(discover(tmp_path), rollback=False, reporter=Reporter())
        assert status(discover(tmp_path)).pending
    recover(discover(tmp_path), rollback=True, reporter=Reporter())
    assert not status(discover(tmp_path)).pending
    assert identity(tmp_path / 'parent') == seen['foreign']
    assert image(tmp_path) == {'keep.txt': b'k', 'parent': None}


@pytest.mark.parametrize('privileged', [True, False])
def test_both_parent_levels_appearing_at_the_rename_are_kept_through_rollback(tmp_path, monkeypatch,
                                                                              privileged):
    """EF2a: every publication attempt lost, so the newest record names no parent and undo removes none."""
    privileged_owner(monkeypatch, privileged)
    parent, sub = tmp_path / 'parent', tmp_path / 'parent/sub'
    real = ownership.rename_noreplace
    seen = {}

    def racing(src, dst):
        if dst == parent and not seen:
            for path in (parent, sub):
                seen[path] = foreign_parent(path)
        return real(src, dst)

    monkeypatch.setattr(ownership, 'rename_noreplace', racing)
    migrate(tmp_path)
    assert (sub / 'item').read_bytes() == b'new'
    records = [r['data']['directory_ids'] for r in parents_records(tmp_path)]
    assert len(records) == 3 and records[-1] == {}
    rollback(discover(tmp_path), reporter=Reporter())
    assert {path: identity(path) for path in seen} == seen
    assert image(tmp_path) == {'parent': None, 'parent/sub': None}


def test_acknowledged_record_naming_another_directory_is_decided_by_identity(tmp_path, monkeypatch):
    """EF2a: an acknowledged operation's record may name a level it did not install (a journal written
    before the outcome was recorded); rollback compares identities, never names alone."""
    parent, sub = tmp_path / 'parent', tmp_path / 'parent/sub'
    real_install = ownership.install_parents
    seen = {}

    def unsettled(paths, owner, scratch, record, *rest):
        def keep_attempts(identities):
            if identities:  # drop the empty outcome record, like the previous release
                record(identities)
        return real_install(paths, owner, scratch, keep_attempts, *rest)

    real = ownership.rename_noreplace

    def racing(src, dst):
        if dst == parent and not seen:
            for path in (parent, sub):
                seen[path] = foreign_parent(path)
        return real(src, dst)

    monkeypatch.setattr(ownership, 'install_parents', unsettled)
    monkeypatch.setattr(ownership, 'rename_noreplace', racing)
    migrate(tmp_path)
    assert list(parents_records(tmp_path)[-1]['data']['directory_ids']) == ['root/parent/sub']
    monkeypatch.undo()
    rollback(discover(tmp_path), reporter=Reporter())
    assert {path: identity(path) for path in seen} == seen  # sub is not removed by name
    assert image(tmp_path) == {'parent': None, 'parent/sub': None}


def test_missing_parents_appear_in_one_rename_and_replay_rebuilds_scratch(tmp_path, monkeypatch):
    if os.name == 'nt':
        pytest.skip('POSIX ownership')
    seen = []
    recorded = []
    monkeypatch.setattr(os, 'chown', lambda path, uid, gid: seen.append(Path(path)))
    work = tmp_path / '.upgrade' / 'stage'
    work.mkdir(parents=True, mode=0o700)
    (tmp_path / '.upgrade').chmod(0o700)
    scratch = work / 'slot.parents'
    (scratch / 'stale').mkdir(parents=True)  # left by a crash before the rename
    paths = [str(tmp_path / 'a/b/c'), str(tmp_path / 'a/b'), str(tmp_path / 'a')]
    ownership.install_parents(paths, (31, 32), scratch, recorded.append)
    assert (tmp_path / 'a/b/c').is_dir() and not scratch.exists()
    # Every owner change happened inside the private scratch, never on the published path.
    assert seen and all(p.is_relative_to(scratch) for p in seen)
    # The identities were recorded before the rename and are the published directories'.
    assert len(recorded) == 1 and set(recorded[0]) == set(paths)
    for name, (dev, ino) in recorded[0].items():
        info = Path(name).lstat()
        assert (info.st_dev, info.st_ino) == (dev, ino)
    ownership.install_parents(paths, (31, 32), scratch, recorded.append)  # replay: nothing to do
    assert len(seen) == 3 and len(recorded) == 1


# Crash cells: identities are journaled before the parents appear; replay records them again.

def crash(root, where):
    env = dict(os.environ)
    if where == 'in-op':
        env['HERMES_UPGRADE_CRASH_IN_OP'] = '0'  # after the CREATE's rename, before its acknowledgement
    worker = subprocess.run([sys.executable, __file__, root, where], env=env, capture_output=True,
                            check=False)
    assert worker.returncode == 70, worker.stderr


def parents_records(root):
    return [r for r in Journal(root / '.upgrade/journal.jsonl').records if r['type'] == 'OP_PARENTS']


@pytest.mark.parametrize('direction', ['undo', 'complete'])
@pytest.mark.parametrize('race', [False, True])
def test_crash_after_recording_parents(tmp_path, direction, race):
    (tmp_path / 'keep.txt').write_bytes(b'k')
    crash(tmp_path, 'after-record')
    assert len(parents_records(tmp_path)) == 1 and not (tmp_path / 'parent').exists()
    seen = foreign_parent(tmp_path / 'parent') if race else None
    for _ in range(2):  # idempotent
        recover(discover(tmp_path), rollback=direction == 'undo', reporter=Reporter())
    assert not status(discover(tmp_path)).pending
    if direction == 'complete':
        assert (tmp_path / 'parent/sub/item').read_bytes() == b'new'
        assert len(parents_records(tmp_path)) == 2  # the replay rebuilt and recorded again
        rollback(discover(tmp_path), reporter=Reporter())
    expected = {'keep.txt': b'k', **({'parent': None} if race else {})}
    assert image(tmp_path) == expected
    if race:
        assert identity(tmp_path / 'parent') == seen


@pytest.mark.parametrize('direction', ['undo', 'complete'])
def test_crash_after_publishing_parents(tmp_path, direction):
    (tmp_path / 'keep.txt').write_bytes(b'k')
    crash(tmp_path, 'in-op')
    assert (tmp_path / 'parent/sub/item').exists()
    recover(discover(tmp_path), rollback=direction == 'undo', reporter=Reporter())
    if direction == 'complete':
        rollback(discover(tmp_path), reporter=Reporter())
    assert image(tmp_path) == {'keep.txt': b'k'}  # the installed parents are removed exactly


@pytest.mark.parametrize('direction', ['undo', 'complete'])
def test_crash_after_every_attempt_lost_before_the_outcome_record(tmp_path, direction):
    """EF2a: the outcome of the last attempt was never journaled; replay settles it before OP_DONE."""
    (tmp_path / 'keep.txt').write_bytes(b'k')
    crash(tmp_path, 'lost-unrecorded')
    parent, sub = tmp_path / 'parent', tmp_path / 'parent/sub'
    seen = {path: identity(path) for path in (parent, sub)}
    assert [list(r['data']['directory_ids']) for r in parents_records(tmp_path)] == [
        ['root/parent', 'root/parent/sub'], ['root/parent/sub']]  # wire paths
    recover(discover(tmp_path), rollback=direction == 'undo', reporter=Reporter())
    assert not status(discover(tmp_path)).pending
    if direction == 'complete':
        assert (sub / 'item').read_bytes() == b'new'
        assert parents_records(tmp_path)[-1]['data']['directory_ids'] == {}  # settled before OP_DONE
        rollback(discover(tmp_path), reporter=Reporter())
    assert {path: identity(path) for path in seen} == seen
    assert image(tmp_path) == {'keep.txt': b'k', 'parent': None, 'parent/sub': None}


@pytest.mark.parametrize('direction', ['undo', 'complete'])
def test_crash_after_the_chain_moved_before_the_operation(tmp_path, direction):
    """The published chain carries its recorded identities: replay keeps the record, undo removes it."""
    (tmp_path / 'keep.txt').write_bytes(b'k')
    crash(tmp_path, 'published-unrecorded')
    assert (tmp_path / 'parent/sub').is_dir() and not (tmp_path / 'parent/sub/item').exists()
    count = len(parents_records(tmp_path))
    recover(discover(tmp_path), rollback=direction == 'undo', reporter=Reporter())
    if direction == 'complete':
        assert (tmp_path / 'parent/sub/item').read_bytes() == b'new'
        assert len(parents_records(tmp_path)) == count  # nothing to settle: the chain is in place
        rollback(discover(tmp_path), reporter=Reporter())
    assert image(tmp_path) == {'keep.txt': b'k'}


def journal_records(root):
    return Journal(root / '.upgrade/journal.jsonl').records


def _child(root, where):
    root = Path(root)
    if where in ('lost-unrecorded', 'published-unrecorded'):
        real = ownership.rename_noreplace

        def rename(src, dst):
            if where == 'lost-unrecorded':
                if dst == root / 'parent':
                    for path in (root / 'parent', root / 'parent/sub'):
                        path.mkdir()
                        if os.name != 'nt':
                            path.chmod(0o755)
                try:
                    return real(src, dst)
                except FileExistsError:
                    if dst == root / 'parent/sub':
                        os._exit(70)  # every attempt lost; the outcome record is not written yet
                    raise
            real(src, dst)
            os._exit(70)  # the chain moved; the operation's own rename and OP_DONE not yet

        ownership.rename_noreplace = rename
    if where == 'undo-record':
        append = Journal.append

        def crash_after_undo_parents(self, txn, kind, data):
            record = append(self, txn, kind, data)
            if kind == 'UNDO_PARENTS':
                os._exit(70)
            return record

        Journal.append = crash_after_undo_parents
        rollback(discover(root), reporter=Reporter())
        return
    if where == 'after-record':
        append = Journal.append

        def crash_after_parents(self, txn, kind, data):
            record = append(self, txn, kind, data)
            if kind == 'OP_PARENTS':
                os._exit(70)
            return record

        Journal.append = crash_after_parents
    migrate(root)


if __name__ == '__main__':
    _child(*sys.argv[1:])
