"""A directory chmod that grants owner bits is published before renames into that directory.

A tagged opener can repair its parent directory (for example 0555 -> 0700) before it writes
below it. The transaction can publish that repair only at commit, so the grant part of the
change (before | after) runs ahead of every structural operation and the remaining restriction
after them; undo reverses both around the restored renames.
"""

import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, require, rolled_back

from hermes_upgrade.engine.api import CommitAccessError, Hold, Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import InstallationJournal, Journal
from hermes_upgrade.engine.runner import recover, rollback, run

ORIGINAL = {'file': b'old', 'gone': b'gone'}
FINAL = {'file': b'new', 'added': b'added'}


def mode(p):
    return stat.S_IMODE(p.stat().st_mode)


def build(root, before):
    d = root / 'dir'
    d.mkdir(parents=True)
    for name, data in ORIGINAL.items():
        (d / name).write_bytes(data)
    d.chmod(before)
    return d


def contents(d):
    # Read through a directory without owner search too, and leave its mode as found.
    stored = mode(d)
    d.chmod(stored | 0o700)
    try:
        return {p.name: p.read_bytes() for p in d.iterdir()}
    finally:
        d.chmod(stored)


def _migrate(root, after, moved=False):
    def apply(c):
        h = c.home
        d = 'dir'
        if moved:
            # The grant runs at the inode's pre-MOVE path, ahead of the MOVE itself.
            h.move('dir', 'moved')
            d = 'moved'
        h.chmod(d, after)
        h.write_bytes(f'{d}/file', b'new')
        h.create(f'{d}/added').write_bytes(b'added')
        h.remove(f'{d}/gone')

    step = Step('repair', 'repair', 'root', lambda c: True, apply)
    run(discover(root), (Migration('a', 'b', (step,)),), reporter=Reporter(), evidence=None)


def intent_ops(root):
    return next(r['data']['operations'] for r in InstallationJournal(root).records
                if r['type'] == 'COMMIT_INTENT')


@pytest.fixture
def restore_modes(tmp_path):
    yield
    # Top-down: a directory without owner search must be opened before it can be listed.
    todo = [tmp_path]
    while todo:
        directory = todo.pop()
        if directory.is_dir() and not directory.is_symlink():
            directory.chmod(0o755)
            todo.extend(directory.iterdir())


@pytest.mark.usefixtures('restore_modes')
@pytest.mark.parametrize(('before', 'after'), [(0o555, 0o700), (0o500, 0o700), (0o555, 0o755)],
                         ids=['0555-0700', '0500-0700', '0555-0755'])
def test_grant_precedes_renames_and_rollback_restores(tmp_path, before, after):
    require(tmp_path, 'modes')
    root = tmp_path / 'home'
    d = build(root, before)
    _migrate(root, after)
    assert contents(d) == FINAL and mode(d) == after
    ops = intent_ops(root)
    chmods = [(i, op) for i, op in enumerate(ops) if op['kind'] == 'CHMOD']
    first, *rest = chmods
    # The grant is the first operation of the commit.
    assert first[0] == 0 and first[1]['rel'] == 'dir'
    assert first[1]['change']['before'] == before
    assert first[1]['change']['after'] == before | after
    if before | after == after:
        assert not rest  # the whole change is a grant
    else:
        # The remaining restriction follows every structural operation.
        assert first[1]['grant'] is True
        (last_index, last), = rest
        assert last_index == len(ops) - 1
        assert (last['change']['before'], last['change']['after']) == (before | after, after)
    rollback(discover(root), reporter=Reporter())
    assert contents(d) == ORIGINAL and mode(d) == before


def journal_types(root):
    return [r['type'] for r in InstallationJournal(root).records]


@pytest.mark.usefixtures('restore_modes')
@pytest.mark.parametrize(('before', 'after'), [(0o400, 0o700), (0o000, 0o700), (0o400, 0o755)],
                         ids=['0400-0700', '0000-0700', '0400-0755'])
@pytest.mark.parametrize('moved', [False, True], ids=['in-place', 'moved'])
def test_search_grant_is_journaled_applied_live_and_undone(tmp_path, before, after, moved):
    # Nothing below an owned directory without owner search can be looked up, so the chmod that
    # grants it is applied live before the step looks below it: a SEARCH_GRANT record first,
    # then only the owner bits. The intent starts with it; rollback restores the stored mode.
    require(tmp_path, 'modes')
    root = tmp_path / 'home'
    build(root, before)
    _migrate(root, after, moved)
    assert state(root) == [('moved' if moved else 'dir', FINAL, after)]
    types = journal_types(root)
    assert types.index('SEARCH_GRANT') < types.index('STAGED') < types.index('COMMIT_INTENT')
    (grant,) = (r['data'] for r in InstallationJournal(root).records if r['type'] == 'SEARCH_GRANT')
    assert grant['path'] == str(root / 'dir')
    assert (grant['change']['before'], grant['change']['after']) == (before, before | 0o700)
    first, *rest = intent_ops(root)
    assert first['kind'] == 'CHMOD' and first['search_grant'] is True and first['rel'] == 'dir'
    assert first['change'] == grant['change']
    # The requested final mode is kept apart from the granted access bits.
    chmods = [op for op in rest if op['kind'] == 'CHMOD']
    if after == before | 0o700:
        assert not chmods
    else:
        (last,) = chmods
        assert (last['change']['before'], last['change']['after']) == (before | 0o700, after)
    rollback(discover(root), reporter=Reporter())
    assert state(root) == [('dir', ORIGINAL, before)]


class _Abort(Exception):
    pass


@pytest.mark.usefixtures('restore_modes')
@pytest.mark.parametrize('restore', ['abort', 'recovery'])
def test_search_grant_without_intent_is_restored(tmp_path, monkeypatch, restore):
    # A transaction that never reaches COMMIT_INTENT restores the stored mode: on the abort
    # path, or (when that restore fails) at the next recovery, which finds no TXN_ROLLED_BACK.
    require(tmp_path, 'modes')
    from hermes_upgrade.engine import txn

    root = tmp_path / 'home'
    d = build(root, 0o400)
    monkeypatch.setattr(txn, 'verify', lambda overlay: (_ for _ in ()).throw(_Abort()))
    if restore == 'recovery':
        def unavailable(grants):
            list(grants)
            raise PermissionError('restore unavailable')
        monkeypatch.setattr(txn, 'revert_search_grants', unavailable)
    with pytest.raises(Exception) as caught:  # the runner wraps the cause
        _migrate(root, 0o700)
    cause = caught.value
    while cause is not None and not isinstance(cause, _Abort):
        cause = cause.__cause__
    assert isinstance(cause, _Abort), caught.value
    types = journal_types(root)
    assert 'SEARCH_GRANT' in types and 'COMMIT_INTENT' not in types
    if restore == 'abort':
        assert types[-1] == 'TXN_ROLLED_BACK' and mode(d) == 0o400
        assert contents(d) == ORIGINAL
        return
    assert 'owner-search grant not restored yet' in ''.join(cause.__notes__)
    assert types[-1] != 'TXN_ROLLED_BACK' and mode(d) == 0o700
    monkeypatch.undo()
    recover(discover(root), reporter=Reporter())
    assert journal_types(root)[-1] == 'TXN_ROLLED_BACK'
    assert (mode(d), contents(d)) == (0o400, ORIGINAL)


@pytest.mark.usefixtures('restore_modes')
def test_search_grant_needs_the_owner(tmp_path, monkeypatch):
    # A chmod the release could not apply (another owner) changes nothing live; the step cannot
    # look below the directory, as the opener could not.
    require(tmp_path, 'modes')
    root = tmp_path / 'home'
    d = build(root, 0o400)
    uid = os.geteuid()

    def apply(c):
        # Another owner only for the step: the engine also checks who owns its workspace.
        with monkeypatch.context() as m:
            m.setattr(os, 'geteuid', lambda: uid + 1)
            c.home.chmod('dir', 0o700)
            c.home.write_bytes('dir/file', b'new')

    step = Step('repair', 'repair', 'root', lambda c: True, apply)
    with rolled_back(CommitAccessError, match='cannot inspect commit entry'):
        run(discover(root), (Migration('a', 'b', (step,)),), reporter=Reporter(), evidence=None)
    assert 'SEARCH_GRANT' not in journal_types(root)
    assert (mode(d), contents(d)) == (0o400, ORIGINAL)


@pytest.mark.usefixtures('restore_modes')
@pytest.mark.parametrize(('before', 'after'), [(0o100, 0o300), (0o300, 0o700), (0o100, 0o700)],
                         ids=['0100-0300', '0300-0700', '0100-0700'])
def test_directory_grant_and_fsync_grant_combine(tmp_path, before, after):
    # The commit fsyncs the directory it renames into, which needs owner read. The fsync grant works
    # on the mode the directory's own grant leaves, and only when that mode still lacks owner read.
    require(tmp_path, 'modes')
    if os.geteuid() == 0:
        pytest.skip('root opens any directory')
    root = tmp_path / 'home'
    build(root, before)
    _migrate(root, after)
    assert state(root) == [('dir', FINAL, after)]
    ops = [op for op in intent_ops(root) if op['kind'] == 'CHMOD']
    assert [op.get('sync_grant') for op in ops] == ([None, 'open', 'close'] if not after & 0o400 else [None])
    rollback(discover(root), reporter=Reporter())
    assert state(root) == [('dir', ORIGINAL, before)]


@pytest.mark.usefixtures('restore_modes')
@pytest.mark.parametrize('outcome', ['commit', 'abort', 'held'])
def test_search_and_read_grants_combine(tmp_path, outcome):
    # A mode-000 file below a directory without owner search: both repairs are granted live, in that
    # order, and undone in reverse by rollback, by an abort and for a home that a hold withholds.
    require(tmp_path, 'modes')
    if os.geteuid() == 0:
        pytest.skip('root reads without owner read')
    root = tmp_path / 'home'
    home = root / 'profiles/p' if outcome == 'held' else root
    d = build(home, 0o700)
    (d / 'file').chmod(0)
    d.chmod(0o400)

    def modes():
        found = mode(d)
        d.chmod(0o700)
        try:
            return found, mode(d / 'file')
        finally:
            d.chmod(found)

    def apply(c):
        c.home.chmod('dir', 0o700)
        c.home.chmod('dir/file', 0o600)
        assert c.home.read_bytes('dir/file') == b'old'
        if outcome == 'abort':
            raise _Abort

    def damaged(view):
        if not view.is_dir('dir'):
            return None
        view.read_bytes('dir/file')
        return 'damaged'

    holds = (Hold('H', damaged, lambda view: {'dir': 0o700, 'dir/file': 0o600} if view.profile else {}),)
    step = Step('repair', 'repair', 'root', lambda c: outcome != 'held', apply)
    migration = Migration('a', 'b', (step,), holds=holds if outcome == 'held' else ())
    if outcome == 'abort':
        with pytest.raises(Exception, match='rolled back'):
            run(discover(root), (migration,), reporter=Reporter(), evidence=None)
    else:
        run(discover(root), (migration,), reporter=Reporter(), evidence=None)
    assert {'SEARCH_GRANT', 'READ_GRANT'} <= set(journal_types(root))
    if outcome == 'commit':
        assert modes() == (0o700, 0o600)
        rollback(discover(root), reporter=Reporter())
    assert modes() == (0o400, 0)


def _attempt(root, command, before, after, moved):
    if command == 'run':
        _migrate(root, after, moved)
    else:
        recover(discover(root), rollback=command == 'abandon', reporter=Reporter())


def state(root):
    """(name, contents, mode) of whichever of dir/moved exists."""
    return [(d.name, contents(d), mode(d)) for d in (root / 'dir', root / 'moved') if d.exists()]


@pytest.mark.usefixtures('restore_modes')
@pytest.mark.parametrize(('before', 'after'), [(0o555, 0o700), (0o555, 0o755)], ids=['split', 'whole'])
def test_grant_on_moved_directory_is_checked_at_its_final_path(tmp_path, before, after):
    # The grant executes at the old path ahead of the MOVE; the committed inode is validated
    # where the MOVE put it (reviewer witness relocated-grant.py).
    require(tmp_path, 'modes')
    root = tmp_path / 'home'
    build(root, before)
    _migrate(root, after, moved=True)
    assert state(root) == [('moved', FINAL, after)]
    ops = intent_ops(root)
    assert ops[0]['kind'] == 'CHMOD' and ops[0]['rel'] == 'dir'
    assert ops[0]['change']['after'] == before | after
    rollback(discover(root), reporter=Reporter())
    assert state(root) == [('dir', ORIGINAL, before)]


@pytest.mark.usefixtures('restore_modes')
def test_whole_grant_on_moved_empty_directory(tmp_path):
    # The reviewer's exact shape: an empty owned 0555 directory moved and granted 0755.
    require(tmp_path, 'modes')
    root = tmp_path / 'home'
    (root / 'old').mkdir(parents=True)
    (root / 'old').chmod(0o555)

    def apply(c):
        c.home.move('old', 'new')
        c.home.chmod('new', 0o755)

    step = Step('repair', 'repair', 'root', lambda c: True, apply)
    run(discover(root), (Migration('a', 'b', (step,)),), reporter=Reporter(), evidence=None)
    assert not (root / 'old').exists() and mode(root / 'new') == 0o755
    rollback(discover(root), reporter=Reporter())
    assert not (root / 'new').exists() and mode(root / 'old') == 0o555


@pytest.mark.usefixtures('restore_modes')
@pytest.mark.parametrize(('before', 'after'), [(0o555, 0o700), (0o555, 0o755), (0o400, 0o700)],
                         ids=['0555-split', '0555-whole', '0400-search'])
@pytest.mark.parametrize('moved', [False, True], ids=['in-place', 'moved'])
@pytest.mark.parametrize('undo', [False, True], ids=['forward', 'undo'])
def test_grant_crash_boundaries(tmp_path, undo, moved, before, after):
    # Every commit operation and every journal record (SEARCH_GRANT included) is a cut; a whole
    # grant on a moved directory is validated at the MOVE's destination on forward recovery.
    require(tmp_path, 'modes')

    def trial(name, command, **hooks):
        args = [sys.executable, __file__, str(tmp_path / name), command, oct(before), oct(after),
                str(int(moved))]
        result = subprocess.run(args, env=os.environ | hooks, capture_output=True, check=False)
        assert result.returncode == (70 if hooks else 0), result.stderr

    gold = tmp_path / 'gold'
    build(gold, before)
    trial('gold', 'run')
    log = Journal(gold / '.upgrade/journal.jsonl').records
    count = len(intent_ops(gold))
    cuts = [(True, False, {'HERMES_UPGRADE_CRASH_IN_OP': str(i)}) for i in range(count)]
    intent = committed = False
    for r in log:
        intent |= r['type'] == 'COMMIT_INTENT'
        committed |= r['type'] == 'TXN_COMMITTED'
        cuts.append((intent, committed, {'HERMES_UPGRADE_CRASH_AFTER': str(r['seq'])}))
    final = [('moved' if moved else 'dir', FINAL, after)]
    original = [('dir', ORIGINAL, before)]
    for i, (intent, committed, hooks) in enumerate(cuts):
        name = f'trial-{i}'
        build(tmp_path / name, before)
        trial(name, 'run', **hooks)
        trial(name, 'abandon' if undo else 'recover')
        done = committed or (intent and not undo)
        assert state(tmp_path / name) == (final if done else original), hooks
        if done:
            rollback(discover(tmp_path / name), reporter=Reporter())
            assert state(tmp_path / name) == original, hooks


if __name__ == '__main__':
    _attempt(Path(sys.argv[1]), sys.argv[2], int(sys.argv[3], 8), int(sys.argv[4], 8), sys.argv[5] == '1')
