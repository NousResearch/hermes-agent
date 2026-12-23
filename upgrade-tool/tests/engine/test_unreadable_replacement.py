"""Review EG2-04-COMPOSE-REPLACE: a new inode at a written path keeps the path's undo obligation.

The first run writes ``datum`` and records its hash. Before the next run an application saves the
file atomically, so another, write-only inode is at that path. A later pair that moves it (or
changes its mode) cannot read it, but undo would still replace it with the baseline. The obligation
follows the path through the journaled operations, not the inode: the commit records the last
verified image of the path, and unforced rollback accepts only those bytes, compared under the
journaled owner-read grant. It otherwise refuses before UNDO_INTENT.
"""

import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter, require

from hermes_upgrade.engine import txn as transaction
from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.runner import recover, rollback, run


def _owner_modes(root):
    require(root, 'modes')
    if os.name == 'nt' or os.geteuid() == 0:
        pytest.skip('owner read checks need a non-root POSIX user')


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def _bytes(path):
    mode = _mode(path)
    path.chmod(mode | stat.S_IRUSR)
    try:
        return path.read_bytes()
    finally:
        path.chmod(mode)


def _journal(root):
    return [json.loads(line) for line in (root / '.upgrade/journal.jsonl').read_text().splitlines()]


def _commits(root):
    return [r['data']['written'] for r in _journal(root) if r['type'] == 'TXN_COMMITTED']


def _migrate(root, source, target, fn):
    step = Step('s', 's', 'root', lambda c: True, fn)
    result = run(discover(root), [Migration(source, target, (step,))], reporter=Reporter(), evidence=None)
    assert result.completed == 1


def _save(path, data, mode=0o220):
    """An application's atomic save: a new inode at the same path."""
    before = path.stat().st_ino if path.exists() else None
    tmp = path.with_name('save.tmp')
    tmp.write_bytes(data)
    tmp.chmod(mode)
    tmp.replace(path)
    assert path.stat().st_ino != before


def _edit(path, data):
    with path.open('wb') as f:
        f.write(data)


def _rewrite(c):
    c.home.chmod('datum', 0o620)
    assert c.home.read_bytes('datum') == b'old'
    c.home.chmod('datum', 0o220)
    c.home.write_bytes('datum', b'new')


def _written(tmp_path, mode=0o220):
    """A home whose first run rewrote ``datum``: 0220 before and after, or readable 0620."""
    root = tmp_path / 'home'
    root.mkdir()
    datum = root / 'datum'
    datum.write_bytes(b'old')
    datum.chmod(mode)
    inode = datum.stat().st_ino
    _migrate(root, 'a', 'b', _rewrite if mode == 0o220 else lambda c: c.home.write_bytes('datum', b'new'))
    return root, datum, inode


def _refused(root, live, data):
    """One refusal naming the path; the file, its inode and mode survive and no undo began."""
    before = live.stat().st_ino, _mode(live)
    with pytest.raises(ChangedPathError, match=live.name):
        rollback(discover(root), reporter=Reporter())
    assert (live.stat().st_ino, _mode(live), _bytes(live)) == (*before, data)
    records = [r['type'] for r in _journal(root) if r['type'] != 'READ_GRANT' or r['data'].get('verify')]
    assert 'UNDO_INTENT' not in records
    assert records.count('READ_GRANT') == records.count('READ_GRANT_RESTORED')
    assert records.count('ROLLBACK_CHECK') == records.count('ROLLBACK_CHECK_DONE')


def _restored(root, datum, inode, mode=0o220):
    assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, mode, b'old')
    assert sorted(p.name for p in root.iterdir()) == ['.upgrade', 'datum']


# name: (later runs, live path after them, live mode after them)
_LATER = {
    'move': ((lambda c: c.home.move('datum', 'renamed'),), 'renamed', 0o220),
    'chmod': ((lambda c: c.home.chmod('datum', 0o200),), 'datum', 0o200),
    'move-then-chmod': ((lambda c: c.home.move('datum', 'renamed'),
                         lambda c: c.home.chmod('renamed', 0o200)), 'renamed', 0o200),
    'move-twice': ((lambda c: c.home.move('datum', 'between'),
                    lambda c: c.home.move('between', 'renamed')), 'renamed', 0o220),
}


@pytest.mark.parametrize('later', sorted(_LATER))
@pytest.mark.parametrize('edited', [False, True], ids=['unedited', 'same-length-edit'])
def test_identical_atomic_save_keeps_the_obligation(tmp_path, later, edited):
    """Same bytes and mode, only the inode changed: no edit is lost, and undo still works without one."""
    _owner_modes(tmp_path)
    steps, rel, mode = _LATER[later]
    root, datum, inode = _written(tmp_path)
    _save(datum, b'new')
    for i, step in enumerate(steps):
        _migrate(root, chr(ord('b') + i), chr(ord('c') + i), step)
    live = root / rel
    assert _commits(root)[-1][f'root/{rel}'] == {
        'size': 3, 'sha256': hashlib.sha256(b'new').hexdigest(), 'mode': mode}
    if edited:
        _edit(live, b'fix')
        _refused(root, live, b'fix')
        rollback(discover(root), force=True, reporter=Reporter())
    else:
        rollback(discover(root), reporter=Reporter())
    _restored(root, datum, inode)


@pytest.mark.parametrize('saved', [b'app', b'longer'], ids=['same-size', 'other-size'])
@pytest.mark.parametrize('edited', [False, True], ids=['unedited', 'same-length-edit'])
@pytest.mark.parametrize('later', sorted(_LATER))
def test_different_atomic_save_refuses_unforced_undo(tmp_path, later, edited, saved):
    """The saved bytes were never verified by a commit, so undo may not discard them."""
    _owner_modes(tmp_path)
    steps, rel, _ = _LATER[later]
    root, datum, inode = _written(tmp_path, 0o620)
    _save(datum, saved)
    for i, step in enumerate(steps):
        _migrate(root, chr(ord('b') + i), chr(ord('c') + i), step)
    live = root / rel
    if edited:
        _edit(live, saved[::-1])
    _refused(root, live, saved[::-1] if edited else saved)
    rollback(discover(root), force=True, reporter=Reporter())
    _restored(root, datum, inode, 0o620)


@pytest.mark.parametrize('edited', [False, True], ids=['unedited', 'same-length-edit'])
def test_obligation_follows_a_moved_directory(tmp_path, edited):
    """The file has no record of its own below a moved directory, only inside the directory image."""
    _owner_modes(tmp_path)
    root = tmp_path / 'home'
    (root / 'd').mkdir(parents=True)
    datum = root / 'd/datum'
    datum.write_bytes(b'old')
    _migrate(root, 'a', 'b', lambda c: c.home.write_bytes('d/datum', b'new'))
    _migrate(root, 'b', 'c', lambda c: c.home.move('d', 'e'))
    live = root / 'e/datum'
    _save(live, b'new')
    _migrate(root, 'c', 'd', lambda c: c.home.write_bytes('e/other', b'x'))
    if edited:
        _edit(live, b'fix')
        with pytest.raises(ChangedPathError):
            rollback(discover(root), reporter=Reporter())
        assert (_mode(live), _bytes(live)) == (0o220, b'fix')
        assert 'UNDO_INTENT' not in [r['type'] for r in _journal(root)]
    else:
        rollback(discover(root), reporter=Reporter())
        assert datum.read_bytes() == b'old'


@pytest.mark.parametrize('edited', [False, True], ids=['unedited', 'same-length-edit'])
def test_readable_save_verified_by_a_commit_is_the_later_image(tmp_path, edited):
    """The move commit hashed the readable save; a later restriction carries that newer image."""
    _owner_modes(tmp_path)
    root, datum, inode = _written(tmp_path, 0o620)
    _save(datum, b'app', 0o620)
    _migrate(root, 'b', 'c', lambda c: c.home.move('datum', 'renamed'))
    _migrate(root, 'c', 'd', lambda c: c.home.chmod('renamed', 0o220))
    live = root / 'renamed'
    assert _commits(root)[-1]['root/renamed']['sha256'] == hashlib.sha256(b'app').hexdigest()
    if edited:
        _edit(live, b'fix')
        _refused(root, live, b'fix')
    else:
        rollback(discover(root), reporter=Reporter())
        _restored(root, datum, inode, 0o620)


@pytest.mark.parametrize('first', [lambda c: c.home.remove('datum'), lambda c: c.home.move('datum', 'kept')],
                         ids=['delete', 'move'])
def test_file_created_at_a_vacated_path_refuses_unforced_undo(tmp_path, first):
    """No commit ever verified content there, and undo needs that path for the baseline."""
    _owner_modes(tmp_path)
    root = tmp_path / 'home'
    root.mkdir()
    datum = root / 'datum'
    datum.write_bytes(b'old')
    _migrate(root, 'a', 'b', first)
    _save(datum, b'app')
    _migrate(root, 'b', 'c', lambda c: c.home.move('datum', 'renamed'))
    _refused(root, root / 'renamed', b'app')


def test_file_the_undo_only_renames_back_keeps_the_marker(tmp_path):
    """Control: the upgrade never wrote it, so undo loses nothing and needs no content image."""
    _owner_modes(tmp_path)
    root = tmp_path / 'home'
    root.mkdir()
    datum = root / 'datum'
    datum.write_bytes(b'old')
    datum.chmod(0o620)
    _migrate(root, 'a', 'b', lambda c: c.home.move('datum', 'renamed'))
    _migrate(root, 'b', 'c', lambda c: c.home.chmod('renamed', 0o220))
    assert _commits(root)[-1]['root/renamed']['kind'] == 'unreadable'
    _edit(root / 'renamed', b'fix')
    rollback(discover(root), reporter=Reporter())
    assert (_mode(datum), _bytes(datum)) == (0o620, b'fix')
    assert 'READ_GRANT' not in [r['type'] for r in _journal(root)]


_CHILD = """
import sys
from pathlib import Path
from driver import Reporter
from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run
step = Step('s', 's', 'root', lambda c: True, lambda c: c.home.move('datum', 'renamed'))
run(discover(Path(sys.argv[1])), [Migration('b', 'c', (step,))], reporter=Reporter(), evidence=None)
"""


@pytest.mark.parametrize('edited', [False, True], ids=['unedited', 'same-length-edit'])
def test_recovered_move_keeps_the_obligation(tmp_path, edited):
    """Interrupted after the rename, before its acknowledgment: roll-forward records the same image."""
    _owner_modes(tmp_path)
    root, datum, inode = _written(tmp_path)
    _save(datum, b'new')
    path = os.pathsep.join([str(Path(__file__).parent), *filter(None, sys.path)])
    child = subprocess.run([sys.executable, '-c', _CHILD, str(root)], check=False,
                           env={**os.environ, 'PYTHONPATH': path, 'HERMES_UPGRADE_CRASH_IN_OP': '0'})
    assert child.returncode == 70
    live = root / 'renamed'
    assert live.exists() and not datum.exists()
    assert recover(discover(root), reporter=Reporter()).outcome == 'completed'
    assert _commits(root)[-1]['root/renamed'] == _commits(root)[0]['root/datum']
    if edited:
        _edit(live, b'fix')
        _refused(root, live, b'fix')
    else:
        rollback(discover(root), reporter=Reporter())
        _restored(root, datum, inode)


def test_replaced_content_walks_the_path_not_the_inode():
    image = {'size': 3, 'sha256': 'a' * 64, 'mode': 0o220}
    newer = {**image, 'sha256': 'b' * 64}
    write = {'kind': 'REPLACE', 'path': '/h/a', 'parents': [], 'image': image}
    move = {'kind': 'MOVE', 'path': '/h/a', 'dst': '/h/b', 'parents': []}
    delete = {'kind': 'DELETE', 'path': '/h/b', 'parents': []}
    moved = str(Path('/h/b'))  # commits record native path strings
    created = {'kind': 'CREATE', 'path': '/h/d', 'parents': [], 'image': {**image, 'kind': 'dir'}}

    def look(path, *commits):
        return transaction.replaced_content(Path(path), commits)

    assert look('/h/b', ([write], {}), ([move], {})) == (True, image)
    assert look('/h/b', ([write, move], {})) == (True, image)
    assert look('/h/b', ([write], {}), ([move], {moved: newer})) == (True, newer)
    assert look('/h/b', ([move], {moved: newer})) == (False, None)  # only renamed back
    assert look('/h/b', ([delete, move], {})) == (False, None)  # moved over a deleted path
    assert look('/h/b/x', ([delete], {})) == (True, None)
    assert look('/h/a', ([write, move], {})) == (True, None)  # foreign file at the vacated source
    assert look('/h/d/x', ([created], {})) == (False, None)
    assert look('/h/other', ([write, move, delete], {})) == (False, None)
