"""Review EG2-04-COMPOSE: a later release pair never turns a verified content image into a marker.

The first pair rewrites ``datum`` at 0220 and records the hash of the bytes it wrote (EG2-04). A
later pair that only moves the file, or only changes its mode (0220 -> 0200), cannot read it at
its commit. The content image is keyed by the inode identity journaled with the write
(``identity`` on the CREATE/REPLACE operation, the record the in-place chain uses too), so that
commit records the carried image at the live path and mode instead of an ``unreadable`` marker,
and unforced rollback compares the bytes under the journaled owner-read grant. Where a file the
upgrade wrote has no verified content image any more, unforced undo is refused.
"""

import hashlib
import json
import os
import stat

import pytest
from driver import Reporter, require

from hermes_upgrade.engine import txn as transaction
from hermes_upgrade.engine.api import Migration, Step, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import InstallationJournal
from hermes_upgrade.engine.recovery import ChangedPathError, History
from hermes_upgrade.engine.runner import rollback, run


def _owner_modes(root):
    require(root, 'modes')
    if os.name == 'nt' or os.geteuid() == 0:
        pytest.skip('owner read checks need a non-root POSIX user')


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def _journal(root):
    return [json.loads(line) for line in (root / '.upgrade/journal.jsonl').read_text().splitlines()]


def _bytes(path):
    mode = _mode(path)
    path.chmod(mode | stat.S_IRUSR)
    try:
        return path.read_bytes()
    finally:
        path.chmod(mode)


def _edit(path, data):
    """A later ordinary edit through the write bit, keeping the inode."""
    with path.open('r+b' if os.access(path, os.R_OK) else 'wb') as f:
        f.write(data)
        f.truncate()


def _content(data, mode):
    return {'size': len(data), 'sha256': hashlib.sha256(data).hexdigest(), 'mode': mode}


def _rewrite(name, final=0o220):
    def apply(c):
        c.home.chmod(name, 0o620)
        assert c.home.read_bytes(name) == b'old'
        c.home.chmod(name, final)
        c.home.write_bytes(name, b'new')
    return apply


def _pair(source, target, apply):
    return Migration(source, target, (Step('s', 's', 'root', lambda c: True, apply),))


def _home(tmp_path, rel='datum'):
    root = tmp_path / 'home'
    datum = root / rel
    datum.parent.mkdir(parents=True)
    datum.write_bytes(b'old')
    datum.chmod(0o220)
    return root, datum, datum.stat().st_ino


def _identity(root):
    (identity,) = (op['identity'] for r in _journal(root) if r['type'] == 'COMMIT_INTENT'
                   for op in r['data']['operations'] if op['kind'] == 'REPLACE' and op['rel'] == 'datum')
    return identity


def _commits(root):
    return [r['data']['written'] for r in _journal(root) if r['type'] == 'TXN_COMMITTED']


# name: (later pairs, live path after them, live mode after them)
_LATER = {
    'move': ((lambda c: c.home.move('datum', 'renamed'),), 'renamed', 0o220),
    'chmod': ((lambda c: c.home.chmod('datum', 0o200),), 'datum', 0o200),
    'move-then-chmod': ((lambda c: c.home.move('datum', 'renamed'),
                         lambda c: c.home.chmod('renamed', 0o200)), 'renamed', 0o200),
    'chmod-then-move': ((lambda c: c.home.chmod('datum', 0o200),
                         lambda c: c.home.move('datum', 'renamed')), 'renamed', 0o200),
}


@pytest.mark.parametrize('edited', [False, True], ids=['unedited', 'same-length-edit'])
@pytest.mark.parametrize('later', sorted(_LATER))
def test_later_pairs_carry_the_content_image(tmp_path, later, edited):
    _owner_modes(tmp_path)
    steps, rel, mode = _LATER[later]
    root, datum, inode = _home(tmp_path)
    pairs = [_pair('a', 'b', _rewrite('datum'))]
    pairs += [_pair(chr(ord('b') + i), chr(ord('c') + i), step) for i, step in enumerate(steps)]
    result = run(discover(root), pairs, reporter=Reporter(), evidence=None)
    assert result.completed == len(pairs)
    live = root / rel
    # The later pairs moved or restricted the very inode the first pair published.
    assert ([live.stat().st_dev, live.stat().st_ino], _mode(live)) == (_identity(root), mode)
    # Every commit records the hash of the bytes the first pair wrote, never the size marker.
    commits = _commits(root)
    assert len(commits) == len(pairs)
    assert commits[0]['root/datum'] == _content(b'new', 0o220)
    assert commits[-1][f'root/{rel}'] == _content(b'new', mode)
    for commit in commits:
        assert not any((image or {}).get('kind') == 'unreadable' for image in commit.values()), commit
    if edited:
        _edit(live, b'fix')
        with pytest.raises(ChangedPathError, match=rel):
            rollback(discover(root), reporter=Reporter())
        # Nothing was undone: the edit and the mode survive.
        assert (_mode(live), _bytes(live)) == (mode, b'fix')
        assert 'UNDO_INTENT' not in [r['type'] for r in _journal(root)]
        if rel != 'datum':
            assert not datum.exists()
        rollback(discover(root), force=True, reporter=Reporter())
    else:
        rollback(discover(root), reporter=Reporter())
    assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, 0o220, b'old')
    assert not (root / 'renamed').exists()


def test_directory_holding_the_file_is_not_moved(tmp_path):
    """No carried image is needed inside a directory image: a MOVE of a directory holding a file
    without owner read is refused before the intent (its subtree cannot be inspected), and the
    earlier commits are rolled back by their content as usual."""
    _owner_modes(tmp_path)
    root = tmp_path / 'home'
    root.mkdir()

    def create(c):
        c.home.mkdir('d')
        c.home.write_bytes('d/datum', b'new')

    pairs = [_pair('a', 'b', create), _pair('b', 'c', lambda c: c.home.chmod('d/datum', 0o220)),
             _pair('c', 'd', lambda c: c.home.move('d', 'e'))]
    with pytest.raises(UpgradeError, match='cannot read commit pre-image'):
        run(discover(root), pairs, reporter=Reporter(), evidence=None)
    live = root / 'd' / 'datum'
    assert _commits(root)[1]['root/d/datum'] == _content(b'new', 0o220)
    _edit(live, b'fix')
    with pytest.raises(ChangedPathError, match='/d'):
        rollback(discover(root), reporter=Reporter())
    assert (_mode(live), _bytes(live)) == (0o220, b'fix')
    _edit(live, b'new')
    rollback(discover(root), reporter=Reporter())
    assert sorted(p.name for p in root.iterdir()) == ['.upgrade']


@pytest.mark.parametrize('edited', [False, True], ids=['unedited', 'same-length-edit'])
def test_readable_write_made_unreadable_by_a_later_pair(tmp_path, edited):
    """A verified readable image (0620) carries into a later restriction to 0220."""
    _owner_modes(tmp_path)
    root, datum, inode = _home(tmp_path)
    pairs = [_pair('a', 'b', _rewrite('datum', 0o620)),
             _pair('b', 'c', lambda c: c.home.chmod('datum', 0o220))]
    run(discover(root), pairs, reporter=Reporter(), evidence=None)
    assert _commits(root)[-1]['root/datum'] == _content(b'new', 0o220)
    if edited:
        _edit(datum, b'fix')
        with pytest.raises(ChangedPathError, match='datum'):
            rollback(discover(root), reporter=Reporter())
        assert (_mode(datum), _bytes(datum)) == (0o220, b'fix')
    else:
        rollback(discover(root), reporter=Reporter())
        assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, 0o220, b'old')


def test_no_verified_content_image_refuses_unforced_undo(tmp_path):
    """Changed behind the tool's back before a later pair moved it: that commit has no verified
    image for the inode the upgrade wrote, so unforced rollback refuses instead of trusting a marker."""
    _owner_modes(tmp_path)
    root, datum, inode = _home(tmp_path)

    def foreign_then_move(c):
        _edit(datum, b'longer')  # not through the tool: a size the recorded image cannot match
        c.home.move('datum', 'renamed')

    run(discover(root), [_pair('a', 'b', _rewrite('datum')), _pair('b', 'c', foreign_then_move)],
        reporter=Reporter(), evidence=None)
    live = root / 'renamed'
    assert _commits(root)[-1]['root/renamed']['kind'] == 'unreadable'
    with pytest.raises(ChangedPathError, match='renamed'):
        rollback(discover(root), reporter=Reporter())
    assert (_mode(live), _bytes(live)) == (0o220, b'longer')
    rollback(discover(root), force=True, reporter=Reporter())
    assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, 0o220, b'old')


def test_written_identity_is_journaled_with_the_operation(tmp_path):
    """The identity is the published inode: the one record the in-place chain keys on too."""
    _owner_modes(tmp_path)
    root, datum, _ = _home(tmp_path)
    run(discover(root), [_pair('a', 'b', _rewrite('datum'))], reporter=Reporter(), evidence=None)
    st = datum.stat()
    assert _identity(root) == [st.st_dev, st.st_ino]
    carried = History(InstallationJournal(root)).written_inodes()
    assert carried == {(st.st_dev, st.st_ino): _content(b'new', 0o220)}


def test_carried_image_needs_the_same_inode_and_size(tmp_path):
    """The reader carries only for the journaled inode; another file or size stays a marker."""
    _owner_modes(tmp_path)
    own, other = tmp_path / 'own', tmp_path / 'other'
    for path in (own, other):
        path.write_bytes(b'abc')
        path.chmod(0o200)

    class NoJournal:
        def append(self, *a):
            raise AssertionError('no grant expected at commit')

    st = own.stat()
    image = {'size': 3, 'sha256': 'a' * 64, 'mode': 0o220}
    read = transaction.ContentGrants(NoJournal(), 'x').reader({}, carried={(st.st_dev, st.st_ino): image})
    assert transaction.stamp(own, unreadable=read) == {'size': 3, 'sha256': 'a' * 64, 'mode': 0o200}
    assert transaction.stamp(other, unreadable=read)['kind'] == 'unreadable'
    read = transaction.ContentGrants(NoJournal(), 'x').reader(
        {}, carried={(st.st_dev, st.st_ino): {**image, 'size': 4}})
    assert transaction.stamp(own, unreadable=read)['kind'] == 'unreadable'
    assert _mode(own) == _mode(other) == 0o200
