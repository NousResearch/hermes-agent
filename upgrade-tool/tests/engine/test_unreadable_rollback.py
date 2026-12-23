"""Review EG2-04: a file the upgrade wrote without owner read is compared by content.

An ``unreadable`` size marker is no proof of unchanged content. The intent and the commit record
the hash of the bytes the tool wrote, taken while the stage was still readable; the published
file keeps the requested mode (here 0220). Unforced rollback and recovery compare the live file
with that hash under the journaled temporary owner-read grant (``txn.ContentGrants``), which is
restored afterwards and, when interrupted, by the next recovery. When no grant can be made the
unforced undo is refused; ``--force`` still works.
"""

import hashlib
import json
import os
import stat
import subprocess
import sys

import pytest
from driver import Reporter, require

from hermes_upgrade.engine import txn as transaction
from hermes_upgrade.engine.api import Migration, Step, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.runner import recover, rollback, run


def _owner_modes(root):
    require(root, 'modes')
    if os.name == 'nt' or os.geteuid() == 0:
        pytest.skip('owner read checks need a non-root POSIX user')


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def _journal(root):
    return [json.loads(line) for line in (root / '.upgrade/journal.jsonl').read_text().splitlines()]


def _types(root):
    return [r['type'] for r in _journal(root)]


def _bytes(path):
    mode = _mode(path)
    path.chmod(mode | stat.S_IRUSR)
    try:
        return path.read_bytes()
    finally:
        path.chmod(mode)


def _edit(path, data):
    """A later ordinary edit through the write bit (0220 allows it), keeping the inode."""
    with path.open('r+b' if os.access(path, os.R_OK) else 'wb') as f:
        f.write(data)
        f.truncate()


def _verify_grants(root):
    log = _journal(root)
    granted = [(r['data']['path'], r['data']['change']['before'], r['data']['change']['after'])
               for r in log if r['type'] == 'READ_GRANT' and r['data'].get('verify')]
    restored = [r['data']['path'] for r in log if r['type'] == 'READ_GRANT_RESTORED']
    return granted, restored


def _home(tmp_path, name='home'):
    root = tmp_path / name
    root.mkdir()
    datum = root / 'datum'
    datum.write_bytes(b'old')
    datum.chmod(0o220)
    return root, datum, datum.stat().st_ino


def _apply(final):
    def apply(c):
        c.home.chmod('datum', 0o620)
        assert c.home.read_bytes('datum') == b'old'
        c.home.chmod('datum', final)
        c.home.write_bytes('datum', b'new')
        c.home.write_bytes('peer', b'written')
    return apply


def _migrate(root, final):
    run(discover(root), (Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, _apply(final)),)),),
        reporter=Reporter(), evidence=None)


def _recorded(root):
    log = _journal(root)
    (intent,) = (op['image'] for r in log if r['type'] == 'COMMIT_INTENT'
                 for op in r['data']['operations'] if op['kind'] == 'REPLACE' and op['path'] == 'root/datum')
    (committed,) = (r['data']['written']['root/datum'] for r in log if r['type'] == 'TXN_COMMITTED')
    return intent, committed


_CASES = {
    # name: (requested final mode, later edit, rollback outcome)
    'unedited-0220': (0o220, None, 'rolled back'),
    'same-length-edit-0220': (0o220, b'fix', 'refused'),
    'longer-edit-0220': (0o220, b'longer', 'refused'),
    'readable-control-0620': (0o620, b'fix', 'refused'),
}


@pytest.mark.parametrize('case', sorted(_CASES))
def test_rollback_compares_the_written_content(tmp_path, case):
    _owner_modes(tmp_path)
    final, later, outcome = _CASES[case]
    root, datum, inode = _home(tmp_path)
    _migrate(root, final)
    assert _mode(datum) == final  # the requested mode is published (EG2-01)
    content = {'size': 3, 'sha256': hashlib.sha256(b'new').hexdigest(), 'mode': final}
    assert _recorded(root) == (content, content)  # a content hash, never the unreadable marker
    if later is not None:
        _edit(datum, later)
    assert _mode(datum) == final
    if outcome == 'rolled back':
        rollback(discover(root), reporter=Reporter())
        assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, 0o220, b'old')
        assert not (root / 'peer').exists()
    else:
        with pytest.raises(ChangedPathError, match='datum'):
            rollback(discover(root), reporter=Reporter())
        # The later edit and every mode survive; nothing was undone.
        assert (_mode(datum), _bytes(datum)) == (final, later)
        assert (root / 'peer').read_bytes() == b'written'
        assert 'UNDO_INTENT' not in _types(root)
        # --force still discards the later change.
        rollback(discover(root), force=True, reporter=Reporter())
        assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, 0o220, b'old')
    granted, restored = _verify_grants(root)
    if final == 0o220 and later != b'longer':
        # Compared under one journaled grant, restored right afterwards.
        assert granted == [('root/datum', 0o220, 0o620)] and restored == ['root/datum']
    else:
        # A readable file needs no grant; a different size already differs.
        assert granted == [] and restored == []
    if outcome == 'refused':
        assert _types(root).count('ROLLBACK_CHECK') == _types(root).count('ROLLBACK_CHECK_DONE')


@pytest.mark.parametrize('later', [None, b'fix'], ids=['unedited', 'same-length-edit'])
@pytest.mark.parametrize('directory', [0o300, 0o700], ids=['sealed-0300', 'open-0700'])
def test_rewrite_inside_a_directory_the_step_seals(tmp_path, directory, later):
    """The sealed subtree image uses the written content too; the grant works inside the open seal."""
    _owner_modes(tmp_path)
    root = tmp_path / 'home'
    (root / 'd').mkdir(parents=True)
    datum = root / 'd' / 'datum'
    datum.write_bytes(b'old')
    datum.chmod(0o220)
    inode = datum.stat().st_ino

    def apply(c):
        c.home.chmod('d/datum', 0o620)
        assert c.home.read_bytes('d/datum') == b'old'
        c.home.chmod('d/datum', 0o220)
        c.home.write_bytes('d/datum', b'new')
        c.home.chmod('d', directory)

    run(discover(root), (Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),)),),
        reporter=Reporter(), evidence=None)
    assert _mode(root / 'd') == directory
    (root / 'd').chmod(0o700)
    assert (_mode(datum), _bytes(datum)) == (0o220, b'new')
    if later is not None:
        _edit(datum, later)
    (root / 'd').chmod(directory)
    if later is None:
        rollback(discover(root), reporter=Reporter())
        assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, 0o220, b'old')
    else:
        with pytest.raises(ChangedPathError):
            rollback(discover(root), reporter=Reporter())
        assert _mode(root / 'd') == directory
        (root / 'd').chmod(0o700)
        assert (_mode(datum), _bytes(datum)) == (0o220, later)


def test_rollback_refuses_when_no_grant_can_be_made(tmp_path, monkeypatch):
    """A read-only filesystem: the content cannot be compared, so the unforced undo is refused."""
    _owner_modes(tmp_path)
    root, datum, inode = _home(tmp_path)
    _migrate(root, 0o220)
    statvfs = os.statvfs

    class ReadOnly:
        def __init__(self, real):
            self.real = real

        def __getattr__(self, name):
            return os.ST_RDONLY | self.real.f_flag if name == 'f_flag' else getattr(self.real, name)

    monkeypatch.setattr(os, 'statvfs', lambda p: ReadOnly(statvfs(p)) if str(p) == str(datum) else statvfs(p))
    refusal = r'cannot verify .*datum.*without owner read.*read-only.*--force'
    with pytest.raises(ChangedPathError, match=refusal):
        rollback(discover(root), reporter=Reporter())
    assert (_mode(datum), _bytes(datum)) == (0o220, b'new')
    assert _verify_grants(root) == ([], [])
    monkeypatch.undo()
    rollback(discover(root), force=True, reporter=Reporter())
    assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, 0o220, b'old')


_ROLLBACK_CHILD = '''
import os
import stat
import sys
from pathlib import Path
from hermes_upgrade.engine import txn
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import rollback

class Quiet:
    def __getattr__(self, _):
        return lambda *a, **k: None

datum = Path(sys.argv[1]) / 'datum'
if sys.argv[2] == 'kill-in-grant':
    real = txn.sha256_file
    def hashed(path):
        if path == datum and stat.S_IMODE(datum.stat().st_mode) & stat.S_IRUSR:
            os._exit(70)  # killed while the temporary owner read is applied
        return real(path)
    txn.sha256_file = hashed
rollback(discover(Path(sys.argv[1])), reporter=Quiet())
'''


def _interrupted_rollback(root, cut, env=None):
    child = subprocess.run([sys.executable, '-c', _ROLLBACK_CHILD, str(root), cut],
                           env={**os.environ, **(env or {})}, timeout=60, check=False)
    assert child.returncode == 70, cut


@pytest.mark.parametrize('later', [None, b'fix'], ids=['unedited', 'same-length-edit'])
def test_rollback_retried_after_an_interrupted_verification_grant(tmp_path, later):
    """A plain retry recovers the grant first, then compares again."""
    _owner_modes(tmp_path)
    root, datum, inode = _home(tmp_path)
    _migrate(root, 0o220)
    if later is not None:
        _edit(datum, later)
    _interrupted_rollback(root, 'kill-in-grant')
    assert _mode(datum) == 0o620
    if later is None:
        rollback(discover(root), reporter=Reporter())
        assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, 0o220, b'old')
    else:
        with pytest.raises(ChangedPathError):
            rollback(discover(root), reporter=Reporter())
        assert (_mode(datum), _bytes(datum)) == (0o220, later)
    granted, restored = _verify_grants(root)
    assert len(granted) == 2 and sorted(restored) == ['root/datum'] * 2


@pytest.mark.parametrize('later', [None, b'fix'], ids=['unedited', 'same-length-edit'])
def test_rollback_interrupted_during_the_verification_grant(tmp_path, later):
    _owner_modes(tmp_path)
    root, datum, inode = _home(tmp_path)
    _migrate(root, 0o220)
    if later is not None:
        _edit(datum, later)
    _interrupted_rollback(root, 'kill-in-grant')
    # Killed with the grant applied: journaled, the live mode still has the temporary owner read.
    assert _mode(datum) == 0o620
    assert _verify_grants(root) == ([('root/datum', 0o220, 0o620)], [])
    assert _types(root)[-2:] == ['ROLLBACK_CHECK', 'READ_GRANT']
    recover(discover(root), reporter=Reporter())
    # Recovery restored the requested mode and closed the check; nothing was undone.
    assert (_mode(datum), _bytes(datum)) == (0o220, later or b'new')
    assert _types(root)[-2:] == ['READ_GRANT_RESTORED', 'ROLLBACK_CHECK_DONE']
    assert (root / 'peer').exists()
    if later is None:
        rollback(discover(root), reporter=Reporter())
        assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, 0o220, b'old')
    else:
        with pytest.raises(ChangedPathError):
            rollback(discover(root), reporter=Reporter())
        assert (_mode(datum), _bytes(datum)) == (0o220, later)


def test_rollback_crash_after_every_verification_record(tmp_path):
    """Crash after ROLLBACK_CHECK, READ_GRANT and READ_GRANT_RESTORED; recovery ends at 0220."""
    _owner_modes(tmp_path)
    gold, _, _ = _home(tmp_path, 'gold')
    _migrate(gold, 0o220)
    start = len(_journal(gold))
    rollback(discover(gold), reporter=Reporter())
    names = [r['type'] for r in _journal(gold)[start:]]
    assert names[:3] == ['ROLLBACK_CHECK', 'READ_GRANT', 'READ_GRANT_RESTORED']
    for offset in range(3):
        root, datum, inode = _home(tmp_path, f'cut-{offset}')
        _migrate(root, 0o220)
        seq = _journal(root)[-1]['seq'] + 1 + offset
        _interrupted_rollback(root, 'crash-after', {'HERMES_UPGRADE_CRASH_AFTER': str(seq)})
        recover(discover(root), reporter=Reporter())
        assert (_mode(datum), _bytes(datum)) == (0o220, b'new'), offset
        rollback(discover(root), reporter=Reporter())
        assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, 0o220, b'old'), offset


_COMMIT_CHILD = '''
import sys
from pathlib import Path
from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run

class Quiet:
    def __getattr__(self, _):
        return lambda *a, **k: None

def apply(c):
    c.home.chmod('datum', 0o620)
    assert c.home.read_bytes('datum') == b'old'
    c.home.chmod('datum', 0o220)
    c.home.write_bytes('datum', b'new')
    c.home.write_bytes('peer', b'written')

run(discover(Path(sys.argv[1])), (Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),)),),
    reporter=Quiet(), evidence=None)
'''


def _interrupted_commit(tmp_path, name, op):
    root, datum, inode = _home(tmp_path, name)
    child = subprocess.run([sys.executable, '-c', _COMMIT_CHILD, str(root)], timeout=60, check=False,
                           env={**os.environ, 'HERMES_UPGRADE_CRASH_IN_OP': str(op)})
    assert child.returncode == 70
    return root, datum, inode


def _op_index(root, kind, path):
    (intent,) = (r for r in _journal(root) if r['type'] == 'COMMIT_INTENT')
    return next(i for i, op in enumerate(intent['data']['operations'])
                if op['kind'] == kind and op['path'] == path)


@pytest.mark.parametrize('edited', [False, True], ids=['unedited', 'same-length-edit'])
def test_recovery_compares_the_written_content(tmp_path, edited):
    """Recovery replays the commit: the stage and the installed file are compared under a grant."""
    _owner_modes(tmp_path)
    gold, _, _ = _home(tmp_path, 'gold')
    _migrate(gold, 0o220)
    replace = _op_index(gold, 'REPLACE', 'root/datum')
    create = _op_index(gold, 'CREATE', 'root/peer')
    assert replace < create
    # (a) Killed after the backup rename: the 0220 stage is still to be published.
    root, datum, inode = _interrupted_commit(tmp_path, 'stage', replace)
    (stage,) = (root / '.upgrade').rglob('stage/**/datum')  # the only staged file
    assert not datum.exists() and _mode(stage) == 0o220
    if edited:
        _edit(stage, b'fix')
        with pytest.raises(UpgradeError, match='staged content changed'):
            recover(discover(root), reporter=Reporter())
        assert (_mode(stage), _bytes(stage)) == (0o220, b'fix')
        recover(discover(root), rollback=True, reporter=Reporter())
        assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, 0o220, b'old')
    else:
        recover(discover(root), reporter=Reporter())
        assert (_mode(datum), _bytes(datum)) == (0o220, b'new')
        content = {'size': 3, 'sha256': hashlib.sha256(b'new').hexdigest(), 'mode': 0o220}
        assert _recorded(root) == (content, content)
        _edit(datum, b'fix')
        with pytest.raises(ChangedPathError):
            rollback(discover(root), reporter=Reporter())
        assert _bytes(datum) == b'fix'
    # (b) Killed after the datum was published: recovery compares the installed 0220 file.
    root, datum, inode = _interrupted_commit(tmp_path, 'installed', create)
    assert _mode(datum) == 0o220
    if edited:
        _edit(datum, b'fix')
        with pytest.raises(UpgradeError, match='installed commit image changed'):
            recover(discover(root), reporter=Reporter())
        assert (_mode(datum), _bytes(datum)) == (0o220, b'fix')
    else:
        recover(discover(root), reporter=Reporter())
        rollback(discover(root), reporter=Reporter())
        assert (datum.stat().st_ino, _mode(datum), _bytes(datum)) == (inode, 0o220, b'old')
    granted, restored = _verify_grants(root)
    assert granted and len(granted) == len(restored)


def test_grant_reader_leaves_markers_for_files_the_tool_did_not_write(tmp_path):
    """Only a recorded content image without owner read is granted; anything else stays a marker."""
    _owner_modes(tmp_path)
    other = tmp_path / 'other'
    other.write_bytes(b'abc')
    other.chmod(0o220)

    class NoJournal:
        def append(self, *a):
            raise AssertionError('no grant expected')

    read = transaction.ContentGrants(NoJournal(), 'x').reader(
        {other: {'size': 3, 'sha256': 'a' * 64, 'mode': 0o620}})
    assert transaction.stamp(other, unreadable=read)['kind'] == 'unreadable'
    read = transaction.ContentGrants(NoJournal(), 'x').reader(
        {other: {'size': 4, 'sha256': 'a' * 64, 'mode': 0o220}})
    assert transaction.stamp(other, unreadable=read)['kind'] == 'unreadable'
    assert _mode(other) == 0o220
