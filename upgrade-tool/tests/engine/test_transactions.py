import codecs
import hashlib
import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from driver import ONE, TWO, Reporter, rolled_back, supports

from hermes_upgrade.engine.api import Migration, Owed, Step, VerificationError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.lock import installation_lock
from hermes_upgrade.engine.recovery import ChangedPathError
from hermes_upgrade.engine.runner import finalize, rollback, run, status


@pytest.fixture
def original(tmp_path):
    root = tmp_path / 'fixture'
    (root / 'profiles/z').mkdir(parents=True)
    (root / 'profiles/z/note').write_bytes(b'profile')
    (root / 'note').write_bytes(codecs.BOM_UTF8 + b'old\r\n')
    (root / 'before').write_bytes(b'moved')
    (root / 'gone').write_bytes(b'deleted')
    (root / 'tree/sub').mkdir(parents=True)
    (root / 'tree/sub/leaf').touch()
    if supports(root, 'symlinks'):
        (root / 'real').write_text('target')
        (root / 'alias').symlink_to('real')
    with closing(sqlite3.connect(tmp_path / 'wal', autocommit=True)) as c:
        c.execute('pragma journal_mode=wal')
        c.execute('pragma wal_autocheckpoint=0')
        c.execute('create table t(x)')
        c.execute('insert into t values(42)')
        for suffix in ('', '-wal', '-shm'):
            shutil.copyfile(tmp_path / ('wal' + suffix), root / ('db' + suffix))
    return root


def digest(root):
    files, dirs = {}, set()
    for directory, children, names in root.walk():
        if '.upgrade' in children:
            children.remove('.upgrade')
        dirs.add(directory.relative_to(root).as_posix())
        for n in names:
            p = directory / n
            files[p.relative_to(root).as_posix()] = (hashlib.sha256(p.read_bytes()).hexdigest(),
                                                      p.readlink().as_posix() if p.is_symlink() else None)
    return files, dirs


def invoke(root, cmd='run', *, externals=(), **hooks):
    result = subprocess.run([sys.executable, Path(__file__).with_name('driver.py'), cmd, root, *externals],
                            capture_output=True, text=True, timeout=15,
                            env=os.environ | {'HERMES_UPGRADE_' + k: str(v) for k, v in hooks.items()})
    assert result.returncode == (70 if hooks else 0), (cmd, hooks, result.stderr)


def records(root):
    return Journal(root / '.upgrade/journal.jsonl').records


def test_crash_matrix(original, tmp_path):
    gold = tmp_path / 'gold'
    shutil.copytree(original, gold, symlinks=True)
    pre = digest(gold)
    midpoint = tmp_path / 'midpoint'
    shutil.copytree(original, midpoint, symlinks=True)
    invoke(midpoint, 'one')
    mid = digest(midpoint)
    invoke(gold)
    post = digest(gold)
    assert pre != mid != post
    assert (gold / 'new/sub/file').read_bytes() == b'created'
    assert (gold / 'after').read_bytes() == b'moved'
    assert not any((gold / n).exists() for n in ('before', 'tree', 'gone', 'db-wal', 'db-shm'))
    if (original / 'alias').is_symlink():
        assert (gold / 'alias').is_symlink() and (gold / 'real').read_bytes() == b'linked'
    assert (gold / 'profiles/z/note').read_bytes() == b'two\n'
    with closing(sqlite3.connect((gold / 'db').as_uri() + '?immutable=1', uri=True, autocommit=True)) as db:
        assert db.execute('select * from t order by x').fetchall() == [(42,), (43,)]
    ops, trials = [], []
    migration, intended = 0, False
    for r in records(gold):
        if r['type'] == 'TXN_BEGIN':
            migration += 1
            intended = False
        if r['type'] == 'COMMIT_INTENT':
            intended = True
            ops.append(len(r['data']['operations']))
        trials.append((migration, intended, 'run', {'CRASH_AFTER': r['seq']}))
    for i, count in enumerate(ops, 1):
        trials.extend((i, True, 'one' if i == 1 else 'two', {'CRASH_IN_OP': n}) for n in range(count))
    for index, (migration, intended, cmd, hook) in enumerate(trials):
        root = tmp_path / f'trial{index}'
        shutil.copytree(original, root, symlinks=True)
        if cmd == 'two':
            invoke(root, 'one')
        invoke(root, cmd, **hook)
        invoke(root, 'recover')
        assert digest(root) == (pre, mid, post)[migration - 1 + intended], hook
        invoke(root)
        assert digest(root) == post, hook


@pytest.mark.parametrize('undo', [False, True])
@pytest.mark.parametrize('existing', [False, True])
def test_external_crash_matrix(tmp_path, undo, existing):
    def seed(name):
        trial = tmp_path / name
        home = trial / 'home'
        home.mkdir(parents=True)
        (home / 'note').write_bytes(b'old')
        marker = trial / 'outside' / 'nested' / 'marker'
        if existing:
            marker.parent.mkdir(parents=True)
            marker.write_bytes(b'old')
        return home, marker

    def outside(marker):
        base = marker.parent.parent
        return digest(base) if base.exists() else None

    gold, marker = seed('gold')
    before = digest(gold), outside(marker)
    invoke(gold, 'simple', externals=(marker,))
    after = digest(gold), outside(marker)
    log = records(gold)
    count = len(next(r['data']['operations'] for r in log if r['type'] == 'COMMIT_INTENT'))
    started = False
    committed = False
    cuts = [(True, False, {'CRASH_IN_OP': i}) for i in range(count)]
    for r in log:
        started |= r['type'] == 'COMMIT_INTENT'
        committed |= r['type'] == 'TXN_COMMITTED'
        cuts.append((started, committed, {'CRASH_AFTER': r['seq']}))
    # External op: before opening the sibling, during its write, and after the atomic rename.
    cuts += [(True, False, {'CRASH_EXTERNAL': point}) for point in ('before-temp', 'during-temp', 'renamed')]
    for i, (intended, sealed, cut) in enumerate(cuts):
        home, marker = seed(f'trial-{i}')
        invoke(home, 'simple', externals=(marker,), **cut)
        invoke(home, 'abandon' if undo else 'recover')
        expected = after if sealed or (intended and not undo) else before
        assert (digest(home), outside(marker)) == expected, cut
        if status(discover(home)).committed:
            invoke(home, 'rollback')
            assert (digest(home), outside(marker)) == before, cut


@pytest.mark.parametrize('point', ['before-temp', 'during-temp', 'renamed', 'acknowledged'])
def test_interrupted_external_baseline_rollback(tmp_path, point):
    original = tmp_path / 'home'
    original.mkdir()
    (original / 'note').write_bytes(b'old')
    marker = tmp_path / 'marker'
    marker.write_bytes(b'old')
    before = digest(original)
    invoke(original, 'simple', externals=(marker,))
    assert marker.read_bytes() == b'b'
    hook = ({'CRASH_AFTER': len(records(original)) + 2} if point == 'acknowledged'
            else {'CRASH_EXTERNAL': point})
    invoke(original, 'rollback', **hook)
    invoke(original, 'recover')
    assert marker.read_bytes() == b'old' and digest(original) == before
    assert not list(tmp_path.glob('.hermes-upgrade-*.tmp'))


def test_chain_rollback_after_relocation(original: Path, tmp_path: Path) -> None:
    before = digest(original)
    invoke(original)
    moved = tmp_path / 'new-installation'
    os.replace(original, moved)  # noqa: PTH105
    installation = discover(moved)
    assert status(installation).committed == (('a', 'b'), ('b', 'c'))
    rollback(installation, reporter=Reporter())
    assert digest(moved) == before
    assert not original.exists()


def test_baseline(original):
    pre = digest(original)
    invoke(original)
    assert (original / 'note').read_bytes() == codecs.BOM_UTF8 + b'two\r\n'
    assert len(list((original / '.upgrade').glob('txn-*/backup/root/*/note'))) == 1
    installation = discover(original)
    assert status(installation).committed == (('a', 'b'), ('b', 'c'))
    (original / 'note').write_bytes(b'external')
    (original / 'after').write_bytes(b'changed after MOVE')
    with pytest.raises(ChangedPathError):
        rollback(installation, reporter=Reporter())
    rollback(installation, force=True, reporter=Reporter())
    assert digest(original) == pre
    invoke(original)
    post = digest(original)
    finalize(installation)
    rollback(installation, reporter=Reporter())
    assert digest(original) == post
    assert not list((original / '.upgrade').glob('txn-*'))


def test_interrupt_undo(original):
    pre = digest(original)
    invoke(original)
    invoke(original, 'rollback', CRASH_AFTER=len(records(original)) + 4)
    invoke(original, 'recover')
    assert digest(original) == pre


def test_abandon_partial(original):
    pre = digest(original)
    invoke(original, CRASH_IN_OP=3)
    invoke(original, 'abandon')
    assert digest(original) == pre


@pytest.mark.parametrize('which', ['apply', 'verify', 'json', 'yaml', 'foreign-key'])
def test_failure(original, which):
    pre = digest(original)

    def fail(c):
        raise VerificationError('failure')

    def apply(c):
        c.home.write_text('invalid.json', '{' if which == 'json' else '{}')
        if which == 'yaml':
            c.home.write_text('broken.yml', 'key: [')
        if which == 'foreign-key':
            db = c.home.store('new.db')
            db.executescript('create table parent(id integer primary key); '
                             'create table child(id references parent); insert into child values(1)')
        if which == 'apply':
            fail(c)

    step = Step('bad', 'bad', 'root', lambda c: True, apply, fail if which == 'verify' else None)
    with rolled_back(VerificationError):
        run(discover(original), [Migration('a', 'b', (step,))], reporter=Reporter(), evidence=None)
    assert digest(original) == pre
    assert records(original)[-1]['type'] == 'TXN_ROLLED_BACK'
    assert not list((original / '.upgrade').glob('txn-*'))


def test_empty_overlay_parent(original):
    def apply(c):
        c.home.create('parent/child')
        c.home.remove('parent/child')
        assert c.home.is_dir('parent')
        assert list(c.home.iterdir('parent')) == []

    migration = Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),))
    installation = discover(original)
    run(installation, [migration], reporter=Reporter(), evidence=None)
    assert (original / 'parent').is_dir()
    rollback(installation, reporter=Reporter())
    assert not (original / 'parent').exists()


def test_lock(original):
    with installation_lock(original):
        invoke(original, 'lock')


def test_events(original):
    (original / 'profiles/z/note').write_bytes(b'two\n')
    reporter = Reporter()
    result = run(discover(original), [ONE, TWO, Migration('c', 'd')], reporter=reporter, evidence=None)
    owed = (Owed('a__b', 'root', 'toy', 'later'),)
    assert result.owed == owed
    expected = [
        ('run_started', (3, 'a', 'd')), ('migration_started', (1, 3, 'a', 'b', 1)),
        ('step_started', (1, 1, 'one', 'root')), ('step_progress', (1, 1)),
        ('step_finished', (1, 1), {'skipped': False}),
        ('committing', (8 + int((original / 'alias').is_symlink()),)),
        ('migration_committed', (1, 3)), ('migration_started', (2, 3, 'b', 'c', 2)),
        ('step_started', (1, 2, 'two', 'root')), ('step_finished', (1, 2), {'skipped': False}),
        ('step_started', (2, 2, 'two', 'profile:z')), ('step_finished', (2, 2), {'skipped': True}),
        ('committing', (1,)), ('migration_committed', (2, 3)), ('migration_started', (3, 3, 'c', 'd', 0)),
        ('committing', (0,)), ('migration_committed', (3, 3)), ('run_finished', (3, 3, owed))]
    assert reporter.events == [(e[0], e[1], e[2] if len(e) > 2 else {}) for e in expected]
