"""One invocation owns the lock; a restarted invocation can finish an interrupted chain."""

import os
import shutil
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter, supports

from hermes_upgrade.engine import runner
from hermes_upgrade.engine.api import Hold, Migration, Notice, Owed, ReadOnlyViewError, Step, UpgradeError
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.journal import InstallationJournal
from hermes_upgrade.engine.lock import LockHeldError


def tree(p):
    return {q: (q.stat().st_ino, q.stat().st_mtime_ns, q.read_bytes() if q.is_file() else None)
            for q in (p, *p.rglob('*'))}


def test_prefix(tmp_path, monkeypatch):
    sparse = tmp_path / 'sparse'
    with sparse.open('wb') as f:
        f.write(b'header')
        f.truncate(128 << 20)
    target = tmp_path / 'file'
    target.write_bytes(b'old')
    alias = 'file'
    if supports(tmp_path, 'symlinks'):
        (tmp_path / 'alias').symlink_to('file')
        alias = 'alias'
    reads = []
    original = Path.open

    def counted(path, *args, **kwargs):
        stream = original(path, *args, **kwargs)
        if path == sparse:
            read = stream.read

            def bounded(n=-1):
                assert 0 <= n <= 6
                data = read(n)
                reads.append(len(data))
                return data

            stream.read = bounded
        return stream

    monkeypatch.setattr(Path, 'open', counted)
    with closing(sqlite3.connect(tmp_path / 'db')) as db:
        db.execute('create table t(x)')
    inst = discover(tmp_path)
    with readonly_views(inst) as (h,):
        assert h.read_prefix('sparse', 6) == b'header' and reads == [6]
        assert h.read_prefix('db', 6) == b'SQLite'
        assert h.read_prefix(alias, 2) == b'ol'
        with pytest.raises(ValueError):
            h.read_prefix(alias, -1)
    assert not (tmp_path / '.upgrade').exists()

    def edit(c):
        c.home.write_bytes('file', b'new')
        assert c.home.read_prefix(alias, 8) == b'new'
        db = c.home.store('db')
        db.executescript('pragma user_version=9; begin; insert into t values(3);')
        assert c.home.read_prefix('db', 64)[60:64] == b'\0\0\0\t'
        db.execute('commit')

    m = Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, edit),))
    runner.run(inst, [m], reporter=Reporter(), evidence=None)
    assert not any(r['data'].get('rel') == 'sparse' for r in InstallationJournal(tmp_path).records)


def chain():
    def hold(h):
        with pytest.raises(ReadOnlyViewError):
            h.create('bad')
        return 'broken' if h.exists('damage') else None

    def root(c):
        assert c.held == frozenset({'profile:p'})
        with pytest.raises(ReadOnlyViewError):
            c.homes[1].create('bad')
        with pytest.raises(ReadOnlyViewError):
            c.root.write_bytes('profiles/p/bad', b'bad')
        c.home.write_bytes('result', b'new')
        c.owe('damaged', 'other input')

    def needed(c):
        assert c.home.id not in c.held
        return True

    def notice(h):
        assert h.id != 'profile:p'
        return False

    each = Step('each', 'each', 'each-home', needed, lambda c: c.home.write_bytes(c.target, b'yes'))
    return [Migration('a', 'b', (Step('root', 'root', 'root', needed, root), each),
                      holds=(Hold('first', hold), Hold('second', hold))),
            Migration('b', 'c', (each,), notices=(Notice('n', 'each-home', applies=notice),))]


def test_holds(tmp_path):
    profile = tmp_path / 'profiles/p'
    profile.mkdir(parents=True)
    (profile / 'damage').touch()
    (tmp_path / 'profiles/q').mkdir()
    before = tree(profile)
    inst = discover(tmp_path)
    reporter = Reporter()
    result = runner.run(inst, chain(), reporter=reporter, evidence=None)
    assert tree(profile) == before
    assert (tmp_path / 'profiles/q/c').read_bytes() == b'yes'
    assert result.owed == (Owed('a__b', 'profile:p', 'held', 'first: broken'),
                           Owed('a__b', 'root', 'damaged', 'other input'))
    assert [kw['skipped'] for e, _, kw in reporter.events if e == 'step_finished'].count(True) == 2
    (profile / 'damage').unlink()
    runner.run(inst, [Migration('a', 'b', chain()[0].steps[1:], holds=chain()[0].holds)],
               reporter=Reporter(), evidence=None)
    assert (profile / 'b').exists()


@pytest.mark.parametrize('point', ['held', 'intent', 'between'])
def test_resume_holds(tmp_path, point):
    profile = tmp_path / 'profiles/p'
    profile.mkdir(parents=True)
    (profile / 'damage').touch()
    (tmp_path / 'result').write_bytes(b'old')
    result = subprocess.run([sys.executable, __file__, tmp_path, point], capture_output=True)
    assert result.returncode == 70, result.stderr
    (profile / 'damage').unlink()  # Even a changed predicate cannot release this interrupted run.
    inst = discover(tmp_path)
    recovered = runner.recover(inst, reporter=Reporter())
    if point == 'intent':
        assert recovered.owed[0] == Owed('a__b', 'profile:p', 'held', 'first: broken')
    rest = chain() if point == 'held' else chain()[1:]
    resumed = runner.run(inst, rest, reporter=Reporter(), evidence=None)
    assert not list(profile.iterdir())
    assert [o.message for o in resumed.owed if o.kind == 'held'] == ['first: broken']


def test_root_refusal(tmp_path):
    (tmp_path / 'damage').touch()
    with pytest.raises(UpgradeError, match=r'root.*first.*broken'):
        runner.run(discover(tmp_path), chain(), reporter=Reporter(), evidence=None)
    assert not any(r['type'] == 'STAGED' for r in InstallationJournal(tmp_path).records)


def test_session(tmp_path):
    inst = discover(tmp_path)
    with runner.session(inst, create=False) as read:
        assert not read.status().pending
        with pytest.raises(ReadOnlyViewError):
            read.finalize()
    assert not list(tmp_path.iterdir())
    with runner.session(inst, create=True) as s:
        assert s.recover(reporter=Reporter()) is None
        with pytest.raises(runner.NoBaselineError):
            s.rollback(reporter=Reporter())
        with pytest.raises(LockHeldError), runner.session(inst, create=False):
            pytest.fail('lock lost')
        s.run([Migration('a', 'b')], reporter=Reporter(), evidence=None)
        with pytest.raises(LockHeldError), runner.session(inst, create=True):
            pytest.fail('lock lost')
        s.finalize()
        with pytest.raises(runner.NoBaselineError):
            s.rollback(reporter=Reporter())
    with pytest.raises(RuntimeError):
        s.status()


def test_outcomes(tmp_path, monkeypatch):
    from hermes_upgrade.engine import txn

    def fail(*args, **kwargs):
        raise ValueError('failed')

    inst = discover(tmp_path)
    bad = Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, fail),))
    with runner.session(inst, create=True) as s:
        with pytest.raises(runner.MigrationRolledBackError) as err:
            s.run([bad], reporter=Reporter(), evidence=None)
        assert err.value.migration == 'a__b' and isinstance(err.value.cause, ValueError)
        assert not s.status().pending
        monkeypatch.setattr(txn, 'complete', fail)
        with pytest.raises(runner.RecoveryRequiredError):
            s.run([Migration('a', 'b')], reporter=Reporter(), evidence=None)
        assert s.status().pending


def test_plan(tmp_path):
    root = tmp_path / 'root'
    (root / 'profiles/p').mkdir(parents=True)
    (root / 'profiles/p/damage').touch()
    scratch = tmp_path / 'outside'
    scratch.mkdir()
    with closing(sqlite3.connect(tmp_path / 'seed', autocommit=True)) as db:
        db.executescript('pragma journal_mode=wal; create table t(x); insert into t values(7)')
        for suffix in ('', '-wal'):
            shutil.copyfile(tmp_path / ('seed' + suffix), root / ('db' + suffix))

    class Levels:
        def path_admissible(self, home, path):
            return True

        def later_than(self, home, datum, target):
            return True

    def needed(c):
        assert c.held == {'profile:p'}
        assert c.home.store_reader('db').execute('select x from t').fetchone() == (7,)
        assert list(scratch.iterdir()) and not (root / '.upgrade').exists()
        with pytest.raises(ReadOnlyViewError):
            c.home.create('bad')
        return True

    step = Step('x', 'x', 'each-home', needed, lambda c: pytest.fail('applied'))
    later = Step('later', 'later', 'root', lambda c: pytest.fail('level'), lambda c: None, datum='db')
    migrations = [Migration('a', 'b', holds=chain()[0].holds), Migration('b', 'c', (step, later))]
    before = tree(root)
    with runner.session(discover(root), create=False, probe_dir=scratch) as s:
        first, second = s.plan(migrations, evidence=Levels())
        assert first.held == second.held == {'profile:p'}
        assert [(u.step, u.home, u.needed, u.reason) for u in second.units] == [
            ('x', 'root', True, 'needed'), ('x', 'profile:p', False, 'held'),
            ('later', 'root', False, 'level')]
    assert not list(scratch.iterdir()) and tree(root) == before
    with readonly_views(discover(root), probe_dir=root) as views, pytest.raises(ValueError):
        views[0].store_reader('db')
    assert tree(root) == before


if __name__ == '__main__':
    class Crash(Reporter):
        def migration_committed(self, *args):
            if sys.argv[2] == 'between':
                os._exit(70)

        def step_started(self, *args):
            if sys.argv[2] == 'held':
                os._exit(70)

    if sys.argv[2] == 'intent':
        os.environ['HERMES_UPGRADE_CRASH_IN_OP'] = '0'
    runner.run(discover(Path(sys.argv[1])), chain(), reporter=Crash(), evidence=None)
