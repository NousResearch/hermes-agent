"""The release's owner-read repair is journaled, applied and read in the pair (review EG2, owner ruling A).

The release adds owner read and write to a store member and then reads the header, probes
and copies it (v1.0.2:sqlite_support.py:999-1018). A pending ``home.chmod`` that grants owner
read to an owned original without it does the same inside the transaction: a ``READ_GRANT``
record is durable before the live original changes, the step reads the repaired original,
a transaction without COMMIT_INTENT restores the original mode, and every undo does too.
"""

import json
import os
import sqlite3
import stat
import subprocess
import sys
from contextlib import closing

import pytest
from driver import Reporter, require

from hermes_upgrade.engine.api import Migration, Notice, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, rollback, run

WAL_MAGIC = (b'\x37\x7f\x06\x82', b'\x37\x7f\x06\x83')


def _rows(db):
    return [r[0] for r in db.execute('select x from t order by x')]


ENTRIES = {
    'store': lambda h, subject: _rows(h.store('db')),
    'store_reader': lambda h, subject: _rows(h.store_reader('db')),
    'read_prefix': lambda h, subject: h.read_prefix(subject, 20),
    'copy_store': lambda h, subject: h.copy_store('db', 'copy.db'),
}


def _owner_modes(root):
    require(root, 'modes')
    if os.name == 'nt' or os.geteuid() == 0:
        pytest.skip('owner read checks need a non-root POSIX user')


def _family(root, member):
    """Rows 17 (main) and, for a WAL subject, 19 kept only in committed WAL frames."""
    main = root / 'db'
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        db.execute('create table t(x)')
        db.execute('insert into t values (17)')
        if member == 'db-wal':
            db.execute('pragma journal_mode=wal')
            db.execute('pragma wal_autocheckpoint=0')
            db.execute('insert into t values (19)')
        images = {p.name: p.read_bytes() for p in root.glob('db*')}
    for name, data in images.items():
        (root / name).write_bytes(data)
    if member == 'db-wal':
        assert (root / 'db-wal').stat().st_size
    return images


def _identity(root):
    return {p.name: (p.stat().st_ino, p.stat().st_mtime_ns, stat.S_IMODE(p.stat().st_mode))
            for p in sorted(root.glob('db*'))}


def _mode(path):
    return stat.S_IMODE(path.stat().st_mode)


def _contents(root):
    """Read the family as the owner after the fact (the test may restore owner read)."""
    for p in root.glob('db*'):
        p.chmod(_mode(p) | stat.S_IRUSR)
    return {p.name: p.read_bytes() for p in root.glob('db*')}


def _journal(root):
    return [json.loads(line) for line in (root / '.upgrade/journal.jsonl').read_text().splitlines()]


def _grants(root):
    return [(r['data']['path'], r['data']['change']['before'], r['data']['change']['after'])
            for r in _journal(root) if r['type'] == 'READ_GRANT']


def _migrate(root, apply):
    return run(discover(root), (Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),)),),
               reporter=Reporter(), evidence=None)


def _published_rows(root):
    copy = root.parent / (root.name + '-read')
    copy.mkdir()
    for p in root.glob('db*'):
        (copy / p.name).write_bytes(p.read_bytes())
    with closing(sqlite3.connect(copy / 'db', autocommit=True)) as db:
        return _rows(db)


@pytest.mark.parametrize('entry', sorted(ENTRIES))
@pytest.mark.parametrize('subject', ['db', 'db-wal'])
def test_pending_owner_read_grant_is_journaled_applied_and_read(tmp_path, subject, entry):
    _owner_modes(tmp_path)
    root = tmp_path / 'home'
    root.mkdir()
    images = _family(root, subject)
    (root / subject).chmod(0o220)
    before = _identity(root)
    seen = []

    def apply(c):
        c.home.chmod(subject, 0o620)
        # Staging the chmod changes nothing live and journals nothing yet.
        assert _mode(root / subject) == 0o220 and not _grants(root)
        seen.append(ENTRIES[entry](c.home, subject))
        # The first read journaled the grant, then repaired the live original.
        assert _grants(root) == [(f'root/{subject}', 0o220, 0o620)]
        assert _mode(root / subject) == 0o620
        c.home.write_bytes('peer', b'written')

    _migrate(root, apply)
    expected = [17, 19] if subject == 'db-wal' else [17]
    if entry in ('store', 'store_reader'):
        assert seen == [expected]
    elif entry == 'read_prefix':
        assert seen[0].startswith(b'SQLite format 3\x00') or seen[0][:4] in WAL_MAGIC
    log = _journal(root)
    types = [r['type'] for r in log]
    assert types.index('READ_GRANT') < types.index('COMMIT_INTENT')
    (first,) = (op for op in log[types.index('COMMIT_INTENT')]['data']['operations'] if op.get('read_grant'))
    assert first['kind'] == 'CHMOD' and first['change']['before'] == 0o220
    assert (root / 'peer').read_bytes() == b'written'
    assert _published_rows(root) == expected
    if entry == 'copy_store':
        assert (root / 'copy.db').exists()
    if (root / subject).exists():
        assert _mode(root / subject) == 0o620
    rollback(discover(root), reporter=Reporter())
    assert _identity(root) == before and not (root / 'peer').exists() and not (root / 'copy.db').exists()
    assert _contents(root) == images


@pytest.mark.parametrize(('final', 'expected'), [(0o220, 0o220), (0o600, 0o600)],
                         ids=['chmod-withdrawn', 'chmod-changed'])
def test_live_original_after_grant_gets_the_steps_final_mode(tmp_path, final, expected):
    """Only read, never rewritten: the live original keeps its inode and ends at the step's mode."""
    _owner_modes(tmp_path)
    images = _family(tmp_path, 'db')
    (tmp_path / 'db').chmod(0o220)
    before = _identity(tmp_path)

    def apply(c):
        c.home.chmod('db', 0o620)
        assert c.home.read_prefix('db', 16) == b'SQLite format 3\x00'
        c.home.chmod('db', final)
        assert c.home.info('db').mode == final
        c.home.write_bytes('peer', b'written')

    _migrate(tmp_path, apply)
    after = _identity(tmp_path)
    assert after['db'][:2] == before['db'][:2] and after['db'][2] == expected
    rollback(discover(tmp_path), reporter=Reporter())
    assert _identity(tmp_path) == before and not (tmp_path / 'peer').exists()
    assert _contents(tmp_path) == images


@pytest.mark.parametrize('subject', ['db', 'db-wal'])
def test_failed_pair_restores_the_granted_mode(tmp_path, subject):
    _owner_modes(tmp_path)
    images = _family(tmp_path, subject)
    (tmp_path / subject).chmod(0o220)
    before = _identity(tmp_path)

    def apply(c):
        c.home.chmod(subject, 0o620)
        c.home.store('db').execute('insert into t values (23)')
        assert _mode(tmp_path / subject) == 0o620
        raise RuntimeError('step failed after the grant')

    with pytest.raises(MigrationRolledBackError):
        _migrate(tmp_path, apply)
    types = [r['type'] for r in _journal(tmp_path)]
    assert 'READ_GRANT' in types and 'COMMIT_INTENT' not in types and types[-1] == 'TXN_ROLLED_BACK'
    assert _identity(tmp_path) == before
    assert _contents(tmp_path) == images


# A companion chmod must keep owner read and write (View.chmod), so only the main can
# receive a grant without owner read.
@pytest.mark.parametrize(('subject', 'grant'), [('db', None), ('db', 0o260), ('db-wal', None)],
                         ids=['main-no-chmod', 'main-chmod-without-read', 'wal-no-chmod'])
def test_denied_read_without_grant_is_not_projected(tmp_path, subject, grant):
    """A genuinely denied opener is never treated as readable and changes no live mode."""
    _owner_modes(tmp_path)
    images = _family(tmp_path, subject)
    (tmp_path / subject).chmod(0o220)
    before = _identity(tmp_path)
    failures = []

    def apply(c):
        if grant is not None:
            c.home.chmod(subject, grant)
        try:
            c.home.store('db')
        except (OSError, sqlite3.Error) as exc:
            failures.append(('denied', type(exc).__name__))
        else:
            failures.append(('admitted', None))

    _migrate(tmp_path, apply)
    assert len(failures) == 1 and failures[0][0] == 'denied'
    assert not _grants(tmp_path)
    assert {k: v[:2] for k, v in _identity(tmp_path).items()} == {k: v[:2] for k, v in before.items()}
    assert _contents(tmp_path) == images


_CHILD = '''
import sys
from pathlib import Path
from hermes_upgrade.engine.api import Migration, Notice, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run

class Quiet:
    def __getattr__(self, _):
        return lambda *a, **k: None

subjects = sys.argv[2].split(',')

def apply(c):
    for subject in subjects:
        c.home.chmod(subject, 0o620)
    db = c.home.store('db')
    rows = [r[0] for r in db.execute('select x from t order by x')]
    assert rows == ([17, 19] if 'db-wal' in subjects else [17])
    db.execute('insert into t values (23)')
    c.home.write_bytes('peer', b'written')

run(discover(Path(sys.argv[1])), (Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),)),),
    reporter=Quiet(), evidence=None)
'''


@pytest.mark.parametrize('subject', ['db', 'db-wal', 'db,db-wal'])
def test_grant_recovers_back_before_intent_and_forward_or_back_after(tmp_path, subject):
    """Crash after every journal record from the grant through the intent, and in every commit op."""
    _owner_modes(tmp_path)
    subjects = subject.split(',')
    wal = 'db-wal' in subjects
    gold = tmp_path / 'gold'
    gold.mkdir()
    _family(gold, 'db-wal' if wal else 'db')
    for name in subjects:
        (gold / name).chmod(0o220)
    subprocess.run([sys.executable, '-c', _CHILD, str(gold), subject], check=True, timeout=60)
    log = _journal(gold)
    grant = next(r['seq'] for r in log if r['type'] == 'READ_GRANT')
    intent = next(r for r in log if r['type'] == 'COMMIT_INTENT')
    cuts = [('HERMES_UPGRADE_CRASH_AFTER', seq) for seq in range(grant, intent['seq'] + 1)]
    cuts += [('HERMES_UPGRADE_CRASH_IN_OP', i) for i in range(len(intent['data']['operations']))]
    assert len(_grants(gold)) == len(subjects)
    expected = [17, 19, 23] if wal else [17, 23]
    for i, (variable, value) in enumerate(cuts):
        committed = variable == 'HERMES_UPGRADE_CRASH_IN_OP' or value == intent['seq']
        for undo in (False, True):
            root = tmp_path / f'cut-{i}-{undo}'
            root.mkdir()
            images = _family(root, 'db-wal' if wal else 'db')
            for name in subjects:
                (root / name).chmod(0o220)
            before = _identity(root)
            child = subprocess.run([sys.executable, '-c', _CHILD, str(root), subject],
                                   env={**os.environ, variable: str(value)}, timeout=60)
            assert child.returncode == 70, (variable, value)
            if value == grant and variable == 'HERMES_UPGRADE_CRASH_AFTER':
                # The record is durable before the live original changes.
                assert _mode(root / subjects[0]) == 0o220 and _grants(root)
            recover(discover(root), rollback=undo, reporter=Reporter())
            if committed and not undo:
                assert (root / 'peer').read_bytes() == b'written', (variable, value)
                assert _mode(root / 'db') == (0o620 if 'db' in subjects else before['db'][2])
                assert _published_rows(root) == expected
                rollback(discover(root), reporter=Reporter())
            assert _identity(root) == before and not (root / 'peer').exists(), (variable, value, undo)
            assert _contents(root) == images


# Review EG2-01: the stage of a granted original carries only temporarily the access the engine
# needs to copy and verify it. A replacement commits in the requested mode, which is the pre-grant
# mode when the step withdrew its chmod.
_REWRITES = {
    'withdrawn': ([('chmod', 0o620), ('read',), ('chmod', 0o220), ('write', b'replacement')], 0o220),
    'withdrawn-unchanged': ([('chmod', 0o620), ('read',), ('chmod', 0o220), ('write', b'original')], 0o220),
    'withdrawn-after-write': ([('chmod', 0o620), ('read',), ('write', b'replacement'), ('chmod', 0o220)],
                              0o220),
    'changed-without-read': ([('chmod', 0o620), ('read',), ('chmod', 0o200), ('write', b'replacement')],
                             0o200),
    'changed': ([('chmod', 0o620), ('read',), ('chmod', 0o600), ('write', b'replacement')], 0o600),
    'kept': ([('chmod', 0o620), ('read',), ('write', b'replacement')], 0o620),
}


def _rewrite(c, actions):
    """Run the actions; the step always sees the requested mode, never the temporary access."""
    requested = None
    for action, *arg in actions:
        if action == 'chmod':
            c.home.chmod('datum', arg[0])
            requested = arg[0]
        elif action == 'read':
            assert c.home.read_bytes('datum') == b'original'
        else:
            c.home.write_bytes('datum', arg[0])
        assert c.home.info('datum').mode == requested, action


def _readable_bytes(path):
    mode = _mode(path)
    path.chmod(mode | stat.S_IRUSR)
    try:
        return path.read_bytes()
    finally:
        path.chmod(mode)


@pytest.mark.parametrize('case', sorted(_REWRITES))
def test_rewritten_original_commits_in_the_requested_mode(tmp_path, case):
    _owner_modes(tmp_path)
    root = tmp_path / 'home'
    root.mkdir()
    datum = root / 'datum'
    datum.write_bytes(b'original')
    datum.chmod(0o220)
    inode = datum.stat().st_ino
    actions, expected = _REWRITES[case]
    data = [arg[0] for action, *arg in actions if action == 'write'][-1]

    _migrate(root, lambda c: _rewrite(c, actions))
    assert _mode(datum) == expected
    assert _readable_bytes(datum) == data
    assert _grants(root) == [('root/datum', 0o220, 0o620)]
    if data == b'original':
        assert datum.stat().st_ino == inode  # unchanged bytes and mode: the original stays live
    rollback(discover(root), reporter=Reporter())
    assert _mode(datum) == 0o220 and datum.stat().st_ino == inode
    assert _readable_bytes(datum) == b'original'


_REWRITE_CHILD = '''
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
    assert c.home.read_bytes('datum') == b'original'
    c.home.chmod('datum', int(sys.argv[2], 8))
    c.home.write_bytes('datum', b'replacement')
    c.home.write_bytes('peer', b'written')

run(discover(Path(sys.argv[1])), (Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),)),),
    reporter=Quiet(), evidence=None)
'''


@pytest.mark.parametrize('final', ['220', '200'])
def test_rewritten_original_recovers_in_the_requested_mode(tmp_path, final):
    """Crash at every record from the grant through the intent and in every op; recover both ways."""
    _owner_modes(tmp_path)

    def home(name):
        root = tmp_path / name
        root.mkdir()
        (root / 'datum').write_bytes(b'original')
        (root / 'datum').chmod(0o220)
        return root, (root / 'datum').stat().st_ino

    gold, _ = home('gold')
    subprocess.run([sys.executable, '-c', _REWRITE_CHILD, str(gold), final], check=True, timeout=60)
    assert _mode(gold / 'datum') == int(final, 8)
    log = _journal(gold)
    grant = next(r['seq'] for r in log if r['type'] == 'READ_GRANT')
    intent = next(r for r in log if r['type'] == 'COMMIT_INTENT')
    cuts = [('HERMES_UPGRADE_CRASH_AFTER', seq) for seq in range(grant, intent['seq'] + 1)]
    cuts += [('HERMES_UPGRADE_CRASH_IN_OP', i) for i in range(len(intent['data']['operations']))]
    for i, (variable, value) in enumerate(cuts):
        committed = variable == 'HERMES_UPGRADE_CRASH_IN_OP' or value == intent['seq']
        for undo in (False, True):
            root, inode = home(f'cut-{i}-{undo}')
            child = subprocess.run([sys.executable, '-c', _REWRITE_CHILD, str(root), final],
                                   env={**os.environ, variable: str(value)}, timeout=60)
            assert child.returncode == 70, (variable, value)
            recover(discover(root), rollback=undo, reporter=Reporter())
            if committed and not undo:
                assert _mode(root / 'datum') == int(final, 8), (variable, value)
                assert _readable_bytes(root / 'datum') == b'replacement'
                assert (root / 'peer').read_bytes() == b'written'
                rollback(discover(root), reporter=Reporter())
            datum = root / 'datum'
            assert (_mode(datum), datum.stat().st_ino) == (0o220, inode), (variable, value, undo)
            assert _readable_bytes(datum) == b'original' and not (root / 'peer').exists()


# Review EG2-02: only the write phase initiates a grant. Read-only views (step predicates and
# notice evaluation) read what is live: a grant already applied is usable, none is started.
_READERS = {
    'read_bytes': lambda h: h.read_bytes('db')[:16],
    'read_prefix': lambda h: h.read_prefix('db', 16),
    'store_reader': lambda h: _rows(h.store_reader('db')),
}


def _read_only_run(root, entry, where, *, granted):
    observed = []

    def look(c):
        try:
            observed.append(('read', _READERS[entry](c.home)))
        except (OSError, sqlite3.Error) as exc:
            observed.append(('denied', type(exc).__name__))
        observed.append((_mode(root / 'db'), len(_grants(root))))

    def write(c):
        c.home.chmod('db', 0o620)
        if granted:
            c.home.read_prefix('db', 16)

    def predicate(c):
        look(c)
        return False

    def notice(c):
        look(c)
        return []

    steps = [Step('set-mode', 'set mode', 'root', lambda c: True, write)]
    notices = ()
    if where == 'needed':
        steps.append(Step('probe', 'read-only predicate', 'root', predicate, lambda c: None))
    else:
        notices = (Notice('n', 'root', entries=notice),)
    run(discover(root), (Migration('a', 'b', tuple(steps), notices=notices),), reporter=Reporter(),
        evidence=None)
    return observed


@pytest.mark.parametrize('where', ['needed', 'notice'])
@pytest.mark.parametrize('entry', sorted(_READERS))
def test_read_only_view_never_initiates_a_grant(tmp_path, entry, where):
    _owner_modes(tmp_path)
    images = _family(tmp_path, 'db')
    (tmp_path / 'db').chmod(0o220)
    before = _identity(tmp_path)

    observed = _read_only_run(tmp_path, entry, where, granted=False)
    # Denied as the opener is denied; the live mode is unchanged and nothing was journaled.
    assert observed[0][0] == 'denied' and observed[1] == (0o220, 0)
    assert 'READ_GRANT' not in [r['type'] for r in _journal(tmp_path)]
    # The write phase's chmod still commits (no grant was needed for it).
    assert _identity(tmp_path)['db'][::2] == (before['db'][0], 0o620)
    rollback(discover(tmp_path), reporter=Reporter())
    assert _identity(tmp_path) == before and _contents(tmp_path) == images


@pytest.mark.parametrize('where', ['needed', 'notice'])
@pytest.mark.parametrize('entry', sorted(_READERS))
def test_read_only_view_uses_a_grant_the_write_phase_applied(tmp_path, entry, where):
    _owner_modes(tmp_path)
    images = _family(tmp_path, 'db')
    (tmp_path / 'db').chmod(0o220)
    before = _identity(tmp_path)

    observed = _read_only_run(tmp_path, entry, where, granted=True)
    assert observed[0] == ('read', [17] if entry == 'store_reader' else b'SQLite format 3\x00')
    assert observed[1] == (0o620, 1)
    assert _grants(tmp_path) == [('root/db', 0o220, 0o620)]
    rollback(discover(tmp_path), reporter=Reporter())
    assert _identity(tmp_path) == before and _contents(tmp_path) == images
