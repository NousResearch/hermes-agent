"""The one write predicate (other_store_boundary.write_refusal) and the stage, against SQLite itself.

Every combination of companions beside an absent, an empty, a rollback-mode and a WAL-mode main:
present or not, empty or not, with each stored mode. SQLite opens one copy; the upgrade opens the
other. Refused exactly when SQLite refuses, and then the whole family is as found; otherwise the same
companions stay and undo restores every entry (EM-05-REMNANTS, EM-06-CRON-*).
"""

import itertools
import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_upgrade.engine.api import Migration, Reporter, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import rollback, run
from hermes_upgrade.passes.other_store_boundary import write_refusal

pytestmark = pytest.mark.skipif(os.name != 'nt' and os.geteuid() == 0, reason='root ignores stored modes')
# Windows keeps only the read-only attribute of a mode.
BITS = (0o400, 0o600) if os.name == 'nt' else (0, 0o400, 0o600)
JUNK, FINISHED = b'old remnant', b'\0' * 600  # the first byte says whether a journal is played back


def states(*contents):
    return [None, *itertools.product(contents, BITS)]


JOURNALS = states(b'', JUNK, FINISHED)


def build(path, main, sides):
    if main == 'empty':
        path.touch()
    elif main != 'absent':
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            db.execute(f'PRAGMA journal_mode={main}')
            db.execute('CREATE TABLE kept(x)')
    for suffix, state in zip(('-journal', '-wal', '-shm'), sides, strict=True):
        if state is not None:
            side = Path(f'{path}{suffix}')
            side.write_bytes(state[0])
            side.chmod(state[1])


def entry(path):
    """Everything of an entry except the access time; the bytes are read under a restored mode."""
    try:
        st = path.lstat()
    except FileNotFoundError:
        return None
    path.chmod(0o600)
    data = path.read_bytes()
    path.chmod(stat.S_IMODE(st.st_mode))
    return st.st_ino, stat.S_IMODE(st.st_mode), st.st_mtime_ns, data


def family(path):
    return {suffix: entry(Path(f'{path}{suffix}')) for suffix in ('', '-journal', '-wal', '-shm')}


def opens(path, switch):
    """Whether SQLite completes the opener: the switch to WAL (if any), then the first declaration."""
    try:
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            if switch and db.execute('PRAGMA journal_mode=WAL').fetchone() != ('wal',):
                return False
            db.execute('CREATE TABLE added(x)')
    except sqlite3.OperationalError:
        return False
    return True


def name_of(state):
    names = {b'': 'empty', JUNK: 'junk', FINISHED: 'finished'}
    return 'none' if state is None else f'{names[state[0]]}-{state[1]:o}'


@pytest.mark.parametrize('journal', JOURNALS, ids=name_of)
@pytest.mark.parametrize('switch', [False, True], ids=['stay', 'to-wal'])
@pytest.mark.parametrize('main', ['absent', 'empty', 'delete', 'wal'])
def test_refused_exactly_when_sqlite_refuses(tmp_path, main, switch, journal):
    for i, wal in enumerate(states(b'', JUNK)):  # small pairs: a lookup walks all staged operations
        compare(tmp_path / str(i), main, switch, [(journal, wal, shm) for shm in states(b'', JUNK)])


def compare(base, main, switch, sides):
    root, control = base / 'home', base / 'control'
    root.mkdir(parents=True)
    control.mkdir()
    cases = {f'{i}.db': case for i, case in enumerate(sides)}
    for name, case in cases.items():
        build(root / name, main, case)
        build(control / name, main, case)
    before = {name: family(root / name) for name in cases}
    accepted = {name: opens(control / name, switch) for name in cases}
    refused = {}

    def upgrade(ctx):
        for name in cases:
            refused[name] = write_refusal(ctx.home, name, switch=switch)
            if refused[name] is None:
                db = ctx.home.store(name)
                if switch:
                    assert db.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
                db.execute('CREATE TABLE added(x)')

    step = Step('open', 'open', 'root', lambda ctx: True, upgrade)
    result = run(discover(root), [Migration('1.0.1', '1.0.2', (step,))], reporter=Mock(spec=Reporter),
                 evidence=None)
    assert result.completed == 1
    assert not {name: (case, refused[name]) for name, case in cases.items()
                if (refused[name] is None) != accepted[name]}
    for name, case in cases.items():
        after = family(root / name)
        if not accepted[name]:
            assert after == before[name], case
            continue
        left = family(control / name)
        assert {s for s in after if after[s]} == {s for s in left if left[s]}, case
        assert all(after[s] in (None, before[name][s]) for s in after if s), case
        with closing(sqlite3.connect(f'{(root / name).as_uri()}?mode=ro&immutable=1', uri=True)) as db:
            assert db.execute("SELECT 1 FROM sqlite_schema WHERE name='added'").fetchone()
    rollback(discover(root), reporter=Mock(spec=Reporter))
    assert {name: family(root / name) for name in cases} == before
