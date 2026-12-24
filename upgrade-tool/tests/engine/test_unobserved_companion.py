"""A -wal/-shm beside a store proved to be in rollback mode that staging could not look at is unknown.

A nonempty -wal is what puts SQLite in WAL mode, so a -wal the mode question cannot look at leaves the
mode itself unproved; these faults hit only the later look that records the entry for the commit.
"""

import errno
import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter

from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run


@pytest.fixture
def store(tmp_path):
    main = tmp_path / 'db'
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        db.execute('create table t(x)')
    return main


def upgrade(root, apply):
    step = Step('save', 'save', 'root', lambda c: True, apply)
    return run(discover(root), (Migration('a', 'b', (step,)),), reporter=Reporter(), evidence=None)


def blind(monkeypatch, side, *, once=False, asked_by='_identity'):
    """Fail ``lstat`` of one entry for one engine question, only once if asked: later looks find it."""
    original, hits = Path.lstat, []

    def fail(self):
        if self == side and not (once and hits) and asked_by in (None, sys._getframe(1).f_code.co_name):
            hits.append(True)
            raise OSError(errno.EIO, 'injected')
        return original(self)

    monkeypatch.setattr(Path, 'lstat', fail)
    return hits


@pytest.mark.parametrize('suffix', ['-wal', '-shm'])
@pytest.mark.parametrize('once', [False, True])
def test_store_commits_and_the_entry_stays(store, monkeypatch, suffix, once):
    side = Path(f'{store}{suffix}')
    side.write_bytes(b'')
    inode = side.stat().st_ino
    hits = blind(monkeypatch, side, once=once)
    upgrade(store.parent, lambda c: c.home.store('db').execute('insert into t values (1)'))
    monkeypatch.undo()
    assert hits and (side.read_bytes(), side.stat().st_ino) == (b'', inode)
    with closing(sqlite3.connect(store)) as db:
        assert db.execute('select x from t').fetchall() == [(1,)]


def switch(home):
    home.store('db').execute('pragma journal_mode=wal')


def move(home):
    home.move('db', 'moved')


def copy(home):
    home.copy_store('db', 'copied')


def look(home):
    home.companion('db', '-wal')


@pytest.mark.parametrize('later', [switch, move, copy, look])
@pytest.mark.parametrize('once', [False, True])
def test_a_later_use_of_the_entry_refuses_before_intent(store, monkeypatch, later, once):
    side = Path(f'{store}-wal')
    side.write_bytes(b'')
    before = store.read_bytes(), store.stat().st_ino
    hits = blind(monkeypatch, side, once=once)

    def apply(c):
        c.home.store('db').execute('insert into t values (1)')
        later(c.home)

    with pytest.raises(MigrationRolledBackError, match=r'cannot be examined|could not be examined'):
        upgrade(store.parent, apply)
    monkeypatch.undo()
    assert hits and side.exists() and (store.read_bytes(), store.stat().st_ino) == before
    assert {p.name for p in store.parent.iterdir()} <= {'db', 'db-wal', '.upgrade'}


@pytest.mark.parametrize('suffix', ['-journal', '-wal'])
def test_an_entry_the_mode_or_recovery_depends_on_is_never_unused(store, monkeypatch, suffix):
    side = Path(f'{store}{suffix}')
    side.write_bytes(b'')
    before = store.read_bytes()
    hits = blind(monkeypatch, side, asked_by=None)
    with pytest.raises(MigrationRolledBackError):
        upgrade(store.parent, lambda c: c.home.store('db').execute('insert into t values (1)'))
    monkeypatch.undo()
    assert hits and store.read_bytes() == before and side.exists()
