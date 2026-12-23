"""Store entry points used by the tagged openers: new directories and permission repairs before open."""

import sqlite3
from contextlib import closing

import pytest
from driver import Reporter, require

from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import run


def _run(root, apply):
    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    return run(discover(root), (m,), reporter=Reporter(), evidence=None)


@pytest.mark.parametrize('profile', [False, True])
def test_store_created_below_new_directories(tmp_path, profile):
    # A release that creates the store's parents before its first open.
    home = tmp_path / 'profiles' / 'p' if profile else tmp_path
    home.mkdir(parents=True, exist_ok=True)
    seen = []

    def apply(c):
        if c.home.is_root != (not profile):
            return
        c.home.mkdir('a')
        c.home.mkdir('a/b')
        db = c.home.store('a/b/new.db')
        db.execute('create table t(x)')
        db.execute('insert into t values (1)')
        seen.append(c.home.store('a/b/new.db').execute('select x from t').fetchall())

    m = Migration('a', 'b', (Step('save', 'save', 'each-home', lambda c: True, apply),))
    run(discover(tmp_path), (m,), reporter=Reporter(), evidence=None)
    assert seen == [[(1,)]]
    with closing(sqlite3.connect((home / 'a/b/new.db').as_uri() + '?mode=ro', uri=True)) as db:
        assert db.execute('select x from t').fetchall() == [(1,)]


def test_owner_permission_repair_before_open_is_honoured(tmp_path):
    # A tagged chmod that really makes the store writable is not blocked by the access check.
    require(tmp_path, 'modes')
    main = tmp_path / 'db'
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        db.execute('create table t(x)')
    main.chmod(0o400)

    def apply(c):
        c.home.chmod('db', 0o600)
        c.home.store('db').execute('insert into t values (1)')

    try:
        _run(tmp_path, apply)
        assert main.stat().st_mode & 0o777 == 0o600
        with closing(sqlite3.connect(main, autocommit=True)) as db:
            assert db.execute('select x from t').fetchall() == [(1,)]
    finally:
        main.chmod(0o600)


def test_permission_change_without_owner_write_is_still_refused(tmp_path):
    require(tmp_path, 'modes')
    main = tmp_path / 'db'
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        db.execute('create table t(x)')
    main.chmod(0o400)
    before = main.read_bytes(), main.stat().st_ino

    def apply(c):
        c.home.chmod('db', 0o440)
        with pytest.raises(sqlite3.OperationalError, match='attempt to write a readonly database'):
            c.home.store('db')

    try:
        _run(tmp_path, apply)
        assert (main.read_bytes(), main.stat().st_ino) == before
    finally:
        main.chmod(0o600)


def test_sidecar_permission_repair_before_open_is_honoured(tmp_path):
    require(tmp_path, 'modes')
    main = tmp_path / 'db'
    keep = sqlite3.connect(main, autocommit=True)
    try:
        keep.execute('pragma journal_mode=wal')
        keep.execute('pragma wal_autocheckpoint=0')
        keep.execute('create table t(x)')
        keep.execute('insert into t values (1)')
        wal = tmp_path / 'db-wal'
        assert wal.stat().st_size
        snapshot = {p.name: p.read_bytes() for p in (main, wal, tmp_path / 'db-shm')}
    finally:
        keep.close()
    # Reinstate the uncheckpointed family the closing connection folded away.
    for name, data in snapshot.items():
        (tmp_path / name).write_bytes(data)
    wal.chmod(0o400)

    def apply(c):
        c.home.chmod('db-wal', 0o600)
        db = c.home.store('db')
        assert db.execute('select x from t').fetchall() == [(1,)]
        db.execute('insert into t values (2)')

    try:
        _run(tmp_path, apply)
        with closing(sqlite3.connect(main, autocommit=True)) as db:
            assert db.execute('select x from t order by x').fetchall() == [(1,), (2,)]
    finally:
        for p in tmp_path.glob('db*'):
            p.chmod(0o600)
