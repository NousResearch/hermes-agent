import sqlite3
import subprocess
import sys
from contextlib import closing

import pytest
from driver import Reporter, require

from hermes_upgrade.engine import ownership
from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import SIDECARS, discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.runner import run


@pytest.mark.parametrize('raw', [False, True])
@pytest.mark.parametrize('protected', ['', 'directory'])
def test_readonly_family_never_staged(tmp_path, raw, protected):
    require(tmp_path, 'modes')
    directory = tmp_path / 'stores'
    directory.mkdir()
    main = directory / 'db'
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        db.execute('create table original(id)')
    members = [directory / ('db' + suffix) for suffix in ('', *SIDECARS)]
    for side in members[1:]:
        side.touch()
    entry = directory if protected == 'directory' else directory / ('db' + protected)
    entry.chmod(0o500 if protected == 'directory' else 0o400)

    def snapshot():
        return [(p.read_bytes(), p.stat().st_mode, p.stat().st_ino, p.stat().st_mtime_ns) for p in members]

    before = snapshot()
    error = 'attempt to write a readonly database' if protected == '' else 'unable to open database file'

    def apply(c):
        with pytest.raises(sqlite3.OperationalError, match=error):
            c.home.store('stores/db', raw=raw)

    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    try:
        run(discover(tmp_path), (m,), reporter=Reporter(), evidence=None)
        assert snapshot() == before
        assert not any(r['type'] == 'STAGED' for r in Journal(tmp_path / '.upgrade/journal.jsonl').records)
    finally:
        entry.chmod(0o700 if protected == 'directory' else 0o600)


@pytest.mark.parametrize('suffix', ['-wal', '-shm', '-journal'])
def test_active_readonly_sidecar_is_refused(tmp_path, suffix):
    require(tmp_path, 'modes')
    main = tmp_path / 'db'
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        db.execute('create table t(x)')
        db.execute('insert into t values(1)')
    if suffix == '-journal':
        change = (
            "db.execute('pragma cache_size=3'); db.execute('begin immediate'); db.execute('delete from t'); "
            "db.executemany('insert into t values(?)', [(b\"x\"*4000,)]*40)"
        )
    else:
        change = "db.execute('pragma journal_mode=WAL'); db.execute('insert into t values(2)')"
    program = 'import os,sqlite3,sys; db=sqlite3.connect(sys.argv[1],autocommit=True); '
    program += f'{change}; os._exit(73)'
    assert subprocess.run([sys.executable, '-c', program, main], check=False).returncode == 73
    side = tmp_path / ('db' + suffix)
    side.chmod(0o400)
    before = side.read_bytes(), side.stat()

    def apply(c):
        with pytest.raises(sqlite3.OperationalError, match='unable to open database file'):
            c.home.store('db')

    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    run(discover(tmp_path), (m,), reporter=Reporter(), evidence=None)
    assert side.read_bytes() == before[0] and side.stat().st_ino == before[1].st_ino
    assert not any(r['type'] == 'STAGED' for r in Journal(tmp_path / '.upgrade/journal.jsonl').records)


def test_empty_wal_does_not_block_delete_mode(tmp_path):
    require(tmp_path, 'modes')
    main = tmp_path / 'db'
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        db.execute('create table t(x)')
    (tmp_path / 'db-wal').touch(mode=0o400)
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        db.execute('insert into t values(1)')
        assert db.execute('select * from t').fetchall() == [(1,)]

    def apply(c):
        c.home.store('db').execute('insert into t values(2)')

    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    run(discover(tmp_path), (m,), reporter=Reporter(), evidence=None)
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        assert db.execute('select * from t order by x').fetchall() == [(1,), (2,)]


def test_privileged_store_can_open_readonly_main(tmp_path, monkeypatch):
    require(tmp_path, 'modes')
    main = tmp_path / 'db'
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        db.execute('create table original(id)')
    main.chmod(0o400)
    monkeypatch.setattr(ownership, 'privileged', lambda: True)

    def apply(c):
        c.home.store('db').execute('insert into original values (1)')

    m = Migration('a', 'b', (Step('save', 'save', 'root', lambda c: True, apply),))
    run(discover(tmp_path), (m,), reporter=Reporter(), evidence=None)
    with closing(sqlite3.connect(main, autocommit=True)) as db:
        assert db.execute('select * from original').fetchall() == [(1,)]
