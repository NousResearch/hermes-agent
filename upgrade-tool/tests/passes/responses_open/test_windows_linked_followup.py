"""Independent review witnesses of GWB-WIN-CROSS-NAME-WAL and GWB-WIN-ALIAS-SHM (Windows only)."""

import os
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_wal_transition import KEY, execute, local_wal_home, sibling, tables  # noqa: F401

from hermes_upgrade.engine.api import Reporter, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import rollback

pytestmark = pytest.mark.skipif(os.name != 'nt', reason='requires Windows SQLite VFS')


def store(root, *, link_name=KEY, real=None):
    root.mkdir(exist_ok=True)
    if real is None:
        real = root / 'real.db'
        with closing(sqlite3.connect(real)) as db, db:
            assert db.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
            db.execute('CREATE TABLE witness(n PRIMARY KEY)')
    alias = root / link_name
    try:
        alias.symlink_to(real)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f'no symlink capability: {exc}')
    return real, alias


def measure(path):
    with closing(sqlite3.connect(path)) as db:
        return (db.execute('PRAGMA integrity_check').fetchall(),
                db.execute('SELECT n FROM witness ORDER BY n').fetchall())


def with_wal(real, alias, rows, oracle):
    wal = Path(f'{alias}-wal')
    with closing(sqlite3.connect(alias)) as db, db:
        db.execute('PRAGMA wal_autocheckpoint=0')
        db.executemany('INSERT INTO witness VALUES (?)', rows)
        db.commit()
        assert wal.is_file() and not Path(f'{real}-wal').exists()
        before = real.read_bytes(), wal.read_bytes()
    real.write_bytes(before[0])
    wal.write_bytes(before[1])
    oracle.write_bytes(before[0])
    Path(f'{oracle}-wal').write_bytes(before[1])
    assert measure(oracle) == ([('ok',)], rows)
    return wal, before


def test_openers_check_used_alias_side_shm(tmp_path):
    _, oracle = store(tmp_path / 'oracle')
    with closing(sqlite3.connect(oracle)) as db, db:
        db.execute('CREATE TABLE control(n)')
    Path(f'{oracle}-shm').mkdir()
    with closing(sqlite3.connect(oracle)) as db, db, pytest.raises(sqlite3.OperationalError) as native:
        db.execute('CREATE TABLE probe(n)')
    assert 'probe' not in tables(oracle)

    root = tmp_path / 'home'
    real, alias = store(root)
    shm = Path(f'{alias}-shm')
    shm.mkdir()
    kept = shm / 'keep.txt'
    kept.write_text('leave this directory alone', encoding='utf-8')
    original = real.read_bytes()
    healthy = sibling(root)
    owed = list(execute(root, '0.22.0'))
    assert alias.is_symlink() and kept.is_file() and 'responses' in tables(healthy)
    assert (len(owed), real.read_bytes() == original) == (1, True), (
        f'SQLite {sqlite3.sqlite_version}: native DDL refused: {native.value}; '
        f'owed={owed!r}, main unchanged={real.read_bytes() == original}, '
        f'tool installed responses={"responses" in tables(real)}; healthy sibling upgraded'
    )


def test_writer_must_not_replace_main_used_by_other_store_name(tmp_path):
    root = tmp_path / 'home'
    real, _ = store(root, link_name='fixture-initial.db')
    (root / 'fixture-initial.db').unlink()
    main = root / KEY
    real.rename(main)
    # Two distinct stock store names share one file via a user-created symbolic link.
    _, alias = store(root, link_name='runs_idempotency.db', real=main)
    rows = [(i,) for i in range(50)]
    wal, before = with_wal(main, alias, rows, tmp_path / 'oracle.db')
    healthy = sibling(root)
    owed = list(execute(root, '0.22.0'))
    assert alias.is_symlink() and 'responses' in tables(healthy)
    untouched = wal.is_file() and (main.read_bytes(), wal.read_bytes()) == before
    try:
        integrity, recovered = measure(alias)
    except sqlite3.DatabaseError as exc:
        pytest.fail(f'valid original contained {len(rows)} rows; after upgrade {exc}; '
                    f'owed={owed!r}, original family unchanged={untouched}')
    assert (integrity, recovered) == ([('ok',)], rows), (owed, untouched)
    assert len(owed) == 1 and untouched, (owed, untouched)


def test_rollback_after_later_committed_alias_wal(tmp_path):
    root = tmp_path / 'home'
    real, alias = store(root)
    pre_upgrade = real.read_bytes()
    assert not execute(root, '0.22.0') and 'responses' in tables(real)
    rows = [(i,) for i in range(50)]
    wal, before_undo = with_wal(real, alias, rows, tmp_path / 'oracle.db')
    try:
        undo_result = rollback(discover(root), reporter=Mock(spec=Reporter))
    except UpgradeError:
        assert wal.is_file() and (real.read_bytes(), wal.read_bytes()) == before_undo
        assert measure(alias) == ([('ok',)], rows)
        return
    restored_main = real.read_bytes() == pre_upgrade
    remains = wal.is_file()
    try:
        integrity, recovered = measure(alias)
    except sqlite3.DatabaseError as exc:
        pytest.fail(f'rollback returned {undo_result!r}, restored old main={restored_main}, '
                    f'WAL remained={remains}; before rollback {len(rows)} recoverable rows, after: {exc}')
    assert (integrity, recovered) == ([('ok',)], rows), (
        undo_result, restored_main, remains, len(recovered)
    )
