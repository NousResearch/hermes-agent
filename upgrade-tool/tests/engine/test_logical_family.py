import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter, require, rolled_back
from test_family_regression import family, migrate, rows, seed

from hermes_upgrade.engine.api import CommitAccessError, StoreFamilyError
from hermes_upgrade.engine.home import RESOLVES_LINKS, LinkedStoreError, discover
from hermes_upgrade.engine.runner import recover, rollback


@pytest.fixture(params=['WAL', 'DELETE'])
def store(tmp_path, request):
    p = seed(tmp_path)
    if request.param == 'WAL':
        return p, '-wal'
    with closing(sqlite3.connect(p, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('CREATE TABLE spill(x)')
        db.executemany('INSERT INTO spill VALUES(?)', [(b'x' * 4000,)] * 30)
    program = """
import os, sqlite3, sys
c = sqlite3.connect(sys.argv[1], autocommit=True)
c.executescript('PRAGMA cache_size=2; BEGIN IMMEDIATE; DELETE FROM spill; DELETE FROM t')
os._exit(73)
"""
    assert subprocess.run([sys.executable, '-c', program, p], check=False).returncode == 73
    assert p.with_name('db-journal').stat().st_size > 512
    return p, '-journal'


def copy_after_writable(c):
    h = c.home
    h.writable('db')
    h.copy_store('db', 'copy')
    assert rows(h.store_reader('copy')) == [(1,), (2,)]


def test_copy_of_staged_main_includes_recovery_members(store):
    p, suffix = store
    before = family(p)

    def apply(c):
        copy_after_writable(c)
        for action in (lambda: c.home.move('copy', 'moved'), lambda: c.home.remove('copy')):
            with pytest.raises(StoreFamilyError) as error:
                action()
            assert (error.value.path, error.value.reason) == ('copy', 'member-changed')

    migrate(p.parent, apply)
    assert family(p) == before
    assert (p.parent / ('copy' + suffix)).is_file()
    with closing(sqlite3.connect(p.parent / 'copy')) as db:
        assert rows(db) == [(1,), (2,)]


@pytest.mark.parametrize('undo', [False, True])
@pytest.mark.parametrize('index', [0, 1])
def test_copy_family_commit_interruption(store, undo, index):
    p, suffix = store
    before = family(p)
    args = [sys.executable, __file__, p.parent]
    result = subprocess.run(args, env=os.environ | {'HERMES_UPGRADE_CRASH_IN_OP': str(index)},
                            capture_output=True, check=False)
    assert result.returncode == 70, result.stderr
    installation = discover(p.parent)
    recover(installation, rollback=undo, reporter=Reporter())
    dest = p.parent / 'copy'
    if not undo:
        assert dest.with_name('copy' + suffix).is_file()
        scratch = p.parent / 'check'
        scratch.mkdir()
        for ext, data in family(dest).items():
            (scratch / ('db' + ext)).write_bytes(data[0])
        with closing(sqlite3.connect(scratch / 'db')) as db:
            assert rows(db) == [(1,), (2,)]
        rollback(installation, reporter=Reporter())
    assert not list(p.parent.glob('copy*'))
    assert family(p) == before


def test_hard_linked_main_is_staged_with_its_own_companions(store):
    # engine.home.linked_fault: where SQLite resolves links, a hard-linked name is a store of its own
    # that keeps its companions; elsewhere a hard link nobody can name refuses the store.
    p, _ = store
    require(p.parent, 'hardlinks')
    (p.parent / 'alias').hardlink_to(p)
    before = family(p)

    def apply(c):
        if not RESOLVES_LINKS:
            with pytest.raises(LinkedStoreError):
                c.home.store('db')
            return
        db = c.home.store('db')
        assert rows(db) == [(1,), (2,)]
        db.execute('INSERT INTO t VALUES (3)')

    migrate(p.parent, apply)
    if RESOLVES_LINKS:
        assert (p.parent / 'alias').read_bytes() == before[''][0]
        with closing(sqlite3.connect(p)) as db:
            assert rows(db) == [(1,), (2,), (3,)]
        rollback(discover(p.parent), reporter=Reporter())
    assert family(p) == before
    assert p.samefile(p.parent / 'alias')


@pytest.mark.parametrize('edit', ['remove', 'move', 'replace'])
@pytest.mark.parametrize('staged_first', [False, True])
def test_all_family_views_refuse_changed_recovery_members(store, edit, staged_first):
    p, suffix = store
    name = p.name + suffix

    def apply(c):
        h = c.home
        if staged_first:
            assert rows(h.store_reader('db')) == [(1,), (2,)]
            h.writable('db')
        with pytest.raises(StoreFamilyError) as error:
            if edit == 'remove':
                h.remove(name)
            elif edit == 'move':
                h.move(name, 'away')
            else:
                h.write_bytes(name, b'different recovery bytes')
        assert (error.value.path, error.value.reason) == (name, 'member-changed')

    before = family(p)
    migrate(p.parent, apply)
    assert family(p) == before


@pytest.mark.parametrize('edit', ['copy', 'move'])
def test_identical_reinstated_member_allows_store_open(store, edit):
    p, suffix = store
    name = p.name + suffix
    (p.parent / 'saved').write_bytes(p.with_name(name).read_bytes())
    before = family(p)

    def apply(c):
        h = c.home
        getattr(h, edit)('saved', name)
        assert h.exists('saved')  # Identical replacements do not consume their source.
        assert rows(h.store_reader('db')) == [(1,), (2,)]
        h.store('db').execute('INSERT INTO t VALUES (3)')

    migrate(p.parent, apply)
    with closing(sqlite3.connect(p)) as db:
        assert rows(db) == [(1,), (2,), (3,)]
    rollback(discover(p.parent), reporter=Reporter())
    assert family(p) == before


@pytest.mark.parametrize('journal', ['WAL', 'DELETE'])
def test_empty_readonly_wal_agrees_with_sqlite(tmp_path, journal):
    require(tmp_path, 'modes')
    for name in ('direct', 'engine'):
        folder = tmp_path / name
        folder.mkdir()
        p = folder / 'db'
        with closing(sqlite3.connect(p, autocommit=True)) as db:
            db.execute('CREATE TABLE t(x)')
            db.execute(f'PRAGMA journal_mode={journal}')
        wal = folder / 'db-wal'
        wal.touch(mode=0o400)
        if os.access(wal, os.W_OK):
            pytest.skip('requires mode enforcement')
    with closing(sqlite3.connect(tmp_path / 'direct/db', autocommit=True)) as db:
        if journal == 'WAL':
            with pytest.raises(sqlite3.OperationalError, match='readonly'):
                db.execute('INSERT INTO t VALUES (1)')
        else:
            db.execute('INSERT INTO t VALUES (1)')

    def apply(c):
        if journal == 'WAL':
            with pytest.raises(StoreFamilyError) as error:
                c.home.store('db')
            assert (error.value.path, error.value.reason) == ('db-wal', 'member-readonly')
        else:
            c.home.store('db').execute('INSERT INTO t VALUES (1)')

    migrate(tmp_path / 'engine', apply)


def test_working_wal_requires_writable_directory_only_for_publication(tmp_path):
    require(tmp_path, 'modes')
    folder = tmp_path / 'board'
    folder.mkdir()
    p = seed(folder)
    folder.chmod(0o500)
    try:
        if os.access(folder, os.W_OK):
            pytest.skip('requires mode enforcement')
        def apply(c):
            c.home.store('board/db').execute('INSERT INTO t VALUES (3)')

        with rolled_back(CommitAccessError, match='board'):
            migrate(tmp_path, apply)
    finally:
        folder.chmod(0o700)
    with closing(sqlite3.connect(p)) as db:
        assert rows(db) == [(1,), (2,)]


if __name__ == '__main__':
    migrate(Path(sys.argv[1]), copy_after_writable)
