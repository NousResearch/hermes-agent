import os
import sqlite3
from contextlib import closing

import pytest
from driver import Reporter, require

from hermes_upgrade.engine.api import Migration, Step, StoreFamilyError
from hermes_upgrade.engine.home import RESOLVES_LINKS, LinkedStoreError, discover, readonly_views
from hermes_upgrade.engine.runner import MigrationRolledBackError, run


def seed(path, mode):
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute(f'PRAGMA journal_mode={mode}')
        db.execute('CREATE TABLE t(x)')
        db.execute('INSERT INTO t VALUES (1)')


@pytest.mark.parametrize('fixture', ['wal', 'journal', 'shm-directory', 'fifo'])
@pytest.mark.parametrize('entry', ['reader', 'transaction-reader', 'writer', 'copy'])
def test_store_refuses_out_of_scope_family(tmp_path, fixture, entry):

    home = tmp_path / 'home'
    home.mkdir()
    name = 'state.db'
    member = name
    seed(home / name, 'WAL' if fixture in ('wal', 'shm-directory') else 'DELETE')
    member += {'wal': '-wal', 'journal': '-journal', 'shm-directory': '-shm', 'fifo': '-journal'}[fixture]
    side = home / member
    if fixture == 'fifo':
        if not hasattr(os, 'mkfifo'):
            pytest.skip('no FIFO support')
        os.mkfifo(side)
    elif fixture == 'shm-directory':
        side.mkdir()
    else:
        require(home, 'symlinks')
        outside = tmp_path / 'outside'
        outside.write_bytes(b'outside')
        side.symlink_to(outside)

    installation = discover(home)
    if entry == 'reader':
        with (
            readonly_views(installation, probe_dir=tmp_path) as views,
            pytest.raises(StoreFamilyError) as error,
        ):
            views[0].store_reader(name)
        cause = error.value
    else:
        def apply(c):
            if entry == 'copy':
                c.home.copy_store(name, 'copy')
            elif entry == 'writer':
                c.home.store(name)
            else:
                c.home.store_reader(name)

        migration = Migration('a', 'b', (Step('scope', 'scope', 'root', lambda c: True, apply),))
        with pytest.raises(MigrationRolledBackError) as error:
            run(installation, (migration,), reporter=Reporter(), evidence=None)
        cause = error.value.cause
    assert isinstance(cause, StoreFamilyError)
    assert (cause.path, cause.reason) == (member, 'out-of-scope')
    assert not (home / 'copy').exists()


def test_store_behind_a_directory_link_is_an_ordinary_store(tmp_path):
    # A store outside the home is upgraded in place; engine.home.linked_fault names the exceptions.
    require(tmp_path, 'symlinks')
    home, outside = tmp_path / 'home', tmp_path / 'outside'
    home.mkdir()
    outside.mkdir()
    seed(outside / 'state.db', 'WAL')
    (home / 'alias').symlink_to(outside, target_is_directory=True)

    def apply(c):
        assert c.home.store_reader('alias/state.db').execute('SELECT x FROM t').fetchall() == [(1,)]
        c.home.copy_store('alias/state.db', 'copy')
        c.home.store('alias/state.db').execute('INSERT INTO t VALUES (2)')

    migration = Migration('a', 'b', (Step('scope', 'scope', 'root', lambda c: True, apply),))
    run(discover(home), (migration,), reporter=Reporter(), evidence=None)
    for path, found in ((outside / 'state.db', [(1,), (2,)]), (home / 'copy', [(1,)])):
        with closing(sqlite3.connect(path)) as db:
            assert db.execute('SELECT x FROM t').fetchall() == found


def test_linked_companion_is_refused_even_inside_the_home(tmp_path):
    # SQLite opens a companion with O_NOFOLLOW, so nothing is recovered through a link.
    require(tmp_path, 'symlinks')
    seed(tmp_path / 'state.db', 'DELETE')
    (tmp_path / 'saved').touch()
    (tmp_path / 'state.db-journal').symlink_to('saved')
    with readonly_views(discover(tmp_path)) as views, pytest.raises(StoreFamilyError) as error:
        views[0].store_reader('state.db')
    assert (error.value.path, error.value.reason) == ('state.db-journal', 'out-of-scope')
    assert (tmp_path / 'state.db-journal').is_symlink()


def test_interior_store_links_use_physical_main_family(tmp_path):
    require(tmp_path, 'symlinks')
    real = tmp_path / 'real'
    real.mkdir()
    seed(real / 'db', 'DELETE')
    (real / 'db-journal').touch()
    (tmp_path / 'state.db').symlink_to(os.path.join('real', 'db'))  # noqa: PTH118 -- native separator
    if not RESOLVES_LINKS:
        # Windows: any companion beside a linked store refuses it (engine.home.linked_fault).
        with readonly_views(discover(tmp_path)) as views, pytest.raises(LinkedStoreError, match='db-journal'):
            views[0].store_reader('state.db')
        return
    with readonly_views(discover(tmp_path)) as views:
        assert views[0].store_reader('state.db').execute('SELECT x FROM t').fetchall() == [(1,)]

    def apply(c):
        c.home.copy_store('state.db', 'copy')
        c.home.store('state.db').execute('INSERT INTO t VALUES (2)')

    migration = Migration('a', 'b', (Step('scope', 'scope', 'root', lambda c: True, apply),))
    run(discover(tmp_path), (migration,), reporter=Reporter(), evidence=None)
    assert (tmp_path / 'copy-journal').is_file()
    assert (tmp_path / 'state.db').is_symlink()
