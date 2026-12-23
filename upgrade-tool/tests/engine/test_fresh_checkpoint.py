import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter
from test_family_regression import migrate

from hermes_upgrade.engine.api import StoreFamilyError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, recover, rollback


def begin(root, mode):
    with closing(sqlite3.connect(root / 'db', autocommit=True)) as db:
        db.execute(f'PRAGMA journal_mode={mode}').close()
        db.executescript('CREATE TABLE t(x); INSERT INTO t VALUES (1)')


def apply(root, edit):
    def step(c):
        db = c.home.store('db')
        with closing(db.execute('PRAGMA integrity_check')) as cursor:
            assert cursor.fetchall() == [('ok',)]
        with closing(db.execute('PRAGMA journal_mode=WAL')) as cursor:
            assert cursor.fetchall() == [('wal',)]
        if edit:
            db.execute('INSERT INTO t VALUES (2)').close()
        assert not db.in_transaction
        c.home.write_bytes('marker', b'new')

    migrate(root, step)


@pytest.mark.parametrize('mode', ['DELETE', 'WAL'])
@pytest.mark.parametrize('edit', [False, True])
@pytest.mark.parametrize('recovery', [None, False, True])
def test_stage_close_uses_new_connection(tmp_path, mode, edit, recovery):
    begin(tmp_path, mode)
    original = (tmp_path / 'db').read_bytes()
    if recovery is None:
        apply(tmp_path, edit)
    else:
        worker = subprocess.run([sys.executable, __file__, tmp_path, str(edit)], capture_output=True,
                                check=False, env=os.environ | {'HERMES_UPGRADE_CRASH_IN_OP': '0'})
        assert worker.returncode == 70, worker.stderr
        recover(discover(tmp_path), rollback=recovery, reporter=Reporter())
    if recovery is not True:
        with closing(sqlite3.connect(tmp_path / 'db', autocommit=True)) as db:
            assert db.execute('PRAGMA journal_mode').fetchone() == ('wal',)
            assert db.execute('SELECT x FROM t').fetchall() == ([(1,), (2,)] if edit else [(1,)])
        assert (tmp_path / 'marker').read_bytes() == b'new'
        rollback(discover(tmp_path), reporter=Reporter())
    assert (tmp_path / 'db').read_bytes() == original
    assert not (tmp_path / 'marker').exists()


def test_open_transaction_at_stage_close_names_store(tmp_path):
    begin(tmp_path, 'DELETE')
    original = (tmp_path / 'db').read_bytes()

    def step(c):
        c.home.store('db').execute('BEGIN')

    with pytest.raises(MigrationRolledBackError, match='open transaction') as caught:
        migrate(tmp_path, step)
    cause = caught.value.__cause__
    assert isinstance(cause, StoreFamilyError)
    assert (cause.path, cause.reason) == ('db', 'checkpoint-failed')
    assert (tmp_path / 'db').read_bytes() == original


def test_fresh_checkpoint_does_not_inherit_step_authorizer(tmp_path):
    begin(tmp_path, 'WAL')

    def step(c):
        db = c.home.store('db')
        db.execute('INSERT INTO t VALUES (2)').close()

        def authorize(action, name, *_):
            denied = action == sqlite3.SQLITE_PRAGMA and name == 'wal_checkpoint'
            return sqlite3.SQLITE_DENY if denied else sqlite3.SQLITE_OK

        db.set_authorizer(authorize)

    migrate(tmp_path, step)
    with closing(sqlite3.connect(tmp_path / 'db')) as db:
        assert db.execute('SELECT x FROM t').fetchall() == [(1,), (2,)]


if __name__ == '__main__':
    apply(Path(sys.argv[1]), sys.argv[2] == 'True')
