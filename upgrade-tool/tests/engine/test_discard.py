"""A refused datum must not abort independent work in the migration."""

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter

from hermes_upgrade.engine.api import Migration, ReadOnlyViewError, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.runner import recover, rollback, run


def test_discard_store_and_its_sidecars_only(tmp_path):
    main = tmp_path / 'board.db'
    wal = tmp_path / 'board.db-wal'
    main.write_bytes(b'bad main')
    wal.write_bytes(b'bad sidecar')
    before = main.stat()

    def apply(c):
        c.home.copy('board.db', 'board.db.corrupt.bak')
        with pytest.raises(sqlite3.DatabaseError):
            c.home.store('board.db')
        c.home.discard('board.db')

    def later(c):
        assert c.home.read_bytes('board.db') == b'bad main'
        assert c.home.read_bytes('board.db-wal') == b'bad sidecar'
        with pytest.raises(ReadOnlyViewError):
            c.home.discard('board.db')
        return False

    inst = discover(tmp_path)
    migration = Migration('a', 'b', (Step('try', 'try', 'root', lambda c: True, apply),
                                     Step('later', 'later', 'root', later, lambda c: None)))
    run(inst, (migration,), reporter=Reporter(), evidence=None)
    assert (main.stat().st_ino, main.stat().st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    assert wal.read_bytes() == b'bad sidecar'
    assert (tmp_path / 'board.db.corrupt.bak').read_bytes() == b'bad main'
    rollback(inst, reporter=Reporter())
    assert not (tmp_path / 'board.db.corrupt.bak').exists()


def test_discard_closes_writer_and_can_restage(tmp_path):
    def apply(c):
        db = c.home.store('nested/board.db')
        db.execute('create table abandoned(id)')
        db.execute('begin')
        c.home.write_bytes('nested/diagnostic', b'retained')
        c.home.discard('nested/board.db')
        with pytest.raises(sqlite3.ProgrammingError):
            db.execute('select 1')
        assert not c.home.exists('nested/board.db')
        c.home.write_bytes('nested/board.db', b'restaged file')

    inst = discover(tmp_path)
    migration = Migration('a', 'b', (Step('discard', 'discard', 'root', lambda c: True, apply),))
    run(inst, (migration,), reporter=Reporter(), evidence=None)
    assert (tmp_path / 'nested/diagnostic').read_bytes() == b'retained'
    assert (tmp_path / 'nested/board.db').read_bytes() == b'restaged file'
    rollback(inst, reporter=Reporter())
    assert not (tmp_path / 'nested').exists()


def _attempt(root, command):
    inst = discover(root)
    if command != 'run':
        recover(inst, rollback=command == 'abandon', reporter=Reporter())
        return

    def apply(c):
        c.home.store('db').execute('create table abandoned(id)')
        c.home.discard('db')
        c.home.write_bytes('kept', b'new')

    migration = Migration('a', 'b', (Step('discard', 'discard', 'root', lambda c: True, apply),))
    run(inst, (migration,), reporter=Reporter(), evidence=None)


@pytest.mark.parametrize('undo', [False, True])
def test_discard_crash_boundaries(tmp_path, undo):
    def trial(name, command, **hooks):
        result = subprocess.run([sys.executable, __file__, str(tmp_path / name), command],
                                env=os.environ | hooks, capture_output=True, check=False)
        assert result.returncode == (70 if hooks else 0), result.stderr

    gold = tmp_path / 'gold'
    gold.mkdir()
    trial('gold', 'run')
    log = Journal(gold / '.upgrade/journal.jsonl').records
    committed = intent = False
    cuts = [(True, False, {'HERMES_UPGRADE_CRASH_IN_OP': '0'})]
    for r in log:
        intent |= r['type'] == 'COMMIT_INTENT'
        committed |= r['type'] == 'TXN_COMMITTED'
        cuts.append((intent, committed, {'HERMES_UPGRADE_CRASH_AFTER': str(r['seq'])}))
    for i, (intent, committed, hooks) in enumerate(cuts):
        name = f'trial-{i}'
        root = tmp_path / name
        root.mkdir()
        trial(name, 'run', **hooks)
        trial(name, 'abandon' if undo else 'recover')
        assert not (root / 'db').exists()
        assert (root / 'kept').exists() == (committed or (intent and not undo))
        assert not list((root / '.upgrade').glob('txn-*/stage'))


if __name__ == '__main__':
    _attempt(Path(sys.argv[1]), sys.argv[2])
