import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from itertools import permutations
from pathlib import Path

import pytest
from driver import Reporter, rolled_back
from test_family_regression import migrate, rows
from test_logical_family import store as store

from hermes_upgrade.engine.api import StoreFamilyError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import Journal
from hermes_upgrade.engine.runner import recover, rollback
from hermes_upgrade.engine.staging import Overlay

_ACTIONS = ['writer', 'reader', 'copy', 'move', 'remove', 'replace']
_ORDERS = [order for n in (2, 3) for order in permutations(_ACTIONS, n)
           if order[-1] not in ('writer', 'reader')]


@pytest.mark.parametrize('order', _ORDERS, ids='-'.join)
def test_family_orders_ending_in_generic_edit(store, order):
    path, suffix = store
    member = 'db' + suffix
    payload = path.with_name(member).read_bytes()
    expected = [(1,), (2,)]

    def apply(c):
        h = c.home

        def writer():
            h.store('db', raw=True).execute('INSERT INTO t VALUES(3)')
            expected.append((3,))

        def reader():
            assert rows(h.store_reader('db')) == expected

        actions = {'writer': writer, 'reader': reader, 'copy': lambda: h.copy('db', 'away'),
                   'move': lambda: h.move('db', 'away'), 'remove': lambda: h.remove(member),
                   'replace': lambda: h.write_bytes(member, payload)}
        for action in order:
            if action in ('writer', 'reader') or (action == 'replace' and len(expected) == 2):
                actions[action]()
            else:
                with pytest.raises(StoreFamilyError) as error:
                    actions[action]()
                assert error.value.reason == 'member-changed'

    migrate(path.parent, apply)
    assert not (path.parent / 'away').exists()
    with closing(sqlite3.connect(path)) as reference:
        assert rows(reference) == expected


@pytest.mark.parametrize('action', ['main-move', 'reader-delete', 'ordinary-copy', 'overwrite-private',
                                    'active-copy', 'move-consumed'])
def test_family_edits_refuse_at_call(store, action):
    path, suffix = store
    companion = path.name + suffix
    payload = path.with_name(companion).read_bytes()

    def apply(c):
        h = c.home
        if action in ('overwrite-private', 'active-copy', 'move-consumed'):
            h.store('db', raw=True).execute('INSERT INTO t VALUES(3)')
        elif action == 'reader-delete':
            assert rows(h.store_reader('db')) == [(1,), (2,)]
        elif action == 'ordinary-copy':
            h.writable('db')
        actions = {
            'main-move': lambda: h.move('db', 'away'),
            'reader-delete': lambda: h.remove(companion),
            'ordinary-copy': lambda: h.copy('db', 'away'),
            'overwrite-private': lambda: h.write_bytes(companion, payload),
            'active-copy': lambda: h.copy_store('db', 'away'),
            'move-consumed': lambda: h.move(companion, 'away'),
        }
        with pytest.raises(StoreFamilyError) as caught:
            actions[action]()
        assert caught.value.reason == ('writer-open' if action == 'active-copy' else 'member-changed')
        assert caught.value.path == (companion if action in ('reader-delete', 'overwrite-private',
                                                            'move-consumed') else 'db')
        if action == 'ordinary-copy':
            assert 'copy_store' in str(caught.value)
        assert not h.exists('away')

    migrate(path.parent, apply)
    with closing(sqlite3.connect(path)) as reference:
        last = [(3,)] if action in ('overwrite-private', 'active-copy', 'move-consumed') else []
        assert rows(reference) == [(1,), (2,), *last]


def test_reader_snapshot_of_staged_main_without_companions(tmp_path):
    p = tmp_path / 'db'
    with closing(sqlite3.connect(p, autocommit=True)) as db:
        db.executescript('CREATE TABLE t(x); INSERT INTO t VALUES(1),(2)')

    def apply(c):
        writer = c.home.store('db')
        first = c.home.store_reader('db')
        writer.execute('INSERT INTO t VALUES(3)')
        assert rows(c.home.store_reader('db')) == [(1,), (2,), (3,)]
        assert rows(first) == [(1,), (2,)]

    migrate(tmp_path, apply)


def test_publication_refuses_companion_if_entry_guard_is_bypassed(store, monkeypatch):
    path, suffix = store
    member = path.with_name(path.name + suffix)
    original = path.read_bytes(), member.read_bytes()
    monkeypatch.setattr(Overlay, 'guard_companion', lambda *args, **kwargs: False)

    def apply(c):
        c.home.store('db', raw=True).execute('INSERT INTO t VALUES(3)')
        c.home.write_bytes(member.name, original[1])

    with rolled_back(StoreFamilyError, match='unexpected published SQLite companion'):
        migrate(path.parent, apply)
    log = Journal(path.parent / '.upgrade/journal.jsonl')
    assert not any(row['type'] == 'COMMIT_INTENT' for row in log.records)
    assert (path.read_bytes(), member.read_bytes()) == original


def test_writable_handle_cannot_publish_new_companion_bytes(store):
    path, suffix = store
    member = path.with_name(path.name + suffix)
    original = member.read_bytes()

    def apply(c):
        c.home.writable(member.name).write_bytes(b'changed')

    with rolled_back(StoreFamilyError, match='SQLite companion bytes changed'):
        migrate(path.parent, apply)
    assert member.read_bytes() == original


@pytest.mark.parametrize('relocate', [False, True])
@pytest.mark.parametrize('edit', ['move', 'remove'])
def test_copied_companion_is_reserved_after_directory_move(store, relocate, edit, monkeypatch):
    path, suffix = store
    # Pin the copied-family identity guard separately from recognition by file name.
    monkeypatch.setattr(Overlay, 'guard_companion', lambda *args, **kwargs: False)

    def apply(c):
        h = c.home
        h.copy_store('db', 'folder/copy')
        name = 'folder/copy' + suffix
        if relocate:
            h.move('folder', 'relocated')
            name = 'relocated/copy' + suffix
        with pytest.raises(StoreFamilyError) as caught:
            if edit == 'move':
                h.move(name, 'away')
            else:
                h.remove(name)
        assert (caught.value.path, caught.value.reason) == (name, 'member-changed')

    migrate(path.parent, apply)
    directory = 'relocated' if relocate else 'folder'
    with closing(sqlite3.connect(path.parent / directory / 'copy')) as db:
        assert rows(db) == [(1,), (2,)]


def test_raw_family_move_requires_explicit_disposition_and_undoes(tmp_path):
    for suffix in ('', '-wal', '-journal'):
        (tmp_path / ('db' + suffix)).write_bytes(('garbage' + suffix).encode())

    def apply(c):
        with pytest.raises(StoreFamilyError) as caught:
            c.home.move_store_raw('db', 'saved', companions={'-wal': 'saved/wal'})
        assert (caught.value.path, caught.value.reason) == ('db-journal', 'member-changed')
        assert c.home.exists('db') and not c.home.exists('saved')
        c.home.move_store_raw('db', 'archive/db', companions={'-wal': 'archive/log', '-journal': None})

    migrate(tmp_path, apply)
    assert (tmp_path / 'archive/db').read_bytes() == b'garbage'
    assert (tmp_path / 'archive/log').read_bytes() == b'garbage-wal'
    assert (tmp_path / 'db-journal').read_bytes() == b'garbage-journal'
    rollback(discover(tmp_path), reporter=Reporter())
    assert not (tmp_path / 'archive').exists()
    assert (tmp_path / 'db').read_bytes() == b'garbage'
    assert (tmp_path / 'db-wal').read_bytes() == b'garbage-wal'


def _raw_move(root):
    def apply(c):
        c.home.move_store_raw('db', 'saved/db', companions={'-wal': 'saved/db-wal', '-journal': None})

    migrate(root, apply)


@pytest.mark.parametrize('undo', [False, True])
@pytest.mark.parametrize('cut', [0, 1])
def test_raw_family_move_crash_recovers_as_one_pair(tmp_path, undo, cut):
    for member in ('db', 'db-wal', 'db-journal'):
        (tmp_path / member).write_bytes(member.encode())
    result = subprocess.run([sys.executable, __file__, tmp_path], capture_output=True, check=False,
                            env=os.environ | {'HERMES_UPGRADE_CRASH_IN_OP': str(cut)})
    assert result.returncode == 70, result.stderr
    inst = discover(tmp_path)
    recover(inst, rollback=undo, reporter=Reporter())
    if not undo:
        assert (tmp_path / 'saved/db').read_bytes() == b'db'
        assert (tmp_path / 'saved/db-wal').read_bytes() == b'db-wal'
        rollback(inst, reporter=Reporter())
    assert not (tmp_path / 'saved').exists()
    assert (tmp_path / 'db').read_bytes() == b'db'
    assert (tmp_path / 'db-wal').read_bytes() == b'db-wal'
    assert (tmp_path / 'db-journal').read_bytes() == b'db-journal'


if __name__ == '__main__':
    _raw_move(Path(sys.argv[1]))
