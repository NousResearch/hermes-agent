"""Board failures stay local; committed tagged SQLite statements survive."""

import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace

import pytest
from test_board_faults import Fault
from test_board_open import migrate
from test_second_review import broken, named, snap, sql

from hermes_upgrade.engine.home import View
from hermes_upgrade.engine.runner import MigrationRolledBackError
from hermes_upgrade.engine.txn import Context
from hermes_upgrade.passes import board_open
from hermes_upgrade.passes.machine import Machine


def test_known_difference_unwritable_board_directory_is_withheld(tmp_path):
    if not Machine.current().platform.posix_modes:
        pytest.skip('requires mode bits')
    board = named(tmp_path, 'a')
    sibling = named(tmp_path, 'z')
    sql(board, 'CREATE TABLE source(x)')
    before = snap(board)
    board.parent.chmod(0o500)
    try:
        skipped, owed = migrate(tmp_path, '1.0.2')
        assert not skipped and len(owed) == 1
        assert board.parent.stat().st_mode & 0o777 == 0o500
        assert snap(board) == before
        assert sibling.is_file() and (tmp_path / 'kanban.db').is_file()
    finally:
        board.parent.chmod(0o700)


@pytest.mark.parametrize('target', ['0.21.2', '0.21.3', '0.21.6', '0.22.2', '0.22.1', '1.0.2'])
@pytest.mark.parametrize('cross', [False, True])
def test_fixed_runtime_unknown_never_sets_mode(target, cross):
    db = Fault({'PRAGMA journal_mode': [sqlite3.OperationalError('database is locked')]})
    mode = board_open._activate_wal(db, target, Machine.current(), not cross, False, cross_vm_mount=cross)
    assert mode == 'unknown'
    assert db.calls == ['PRAGMA journal_mode']


@pytest.mark.parametrize('target', ['0.20.1', '1.0.2'])
def test_tagged_autocommit_prefix_survives_trigger_abort(tmp_path, target):
    # The tagged ALTER and UPDATE are separate autocommits; the UPDATE is first-add only.
    board = tmp_path / 'kanban.db'
    sibling = named(tmp_path, 'z')
    sql(board, '''CREATE TABLE kanban_notify_subs(task_id TEXT, platform TEXT, chat_id TEXT,
        thread_id TEXT DEFAULT '', last_event_id INTEGER DEFAULT 0, created_at INTEGER,
        PRIMARY KEY(task_id,platform,chat_id,thread_id));
        INSERT INTO kanban_notify_subs(task_id,platform,chat_id,created_at) VALUES('t','slack','c',1);
        CREATE TRIGGER reject_update BEFORE UPDATE ON kanban_notify_subs BEGIN
          SELECT RAISE(ABORT,'no update'); END;''')
    skipped, owed = migrate(tmp_path, target)
    assert not skipped and len(owed) == 1 and sibling.exists()
    with closing(sqlite3.connect(board)) as db:
        assert db.execute('SELECT delivery_mode FROM kanban_notify_subs').fetchall() == [('notify',)]
        assert 'chat_type' not in {row[1] for row in db.execute('PRAGMA table_info(kanban_notify_subs)')}
    assert not migrate(tmp_path, target)[1]
    with closing(sqlite3.connect(board)) as db:
        assert db.execute('SELECT delivery_mode FROM kanban_notify_subs').fetchall() == [('notify',)]


@pytest.mark.parametrize('fault', [OSError(5, 'I/O error'), RuntimeError('open failed')])
def test_tagged_configure_fault_keeps_sibling(tmp_path, monkeypatch, fault):
    sibling = named(tmp_path, 'z')
    board = tmp_path / 'kanban.db'
    sql(board, 'CREATE TABLE source(x)')
    before = snap(board)
    configure = board_open._configure

    def fail(db, ctx, member, machine):
        if member.key == 'kanban.db':
            raise fault
        configure(db, ctx, member, machine)

    monkeypatch.setattr(board_open, '_configure', fail)
    assert len(migrate(tmp_path, '1.0.2')[1]) == 1
    assert sibling.exists() and snap(board) == before


def test_self_linked_default_does_not_prevent_sibling(tmp_path):
    sibling = named(tmp_path, 'z')
    board = tmp_path / 'kanban.db'
    try:
        board.symlink_to(board.name)
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')
    assert len(migrate(tmp_path, '1.0.2')[1]) == 1
    assert sibling.exists() and board.readlink().name == board.name


def test_engine_staging_io_error_stays_fatal(tmp_path, monkeypatch):
    sibling = named(tmp_path, 'z')

    def fail(*args):
        raise OSError(5, 'stage copy failed')

    monkeypatch.setattr(View, 'store', fail)
    with pytest.raises(MigrationRolledBackError, match='stage copy failed'):
        migrate(tmp_path, '1.0.2')
    assert not sibling.exists()


def test_writer_never_stages_board_with_exterior_wal(tmp_path, monkeypatch):
    root = tmp_path / 'home'
    root.mkdir()
    board, sibling = root / 'kanban.db', named(root, 'z')
    sql(board, 'CREATE TABLE source(x)')
    outside = tmp_path / 'outside-wal'
    outside.write_bytes(b'outside')
    try:
        board.with_name('kanban.db-wal').symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')
    original = snap(board)
    inspect = board_open._inspect

    def fenced(member, set_wal):
        assert member.key != 'kanban.db'
        return inspect(member, set_wal)

    monkeypatch.setattr(board_open, '_inspect', fenced)
    assert len(migrate(root, '1.0.2')[1]) == 1
    assert sibling.exists() and snap(board) == original and outside.read_bytes() == b'outside'


@pytest.mark.parametrize('raw', ['[broken', 'null', '[]', '${UNSET_VAR}', 'directory',
                                 'kanban: {dispatch_in_gateway: "${UNSET_VAR}"}',
                                 'kanban: "${UNSET_VAR}"'])
def test_unknown_dispatch_config_does_not_open(tmp_path, raw):
    path = tmp_path / 'config.yaml'
    if raw == 'directory':
        path.mkdir()
    else:
        path.write_text(raw)
    skipped, owed = migrate(tmp_path, '1.0.2')
    unresolved = raw.startswith('kanban:')
    assert skipped is not unresolved
    assert [issue.message.split(':', 1)[0] for issue in owed] == (['K15'] if unresolved else [])
    assert not (tmp_path / 'kanban.db').exists()


@pytest.mark.parametrize('key', ['HERMES_KANBAN_DISPATCH_IN_GATEWAY', 'HERMES_KANBAN_DB'])
def test_dispatch_environment_winners(tmp_path, monkeypatch, key):
    board = tmp_path / 'pinned.db'
    monkeypatch.setenv(key, 'off' if key.endswith('GATEWAY') else str(board))
    skip = key.endswith('GATEWAY')
    assert migrate(tmp_path, '1.0.2') == (skip, ())
    assert board.exists() is not skip and not (tmp_path / 'kanban.db').exists()


def test_external_umbrella_does_not_hide_default_local_pin(tmp_path, monkeypatch):
    root = tmp_path / 'home'
    root.mkdir()
    board = root / 'pinned.db'
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(tmp_path / 'outside'))
    (root / '.env').write_text(f'HERMES_KANBAN_DB={board}\n')
    assert migrate(root, '1.0.2') == (False, ())
    assert board.exists() and not (tmp_path / 'outside').exists()


def test_hardlinked_board_members_are_withheld_together(tmp_path, monkeypatch):
    board, other, sibling = tmp_path / 'kanban.db', named(tmp_path, 'a'), named(tmp_path, 'z')
    third = named(tmp_path, 'b')
    sql(board, 'CREATE TABLE source(x)')
    try:
        other.hardlink_to(board)
        third.hardlink_to(board)
    except (OSError, NotImplementedError):
        pytest.skip('requires hard links')
    before = snap(board)
    emitted = []
    owe = Context.owe

    def observe(ctx, kind, message):
        if 'K14:' in message:
            emitted.append(message)
        owe(ctx, kind, message)

    monkeypatch.setattr(Context, 'owe', observe)
    skipped, owed = migrate(tmp_path, '1.0.2')
    assert not skipped and len(owed) == 1
    keys = ', '.join(path.relative_to(tmp_path).as_posix() for path in (board, other, third))
    assert owed[0].message == f'board-open: K14: hard-linked board group withheld: {keys}'
    assert emitted == [owed[0].message]
    assert snap(board) == snap(other) == snap(third) == before
    assert sibling.exists()


@pytest.mark.parametrize('kind', ['header', 'corrupt', 'no-index', 'configure', 'pending', 'after-reindex'])
def test_preflight_file_mode_survives_board_failure(tmp_path, monkeypatch, kind):
    machine = Machine.current()
    if not machine.platform.posix_modes:
        pytest.skip('requires mode bits')
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: replace(machine, user_id=1000)))
    board = tmp_path / 'kanban.db'
    sibling = named(tmp_path, 'z')
    if kind == 'header':
        board.write_bytes(b'bad SQLite header')
    elif kind in {'corrupt', 'no-index', 'after-reindex'}:
        broken(board)
    else:
        sql(board, 'CREATE TABLE source(x)')
    board.chmod(0o400)
    before = snap(board)
    if kind == 'corrupt':
        def fail_repair(*args):
            raise sqlite3.OperationalError('REINDEX failed')

        monkeypatch.setattr(board_open, 'repair_indexes', fail_repair)
    if kind == 'no-index':
        monkeypatch.setattr(board_open, 'repairable_indexes', lambda messages: ())
    if kind == 'pending':
        configure = board_open._configure

        def deny_schema_read(db, ctx, member, seen_machine):
            configure(db, ctx, member, seen_machine)
            if member.key == 'kanban.db':
                # The first pending query fails after a completed open, before any tagged SQL.
                db.set_authorizer(lambda event, table, *_: sqlite3.SQLITE_DENY
                                  if event == sqlite3.SQLITE_READ and table == 'sqlite_master'
                                  else sqlite3.SQLITE_OK)

        monkeypatch.setattr(board_open, '_configure', deny_schema_read)
    if kind in {'configure', 'after-reindex'}:
        configure = board_open._configure

        def fail_config(db, ctx, member, seen_machine):
            if member.key == 'kanban.db':
                assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
                if kind == 'after-reindex':
                    raise PermissionError('open failed after REINDEX')
                raise sqlite3.OperationalError('configure failed')
            configure(db, ctx, member, seen_machine)

        monkeypatch.setattr(board_open, '_configure', fail_config)
    assert len(migrate(tmp_path, '1.0.2')[1]) == 1
    assert board.stat().st_mode & 0o777 == 0o600
    if kind == 'after-reindex':
        with closing(sqlite3.connect(board)) as db:
            assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
    else:
        assert snap(board) == before
    assert sibling.exists()


def test_zero_length_main_with_stopped_wal_matches_private_sqlite_open(tmp_path):
    # The tagged health check skips empty mains; SQLite, not K01, handles this family.
    board = tmp_path / 'kanban.db'
    subprocess.run([sys.executable, '-c', '''
import os, sqlite3, sys
db = sqlite3.connect(sys.argv[1], autocommit=True)
db.execute('PRAGMA journal_mode=WAL')
db.execute('CREATE TABLE stale_wal(x)')
os._exit(0)
''', str(board)], check=True)
    board.write_bytes(b'')
    oracle = tmp_path / 'oracle.db'
    for suffix in ('', '-wal', '-shm'):
        board.with_name(oracle.name + suffix).write_bytes(board.with_name(board.name + suffix).read_bytes())
    sql(oracle, 'CREATE TABLE opener_witness(x)')
    with closing(sqlite3.connect(oracle)) as db:
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name='stale_wal'").fetchone()
    assert migrate(tmp_path, '1.0.2') == (False, ())
    with closing(sqlite3.connect(board)) as db:
        assert db.execute('SELECT count(*) FROM tasks').fetchone() == (0,)
        assert not db.execute("SELECT 1 FROM sqlite_schema WHERE name='stale_wal'").fetchone()
    assert not list(tmp_path.glob('kanban.db.corrupt.*'))
    assert migrate(tmp_path, '1.0.2') == (True, ())
