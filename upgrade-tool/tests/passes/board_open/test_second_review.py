"""Tagged startup and exceptional-board oracles from the second review."""

import hashlib
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import pytest
from test_board_faults import Fault
from test_board_open import migrate

from hermes_upgrade.engine.api import VerificationError
from hermes_upgrade.engine.home import View
from hermes_upgrade.engine.runner import MigrationRolledBackError
from hermes_upgrade.passes import board_open
from hermes_upgrade.passes.board_open_memory import Member, backup_corrupt
from hermes_upgrade.passes.machine import Machine


def named(root, slug):
    directory = root / 'kanban' / 'boards' / slug
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'board.json').write_text('{}')
    return directory / 'kanban.db'


def sql(path, statement):
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.executescript(statement)


def snap(path):
    return path.read_bytes(), path.stat().st_ino, path.stat().st_mtime_ns


@pytest.mark.parametrize('target', ['0.20.1', '0.21.0', '1.0.2'])
def test_estop_prevents_dispatcher_board_opens(tmp_path, target):
    # The pause gate surrounds the tick, not only dispatch_once.
    (tmp_path / 'ESTOP').touch()
    sibling = named(tmp_path, 'other')
    assert migrate(tmp_path, target) == (True, ())
    assert not sibling.exists() and not (tmp_path / 'kanban.db').exists()


def test_yaml_db_path_is_not_a_pin(tmp_path):
    (tmp_path / 'config.yaml').write_text('kanban: {db_path: /outside.db}\n')
    assert migrate(tmp_path, '1.0.2') == (False, ())
    assert (tmp_path / 'kanban.db').exists()


@pytest.mark.parametrize('persisted', [False, True])
def test_kanban_home_selects_both_default_and_registry(tmp_path, monkeypatch, persisted):
    umbrella = tmp_path / 'other-root'
    expected = named(umbrella, 'selected')
    unselected = named(tmp_path, 'unselected')
    if persisted:
        (tmp_path / '.env').write_text(f'HERMES_KANBAN_HOME={umbrella}\n')
    else:
        monkeypatch.setenv('HERMES_KANBAN_HOME', str(umbrella))
    assert migrate(tmp_path, '1.0.2') == (False, ())
    assert expected.exists() and (umbrella / 'kanban.db').exists()
    assert not unselected.exists() and not (tmp_path / 'kanban.db').exists()


def test_standalone_flag_alone_does_not_select_named_startup(tmp_path):
    profile = tmp_path / 'profiles' / 'p'
    profile.mkdir(parents=True)
    (profile / 'SOUL.md').write_text('# Profile')
    (profile / 'config.yaml').write_text('gateway: {standalone: true}\n')
    (profile / 'gateway_state.json').write_text('{"desired_state":"running"}')
    (profile / '.env').write_text(f'HERMES_KANBAN_DB={profile / "another.db"}\n')
    (tmp_path / 'config.yaml').write_text('kanban: {dispatch_in_gateway: false}\n')
    assert migrate(tmp_path, '1.0.2') == (True, ())
    assert not (profile / 'another.db').exists()


@pytest.mark.parametrize('target', ['0.20.1', '0.21.6', '1.0.2'])
@pytest.mark.parametrize('invalid', [True, False])
def test_default_metadata_fallback_rereads_default(tmp_path, target, invalid):
    default_meta = named(tmp_path, 'default').with_name('board.json')
    default_meta.write_bytes(b'\xff' if invalid else b'{"archived": "yes"}')
    sibling = named(tmp_path, 'other')
    assert migrate(tmp_path, target) == (invalid, ())
    assert sibling.exists() is not invalid
    assert (tmp_path / 'kanban.db').exists() is not invalid


@pytest.mark.parametrize('position', [0, 1, 2])
@pytest.mark.parametrize('boundary', ['inspect', 'configure'])
def test_board_open_failure_does_not_exit_siblings(tmp_path, monkeypatch, position, boundary):
    boards = [tmp_path / 'kanban.db', named(tmp_path, 'a'), named(tmp_path, 'z')]
    failing = boards[position]
    sql(failing, 'CREATE TABLE source(x)')
    before = snap(failing)
    symbol, member_pos = {'inspect': ('_inspect', 0), 'configure': ('_configure', 2)}[boundary]
    original = getattr(board_open, symbol)

    def fail_phase(*args):
        if args[member_pos].home.location(args[member_pos].key) == str(failing):
            raise sqlite3.OperationalError('busy')
        return original(*args)

    monkeypatch.setattr(board_open, symbol, fail_phase)
    skipped, owed = migrate(tmp_path, '1.0.2')
    assert not skipped and len(owed) == 1 and 'board open stopped' in owed[0].message
    assert snap(failing) == before
    for path in set(boards) - {failing}:
        with closing(sqlite3.connect(path)) as db:
            assert db.execute('SELECT count(*) FROM tasks').fetchone() == (0,)


def test_upgrade_verification_fault_is_not_a_board_local_error(tmp_path, monkeypatch):
    sibling = named(tmp_path, 'a')

    def fail(*args):
        raise VerificationError('stage recovery invariant')

    monkeypatch.setattr(View, 'store', fail)
    with pytest.raises(MigrationRolledBackError, match='stage recovery invariant'):
        migrate(tmp_path, '1.0.2')
    assert not sibling.exists()


_BROKEN = '''
import sqlite3, sys
from contextlib import closing
with closing(sqlite3.connect(sys.argv[1], autocommit=True)) as db:
    db.create_collation('NOCASE', lambda a, b: (a < b) - (a > b))
    db.executescript("""CREATE TABLE sample(x TEXT);
    CREATE INDEX idx_sample ON sample(x COLLATE NOCASE);
    INSERT INTO sample VALUES ('1'),('2'),('3'),('4'),('5');""")
    if len(sys.argv) > 2:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE pending_wal(y)')
        __import__('os')._exit(0)
'''


def broken(path, *, wal=False):
    subprocess.run([sys.executable, '-c', _BROKEN, str(path), *(['wal'] if wal else [])], check=True)


def test_failed_configuration_after_successful_reindex_publishes_clean_repair(tmp_path, monkeypatch):
    failing = tmp_path / 'kanban.db'
    sibling = named(tmp_path, 'sibling')
    broken(failing)
    old = snap(failing)
    original = board_open._configure

    def failing_config(db, ctx, member, machine):
        if member.key == 'kanban.db':
            assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
            raise sqlite3.OperationalError('configuration failed')
        original(db, ctx, member, machine)

    monkeypatch.setattr(board_open, '_configure', failing_config)
    skipped, owed = migrate(tmp_path, '1.0.2')
    assert not skipped and len(owed) == 1 and sibling.exists()
    with closing(sqlite3.connect(failing)) as db:
        assert db.execute("PRAGMA integrity_check").fetchall() == [("ok",)]
    (backup,) = tmp_path.glob('kanban.db.corrupt.*.bak')
    assert backup.read_bytes() == old[0]


def test_backup_uses_closed_probe_checkpoint_image(tmp_path, monkeypatch):
    board = tmp_path / 'kanban.db'
    broken(board, wal=True)
    family = tuple(Path(str(board) + suffix) for suffix in ('', '-wal', '-shm'))
    before = tuple(snap(p) for p in family)
    oracle = tmp_path / 'oracle.db'
    for suffix, old in zip(('', '-wal', '-shm'), before, strict=True):
        Path(str(oracle) + suffix).write_bytes(old[0])
    with closing(sqlite3.connect(oracle, autocommit=True)) as db:
        assert db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]
    expected = oracle.read_bytes()
    assert expected != before[0][0]
    assert not Path(str(oracle) + '-wal').exists()
    digest = hashlib.sha256(expected).hexdigest()[:16]

    def fail(*args):
        raise sqlite3.OperationalError('reindex failed')

    monkeypatch.setattr(board_open, 'repair_indexes', fail)
    for _ in range(2):
        assert len(migrate(tmp_path, '1.0.2')[1]) == 1
        assert tuple(snap(p) for p in family) == before
        (backup,) = tmp_path.glob('kanban.db.corrupt.*')
        assert backup.name == f'kanban.db.corrupt.{digest}.bak'
        assert backup.read_bytes() == expected


@pytest.mark.parametrize('failed_suffix', ['', '-wal'])
def test_diagnostic_copy_failure_main_aborts_sidecars_are_best_effort(tmp_path, monkeypatch, failed_suffix):
    class CopyView:
        def location(self, key=''):
            return str(tmp_path / key)

        def writable(self, key):
            return tmp_path / key

        def exists(self, key):
            return (tmp_path / key).exists()

        is_file = exists

        def glob(self, key):
            return ()

        def create(self, key):
            path = tmp_path / key
            path.touch()
            return path

        def discard(self, key):
            (tmp_path / key).unlink()

    from hermes_upgrade.passes import board_open_memory as memory

    copy = memory.copyfileobj

    def fail(source, destination):
        if Path(source.name).name == 'kanban.db' + failed_suffix:
            raise OSError('copy2 failed')
        copy(source, destination)

    monkeypatch.setattr(memory, 'copyfileobj', fail)
    for suffix in ('', '-wal', '-shm'):
        (tmp_path / f'kanban.db{suffix}').write_bytes(suffix.encode())
    backup_corrupt(Member(CopyView(), 'kanban.db'))
    assert sorted(p.name.rsplit('.bak', 1)[1] for p in tmp_path.glob('*.bak*')) == (
        [] if failed_suffix == '' else ['', '-shm']
    )


def test_known_difference_backup_copy2_mtime_not_preserved(tmp_path):
    board = tmp_path / 'kanban.db'
    broken(board)
    old_mtime = 1_600_000_000_000_000_000
    os.utime(board, ns=(old_mtime, old_mtime))
    assert migrate(tmp_path, '1.0.2') == (False, ())
    (backup,) = tmp_path.glob('kanban.db.corrupt.*.bak')
    assert backup.stat().st_mtime_ns != 1_600_000_000_000_000_000


@pytest.mark.parametrize('target', ['0.20.1', '1.0.2'])
@pytest.mark.parametrize('managed', ['.managed', 'HERMES_CONTAINER'])
def test_owner_repair_runs_before_header_even_in_managed_or_container(tmp_path, monkeypatch, target, managed):
    if not Machine.current().platform.posix_modes:
        pytest.skip('POSIX owner write bits')
    board = tmp_path / 'kanban.db'
    board.write_bytes(b'not SQLite')
    board.chmod(0o400)
    if managed == '.managed':
        (tmp_path / managed).touch()
    else:
        monkeypatch.setenv(managed, '1')
    original = board_open._inspect
    writes = []

    def inspect(member, set_wal):
        if member.home.info(member.key).mode & 0o200:
            writes.append(member.key)
        return original(member, set_wal)

    real_machine = Machine.current()
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: replace(real_machine, user_id=1000)))
    monkeypatch.setattr(board_open, '_inspect', inspect)
    assert len(migrate(tmp_path, target)[1]) == 1
    assert writes == ['kanban.db']
    assert board.stat().st_mode & 0o777 == 0o600


@pytest.mark.parametrize('target', ['0.20.1', '1.0.2'])
@pytest.mark.parametrize('mode', ['persist', 'wal', None])
def test_vulnerable_runtime_delete_command_is_bounded(target, mode):
    db = Fault({'PRAGMA journal_mode': [mode], 'PRAGMA busy_timeout': [876],
                'PRAGMA journal_mode=DELETE': ['delete']})
    board_open._activate_wal(db, target, Machine.current(), False, False, vulnerable=True)
    assert db.calls == ['PRAGMA journal_mode'] + ([] if mode != 'persist' else [
        'PRAGMA busy_timeout', 'PRAGMA busy_timeout=0',
        'PRAGMA journal_mode=DELETE', 'PRAGMA busy_timeout=876',
    ])


def test_fixed_runtime_unknown_does_not_issue_mode_command():
    db = Fault({'PRAGMA journal_mode': [sqlite3.OperationalError('database is locked')]})
    mode = board_open._activate_wal(db, '1.0.2', Machine.current(), False, False, cross_vm_mount=True)
    assert mode == 'unknown'
    assert db.calls == ['PRAGMA journal_mode']


def test_named_board_alias_resolves_physical_profile_path_once(tmp_path, monkeypatch):
    profile = tmp_path / 'profiles' / 'p'
    profile.mkdir(parents=True)
    (profile / 'SOUL.md').write_text('# p')
    (profile / 'board.json').write_text('{}')
    (tmp_path / 'kanban' / 'boards').mkdir(parents=True)
    try:
        for slug in ('alias', 'alias2'):
            (tmp_path / 'kanban' / 'boards' / slug).symlink_to(profile, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip('directory symlinks unavailable')
    original = board_open._configure
    physical = []

    def record(db, ctx, member, machine):
        physical.append(member.home.location(member.key))
        original(db, ctx, member, machine)

    monkeypatch.setattr(board_open, '_configure', record)
    assert migrate(tmp_path, '1.0.2') == (False, ())
    assert physical == [str(tmp_path / 'kanban.db'), str(profile / 'kanban.db')]


def test_absolute_pin_with_parent_components(tmp_path):
    (tmp_path / 'other').mkdir()
    path = tmp_path / 'other' / '..' / 'selected.db'
    (tmp_path / '.env').write_text(f'HERMES_KANBAN_DB={path}\n')
    assert migrate(tmp_path, '1.0.2') == (False, ())
    assert (tmp_path / 'selected.db').exists() and not (tmp_path / 'kanban.db').exists()
