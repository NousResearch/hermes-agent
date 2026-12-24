"""Tagged startup and exceptional-board oracles from the second review."""

import hashlib
import os
import sqlite3
import subprocess
import sys
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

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


_FAMILIES = ('wal', 'wal-without-shm', 'wal-and-journal', 'empty-wal', 'none')


def damaged_family(board, kind):
    """A board with a damaged index whose recovery sidecars are of the given kind."""
    broken(board, wal=kind in ('wal', 'wal-without-shm'))
    if kind == 'wal-without-shm':
        Path(f'{board}-shm').unlink()
    elif kind == 'wal-and-journal':
        # A rollback-mode board stopped inside a transaction: the hot journal undoes the update.
        code = ("import sqlite3,os,sys; c=sqlite3.connect(sys.argv[1], autocommit=True);"
                "c.create_collation('NOCASE', lambda a, b: (a < b) - (a > b));"
                "c.execute('pragma cache_size=1'); c.execute('begin immediate');"
                "c.execute(\"insert into sample select printf('%01000d', value) from json_each('[' || "
                "(select group_concat(x) from (with recursive n(x) as (values(1) union all select x+1 from n "
                "where x<200) select x from n)) || ']')\"); os._exit(0)")
        subprocess.run([sys.executable, '-c', code, str(board)], check=True)
        assert Path(f'{board}-journal').stat().st_size
    elif kind == 'empty-wal':
        Path(f'{board}-wal').touch()
    paths = (Path(str(board) + suffix) for suffix in ('', '-wal', '-shm', '-journal'))
    return tuple(p for p in paths if p.exists())


@pytest.mark.parametrize('kind', _FAMILIES)
def test_backup_name_declared_at_admission_is_the_apply_image(tmp_path, monkeypatch, kind):
    """Owner ruling item 2 = A: admission asks the engine for the recovered image's digest."""
    family = damaged_family(tmp_path / 'kanban.db', kind)
    before = tuple(snap(p) for p in family)
    declared, hashed = [], []
    original = View.store_digest

    def digest(view, rel):
        declared.append(original(view, rel))
        return declared[-1]

    def fail(*args):
        raise sqlite3.OperationalError('reindex failed')

    real = board_open.backup_corrupt

    def backup(member, plan):
        hashed.append(hashlib.sha256(member.home.writable(member.key).read_bytes()).hexdigest())
        return real(member, plan)

    monkeypatch.setattr(View, 'store_digest', digest)
    monkeypatch.setattr(board_open, 'repair_indexes', fail)
    monkeypatch.setattr(board_open, 'backup_corrupt', backup)
    for _ in range(2):
        assert len(migrate(tmp_path, '1.0.2')[1]) == 1
        assert tuple(snap(p) for p in family) == before
        backup_file, *companions = sorted(tmp_path.glob('kanban.db.corrupt.*'))
        # v2026.8.13 kanban_db.py:2005-2016 copies the entries the failed open left beside the board; SQLite
        # neither uses nor removes an empty -wal beside a board in rollback mode.
        assert [p.name for p in companions] == [f'{backup_file.name}-wal'] * (kind == 'empty-wal')
        image = hashlib.sha256(backup_file.read_bytes()).hexdigest()
        assert backup_file.name == f'kanban.db.corrupt.{image[:16]}.bak'
        assert declared and set(declared) == set(hashed) == {image}
    recovered = kind in ('wal', 'wal-without-shm', 'wal-and-journal')
    assert (image != hashlib.sha256(before[0][0]).hexdigest()) is recovered


@pytest.mark.parametrize('kind', _FAMILIES)
def test_backup_under_an_undeclared_name_is_not_written(tmp_path, monkeypatch, kind):
    """If admission and apply disagree on the image, no backup is written or claimed (K12).

    The index repair goes on without one, as the release does ("<backup failed>",
    v2026.8.13:hermes_cli/kanban_db.py:2160-2186).
    """
    board = tmp_path / 'kanban.db'
    damaged_family(board, kind)
    monkeypatch.setattr(View, 'store_digest', lambda view, rel: '0' * 64)
    (owed,) = migrate(tmp_path, '1.0.2')[1]
    assert owed.message.startswith('K12: kanban.db: ') and 'none was written' in owed.message
    assert not list(tmp_path.glob('kanban.db.corrupt.*'))
    with closing(sqlite3.connect(board)) as db:
        assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]


def test_prune_with_a_recovered_family_goes_through_declared_destinations(tmp_path, monkeypatch):
    family = damaged_family(tmp_path / 'kanban.db', 'wal')
    before = tuple(snap(p) for p in family)
    old = [tmp_path / f'kanban.db.corrupt.{i:016x}.bak' for i in range(11)]
    for i, path in enumerate(old):
        path.write_bytes(b'old')
        stamp = (1_600_000_000 + i) * 1_000_000_000
        os.utime(path, ns=(stamp, stamp))
    Path(f'{old[0]}-wal').write_bytes(b'companion')

    def fail(*args):
        raise sqlite3.OperationalError('reindex failed')

    monkeypatch.setattr(board_open, 'repair_indexes', fail)
    assert len(migrate(tmp_path, '1.0.2')[1]) == 1
    assert tuple(snap(p) for p in family) == before
    kept = {p.name for p in tmp_path.glob('kanban.db.corrupt.*')}
    assert {p.name for p in old[2:]} < kept and len(kept) == 10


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

        def info(self, key):
            return SimpleNamespace(kind='file', size=1, mode=None)

        def store_digest(self, key):
            return hashlib.sha256((tmp_path / key).read_bytes()).hexdigest()

        def read_bytes(self, key):
            if key == 'kanban.db' + failed_suffix:
                raise OSError('copy2 failed')
            return (tmp_path / key).read_bytes()

        def glob(self, key):
            return ()

        def create(self, key):
            path = tmp_path / key
            path.touch()
            return path

        def savepoint(self, key):
            return (tmp_path / key).unlink

    from hermes_upgrade.passes import board_open_memory as memory

    copy = memory.copyfileobj

    def fail(source, destination):
        if Path(source.name).name == 'kanban.db' + failed_suffix:
            raise OSError('copy2 failed')
        copy(source, destination)

    monkeypatch.setattr(memory, 'copyfileobj', fail)
    for suffix in ('', '-wal', '-shm'):
        (tmp_path / f'kanban.db{suffix}').write_bytes(suffix.encode())
    member = Member(CopyView(), 'kanban.db')
    backup_corrupt(member, memory.plan_backup(member.home, member.key))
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


def test_prune_removes_oldest_backups_through_declared_destinations(tmp_path):
    board = tmp_path / 'kanban.db'
    broken(board)
    old = [tmp_path / f'kanban.db.corrupt.{i:016x}.bak' for i in range(11)]
    for i, path in enumerate(old):
        path.write_bytes(b'old')
        stamp = (1_600_000_000 + i) * 1_000_000_000
        os.utime(path, ns=(stamp, stamp))
    Path(f'{old[0]}-wal').write_bytes(b'companion')
    Path(f'{old[1]}-shm').write_bytes(b'companion')
    assert migrate(tmp_path, '1.0.2') == (False, ())
    kept = {p.name for p in tmp_path.glob('kanban.db.corrupt.*')}
    assert {p.name for p in old[2:]} < kept and len(kept) == 10
    assert all(p.read_bytes() == b'old' for p in old[2:])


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
