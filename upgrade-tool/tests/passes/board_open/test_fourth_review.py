"""Tagged opener failure boundaries, including faults introduced by the engine."""

import hashlib
import sqlite3
from contextlib import closing
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from test_board_faults import Fault
from test_board_open import migrate
from test_second_review import broken, named, sql

from hermes_upgrade import RELEASES
from hermes_upgrade.cli import Exit, _completion, _sections
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import api
from hermes_upgrade.engine.home import View, discover, readonly_views
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.engine.txn import Context
from hermes_upgrade.passes import board_open, plan
from hermes_upgrade.passes import board_open_memory as memory
from hermes_upgrade.passes.api import Member, Registry
from hermes_upgrade.passes.board_open_memory import family_status
from hermes_upgrade.passes.machine import Machine


def test_blocked_pin_parent_does_not_stage(tmp_path):
    if not Machine.current().platform.posix_modes:
        pytest.skip('requires mode bits')
    sibling = named(tmp_path, 'z')
    directory = tmp_path / 'kanban'
    pin = directory / 'nested/pin.db'
    # Exercise the blocked member alongside an independently selected writable member.
    discover_members = board_open.members
    def candidates(ctx):
        yield Member(ctx.root, 'kanban/nested/pin.db')
        yield from discover_members(ctx)

    binding = replace(board_open.BINDING, members=candidates)
    registry = Registry(plan.PLANS, plan.PASSES, {'board-open': binding}, board_open.VARIANTS)
    installation = discover(tmp_path)
    migration = api.Migration('1.0.1', '1.0.2', registry.complete_steps('1.0.2'))
    directory.chmod(0o500)
    try:
        evidence = detect(installation)
        outcome = run(installation, [migration], reporter=Mock(spec=api.Reporter), evidence=evidence)
        owed = outcome.owed
        assert len(owed) == 1 and 'owner-writable' in owed[0].message
        assert not pin.parent.exists() and sibling.exists()
        assert (tmp_path / 'kanban.db').exists()
        # A real dispatcher DB pin redirects every slug to one destination.
        (tmp_path / '.env').write_text(f'HERMES_KANBAN_DB={pin}\n')
        assert len(migrate(tmp_path, '1.0.2')[1]) == 1
        assert not pin.parent.exists()
    finally:
        directory.chmod(0o700)


@pytest.mark.parametrize('target', ['0.20.1', '0.21.6', '1.0.2'])
@pytest.mark.parametrize('linked', [False, True])
def test_nonsearchable_outer_ancestor_is_checked_before_descendants(tmp_path, monkeypatch, target, linked):
    if not Machine.current().platform.posix_modes:
        pytest.skip('requires mode bits')
    sibling = named(tmp_path, 'z')
    blocked = tmp_path / 'blocked'
    blocked.mkdir()
    another = named(tmp_path, 'q')
    key = 'blocked/a/b/c/new.db'
    if linked:
        (blocked / 'inner').mkdir()
        (tmp_path / 'link').symlink_to('blocked/inner', target_is_directory=True)
        key = 'link/a/new.db'
    original = View.info

    def info(view, key='', **kwargs):
        below = key.startswith('blocked/') or key.startswith('link/')
        follows_link = key == 'link' and kwargs.get('follow_symlinks', True)
        if below or follows_link:
            raise PermissionError('descendant not searchable')
        return original(view, key, **kwargs)

    def candidates(ctx):
        yield Member(ctx.root, key)
        yield from board_open.members(ctx)

    binding = replace(board_open.BINDING, members=candidates)
    registry = Registry(plan.PLANS, plan.PASSES, {'board-open': binding}, board_open.VARIANTS)
    installation = discover(tmp_path)
    evidence = detect(installation)
    migration = api.Migration(RELEASES[RELEASES.index(target) - 1], target, registry.complete_steps(target))
    previous = blocked.stat().st_mode & 0o777
    blocked.chmod(0o600)
    try:
        monkeypatch.setattr(View, 'info', info)
        result = run(installation, [migration], reporter=Mock(spec=api.Reporter), evidence=evidence)
        assert len(result.owed) == 1 and 'searchable' in result.owed[0].message
        (tmp_path / '.env').write_text(f'HERMES_KANBAN_DB=${{HERMES_HOME}}/{key}\n')
        assert len(migrate(tmp_path, target)[1]) == 1
    finally:
        blocked.chmod(previous)
    assert not list(blocked.rglob('*.db')) and sibling.is_file() and another.is_file()


@pytest.mark.parametrize('target', ['0.20.1', '0.21.6', '1.0.2'])
@pytest.mark.parametrize('directory,mode', [
    ('kanban/boards', 0), ('kanban/boards', 0o400), ('kanban', 0o600), ('kanban', 0), ('link', 0o600),
])
def test_stored_registry_permissions_select_only_default(tmp_path, monkeypatch, target, directory, mode):
    if not Machine.current().platform.posix_modes:
        pytest.skip('requires mode bits')
    board = named(tmp_path, 'z')
    blocked = tmp_path / directory
    if directory == 'link':
        (tmp_path / 'kanban').rename(blocked)
        (tmp_path / 'kanban').symlink_to('link', target_is_directory=True)
    original = View.info

    def info(view, key='', **kwargs):
        if view.location(key).startswith(str(blocked) + '/'):
            raise PermissionError('stored mode denies descendant search')
        return original(view, key, **kwargs)

    old_mode = blocked.stat().st_mode & 0o777
    blocked.chmod(mode)
    try:
        monkeypatch.setattr(View, 'info', info)
        assert migrate(tmp_path, target) == (False, ())
    finally:
        blocked.chmod(old_mode)
    assert (tmp_path / 'kanban.db').is_file() and not board.exists()


@pytest.mark.parametrize('method', ['store', 'store-damaged', 'store_reader', 'location', 'writable'])
def test_engine_origin_aborts_pair_with_cause(tmp_path, monkeypatch, method):
    sibling = named(tmp_path, 'z')
    board = tmp_path / 'kanban.db'
    if method in {'writable', 'store-damaged'}:
        broken(board)
    else:
        sql(board, 'CREATE TABLE source(x)')
    method = 'store' if method == 'store-damaged' else method
    original = getattr(View, method)

    def fail(view, key='', *args, **kwargs):
        if key == 'kanban.db':
            if method == 'store':
                raise sqlite3.OperationalError('private checkpoint failed')
            raise OSError(5, f'engine {method} failed')
        return original(view, key, *args, **kwargs)

    monkeypatch.setattr(View, method, fail)
    cause = 'private checkpoint failed' if method == 'store' else f'engine {method} failed'
    with pytest.raises(MigrationRolledBackError, match=cause):
        migrate(tmp_path, '1.0.2')
    assert not sibling.exists()


@pytest.mark.parametrize('target', ['0.20.1', '0.21.1', '0.21.4', '1.0.2'])
@pytest.mark.parametrize('damaged', [False, True])
@pytest.mark.parametrize('mode', ['default', 'delete'])
def test_denied_foreign_key_setter_is_board_local(tmp_path, monkeypatch, request, target, damaged, mode):
    board, sibling = tmp_path / 'kanban.db', named(tmp_path, 'z')
    fixed = replace(Machine.current(), sqlite_version=(3, 54, 1), mount_type=lambda _: '')
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: fixed))
    if mode == 'delete':
        (tmp_path / 'config.yaml').write_text('database: {journal_mode: delete}\n')
    elif damaged:
        pin_wal_checkpoint_failure(request)
    if damaged:
        broken(board)
    else:
        sql(board, 'CREATE TABLE source(x)')
    original = View.store
    statements = []

    def store(view, key):
        db = original(view, key)
        if key == 'kanban.db':
            db.set_trace_callback(statements.append)

            def authorize(event, arg, value, *_):
                if event == sqlite3.SQLITE_PRAGMA and arg == 'foreign_keys' and value == 'ON':
                    statements.append('denied foreign_keys')
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            db.set_authorizer(authorize)
        return db

    monkeypatch.setattr(View, 'store', store)
    assert len(migrate_configured_board(tmp_path, target)[1]) == 1 and sibling.exists()
    denial = statements.index('denied foreign_keys')
    assert statements[denial - 1] == 'PRAGMA journal_size_limit=8388608'
    assert 'PRAGMA secure_delete=ON' not in statements
    assert any(s.startswith('REINDEX') for s in statements) is damaged


def pin_wal_checkpoint_failure(request):
    request.node.add_marker(pytest.mark.xfail(
        strict=True, raises=WalCheckpointLocked,
        reason='engine checkpoint on the same connection after integrity_check in DELETE then WAL',
    ))


class WalCheckpointLocked(MigrationRolledBackError):
    """Only the isolated engine checkpoint failure satisfies this pin."""


def migrate_configured_board(root, target):
    try:
        return migrate(root, target)
    except MigrationRolledBackError as exc:
        cause = exc.__cause__
        if isinstance(cause, sqlite3.OperationalError) and str(cause) == 'database table is locked':
            raise WalCheckpointLocked(exc.migration, cause) from exc
        raise


@pytest.mark.parametrize('mode', ['default', 'delete'])
@pytest.mark.parametrize('pragma', [
    'busy_timeout', 'journal_mode', 'synchronous', 'wal_autocheckpoint',
    'journal_size_limit', 'foreign_keys', 'secure_delete', 'cell_size_check',
])
def test_configure_statement_failure_keeps_clean_repair(tmp_path, monkeypatch, request, mode, pragma):
    board, sibling = tmp_path / 'kanban.db', named(tmp_path, 'z')
    broken(board)
    fixed = replace(Machine.current(), sqlite_version=(3, 54, 1), mount_type=lambda _: '')
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: fixed))
    if mode == 'delete':
        (tmp_path / 'config.yaml').write_text('database: {journal_mode: delete}\n')
    elif pragma not in {'busy_timeout', 'journal_mode'}:
        pin_wal_checkpoint_failure(request)
    configure = board_open._configure
    denied = []

    def fail_configure(db, ctx, member, machine):
        if member.key != 'kanban.db':
            return configure(db, ctx, member, machine)

        def authorize(event, name, value, *_):
            if event == sqlite3.SQLITE_PRAGMA and name == pragma and value is not None:
                denied.append(name)
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        db.set_authorizer(authorize)
        return configure(db, ctx, member, machine)

    monkeypatch.setattr(board_open, '_configure', fail_configure)
    assert len(migrate_configured_board(tmp_path, '1.0.2')[1]) == 1
    assert denied == [pragma] and sibling.exists()
    with closing(sqlite3.connect(board)) as db:
        assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]


def test_pending_board_read_failure_is_local(tmp_path, monkeypatch):
    assert migrate(tmp_path, '1.0.2') == (False, ())
    board, sibling = tmp_path / 'kanban.db', named(tmp_path, 'z')
    # The pending read can fail after stage preparation would change DELETE to WAL.
    sql(board, 'PRAGMA journal_mode=DELETE')
    fixed = replace(Machine.current(), sqlite_version=(3, 54, 1), mount_type=lambda _: '')
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: fixed))
    before = board.read_bytes()
    assert before[18:20] == b'\x01\x01'
    original = View.store_reader
    denied = []

    def reader(view, key):
        db = original(view, key)
        if key == 'kanban.db' and view.overlay is not None:
            def authorize(action, table, column, *_):
                if action == sqlite3.SQLITE_READ and (table, column) == ('task_events', 'kind'):
                    denied.append(key)
                    return sqlite3.SQLITE_DENY
                return sqlite3.SQLITE_OK

            db.set_authorizer(authorize)
        return db

    monkeypatch.setattr(View, 'store_reader', reader)
    assert len(migrate(tmp_path, '1.0.2')[1]) == 1
    assert denied and sibling.exists() and board.read_bytes() == before


@pytest.mark.parametrize('phase', ['enumerate', 'configure', 'extent', 'backup-stage'])
def test_overlay_io_does_not_take_tagged_fallback(tmp_path, monkeypatch, phase):
    board = tmp_path / 'kanban.db'
    if phase == 'extent':
        (tmp_path / 'config.yaml').write_text('database: {journal_mode: delete}\n')
        assert migrate(tmp_path, '1.0.2') == (False, ())
        sql(board, "INSERT INTO tasks(id,title,status,created_at,started_at) VALUES('t','t','running',1,2)")
    elif phase == 'configure':
        sql(board, 'CREATE TABLE source(x)')
    elif phase == 'backup-stage':
        broken(board)
    sibling = named(tmp_path, 'z')
    before = board.read_bytes() if board.exists() else None
    method = {
        'enumerate': 'iterdir', 'configure': 'location', 'extent': 'info', 'backup-stage': 'create',
    }[phase]
    original = getattr(View, method)
    active = phase in {'enumerate', 'backup-stage'}
    if not active:
        module, symbol = (board_open, '_configure') if phase == 'configure' else (memory, '_check_extent')
        phase_fn = getattr(module, symbol)

        def inject(*args):
            nonlocal active
            active = True
            try:
                return phase_fn(*args)
            finally:
                active = False

        monkeypatch.setattr(module, symbol, inject)

    def fail(view, key='', **kwargs):
        selected = key.endswith('.bak') if phase == 'backup-stage' else key == (
            'kanban/boards' if phase == 'enumerate' else 'kanban.db'
        )
        if active and selected:
            raise OSError(5, f'overlay {phase} EIO')
        return original(view, key, **kwargs)

    monkeypatch.setattr(View, method, fail)
    with pytest.raises(MigrationRolledBackError, match=f'overlay {phase} EIO'):
        migrate(tmp_path, '1.0.2')
    assert not sibling.exists()
    assert (board.read_bytes() if board.exists() else None) == before


def test_failed_diagnostic_copy_is_reported_but_repair_proceeds(tmp_path, monkeypatch):
    board = tmp_path / 'kanban.db'
    broken(board)
    sibling = named(tmp_path, 'z')
    def fail(*args):
        raise OSError(5, 'copy2 failed')

    monkeypatch.setattr(memory, 'copyfileobj', fail)
    assert any('copy' in issue.message.lower() for issue in migrate(tmp_path, '1.0.2')[1])
    assert sibling.exists() and not list(tmp_path.glob('*.bak'))
    with closing(sqlite3.connect(board)) as db:
        assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]


@pytest.mark.parametrize('existing', [False, True, 'directory'])
def test_failed_reindex_reports_backup_only_if_present(tmp_path, monkeypatch, existing):
    board, sibling = tmp_path / 'kanban.db', named(tmp_path, 'z')
    broken(board)
    before = board.read_bytes()
    backup = tmp_path / f'kanban.db.corrupt.{hashlib.sha256(before).hexdigest()[:16]}.bak'
    if existing == 'directory':
        backup.mkdir()
    elif existing:
        backup.write_bytes(before)
    def fail_copy(*args):
        raise OSError('diagnostic copy EIO')

    def fail_repair(*args):
        raise sqlite3.OperationalError('REINDEX failed')

    monkeypatch.setattr(memory, 'copyfileobj', fail_copy)
    monkeypatch.setattr(board_open, 'repair_indexes', fail_repair)
    _, owed = migrate(tmp_path, '1.0.2')
    assert len(owed) == (1 if existing else 2)
    assert ('diagnostic backup kept' in owed[-1].message) is (existing is True)
    assert backup.exists() is bool(existing)
    assert sibling.exists() and board.read_bytes() == before


def test_tagged_reindex_runtime_failure_keeps_original_and_sibling(tmp_path, monkeypatch):
    board, sibling = tmp_path / 'kanban.db', named(tmp_path, 'z')
    broken(board)
    original = board.read_bytes()

    def fail(*args):
        raise RuntimeError('tagged REINDEX failed')

    monkeypatch.setattr(board_open, 'repair_indexes', fail)
    assert len(migrate(tmp_path, '1.0.2')[1]) == 1
    assert sibling.exists() and board.read_bytes() == original
    assert len(list(tmp_path.glob('*.bak'))) == 1


def test_clean_bare_reindex_fallback_survives_later_configure_failure(tmp_path, monkeypatch):
    board, sibling = tmp_path / 'kanban.db', named(tmp_path, 'z')
    broken(board)
    original = board.read_bytes()
    repair, configure = board_open.repair_indexes, board_open._configure
    reindexes = []

    class RejectNamed:
        def __init__(self, db):
            self.db = db

        def execute(self, statement):
            if statement.startswith('REINDEX'):
                reindexes.append(statement)
                if statement != 'REINDEX':
                    raise sqlite3.OperationalError('named repair refused')
            return self.db.execute(statement)

    def fail_config(db, ctx, member, machine):
        if member.key == 'kanban.db':
            raise sqlite3.OperationalError('configuration failed after bare repair')
        configure(db, ctx, member, machine)

    monkeypatch.setattr(board_open, 'repair_indexes', lambda db, indexes: repair(RejectNamed(db), indexes))
    monkeypatch.setattr(board_open, '_configure', fail_config)
    assert len(migrate(tmp_path, '1.0.2')[1]) == 1
    assert reindexes == ['REINDEX "idx_sample"', 'REINDEX'] and sibling.exists()
    (backup,) = tmp_path.glob('*.bak')
    assert backup.read_bytes() == original
    with closing(sqlite3.connect(board)) as db:
        assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]


@pytest.mark.xfail(
    strict=True, raises=MigrationRolledBackError,
    reason='F-10: framework BEGIN/COMMIT run outside the tagged per-board exception boundary',
)
@pytest.mark.parametrize('edge', ['BEGIN', 'COMMIT'])
def test_tagged_rebuild_boundary_failure_keeps_prior_rename(tmp_path, monkeypatch, edge):
    assert migrate(tmp_path, '1.0.2') == (False, ())
    board, sibling = tmp_path / 'kanban.db', named(tmp_path, 'z')
    sql(board, '''INSERT INTO tasks(id,title,status,created_at) VALUES('t','t','ready',1);
        DROP TABLE task_events;
        CREATE TABLE task_events(id TEXT PRIMARY KEY, task_id TEXT, run_id INTEGER,
            kind TEXT, payload TEXT, created_at INTEGER);
        INSERT INTO task_events VALUES('e','t',NULL,'ready',NULL,1);''')
    original = View.store

    def store(view, key):
        db = original(view, key)
        if key == 'kanban.db':
            db.set_authorizer(lambda event, arg, *_: sqlite3.SQLITE_DENY
                              if event == sqlite3.SQLITE_TRANSACTION and arg == edge else sqlite3.SQLITE_OK)
        return db

    monkeypatch.setattr(View, 'store', store)
    assert len(migrate(tmp_path, '1.0.2')[1]) == 1 and sibling.exists()
    with closing(sqlite3.connect(board)) as db:
        assert db.execute('SELECT id,kind FROM task_events').fetchall() == [('e', 'promoted')]


@pytest.mark.parametrize('dotenv,expected', [
    ('HERMES_KANBAN_DB=${HERMES_HOME}/wanted.db', 'wanted.db'),
    ('KB_ROOT=${HERMES_HOME}\nHERMES_KANBAN_DB=${KB_ROOT}/wanted.db', 'wanted.db'),
    ('HERMES_KANBAN_DB=${UNSET_KB_ROOT}/wanted.db', None),
])
def test_dotenv_pins_use_installation_home(tmp_path, monkeypatch, dotenv, expected):
    monkeypatch.setenv('HERMES_HOME', str(tmp_path / 'unrelated'))
    (tmp_path / '.env').write_text(dotenv)
    skipped, owed = migrate(tmp_path, '1.0.2')
    assert not skipped
    assert len(owed) == (expected is None)
    assert (tmp_path / 'wanted.db').exists() is (expected == 'wanted.db')
    assert not (tmp_path / 'unrelated').exists()


@pytest.fixture
def layered_pin(tmp_path, monkeypatch):
    (tmp_path / '.env').write_text('KB_PARENT=${HERMES_HOME}/kanban\n')
    machine = replace(
        Machine.current(),
        managed_file=lambda name: b'HERMES_KANBAN_DB=${KB_PARENT}/wanted.db\n' if name == '.env' else None,
    )
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: machine))
    return tmp_path


def test_unknown_layered_pin_reports_one_owed_and_withholds(layered_pin):
    sibling = named(layered_pin, 'z')
    skipped, owed = migrate(layered_pin, '1.0.2')
    assert not skipped and len(owed) == 1 and owed[0].kind == 'held'
    expected = 'K15: Kanban board selection could not be determined; boards were left for Hermes.'
    assert owed[0].message == expected
    assert _completion(_sections(owed)) == Exit.LEFT_BEHIND
    assert not sibling.exists() and not list(layered_pin.rglob('*.db'))


@pytest.mark.parametrize('veto', ['config', 'env'])
def test_unresolved_pin_is_not_deciding_when_dispatch_is_off(tmp_path, veto):
    raw = 'HERMES_KANBAN_DB=${UNSET_KB}/wanted.db\n'
    if veto == 'config':
        (tmp_path / 'config.yaml').write_text('kanban: {dispatch_in_gateway: false}\n')
    else:
        raw += 'HERMES_KANBAN_DISPATCH_IN_GATEWAY=off\n'
    (tmp_path / '.env').write_text(raw)
    assert migrate(tmp_path, '1.0.2') == (True, ())
    assert not list(tmp_path.rglob('*.db'))


@pytest.mark.xfail(strict=True, reason='shared reader: layered interpolation')
def test_layered_pin_selects_board_after_shared_reader_support(layered_pin):
    migrate(layered_pin, '1.0.2')
    assert (layered_pin / 'kanban/wanted.db').is_file()


@pytest.mark.parametrize('config,opened', [('kanban: loud', False), ('kanban: null', True)])
def test_dispatch_requires_effective_kanban_mapping(tmp_path, config, opened):
    (tmp_path / 'config.yaml').write_text(config)
    assert migrate(tmp_path, '1.0.2') == (not opened, ())
    assert (tmp_path / 'kanban.db').exists() is opened


@pytest.mark.parametrize('kind', ['internal-link', 'directory', 'exterior-parent'])
def test_family_fences_independently_reject_out_of_scope_or_nonregular_entries(tmp_path, kind):
    root = tmp_path / 'home'
    root.mkdir()
    key = 'kanban.db'
    sql(root / key, 'CREATE TABLE source(x)')
    if kind == 'directory':
        (root / f'{key}-wal').mkdir()
    else:
        try:
            if kind == 'internal-link':
                (root / 'local-wal').touch()
                (root / f'{key}-wal').symlink_to('local-wal')
            else:
                outside = tmp_path / 'outside'
                outside.mkdir()
                sql(outside / key, 'CREATE TABLE source(x)')
                (root / 'alias').symlink_to(outside, target_is_directory=True)
                key = f'alias/{key}'  # Regular leaf, exterior parent.
        except (OSError, NotImplementedError):
            pytest.skip('requires symlinks')
    installation = discover(root)
    with readonly_views(installation) as views:
        ctx = Context(views[0], views, '1.0.1', '1.0.2', Mock(spec=api.Evidence), lambda *_: None, None)
        assert family_status(ctx, views[0], key) == 'unavailable'


@pytest.mark.xfail(strict=True, reason='Detection lacks the engine family fence before its reader copy')
def test_detection_never_copies_exterior_wal(tmp_path, monkeypatch):
    from hermes_upgrade.engine import home

    root = tmp_path / 'home'
    root.mkdir()
    sql(root / 'kanban.db', 'CREATE TABLE source(x)')
    outside = tmp_path / 'outside-wal'
    outside.write_bytes(b'outside')
    try:
        (root / 'kanban.db-wal').symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')
    copied = []
    original = home.copy_file

    def observe(src, *args, **kwargs):
        if src.resolve() == outside:
            copied.append(src)
        return original(src, *args, **kwargs)

    monkeypatch.setattr(home, 'copy_file', observe)
    detect(discover(root))
    assert not copied


@pytest.mark.parametrize('target', ['0.20.1', '0.21.2', '1.0.2'])
def test_configured_open_keeps_board_pragmas_on_unknown(tmp_path, monkeypatch, target):
    monkeypatch.setattr(board_open, 'wants_wal', lambda *_: True)
    monkeypatch.setattr(board_open, 'configured_journal_mode', lambda *_: None)
    monkeypatch.setattr(board_open, 'cross_vm', lambda *_: False)
    machine = replace(Machine.current(), sqlite_version=(3, 53, 1))
    monkeypatch.setattr(board_open, 'busy_timeout', lambda *_: 120000)
    db = Fault({'PRAGMA journal_mode': [sqlite3.OperationalError('unknown')],
                'PRAGMA journal_mode=WAL': ['wal']})
    board_open._configure(db, SimpleNamespace(target=target), SimpleNamespace(home=None), machine)
    assert db.calls.count('PRAGMA wal_autocheckpoint=100') == 1
    assert db.calls.count('PRAGMA journal_size_limit=8388608') == 1
    assert ('PRAGMA journal_mode=WAL' in db.calls) is (target == '0.20.1')


@pytest.mark.parametrize('target', ['0.20.1', '1.0.2'])
def test_autocommit_raise_fail_retains_first_updated_row(tmp_path, target):
    assert migrate(tmp_path, target) == (False, ())
    board, sibling = tmp_path / 'kanban.db', named(tmp_path, 'z')
    sql(board, '''INSERT INTO tasks(id,title,status,created_at) VALUES('t','t','ready',1);
        INSERT INTO task_events(task_id,kind,created_at)
          VALUES('t','ready',1),('t','ready',2),('t','ready',3);
        CREATE TRIGGER stop_event BEFORE UPDATE OF kind ON task_events WHEN OLD.id=2
        BEGIN SELECT RAISE(FAIL,'stop second row'); END;''')
    for _ in range(2):
        assert len(migrate(tmp_path, target)[1]) == 1 and sibling.exists()
        with closing(sqlite3.connect(board)) as db:
            assert db.execute('SELECT kind FROM task_events ORDER BY id').fetchall() == [
                ('promoted',), ('ready',), ('ready',),
            ]
