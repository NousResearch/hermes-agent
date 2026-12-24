"""Passes on a database reached through a link whose -wal may hold committed frames.

The engine refuses such a store before it is staged, probed or opened (engine.home.linked_fault).
A pass with a member-local refusal reports the member once and siblings continue; for any other the
pair is refused before COMMIT_INTENT, naming the store. Nothing of the family changes either way.
"""

import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import home as engine_home
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.journal import InstallationJournal
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes import registry
from hermes_upgrade.routines import state_declared_schema

ROWS = [(n,) for n in range(50)]
WHY = 'the database is reached through a link, and '


@pytest.fixture(params=['beside-link', 'beside-database-on-windows'])
def side(request, monkeypatch):
    """Which entry holds the frames; the second is refused only where nothing is predicted (Windows)."""
    if request.param == 'beside-link':
        return 'link'
    monkeypatch.setattr(engine_home, 'RESOLVES_LINKS', False)
    return 'database'


def family(base, home, key, side, schema=''):
    """Link ``home/key`` to a WAL-mode database outside the home with 50 committed, unsaved rows."""
    storage = base / 'storage'
    storage.mkdir()
    real, link = storage / 'real.db', home / key
    with closing(sqlite3.connect(real, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.executescript(schema)
        db.execute('CREATE TABLE witness(n PRIMARY KEY)')
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        db.execute('PRAGMA wal_autocheckpoint=0')
        db.executemany('INSERT INTO witness VALUES (?)', ROWS)
        files = real.read_bytes(), Path(f'{real}-wal').read_bytes()
    real.write_bytes(files[0])
    link.parent.mkdir(parents=True, exist_ok=True)
    try:
        link.symlink_to(real)
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')
    wal = Path(f'{link if side == "link" else real}-wal')
    wal.write_bytes(files[1])
    return link, real, wal


def state(link, real, wal):
    return link.readlink(), *((p.lstat().st_ino, p.lstat().st_mtime_ns, p.read_bytes()) for p in (real, wal))


def rows(base, real, wal):
    copy = base / 'recovered.db'
    copy.write_bytes(real.read_bytes())
    Path(f'{copy}-wal').write_bytes(wal.read_bytes())
    with closing(sqlite3.connect(copy)) as db:
        return (db.execute('PRAGMA integrity_check').fetchall(),
                db.execute('SELECT n FROM witness ORDER BY n').fetchall())


def opens(link):
    """The store SQLite itself opens through the link afterwards is sound."""
    with closing(sqlite3.connect(link)) as db:
        return db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]


def execute(root, target, name=None):
    source = RELEASES[RELEASES.index(target) - 1]
    migration = registry.migration(source, target)
    if name is not None:
        migration = Migration(source, target, tuple(s for s in migration.steps if s.id == name))
        assert migration.steps
    installation = discover(root)
    return run(installation, [migration], reporter=Mock(spec=Reporter), evidence=detect(installation)).owed


@pytest.mark.parametrize('target', ['0.20.1', '0.21.4', '0.22.1', '0.23.1', '1.0.2'])
@pytest.mark.parametrize('name', ['state-open', 'acp-cwd', 'room-driver', 'room-policy', 'room-work'])
def test_every_state_writer_leaves_the_family_alone(tmp_path, side, name, target):
    source = RELEASES[RELEASES.index(target) - 1]
    if name not in {s.id for s in registry.migration(source, target).steps}:
        pytest.skip('the pass does not run at this target')
    root = tmp_path / 'home'
    root.mkdir()
    link, real, wal = family(tmp_path, root, 'state.db', side, state_declared_schema.SCHEMAS[target])
    before = state(link, real, wal)
    if name in ('state-open', 'acp-cwd'):  # no member-local refusal of their own
        with pytest.raises(MigrationRolledBackError, match=rf'root: state.db: {WHY}{wal.name} beside'):
            execute(root, target, name)
        assert 'COMMIT_INTENT' not in [r['type'] for r in InstallationJournal(root).records]
    else:
        report, = execute(root, target, name)
        assert report.kind == 'damaged' and 'state.db' in report.message
    assert state(link, real, wal) == before
    assert rows(tmp_path, real, wal) == ([('ok',)], ROWS)
    assert opens(link)


@pytest.mark.parametrize('target', ['0.20.1', '0.22.1', '1.0.2'])
@pytest.mark.parametrize('damaged', [False, True], ids=['sqlite', 'not-sqlite'])
def test_a_profile_state_store_is_held_and_the_root_upgrades(tmp_path, side, target, damaged):
    # The hold comes before the quarantine of a file that is no database, which would move the link
    # away from the -wal beside it.
    root = tmp_path / 'home'
    profile = root / 'profiles/linked'
    profile.mkdir(parents=True)
    link, real, wal = family(tmp_path, profile, 'state.db', side, state_declared_schema.SCHEMAS[target])
    if damaged:
        real.write_bytes(b'not a database' * 10)
    before = state(link, real, wal)
    held = [o for o in execute(root, target) if o.kind == 'held']
    assert [(o.home, WHY in o.message, f'{wal.name} beside' in o.message) for o in held] == [
        ('profile:linked', True, True)]
    assert state(link, real, wal) == before
    assert {p.name for p in profile.iterdir()} == {'state.db', *([wal.name] if side == 'link' else [])}
    assert (root / 'state.db').is_file()
    if not damaged:
        assert rows(tmp_path, real, wal) == ([('ok',)], ROWS) and opens(link)


def test_a_linked_root_state_store_refuses_the_pair(tmp_path, side):
    root = tmp_path / 'home'
    root.mkdir()
    link, real, wal = family(tmp_path, root, 'state.db', side, state_declared_schema.SCHEMAS['1.0.2'])
    before = state(link, real, wal)
    with pytest.raises(MigrationRolledBackError, match=rf'cannot upgrade root: .*state.db: {WHY}'):
        execute(root, '1.0.2')
    assert state(link, real, wal) == before
    assert 'COMMIT_INTENT' not in [r['type'] for r in InstallationJournal(root).records]


# The other-store boundary passes, and the cron stores with their own refusal.
STORES = [
    ('metrics-open', '1.0.2', 'telemetry/shared_metrics/metrics.sqlite3'),
    ('metrics-latch', '1.0.2', 'telemetry/shared_metrics/metrics.sqlite3'),
    ('projects-open', '1.0.2', 'projects.db'),
    ('discord-open', '1.0.2', 'gateway/discord_message_recovery.db'),
    ('idempotency-open', '1.0.2', 'runs_idempotency.db'),
    ('retain-open', '0.23.5', 'retaindb_queue.db'),
    ('holographic-open', '0.21.6', 'memory_store.db'),
    ('responses-open', '0.22.0', 'response_store.db'),
    ('executions-open', '1.0.2', 'cron/executions.db'),
    ('deliveries-open', '1.0.2', 'cron/deliveries.db'),
    ('notepad-open', '1.0.2', 'cron/notepad.db'),
]


@pytest.mark.parametrize(('name', 'target', 'key'), STORES)
def test_a_store_with_its_own_refusal_is_reported_once(tmp_path, side, name, target, key):
    root = tmp_path / 'home'
    healthy = root / 'profiles/healthy' / key
    healthy.parent.mkdir(parents=True)
    with closing(sqlite3.connect(healthy)) as db, db:
        # An unstamped metrics ledger with objects no release writes is held at detection.
        db.execute('CREATE TABLE telemetry_state(key TEXT PRIMARY KEY,value TEXT)'
                   if name.startswith('metrics-') else 'CREATE TABLE unrelated(n)')
        if name == 'metrics-latch':
            db.execute('INSERT INTO telemetry_state VALUES (?,?)',
                       ('daily_once:hermes.desktop.feature_use:{"area":"projects"}', '9999-12-31'))
    original = healthy.read_bytes()
    link, real, wal = family(tmp_path, root, key, side)
    before = state(link, real, wal)
    report, = execute(root, target, name)
    assert (report.home, report.kind) == ('root', 'damaged')
    assert f'{key}: {WHY}{wal.name} beside' in report.message
    assert state(link, real, wal) == before
    assert rows(tmp_path, real, wal) == ([('ok',)], ROWS) and opens(link)
    assert healthy.read_bytes() != original


@pytest.mark.parametrize('target', ['0.20.1', '0.21.6', '1.0.2'])
def test_a_linked_board_is_reported_with_the_reason(tmp_path, side, target):
    # The pass addresses a board by its final path: only the engine's own names lead back to the link.
    root = tmp_path / 'home'
    root.mkdir()
    link, real, wal = family(root, root, 'kanban.db', side)
    before = state(link, real, wal)
    report, = execute(root, target, 'board-open')
    assert report.kind == 'damaged'
    assert f'storage/real.db: K01: {WHY}{wal.name} beside' in report.message
    assert state(link, real, wal) == before
    assert rows(tmp_path, real, wal) == ([('ok',)], ROWS) and opens(link)


def test_launch_evidence_behind_a_link_is_unknown_not_fatal(tmp_path, side):
    # The shared launch reader only gathers evidence: a refused ledger decides nothing.
    from hermes_upgrade.passes import launch

    root = tmp_path / 'home'
    root.mkdir()
    family(tmp_path, root, 'cron/executions.db', side)
    view, = engine_home.readonly_views(discover(root))
    assert launch._tables(view, 'cron/executions.db') is launch._UNKNOWN
