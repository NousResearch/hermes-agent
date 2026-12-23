"""The engine's own list of store names, and the groups of names that lead to one file."""

import ast
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter, require

import hermes_upgrade
from hermes_upgrade.detect import detect, shapes, stores
from hermes_upgrade.engine import home as engine_home
from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.runner import run
from hermes_upgrade.engine.stores import STORES, supported
from hermes_upgrade.preflight import ledger


@pytest.fixture
def windows(monkeypatch):
    monkeypatch.setattr(engine_home, 'RESOLVES_LINKS', False)


def test_the_list_has_every_store_detection_and_the_passes_know():
    known = {shapes.STATE, shapes.SHARED, *stores.LADDERS}
    for path in (Path(hermes_upgrade.__file__).parent / 'passes').glob('*.py'):
        for node in ast.walk(ast.parse(path.read_text(encoding='utf-8'))):
            if (isinstance(node, ast.Constant) and isinstance(node.value, str) and ' ' not in node.value
                    and node.value.endswith(('.db', '.sqlite3')) and node.value[0] not in './'):
                known.add(node.value)
    assert known == set(STORES)


def test_configured_and_board_stores_are_names_too(tmp_path, monkeypatch):
    monkeypatch.delenv('HERMES_KANBAN_HOME', raising=False)
    monkeypatch.setenv('HERMES_KANBAN_DB', str(tmp_path / 'pinned/tasks.db'))
    for board in ('kanban/boards/one', 'team/kanban/boards/two'):
        (tmp_path / board).mkdir(parents=True)
    (tmp_path / 'config.yaml').write_text(
        'plugins:\n  hermes-memory-store: {db_path: $HERMES_HOME/memories/facts.db}\n', encoding='utf-8')
    (tmp_path / '.env').write_text(f"HERMES_KANBAN_HOME='{tmp_path / 'team'}'\n", encoding='utf-8')
    assert set(supported(tmp_path)) - set(STORES) == {
        'kanban/boards/one/kanban.db', 'memories/facts.db', 'team/kanban.db',
        'team/kanban/boards/two/kanban.db', 'pinned/tasks.db'}


def test_a_setting_with_dotdot_names_the_file_the_system_opens(tmp_path, monkeypatch):
    # GWB-WIN-CONFIGURED-ALIAS-WAL: a dropped name hides its -wal from the other names of the file.
    require(tmp_path, 'symlinks')
    root = tmp_path / 'home'
    (root / 'a/b').mkdir(parents=True)
    (root / 'link').symlink_to(Path('a', 'b'), target_is_directory=True)
    monkeypatch.delenv('HERMES_KANBAN_HOME', raising=False)

    def names(pin):
        monkeypatch.setenv('HERMES_KANBAN_DB', str(pin))
        return set(supported(root)) - set(STORES)

    assert names(root / 'a/../pinned.db') == {'pinned.db'}
    assert names(root / 'link/../pinned.db') == {'pinned.db' if os.name == 'nt' else 'a/pinned.db'}
    assert names(root / 'a/../../outside.db') == set()
    monkeypatch.delenv('HERMES_KANBAN_DB')
    monkeypatch.setenv('HERMES_KANBAN_HOME', str(root / 'a/b/..'))
    assert set(supported(root)) - set(STORES) == {'a/kanban.db'}


def test_a_dotdot_pin_shares_the_file_it_leads_to(tmp_path, windows, monkeypatch):
    require(tmp_path, 'symlinks')
    root = tmp_path / 'home'
    (root / 'dir').mkdir(parents=True)
    create(root / 'response_store.db')
    (root / 'board.db').symlink_to('response_store.db')
    (root / 'board.db-wal').write_bytes(b'x')
    monkeypatch.setenv('HERMES_KANBAN_DB', str(root / 'dir/../board.db'))
    view, = readonly_views(discover(root))
    assert 'board.db-wal beside' in view.linked_store_fault('response_store.db')


@pytest.mark.parametrize('config', ['plugins: [hermes-memory-store', 'plugins: {hermes-memory-store: 3}',
                                    'plugins: {hermes-memory-store: {db_path: /outside/facts.db}}',
                                    'plugins: {hermes-memory-store: {db_path: ../facts.db}}'])
def test_a_setting_that_names_no_store_of_the_home_adds_nothing(tmp_path, monkeypatch, config):
    for name in ('HERMES_KANBAN_HOME', 'HERMES_KANBAN_DB'):
        monkeypatch.delenv(name, raising=False)
    (tmp_path / 'config.yaml').write_text(config, encoding='utf-8')
    (tmp_path / '.env').write_bytes(b'HERMES_KANBAN_HOME=\xff\n')
    assert supported(tmp_path) == list(STORES)


def create(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE t(n)')


def test_a_configured_store_and_a_stock_name_share_a_file(tmp_path, windows):
    require(tmp_path, 'hardlinks')
    create(tmp_path / 'state.db')
    (tmp_path / 'facts.db').hardlink_to(tmp_path / 'state.db')
    view, = readonly_views(discover(tmp_path))
    assert 'has 2 hard links' in view.linked_store_fault('state.db')
    (tmp_path / 'config.yaml').write_text(
        'plugins: {hermes-memory-store: {db_path: $HERMES_HOME/facts.db}}\n', encoding='utf-8')
    view, = readonly_views(discover(tmp_path))
    assert view.linked_store_fault('state.db') is view.linked_store_fault('facts.db') is None
    (tmp_path / 'facts.db-shm').write_bytes(b'')
    for name in ('state.db', 'facts.db'):
        assert 'reached under more than one name, and facts.db-shm beside' in view.linked_store_fault(name)


def test_detection_dates_a_store_whose_other_name_is_in_another_home(tmp_path, windows):
    # Seen from one home alone the second hard link would be unknown and the store undated.
    require(tmp_path, 'hardlinks')
    (tmp_path / 'profiles/one').mkdir(parents=True)
    name = 'retaindb_queue.db'
    with closing(sqlite3.connect(tmp_path / name)) as db, db:
        db.execute('CREATE TABLE pending(messages_json,user_id)')
    level = detect(discover(tmp_path)).level('root', name)
    (tmp_path / 'profiles/one' / name).hardlink_to(tmp_path / name)
    evidence = detect(discover(tmp_path))
    assert evidence.level('root', name) == evidence.level('profile:one', name) == level is not None


def test_one_path_spelled_from_two_homes_is_one_name(tmp_path, windows):
    # The liveness check asks for a profile's ledger as a path of the root home.
    profile = tmp_path / 'profiles/one'
    create(profile / 'state.db')
    (profile / 'state.db-shm').write_bytes(b'x' * 600)
    root, one = readonly_views(discover(tmp_path))
    for _ in range(2):
        assert root.linked_store_fault('profiles/one/state.db') is one.linked_store_fault('state.db') is None
    with ledger.reader(profile / 'state.db', discover(tmp_path)) as db:
        assert db.execute('SELECT count(*) FROM t').fetchone() == (0,)


def test_two_profiles_in_one_directory_share_their_stores(tmp_path, windows):
    require(tmp_path, 'symlinks')
    create(tmp_path / 'profiles/one/state.db')
    (tmp_path / 'profiles/two').symlink_to('one', target_is_directory=True)
    views = readonly_views(discover(tmp_path))[1:]
    assert [view.linked_store_fault('state.db') for view in views] == [None, None]
    (tmp_path / 'profiles/one/state.db-shm').write_bytes(b'')
    for view in views:
        assert 'state.db-shm beside the database exists' in view.linked_store_fault('state.db')


def test_names_are_examined_once_per_plan(tmp_path, windows, monkeypatch):
    (tmp_path / 'profiles/one').mkdir(parents=True)
    create(tmp_path / 'state.db')
    calls = []
    listed = engine_home.supported
    monkeypatch.setattr(engine_home, 'supported', lambda home: calls.append(home) or listed(home))
    views = readonly_views(discover(tmp_path))
    for view in views:
        for name in STORES:
            assert view.linked_store_fault(name) is None
    assert len(calls) == len(views) == 2


def test_a_replaced_hard_link_stays_known(tmp_path, windows):
    # The first migration replaces one name; the other then shares its file with a backup of the
    # upgrade, which is not an unknown name. Any further link still is.
    require(tmp_path, 'hardlinks')
    create(tmp_path / 'state.db')
    (tmp_path / 'projects.db').hardlink_to(tmp_path / 'state.db')

    def step(store):
        return Step(store, store, 'root', lambda c: True,
                    lambda c: c.home.store(store).execute('CREATE TABLE added(n)'))

    run(discover(tmp_path), [Migration('1.0.0', '1.0.1', (step('state.db'),)),
                             Migration('1.0.1', '1.0.2', (step('projects.db'),))],
        reporter=Reporter(), evidence=None)
    for name in ('state.db', 'projects.db'):
        with closing(sqlite3.connect(tmp_path / name)) as db:
            assert db.execute('PRAGMA integrity_check').fetchall() == [('ok',)]
            names = db.execute('SELECT name FROM sqlite_schema ORDER BY name').fetchall()
            assert names == [('added',), ('t',)]


def test_a_document_with_hard_links_is_no_database(tmp_path, windows):
    require(tmp_path, 'hardlinks')
    root = tmp_path / 'home'
    root.mkdir()
    (root / 'note').write_text('old', encoding='utf-8')
    (tmp_path / 'copy').hardlink_to(root / 'note')
    step = Step('s', 's', 'root', lambda c: True, lambda c: c.home.write_text('note', 'new'))
    run(discover(root), [Migration('1.0.1', '1.0.2', (step,))], reporter=Reporter(), evidence=None)
    assert (root / 'note').read_text(encoding='utf-8') == 'new'
