"""A database reached through a link: the entries beside every name decide, before any stage.

SQLite's unix VFS keeps the companions beside the database a link names; its Windows VFS keeps them
beside the link. Replacing the main without the side that holds committed frames corrupts the store
(GWB-WIN-ALIAS-WAL), so the engine examines all sides (engine.home.linked_fault) at every entry
point that reads or writes a store. ``windows`` runs the Windows branch of the rule on any platform:
there any companion at all refuses. Several store names of one file: test_store_names.py and
passes/responses_open/test_shared_stores.py.
"""

import errno
import os
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter, require, rolled_back

from hermes_upgrade.engine import home as engine_home
from hermes_upgrade.engine.api import Migration, Step, UpgradeError
from hermes_upgrade.engine.home import LinkedStoreError, View, discover, readonly_views
from hermes_upgrade.engine.journal import InstallationJournal
from hermes_upgrade.engine.runner import rollback, run
from hermes_upgrade.engine.staging import Overlay
from hermes_upgrade.preflight import ledger

STORES = ['state.db', 'response_store.db']
ROWS = [(n,) for n in range(50)]


@pytest.fixture(params=['native', 'windows'])
def resolves(request, monkeypatch):
    """Whether SQLite resolves links, natively or as on Windows."""
    if request.param == 'windows':
        monkeypatch.setattr(engine_home, 'RESOLVES_LINKS', False)
    return engine_home.RESOLVES_LINKS


def frames(scratch: Path) -> tuple[bytes, bytes]:
    """A WAL-mode main with an empty table, and the -wal that holds 50 committed rows."""
    scratch.mkdir()
    path = scratch / 'frames.db'
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE witness(n PRIMARY KEY)')
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        db.execute('PRAGMA wal_autocheckpoint=0')
        db.execute('BEGIN')
        db.executemany('INSERT INTO witness VALUES (?)', ROWS)
        db.execute('COMMIT')
        return path.read_bytes(), Path(f'{path}-wal').read_bytes()


def measure(path: Path) -> tuple[list, list]:
    with closing(sqlite3.connect(path)) as db:
        return (db.execute('PRAGMA integrity_check').fetchall(),
                db.execute('SELECT n FROM witness ORDER BY n').fetchall())


def recovered(scratch: Path, main: Path, wal: Path) -> tuple[list, list]:
    """What SQLite recovers from the two files as one family, without touching them."""
    scratch.mkdir()
    copy = scratch / 'copy.db'
    copy.write_bytes(main.read_bytes())
    Path(f'{copy}-wal').write_bytes(wal.read_bytes())
    return measure(copy)


def build(base: Path, store: str, where: str = 'outside', *, chain: bool = False):
    """(home, [link, further links...], database, -wal bytes); no companion exists yet."""
    require(base, 'symlinks')
    root = base / 'home'
    root.mkdir()
    storage = (root if where == 'inside' else base) / 'storage'
    storage.mkdir()
    main, wal = frames(base / 'frames')
    real = storage / 'real.db'
    real.write_bytes(main)
    links = [root / store]
    if chain:
        (base / 'middle').mkdir()
        links.append(base / 'middle/hop.db')
        links[1].symlink_to(real)
    links[0].symlink_to(links[1] if chain else real)
    return root, links, real, wal


def snapshot(base: Path) -> dict:
    """Every entry outside the engine's own directories: identity, times, link text or bytes."""
    own = ('.upgrade', '.hermes-upgrade-')
    return {p: (p.lstat().st_ino, p.lstat().st_mtime_ns,
                p.readlink() if p.is_symlink() else p.read_bytes() if p.is_file() else None)
            for p in sorted(base.rglob('*'))
            if not p.is_dir() and not any(part.startswith(own) for part in p.parts)}


def migrate(root: Path, apply) -> None:
    step = Step('s', 's', 'each-home', lambda c: True, apply)
    run(discover(root), [Migration('1.0.1', '1.0.2', (step,))], reporter=Reporter(), evidence=None)


def types(root: Path) -> list[str]:
    return [r['type'] for r in InstallationJournal(root).records]


def widen(store: str):
    def apply(c):
        if c.home.store_exists(store):
            c.home.store(store).execute('CREATE TABLE IF NOT EXISTS added(n)')
    return apply


# Every call of a writable view that can reach a store, and the two reads that open one.
ENTRIES = {
    'store': lambda h, s: h.store(s),
    'store_reader': lambda h, s: h.store_reader(s),
    'writable': lambda h, s: h.writable(s),
    'write_bytes': lambda h, s: h.write_bytes(s, b''),
    'write_text': lambda h, s: h.write_text(s, ''),
    'chmod': lambda h, s: h.chmod(s, 0o600),
    'remove': lambda h, s: h.remove(s),
    'move': lambda h, s: h.move(s, 'elsewhere.db'),
}


@pytest.mark.parametrize('entry', ENTRIES)
@pytest.mark.parametrize('store', STORES)
@pytest.mark.parametrize('where', ['inside', 'outside'])
def test_every_entry_point_refuses_frames_beside_the_link(tmp_path, resolves, where, store, entry):
    root, (link,), real, wal = build(tmp_path, store, where)
    side = Path(f'{link}-wal')
    side.write_bytes(wal)
    assert recovered(tmp_path / 'before', real, side) == ([('ok',)], ROWS)
    before = snapshot(tmp_path)
    with rolled_back(LinkedStoreError, match=rf'root: {store}: the database is reached through a link, and '
                     rf'{store}-wal beside the link is not empty'):
        migrate(root, lambda c: ENTRIES[entry](c.home, store))
    assert snapshot(tmp_path) == before
    assert 'STAGED' not in types(root) and 'COMMIT_INTENT' not in types(root)
    assert recovered(tmp_path / 'after', real, side) == ([('ok',)], ROWS)
    # The family SQLite itself opens here: natively the rows are beside the link only on Windows.
    native = ROWS if os.name == 'nt' else []
    assert measure(link) == ([('ok',)], native)


@pytest.mark.parametrize('store', STORES)
@pytest.mark.parametrize('suffix', ['-wal', '-journal'])
@pytest.mark.parametrize('shape', ['bytes', 'directory', 'dangling-link', 'unexaminable'])
@pytest.mark.parametrize('side', ['link', 'hop', 'database'])
def test_an_unclean_companion_on_either_side_refuses(tmp_path, monkeypatch, resolves, side, shape, suffix,
                                                     store):
    root, links, real, _ = build(tmp_path, store, chain=True)
    path = Path(f'{[*links, real][["link", "hop", "database"].index(side)]}{suffix}')
    if shape == 'bytes':
        path.write_bytes(b'x' * 600)
    elif shape == 'directory':
        path.mkdir()
    elif shape == 'dangling-link':
        path.symlink_to('nowhere')
    else:
        path.write_bytes(b'')
    before = snapshot(tmp_path)
    if shape == 'unexaminable':
        lstat = Path.lstat

        def failing(self):
            if self == path:
                raise OSError(errno.EIO, 'input/output error')
            return lstat(self)

        monkeypatch.setattr(Path, 'lstat', failing)
    view, = readonly_views(discover(root))
    fault = view.linked_store_fault(store)
    if side == 'database' and resolves:
        assert fault is None  # the side SQLite uses: recovered or judged as for any store
        return
    text = {'bytes': 'is not empty', 'unexaminable': 'cannot be examined'}.get(shape, 'is not a regular file')
    assert fault is not None and f'{path.name} beside' in fault and text in fault
    with pytest.raises(LinkedStoreError):
        view.store_reader(store)
    with rolled_back(LinkedStoreError, match=text):
        migrate(root, widen(store))
    monkeypatch.undo()
    assert snapshot(tmp_path) == before and 'STAGED' not in types(root)


@pytest.mark.parametrize('store', STORES)
@pytest.mark.parametrize('where', ['inside', 'outside'])
@pytest.mark.parametrize('leftovers', [(), ('-shm',), ('-wal', '-journal', '-shm')],
                         ids=['none', 'shm', 'empty-and-shm'])
def test_clean_sides_upgrade_and_keep_the_unused_companions(tmp_path, resolves, where, store, leftovers):
    root, (link,), real, _ = build(tmp_path, store, where)
    sides = [Path(f'{path}{suffix}') for path in (link, real) for suffix in leftovers]
    for side in sides:
        side.write_bytes(b'x' * 600 if side.name.endswith('-shm') else b'')
    before = snapshot(tmp_path)
    if sides and not resolves:  # an -shm or an empty -wal is no clean close: SQLite leaves neither
        with rolled_back(LinkedStoreError, match=r'beside the link (exists|is not empty); .*Close Hermes'):
            migrate(root, widen(store))
        assert snapshot(tmp_path) == before
        return
    migrate(root, widen(store))
    after = snapshot(tmp_path)
    assert after[link] == before[link] and after[real] != before[real]
    for side in sides:
        if side.parent == link.parent and side.name.startswith(store):
            assert after[side] == before[side]
    assert measure(link) == ([('ok',)], [])
    with closing(sqlite3.connect(link)) as db:
        assert db.execute("SELECT 1 FROM sqlite_schema WHERE name='added'").fetchone()
    rollback(discover(root), reporter=Reporter())
    assert real.read_bytes() == before[real][2] and measure(link) == ([('ok',)], [])


@pytest.mark.parametrize('store', STORES)
@pytest.mark.parametrize('where', ['inside', 'outside'])
def test_frames_beside_the_database(tmp_path, resolves, where, store):
    # Where SQLite resolves links these are the store's own frames: recovered in the stage, as today.
    # Elsewhere it does not see them, and the store is left alone.
    root, (link,), real, wal = build(tmp_path, store, where)
    side = Path(f'{real}-wal')
    side.write_bytes(wal)
    before = snapshot(tmp_path)
    if resolves:
        migrate(root, widen(store))
        assert not side.exists() and measure(link) == ([('ok',)], ROWS)
        return
    with rolled_back(LinkedStoreError, match=r'real.db-wal beside the database it names is not empty'):
        migrate(root, widen(store))
    assert snapshot(tmp_path) == before
    assert recovered(tmp_path / 'after', real, side) == ([('ok',)], ROWS)


@pytest.mark.parametrize('store', STORES)
@pytest.mark.parametrize('owner', ['root', 'profile'])
def test_a_link_in_another_home_counts_for_the_database_itself(tmp_path, resolves, owner, store):
    # One home holds the database, the other links to it and has the frames beside that link. The
    # upgrade of the owner would replace the main under them.
    require(tmp_path, 'symlinks')
    root = tmp_path / 'home'
    homes = [root, root / 'profiles/other']
    homes[1].mkdir(parents=True)
    main, wal = frames(tmp_path / 'frames')
    real, link = (h / store for h in (homes if owner == 'root' else reversed(homes)))
    real.write_bytes(main)
    link.symlink_to(real)
    side = Path(f'{link}-wal')
    side.write_bytes(wal)
    before = snapshot(tmp_path)

    def upgrade(c):
        if not c.home.info(store, follow_symlinks=False).link_target:
            widen(store)(c)

    with rolled_back(LinkedStoreError, match=rf'{store}-wal beside a link in another home is not empty'):
        migrate(root, upgrade)
    assert snapshot(tmp_path) == before
    assert recovered(tmp_path / 'after', real, side) == ([('ok',)], ROWS)
    side.write_bytes(b'')
    if not resolves:
        with rolled_back(LinkedStoreError, match=rf'{store}-wal beside (the|a) link.* exists'):
            migrate(root, widen(store))
        side.unlink()
    migrate(root, widen(store))
    assert measure(link) == measure(real) == ([('ok',)], [])


@pytest.mark.parametrize('store', STORES)
def test_a_new_store_behind_a_dangling_link(tmp_path, resolves, store):
    root, (link,), real, wal = build(tmp_path, store)
    real.unlink()
    side = Path(f'{link}-wal')
    side.write_bytes(wal)
    before = snapshot(tmp_path)
    for create in (lambda c: c.home.store(store), lambda c: c.home.create(store)):
        with rolled_back(LinkedStoreError, match=rf'{store}-wal beside the link'):
            migrate(root, create)
        assert snapshot(tmp_path) == before and not real.exists()


def test_the_stage_checks_the_rule_again(tmp_path, resolves):
    # The names are examined once, the entries beside them right before staging: frames that appear
    # after the admission still refuse the store.
    root, (link,), _, wal = build(tmp_path, 'state.db')
    installation = discover(root)
    overlay = Overlay(installation, InstallationJournal(root), 'txn')
    view = View(installation.homes[0], overlay.work, overlay, readonly=False)
    assert view.linked_store_fault('state.db') is None
    Path(f'{link}-wal').write_bytes(wal)
    with pytest.raises(LinkedStoreError, match=r'state.db-wal beside the link is not empty'):
        view.store('state.db')
    assert not overlay.ops and not overlay.stages


def test_refusal_is_local_for_evidence_readers_and_fatal_otherwise():
    # Evidence probes catch sqlite3.Error as "unreadable"; anything else stops the pair.
    assert issubclass(LinkedStoreError, UpgradeError)
    assert issubclass(LinkedStoreError, sqlite3.OperationalError)


def test_ordinary_directories_and_files_behind_links_are_not_databases(tmp_path, resolves):
    # A linked directory above a store is the same directory on both sides, so its -wal is the store's
    # own; only on Windows, where nothing is predicted, does it refuse. A linked document has none.
    require(tmp_path, 'symlinks')
    root = tmp_path / 'home'
    (tmp_path / 'cron').mkdir(parents=True)
    root.mkdir()
    main, wal = frames(tmp_path / 'frames')
    (tmp_path / 'cron/executions.db').write_bytes(main)
    (tmp_path / 'cron/executions.db-wal').write_bytes(wal)
    (root / 'cron').symlink_to(tmp_path / 'cron', target_is_directory=True)
    (tmp_path / 'notes').write_text('old')
    (root / 'notes').symlink_to(tmp_path / 'notes')

    def upgrade(c):
        c.home.write_text('notes', 'new')
        widen('cron/executions.db')(c)

    if not resolves:
        with rolled_back(LinkedStoreError, match=r'executions.db-wal beside the database is not empty'):
            migrate(root, upgrade)
        assert (tmp_path / 'notes').read_text() == 'old'
        assert measure(root / 'cron/executions.db') == ([('ok',)], ROWS)  # SQLite closes it cleanly
    migrate(root, upgrade)
    assert (tmp_path / 'notes').read_text() == 'new'
    assert measure(root / 'cron/executions.db') == ([('ok',)], ROWS)


def test_liveness_ledger_behind_a_link(tmp_path, resolves):
    # Preflight reads heartbeats from the family beside the database. Where SQLite writes beside the
    # link that reading is no evidence of a stopped Hermes; the caller reports it as inconclusive.
    root, (link,), _, wal = build(tmp_path, 'state.db')
    Path(f'{link}-wal').write_bytes(wal)
    installation = discover(root)
    if resolves:
        with ledger.reader(link, installation) as db:
            assert db.execute('SELECT count(*) FROM witness').fetchone() == (0,)
        return
    with pytest.raises(LinkedStoreError, match=r'state.db-wal beside the link'), \
            ledger.reader(link, installation):
        pass
