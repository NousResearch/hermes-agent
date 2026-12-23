"""GWB-WIN-CROSS-NAME-WAL, GWB-WIN-ALIAS-SHM: one database under several names, or behind a link.

Where SQLite keeps the companions beside the name it was given (Windows), nothing is predicted: a
shared database is upgraded only if no -wal, -shm or -journal of any kind lies beside any name of it
(engine.home.linked_fault). ``shared`` runs that branch on every platform; on Windows it is the
native one. After every run the rows are read back through SQLite.
"""

import os
import shutil
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest
from test_wal_transition import KEY, local_wal_home, sibling, started, tables  # noqa: F401

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import home as engine_home
from hermes_upgrade.engine.api import Migration, Reporter, Step
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.runner import run
from hermes_upgrade.passes import registry

RUNS = 'runs_idempotency.db'
ROWS = [(n,) for n in range(50)]
SOUND = [('ok',)], ROWS
# layout -> (the link, relative to the root home; the file it names; every affected store name)
LAYOUTS = {
    'alias-side': (KEY, 'real.db', [('root', KEY)]),
    'target-side': (KEY, 'real.db', [('root', KEY)]),
    'other-store-name': (RUNS, KEY, [('root', KEY), ('root', RUNS)]),
    'other-home': (f'profiles/other/{KEY}', KEY, [('root', KEY), ('profile:other', KEY)]),
}


@pytest.fixture
def shared(monkeypatch):
    monkeypatch.setattr(engine_home, 'RESOLVES_LINKS', False)


def upgraded(path):
    return 'responses' in tables(path)


def execute(root, *, before=None):
    """The passes of the stores that exist; ``before`` runs as a step ahead of them.

    From 1.0.x a response store that another home links to has no known owner, so a layout without
    the second store name runs at the last target before that.
    """
    both = (root / RUNS).exists()
    target = '1.0.2' if both else '0.22.0'
    wanted = {'responses-open', *(['idempotency-open'] if both else [])}
    source = RELEASES[RELEASES.index(target) - 1]
    steps = tuple(s for s in registry.migration(source, target).steps if s.id in wanted)
    assert len(steps) == len(wanted)
    if before is not None:
        steps = (Step('before', 'before', 'root', lambda ctx: True, lambda ctx: before()), *steps)
    installation = discover(root)
    return run(installation, [Migration(source, target, steps)], reporter=Mock(spec=Reporter),
               evidence=detect(installation)).owed


def database(path, *, frames=False):
    """A stopped WAL-mode store with 50 rows; with ``frames`` they are only in the returned -wal bytes."""
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        db.execute('PRAGMA journal_mode=WAL')
        db.execute('CREATE TABLE witness(n PRIMARY KEY)')
        db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        db.execute('PRAGMA wal_autocheckpoint=0')
        db.executemany('INSERT INTO witness VALUES (?)', ROWS)
        if not frames:
            db.execute('PRAGMA wal_checkpoint(TRUNCATE)')
        data = path.read_bytes(), Path(f'{path}-wal').read_bytes()
    path.write_bytes(data[0])
    path.chmod(0o600)
    return data[1]


def measure(path):
    with closing(sqlite3.connect(path)) as db:
        return (db.execute('PRAGMA integrity_check').fetchall(),
                db.execute('SELECT n FROM witness ORDER BY n').fetchall())


def recovered(base, main, side):
    """What SQLite reads from the two files as one family, on a private copy."""
    copy = base / 'recovered.db'
    copy.write_bytes(main.read_bytes())
    if side.name.endswith('-wal') and side.is_file():
        Path(f'{copy}-wal').write_bytes(side.read_bytes())
    try:
        return measure(copy)
    finally:
        copy.unlink()


def link(path, target, kind):
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        path.hardlink_to(target) if kind == 'hardlink' else path.symlink_to(target)
    except (OSError, NotImplementedError) as exc:
        pytest.skip(f'requires a {kind}: {exc}')


def build(base, layout, kind, *, frames=False):
    """(root home, the link, the file, the affected (home, key) pairs, a healthy sibling, -wal bytes)."""
    root = base / 'home'
    root.mkdir()
    started(root)
    name, target, affected = LAYOUTS[layout]
    wal = database(root / target, frames=frames)
    link(root / name, root / target, kind)
    if layout == 'other-home':
        started(root / 'profiles/other')
    return root, root / name, root / target, affected, sibling(root), wal


def snapshot(base):
    """Every entry outside the engine's and the healthy home: identity, times, link text or bytes."""
    def ours(p):
        return not any(part.startswith(('.upgrade', '.hermes-upgrade-', 'healthy')) for part in p.parts)

    return {p: (p.lstat().st_ino, p.lstat().st_mtime_ns if not p.is_dir() else None,
                p.readlink() if p.is_symlink() else p.read_bytes() if p.is_file() else None)
            for p in sorted(base.rglob('*')) if ours(p) and p.name != 'home'}


def assert_refused(owed, affected, text):
    assert sorted((o.home, o.kind, o.message.split(': ')[1]) for o in owed) == sorted(
        (home, 'damaged', key) for home, key in affected)
    for entry in owed:
        assert text in entry.message and 'Close Hermes' in entry.message, entry


@pytest.mark.parametrize('shape', ['empty', 'regular', 'directory'])
@pytest.mark.parametrize('suffix', ['-wal', '-journal', '-shm'])
@pytest.mark.parametrize(('layout', 'kind'), [
    *((layout, 'symlink') for layout in LAYOUTS),
    ('other-store-name', 'hardlink'), ('other-home', 'hardlink')])
def test_any_companion_of_a_shared_database_refuses_every_name(tmp_path, shared, layout, kind, suffix, shape):
    frames = (suffix, shape) == ('-wal', 'regular')
    root, alias, real, affected, healthy, wal = build(tmp_path, layout, kind, frames=frames)
    side = Path(f'{real if layout == "target-side" else alias}{suffix}')
    if shape == 'directory':
        side.mkdir()
        (side / 'keep.txt').write_text('leave this directory alone', encoding='utf-8')
    else:
        side.write_bytes(b'' if shape == 'empty' else wal if frames else b'x' * 600)
    assert recovered(tmp_path, real, side) == SOUND
    before = snapshot(root)
    assert_refused(execute(root), affected, f'{side.name} beside ')
    assert snapshot(root) == before
    assert upgraded(healthy)
    assert recovered(tmp_path, real, side) == SOUND
    if frames:
        return
    # What the report asks for: without the companion the same store upgrades and keeps its rows.
    if side.is_dir():
        shutil.rmtree(side)
    else:
        side.unlink()
    assert execute(root) == ()
    assert upgraded(real) and measure(real) == measure(alias) == SOUND


@pytest.mark.parametrize(('layout', 'kind'), [
    ('alias-side', 'symlink'), ('other-store-name', 'symlink'), ('other-home', 'symlink'),
    ('other-store-name', 'hardlink'), ('other-home', 'hardlink')])
def test_a_cleanly_closed_shared_database_upgrades(tmp_path, shared, layout, kind):
    root, alias, real, _, healthy, _ = build(tmp_path, layout, kind)
    assert execute(root) == ()
    assert upgraded(real) and upgraded(healthy)
    assert alias.is_symlink() == (kind == 'symlink')
    assert measure(real) == measure(alias) == SOUND
    if layout != 'other-store-name':
        assert upgraded(alias)
    assert execute(root) == ()  # the names a replacement separated are no unknown hard links


@pytest.mark.parametrize('shape', ['empty', 'regular'])
def test_an_ordinary_database_with_an_shm_upgrades(tmp_path, shared, shape):
    root = tmp_path / 'home'
    root.mkdir()
    started(root)
    database(root / KEY)
    Path(f'{root / KEY}-shm').write_bytes(b'' if shape == 'empty' else b'x' * 600)
    healthy = sibling(root)
    assert execute(root) == ()
    assert upgraded(root / KEY) and upgraded(healthy) and measure(root / KEY) == SOUND


def test_an_unknown_hard_link_refuses(tmp_path, shared):
    root = tmp_path / 'home'
    root.mkdir()
    started(root)
    database(root / KEY)
    link(tmp_path / 'elsewhere.db', root / KEY, 'hardlink')
    healthy = sibling(root)
    before = snapshot(root)
    assert_refused(execute(root), [('root', KEY)], 'the database has 2 hard links')
    assert snapshot(root) == before and upgraded(healthy)
    assert measure(root / KEY) == measure(tmp_path / 'elsewhere.db') == SOUND
    # Three entries, two of them known store names: still one nobody examined.
    link(root / RUNS, root / KEY, 'hardlink')
    assert_refused(execute(root), [('root', KEY), ('root', RUNS)], 'the database has 3 hard links')
    (tmp_path / 'elsewhere.db').unlink()
    assert execute(root) == () and upgraded(root / KEY)
    assert measure(root / KEY) == measure(root / RUNS) == SOUND


@pytest.mark.parametrize('failure', ['error', 'no-file-id'])
def test_an_unreadable_identity_refuses(tmp_path, shared, monkeypatch, failure):
    # Without the identity nobody can tell whether another name leads to the file.
    root = tmp_path / 'home'
    root.mkdir()
    started(root)
    database(root / KEY)
    healthy = sibling(root)
    main, stat = discover(root).root / KEY, Path.stat
    identify = engine_home.View._name

    def failing(self, **kw):
        if self == main:
            if failure == 'error':
                raise OSError(5, 'input/output error')
            values = list(stat(self, **kw))
            values[1] = 0  # st_ino: what Windows reports when it cannot open the file
            return os.stat_result(values)
        return stat(self, **kw)

    def name(self, home, rel):
        with monkeypatch.context() as patch:
            patch.setattr(Path, 'stat', failing)
            return identify(self, home, rel)

    monkeypatch.setattr(engine_home.View, '_name', name)
    before = snapshot(root)
    assert_refused(execute(root), [('root', KEY)], 'the file identity of the database cannot be read')
    assert snapshot(root) == before and upgraded(healthy) and measure(main) == SOUND


@pytest.mark.parametrize('suffix', ['-wal', '-journal', '-shm'])
@pytest.mark.parametrize('kind', ['symlink', 'hardlink'])
def test_a_companion_that_appears_after_the_plan_refuses(tmp_path, shared, kind, suffix):
    root, alias, _, affected, healthy, _ = build(tmp_path, 'other-store-name', kind)
    side = Path(f'{alias}{suffix}')
    installation = discover(root)
    with readonly_views(installation) as (view, *_):
        assert view.linked_store_fault(KEY) is view.linked_store_fault(RUNS) is None
        side.write_bytes(b'')
        assert view.linked_store_fault(KEY) and view.linked_store_fault(RUNS)
        side.unlink()
    before = snapshot(root)
    owed = execute(root, before=lambda: side.write_bytes(b''))
    assert_refused(owed, affected, f'{side.name} beside ')
    after = snapshot(root)
    assert after.pop(side) and after == before and upgraded(healthy)
    assert recovered(tmp_path, root / KEY, side) == SOUND


@pytest.mark.skipif(os.name != 'nt', reason='requires junctions')
@pytest.mark.parametrize('shape', ['absent', 'empty', 'directory'])
@pytest.mark.parametrize('other', [False, True], ids=['one-home', 'two-homes'])
def test_a_store_below_a_junction_is_shared(tmp_path, shape, other):
    import _winapi

    from hermes_upgrade.engine.home import LinkedStoreError

    root, storage = tmp_path / 'home', tmp_path / 'storage'
    (root / 'profiles/other').mkdir(parents=True)
    storage.mkdir()
    database(storage / 'executions.db')
    _winapi.CreateJunction(str(storage), str(root / 'cron'))
    if other:
        _winapi.CreateJunction(str(storage), str(root / 'profiles/other/cron'))
    side = storage / 'executions.db-shm'
    if shape != 'absent':
        side.mkdir() if shape == 'directory' else side.write_bytes(b'')
    with readonly_views(discover(root)) as views:
        for view in views[:1 + other]:
            fault = view.linked_store_fault('cron/executions.db')
            assert (fault is None) == (shape == 'absent')  # one directory entry, not two hard links
            if fault:
                assert 'reached through a link, and executions.db-shm beside the database' in fault
                with pytest.raises(LinkedStoreError):
                    view.store_reader('cron/executions.db')


@pytest.mark.skipif(os.name == 'nt', reason='the rule where SQLite resolves links')
@pytest.mark.parametrize('suffix', ['-wal', '-journal'])
@pytest.mark.parametrize('layout', ['other-store-name', 'other-home'])
def test_posix_refuses_both_names_for_frames_beside_the_link(tmp_path, layout, suffix):
    root, alias, real, affected, healthy, wal = build(tmp_path, layout, 'symlink', frames=True)
    side = Path(f'{alias}{suffix}')
    side.write_bytes(wal)
    before = snapshot(root)
    owed = execute(root)
    assert sorted((o.home, o.message.split(': ')[1]) for o in owed) == sorted(affected)
    assert all(f'{side.name} beside ' in o.message and 'is not empty; it can hold changes' in o.message
               for o in owed)
    assert snapshot(root) == before and upgraded(healthy)
    if suffix == '-wal':
        assert recovered(tmp_path, real, side) == SOUND
    assert measure(alias) == ([('ok',)], [])  # SQLite resolves the link and never sees the frames


@pytest.mark.skipif(os.name == 'nt', reason='the rule where SQLite resolves links')
@pytest.mark.parametrize(('suffix', 'data'), [('-wal', b''), ('-journal', b''), ('-shm', b'x' * 600)])
def test_posix_keeps_admitting_harmless_entries_beside_the_link(tmp_path, suffix, data):
    root, alias, real, _, _, _ = build(tmp_path, 'other-store-name', 'symlink')
    side = Path(f'{alias}{suffix}')
    side.write_bytes(data)
    assert execute(root) == ()
    assert upgraded(real) and side.read_bytes() == data and measure(alias) == SOUND
    assert 'witness' in tables(real)
