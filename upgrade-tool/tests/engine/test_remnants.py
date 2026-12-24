"""EM-05: what the stage does with the companions of a database that is not there (any more)."""

import os
import sqlite3
import stat
from contextlib import closing
from pathlib import Path

import pytest
from driver import Reporter, require

from hermes_upgrade.engine import home as engine_home
from hermes_upgrade.engine.api import Migration, Step, StoreMemberReadOnlyError
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.runner import MigrationRolledBackError, rollback, run


def upgrade(root, apply):
    step = Step('open', 'open', 'root', lambda ctx: True, apply)
    return run(discover(root), [Migration('0.22.0', '0.22.1', (step,))], reporter=Reporter(), evidence=None)


def create(ctx):
    ctx.home.store('fixture.db').execute('CREATE TABLE new(x)')


def beside(root, empty, **sides):
    root.mkdir(exist_ok=True)
    main = root / 'fixture.db'
    if empty:
        main.touch()
    paths = []
    for name, data in sides.items():
        path = Path(f'{main}-{name}')
        path.write_bytes(data)
        paths.append(path)
    return main, *paths


@pytest.fixture
def real():
    """The -wal, -shm and -journal bytes of real, unfinished SQLite transactions."""
    import tempfile

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'source.db'
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            db.execute('CREATE TABLE origin(x)')
            db.execute('INSERT INTO origin VALUES (1)')
            db.execute('BEGIN IMMEDIATE')
            db.execute('UPDATE origin SET x=2')
            journal = Path(f'{path}-journal').read_bytes()
            db.execute('ROLLBACK')
            db.execute('PRAGMA journal_mode=WAL')
            db.execute('INSERT INTO origin VALUES (3)')
            wal, shm = (Path(f'{path}-{name}').read_bytes() for name in ('wal', 'shm'))
    assert len(journal) > 512 and wal and shm
    return {'journal': journal, 'wal': wal, 'shm': shm}


@pytest.mark.parametrize('empty', [False, True], ids=['absent', 'empty'])
def test_real_remnants_leave_no_trace_in_the_new_store(tmp_path, real, empty):
    # The deleted database's rows never come back, the ignored -shm keeps its bytes and inode.
    for sub in ('control', 'home'):
        beside(tmp_path / sub, empty, **real)
    with closing(sqlite3.connect(tmp_path / 'control/fixture.db', autocommit=True)) as db:
        db.execute('CREATE TABLE new(x)')
    root = tmp_path / 'home'
    before = {p.name: (p.read_bytes(), p.stat().st_ino) for p in root.iterdir()}
    upgrade(root, create)
    names = {p.name for p in root.iterdir() if p.name != '.upgrade'}
    assert names == {p.name for p in (tmp_path / 'control').iterdir()} == {'fixture.db', 'fixture.db-shm'}
    shm = root / 'fixture.db-shm'
    assert (shm.read_bytes(), shm.stat().st_ino) == before[shm.name]
    with closing(sqlite3.connect(f'{(root / "fixture.db").as_uri()}?mode=ro', uri=True)) as db:
        assert db.execute('SELECT name FROM sqlite_schema').fetchall() == [('new',)]
    rollback(discover(root), reporter=Reporter())
    assert {p.name: (p.read_bytes(), p.stat().st_ino) for p in root.iterdir()
            if p.name != '.upgrade'} == before


@pytest.mark.parametrize('suffix', ['wal', 'journal'])
@pytest.mark.parametrize('empty', [False, True], ids=['absent', 'empty'])
def test_unreadable_remnant_is_renamed_never_read(tmp_path, suffix, empty):
    require(tmp_path, 'modes')
    root = tmp_path / 'home'
    main, side = beside(root, empty, **{suffix: b'old remnant'})
    side.chmod(0)
    ino = side.stat().st_ino
    upgrade(root, create)
    assert main.stat().st_size and not side.exists()
    held = [p for p in (root / '.upgrade').rglob(side.name)]
    assert [p.stat().st_ino for p in held] == [ino] and stat.S_IMODE(held[0].stat().st_mode) == 0
    rollback(discover(root), reporter=Reporter())
    assert (side.stat().st_ino, stat.S_IMODE(side.stat().st_mode)) == (ino, 0)
    assert main.exists() == empty and (not empty or not main.stat().st_size)


@pytest.mark.parametrize('suffix', ['wal', 'journal'])
@pytest.mark.parametrize('empty', [False, True], ids=['absent', 'empty'])
def test_remnant_that_cannot_be_unlinked_is_refused_before_staging(tmp_path, monkeypatch, suffix, empty):
    root = tmp_path / 'home'
    main, side = beside(root, empty, **{suffix: b'old remnant'})
    monkeypatch.setattr(engine_home, '_windows_unlinkable' if os.name == 'nt' else '_posix_unlinkable',
                        lambda *args, **options: False)
    seen = []

    def attempt(ctx):
        assert not ctx.home.companion_removable('fixture.db', f'-{suffix}')
        with pytest.raises(StoreMemberReadOnlyError) as refusal:
            ctx.home.store('fixture.db')
        seen.append((refusal.value.path, isinstance(refusal.value, sqlite3.OperationalError)))
        ctx.home.write_bytes('peer', b'published')

    before = side.stat().st_ino
    assert upgrade(root, attempt).completed == 1  # the caller's refusal: nothing of the store is staged
    assert seen == [(f'fixture.db-{suffix}', True)]
    assert (root / 'peer').read_bytes() == b'published'
    assert side.read_bytes() == b'old remnant' and side.stat().st_ino == before and main.exists() == empty


@pytest.mark.parametrize('suffix', ['wal', 'journal'])
@pytest.mark.parametrize('kind', ['link', 'directory'])
def test_link_or_directory_is_never_a_removable_remnant(tmp_path, suffix, kind):
    root = tmp_path / 'home'
    main, target = beside(root, False, target=b'user data')
    side = Path(f'{main}-{suffix}')
    if kind == 'link':
        require(tmp_path, 'symlinks')
        side.symlink_to(target.name)
    else:
        side.mkdir()
    with pytest.raises(MigrationRolledBackError, match='store companion is not a regular file'):
        upgrade(root, create)
    assert target.read_bytes() == b'user data' and not main.exists()
    assert side.is_symlink() if kind == 'link' else side.is_dir()


@pytest.mark.parametrize('overlay', [False, True], ids=['detection', 'transaction'])
def test_reader_of_an_empty_store_does_not_read_the_remnants(tmp_path, overlay):
    require(tmp_path, 'modes')
    root = tmp_path / 'home'
    _, wal, journal, shm = beside(root, True, wal=b'old', journal=b'old', shm=b'old')
    for side in (wal, journal, shm):
        side.chmod(0)

    def read(home):
        assert home.store_remnants('fixture.db') == ('-journal', '-wal')
        assert not home.store_wal_mode('fixture.db')
        db = home.store_reader('fixture.db')
        assert db.execute('SELECT count(*) FROM sqlite_schema').fetchone() == (0,)

    if overlay:
        upgrade(root, lambda ctx: read(ctx.home))
    else:
        with readonly_views(discover(root), probe_dir=tmp_path) as views:
            read(views[0])
    assert all(side.exists() for side in (wal, journal, shm))


def test_directory_repair_staged_before_counts_for_the_unlink(tmp_path):
    # A tagged opener that repairs its directory first can then unlink the remnant.
    require(tmp_path, 'modes')
    root = tmp_path / 'home'
    store = root / 'sub'
    root.mkdir()
    _, wal = beside(store, True, wal=b'old')
    store.chmod(0o500)

    def repaired(ctx):
        assert not ctx.home.companion_removable('sub/fixture.db', '-wal')
        ctx.home.chmod('sub', 0o700)
        assert ctx.home.companion_removable('sub/fixture.db', '-wal')
        ctx.home.store('sub/fixture.db').execute('CREATE TABLE new(x)')

    try:
        upgrade(root, repaired)
        assert not wal.exists() and stat.S_IMODE(store.stat().st_mode) == 0o700
        rollback(discover(root), reporter=Reporter())
        assert wal.read_bytes() == b'old' and stat.S_IMODE(store.stat().st_mode) == 0o500
    finally:
        store.chmod(0o700)
