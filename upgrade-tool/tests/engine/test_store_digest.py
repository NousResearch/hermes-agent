"""The image admission hashes is the image staging hands to a step, for every recovery family."""

import hashlib
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from driver import Reporter

from hermes_upgrade.engine import home as engine_home
from hermes_upgrade.engine.api import Migration, Step
from hermes_upgrade.engine.home import discover, readonly_views
from hermes_upgrade.engine.runner import run

_SEED = (
    "c.execute('create table t(x)');"
    "c.execute(\"with recursive n(i) as (values(1) union all select i+1 from n where i<200) "
    "insert into t select printf('%01000d',i) from n\");"
)
_WAL = "c.execute('pragma journal_mode=wal'); c.execute('pragma wal_autocheckpoint=0');"
_UPDATE = "c.execute(\"update t set x=replace(x,'0','9') where rowid%3=0\");"
# Each writer leaves its sidecars behind by exiting without closing the connection.
_WRITERS = {
    'clean': _SEED,
    'wal-committed': _SEED + _WAL + _UPDATE + "c.execute('create table late(y)');",
    'wal-uncommitted': _SEED + _WAL + _UPDATE + "c.execute('pragma cache_size=1');"
    "c.execute('begin immediate');"
    "c.execute(\"update t set x=replace(x,'9','7')\");",
    'wal-partly-checkpointed': _SEED + _WAL + _UPDATE + "c.execute('pragma wal_checkpoint(PASSIVE)');"
    "c.execute('insert into t values (1), (2), (3)'); c.execute('delete from t where rowid%5=0');",
    'hot-journal': _SEED + "c.execute('pragma journal_mode=delete'); c.execute('pragma cache_size=1');"
    "c.execute('begin immediate');" + _UPDATE,
}
_FIXTURES = (*_WRITERS, 'wal-without-shm', 'shm-without-wal', 'empty-wal')


def family(db: Path) -> dict[str, bytes]:
    paths = (Path(f'{db}{suffix}') for suffix in ('', '-wal', '-shm', '-journal'))
    return {p.name: p.read_bytes() for p in paths if p.exists()}


def build(db: Path, fixture: str) -> dict[str, bytes]:
    writer = {'wal-without-shm': 'wal-committed', 'shm-without-wal': 'wal-committed',
              'empty-wal': 'clean'}.get(fixture, fixture)
    code = f"import sqlite3,os,sys; c=sqlite3.connect(sys.argv[1], autocommit=True); {_WRITERS[writer]}"
    code += " os._exit(0)"
    subprocess.run([sys.executable, '-c', code, db], check=True)
    if fixture == 'wal-without-shm':
        Path(f'{db}-shm').unlink()
    elif fixture == 'shm-without-wal':
        Path(f'{db}-wal').unlink()
    elif fixture == 'empty-wal':
        Path(f'{db}-wal').touch()
    before = family(db)
    sidecars = {
        'clean': set(), 'hot-journal': {'db-journal'}, 'wal-without-shm': {'db-wal'},
        'shm-without-wal': {'db-shm'}, 'empty-wal': {'db-wal'},
    }.get(fixture, {'db-wal', 'db-shm'})
    assert set(before) == {'db'} | sidecars
    return before


def staged(root: Path) -> tuple[str, str, str]:
    """(digest declared before staging, digest of the staged main file, digest asked again afterwards)."""
    seen = []

    def needed(c):
        seen.append(c.home.store_digest('db'))
        return True

    def apply(c):
        seen.append(c.home.store_digest('db'))
        c.home.store('db')
        seen.append(hashlib.sha256(c.home.writable('db').read_bytes()).hexdigest())
        seen.append(c.home.store_digest('db'))

    run(discover(root), [Migration('a', 'b', (Step('s', 's', 'root', needed, apply),))],
        reporter=Reporter(), evidence=None)
    in_needed, declared, actual, after = seen
    assert in_needed == declared
    return declared, actual, after


@pytest.mark.parametrize('fixture', _FIXTURES)
def test_admission_image_is_the_staged_image(tmp_path: Path, fixture: str) -> None:
    root, twin, scratch = tmp_path / 'root', tmp_path / 'twin', tmp_path / 'scratch'
    for directory in (root, twin, scratch):
        directory.mkdir()
    before = build(root / 'db', fixture)
    for name, data in before.items():
        (twin / name).write_bytes(data)

    with readonly_views(discover(root), probe_dir=scratch) as views:
        planned = views[0].store_digest('db')
        assert views[0].store_digest('db') == planned
    # A read-only question: the family is untouched, no workspace appears, no probe copy is left.
    assert family(root / 'db') == before
    assert not (root / '.upgrade').exists()
    assert not list(scratch.iterdir())

    declared, actual, after = staged(root)
    assert planned == declared == actual == after
    # The same bytes in another installation recover to the same image.
    assert staged(twin) == (actual, actual, actual)
    if fixture == 'clean':
        assert actual == hashlib.sha256(before['db']).hexdigest()
    elif fixture not in ('shm-without-wal', 'empty-wal'):
        assert actual != hashlib.sha256(before['db']).hexdigest()


def test_digest_of_an_edited_stage_is_the_stage(tmp_path: Path) -> None:
    build(tmp_path / 'db', 'wal-committed')
    seen = []

    def apply(c):
        c.home.store('db').execute('create table edited(z)')
        staged_bytes = c.home.writable('db').read_bytes()
        seen.append((c.home.store_digest('db'), hashlib.sha256(staged_bytes).hexdigest()))

    run(discover(tmp_path), [Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),))],
        reporter=Reporter(), evidence=None)
    ((declared, actual),) = seen
    assert declared == actual


def test_unrecoverable_family_has_no_digest_where_staging_fails(tmp_path: Path) -> None:
    (tmp_path / 'db').write_bytes(b'bad main')
    (tmp_path / 'db-wal').write_bytes(b'bad sidecar')
    scratch = tmp_path.parent / (tmp_path.name + '-scratch')
    scratch.mkdir()
    with readonly_views(discover(tmp_path), probe_dir=scratch) as views:
        with pytest.raises(sqlite3.DatabaseError):
            views[0].store_digest('db')
        with pytest.raises(FileNotFoundError):
            views[0].store_digest('absent')
    assert not list(scratch.iterdir())

    def apply(c):
        with pytest.raises(sqlite3.DatabaseError):
            c.home.store_digest('db')
        with pytest.raises(sqlite3.DatabaseError):
            c.home.store('db')
        c.home.discard('db')

    run(discover(tmp_path), [Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),))],
        reporter=Reporter(), evidence=None)
    assert (tmp_path / 'db').read_bytes() == b'bad main'
    assert (tmp_path / 'db-wal').read_bytes() == b'bad sidecar'
    assert not list((tmp_path / '.upgrade' / 'probe').glob('*/*'))


def test_digest_and_staging_share_one_recovery(tmp_path: Path, monkeypatch) -> None:
    """If the two recoveries ever diverge the declared name is wrong; keep them one function."""
    build(tmp_path / 'db', 'wal-committed')
    calls = []
    original = engine_home.recover_store

    def recover(main):
        calls.append(main.name)
        original(main)

    monkeypatch.setattr(engine_home, 'recover_store', recover)
    monkeypatch.setattr('hermes_upgrade.engine.staging.recover_store', recover)

    def apply(c):
        c.home.store_digest('db')
        c.home.store('db')

    run(discover(tmp_path), [Migration('a', 'b', (Step('s', 's', 'root', lambda c: True, apply),))],
        reporter=Reporter(), evidence=None)
    assert len(calls) == 2 and calls[0] == 'db'
