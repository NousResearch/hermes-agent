import errno
import os
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine import staging
from hermes_upgrade.engine.api import Migration, Reporter
from hermes_upgrade.engine.home import View, discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes import registry

CASES = [
    ('responses-open', '1.0.2', 'response_store.db'),
    ('metrics-open', '1.0.2', 'telemetry/shared_metrics/metrics.sqlite3'),
    ('metrics-latch', '1.0.2', 'telemetry/shared_metrics/metrics.sqlite3'),
    ('projects-open', '1.0.2', 'projects.db'),
    ('discord-open', '1.0.2', 'gateway/discord_message_recovery.db'),
    ('idempotency-open', '1.0.2', 'runs_idempotency.db'),
    ('retain-open', '0.23.5', 'retaindb_queue.db'),
    ('holographic-open', '0.21.6', 'memory_store.db'),
]


def seed(path, name):
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path)) as db, db:
        if name.startswith('metrics-'):  # objects no release writes hold an unstamped ledger at detection
            db.execute('CREATE TABLE telemetry_state(key TEXT PRIMARY KEY,value TEXT)')
        else:
            db.execute('CREATE TABLE unrelated(n INTEGER)')
        if name == 'metrics-latch':
            db.execute('INSERT INTO telemetry_state VALUES (?,?)',
                       ('daily_once:hermes.desktop.feature_use:{"area":"projects"}', '9999-12-31'))


def execute(root, name, target):
    source = RELEASES[RELEASES.index(target) - 1]
    (step,) = [step for step in registry.migration(source, target).steps if step.id == name]
    installation = discover(root)
    return run(installation, [Migration(source, target, (step,))], reporter=Mock(spec=Reporter),
               evidence=detect(installation)).owed


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('damage', ['garbage', 'integrity'])
def test_damaged_store_does_not_block_healthy_profile(tmp_path, name, target, key, damage):
    bad = tmp_path / key
    good = tmp_path / 'profiles/healthy' / key
    seed(good, name)
    original_good = good.read_bytes()
    if damage == 'garbage':
        bad.parent.mkdir(parents=True, exist_ok=True)
        bad.write_bytes(b'not SQLite')
    else:
        seed(bad, name)
        with closing(sqlite3.connect(bad)) as db, db:
            if name.startswith('metrics-'):  # stamped: extra objects do not hold it at detection
                db.execute("INSERT INTO telemetry_state VALUES ('schema_version', '1')")
            db.execute('CREATE TABLE broken(a INTEGER, b INTEGER)')
            db.execute('INSERT INTO broken VALUES (1, 2)')
            db.execute('CREATE INDEX broken_index ON broken(a)')
            db.execute('PRAGMA writable_schema=ON')
            db.execute('UPDATE sqlite_master SET sql=? WHERE name=?',
                       ('CREATE INDEX broken_index ON broken(b)', 'broken_index'))
        with closing(sqlite3.connect(bad)) as db:
            assert db.execute('PRAGMA integrity_check').fetchall() != [('ok',)]
    original = bad.read_bytes(), bad.stat().st_ino
    owed = execute(tmp_path, name, target)
    assert len(owed) == 1 and owed[0].kind == 'damaged' and key in owed[0].message
    # PASSES.md Q07: pre-existing damage is reported under its audit ID, path only.
    assert owed[0].message.startswith('Q07: ')
    assert (bad.read_bytes(), bad.stat().st_ino) == original
    assert good.read_bytes() != original_good


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('entry', ['file', 'directory'])
def test_unwritable_opener_keeps_original(tmp_path, name, target, key, entry):
    # On Windows a file mode without write bits is the read-only attribute (RM4: refused there too);
    # directory mode bits do not gate file creation on Windows.
    if os.name == 'nt' and entry == 'directory':
        pytest.skip('directory mode bits do not gate file creation on Windows')
    root = tmp_path / 'home'
    bad = root / 'profiles/blocked' / key
    good = root / 'profiles/healthy' / key
    seed(bad, name)
    seed(good, name)
    # Keep the transaction workspace writable; only the datum or its parent is denied.
    readonly = bad if entry == 'file' else bad.parent
    readonly.chmod(0o444 if entry == 'file' else 0o555)
    original = bad.read_bytes(), bad.stat().st_ino
    try:
        owed = execute(root, name, target)
        assert len(owed) == 1 and owed[0].kind == 'damaged' and key in owed[0].message
        # A failed opener is not Q07 damage: the original is intact.
        assert not owed[0].message.startswith('Q07')
        assert (bad.read_bytes(), bad.stat().st_ino) == original
    finally:
        readonly.chmod(0o644 if entry == 'file' else 0o755)

def physical(path):
    info = path.stat()
    return path.read_bytes(), info.st_ino, info.st_mode, info.st_mtime_ns


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('seam', ['view', 'copy'])
def test_stage_failure_is_fatal_not_store_damage(tmp_path, monkeypatch, name, target, key, seam):
    # The engine's staging machinery failing is not the original's damage: the pair rolls back
    # with the original cause and neither healthy home is published (PASSES.md Q07, ROUTINES.md).
    red = tmp_path / key
    blue = tmp_path / 'profiles/second' / key
    seed(red, name)
    seed(blue, name)
    before = [physical(red), physical(blue)]
    if seam == 'view':
        original = View.store

        def store(view, rel):
            if view.is_root and rel == key:
                raise OSError(errno.ENOSPC, 'injected stage allocation failure')
            return original(view, rel)

        monkeypatch.setattr(View, 'store', store)
    else:
        # Fails inside Overlay.stage after its operation was journalled and recorded.
        copy = staging.copy_file

        def copy_file(source, destination, *args, **kwargs):
            if Path(source) == red:
                raise OSError(errno.ENOSPC, 'injected stage copy failure')
            return copy(source, destination, *args, **kwargs)

        monkeypatch.setattr(staging, 'copy_file', copy_file)
    with pytest.raises(MigrationRolledBackError) as caught:
        execute(tmp_path, name, target)
    assert isinstance(caught.value.__cause__, OSError) and caught.value.__cause__.errno == errno.ENOSPC
    assert [physical(red), physical(blue)] == before


def wal_family(path, name):
    # A genuine WAL family whose last row lives only in the uncheckpointed WAL.
    seed(path, name)
    with closing(sqlite3.connect(path, autocommit=True)) as db:
        assert db.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
        db.execute('PRAGMA wal_autocheckpoint=0')
        db.execute('INSERT INTO telemetry_state VALUES (1, 1)' if name.startswith('metrics-') else
                   'INSERT INTO unrelated VALUES (1)')
        main, wal = path.read_bytes(), Path(f'{path}-wal').read_bytes()
    path.write_bytes(main)
    Path(f'{path}-wal').write_bytes(wal)
    Path(f'{path}-shm').unlink(missing_ok=True)


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX modes')
@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('suffix', ['-wal', '-shm'])
def test_readonly_wal_companion_keeps_family(tmp_path, name, target, key, suffix):
    # SQLite cannot write through a read-only WAL companion ("attempt to write a readonly
    # database"); stage writability is not a grant, so the family stays exactly as found.
    bad = tmp_path / key
    good = tmp_path / 'profiles/healthy' / key
    wal_family(bad, name)
    if suffix == '-shm':
        Path(f'{bad}-shm').write_bytes(b'')
    seed(good, name)
    original_good = good.read_bytes()
    companion = Path(f'{bad}{suffix}')
    companion.chmod(0o444)
    family = [bad, Path(f'{bad}-wal'), *([companion] if suffix == '-shm' else [])]
    before = [physical(p) for p in family]
    try:
        owed = execute(tmp_path, name, target)
        assert [(o.kind, o.message) for o in owed] == [
            ('damaged', f'other-store-open: {key}: stored permissions prevent opening for write.'),
        ]
        assert [physical(p) for p in family] == before
        with closing(sqlite3.connect(f'file:{bad}?mode=ro', uri=True)) as db:
            row = "SELECT value FROM telemetry_state WHERE key='1'" if name.startswith('metrics-') else (
                'SELECT n FROM unrelated')
            assert [int(value) for value, in db.execute(row)] == [1]
        assert good.read_bytes() != original_good
    finally:
        companion.chmod(0o644)


@pytest.mark.parametrize('target', ['0.23.3', '1.0.2'])
@pytest.mark.parametrize('content', ['garbage', 'sqlite'])
def test_unsupported_provider_refuses_before_reading_the_store(tmp_path, target, content):
    # G4-1: a known unsupported persistence provider is the release's own failure for the whole
    # unit: no store is read here, so there is nothing to report even for non-database bytes.
    path = tmp_path / 'response_store.db'
    if content == 'garbage':
        path.write_bytes(b'plain text fixture')
    else:
        seed(path, 'responses-open')
    (tmp_path / 'config.yaml').write_text('persistence: {provider: not-a-provider}\n')
    before = physical(path)
    assert execute(tmp_path, 'responses-open', target) == ()
    assert physical(path) == before


def test_direct_reader_before_persistence_boundary_reports_non_database(tmp_path):
    # Positive control: at 0.23.2 the constructor opens SQLite directly whatever the provider, so
    # the admitted opener meets the non-database file and reports it once.
    path = tmp_path / 'response_store.db'
    path.write_bytes(b'plain text fixture')
    (tmp_path / 'config.yaml').write_text('persistence: {provider: not-a-provider}\n')
    before = physical(path)
    owed = execute(tmp_path, 'responses-open', '0.23.2')
    assert [o.message for o in owed] == ['Q07: response_store.db: could not open SQLite store.']
    assert physical(path) == before


def entry(path):
    # Identity without reading: a mode-000 companion cannot be opened by its owner either.
    info = path.stat()
    return info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns


LEFTOVER = b'leftover companion'
# id -> (journal mode, companions as (suffix, bytes, mode); a mode-000 one is unreadable, refused).
# SQLite enters WAL mode on a WAL header or a nonempty -wal (its VFS reports an empty one as absent).
COMPANION_CASES = {
    'rollback-shm-000': ('rollback', [('-shm', LEFTOVER, 0)], False),
    # ... also when the probe needs a private copy (a cold rollback journal: zero header)
    'rollback-shm-000-cold-journal': ('rollback', [('-journal', bytes(512), 0o600), ('-shm', LEFTOVER, 0)],
                                      False),
    'rollback-empty-wal-000': ('rollback', [('-wal', b'', 0)], False),
    'rollback-empty-wal-shm-000': ('rollback', [('-wal', b'', 0o600), ('-shm', LEFTOVER, 0)], False),
    'rollback-empty-wal-000-cold-journal': ('rollback', [('-journal', bytes(512), 0o600), ('-wal', b'', 0)],
                                            False),
    # A nonempty (even stale, unrelated) -wal puts the opener in WAL mode: it maps -shm.
    'rollback-stale-wal-shm-000': ('rollback', [('-wal', b'stale unrelated bytes', 0o600),
                                                ('-shm', LEFTOVER, 0)], True),
    'wal-shm-000': ('wal', [('-shm', LEFTOVER, 0)], True),        # in WAL mode every connection maps -shm
    'wal-empty-wal-000': ('wal', [('-wal', b'', 0)], True),       # a WAL header opens -wal whatever its size
    'rollback-journal-000': ('rollback', [('-journal', LEFTOVER, 0)], True),  # the hot-journal test
    'rollback-empty-journal-000': ('rollback', [('-journal', b'', 0)], True),  # a writer opens it
}


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX modes')
@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('case', COMPANION_CASES)
def test_only_companions_the_opener_uses_decide(tmp_path, name, target, key, case):
    # GWB-02: the boundary checks the companions plain SQLite opens for this journal mode (the main
    # file's header, or a nonempty -wal), and the stage and probe copies leave the companions of a
    # rollback-mode store exactly as SQLite does: same entries, never copied or removed.
    mode, companions, refused = COMPANION_CASES[case]
    path = tmp_path / key
    good = tmp_path / 'profiles/healthy' / key
    seed(good, name)
    original_good = good.read_bytes()
    if mode == 'wal':
        wal_family(path, name)
        assert path.read_bytes()[18:20] == b'\x02\x02'
    else:
        seed(path, name)
        assert path.read_bytes()[18:20] == b'\x01\x01'
    for suffix, data, _ in companions:
        Path(f'{path}{suffix}').write_bytes(data)
    for suffix, _, bits in companions:
        Path(f'{path}{suffix}').chmod(bits)
    family = [p for p in (Path(f'{path}{s}') for s in ('', '-wal', '-shm', '-journal')) if p.exists()]
    sides = [Path(f'{path}{suffix}') for suffix, _, _ in companions]
    before = {p: entry(p) for p in family}
    original = path.read_bytes()
    try:
        owed = execute(tmp_path, name, target)
        if refused:
            # A reader ignores an empty journal; only the write that follows pending work needs it.
            what = 'opening for write' if case == 'rollback-empty-journal-000' else 'opening'
            assert [(o.kind, o.message) for o in owed] == [
                ('damaged', f'other-store-open: {key}: stored permissions prevent {what}.'),
            ]
            assert {p: entry(p) for p in family} == before
        else:
            assert owed == ()
            assert path.read_bytes() != original
            if '-journal' not in (s for s, _, _ in companions):
                # Never copied or removed: the same entries, unchanged.
                assert {p: entry(p) for p in sides} == {p: before[p] for p in sides}
            else:
                assert all(entry(p) == before[p] for p in sides if not p.name.endswith('-journal'))
        assert good.read_bytes() != original_good
    finally:
        for p in sides:
            if p.exists():
                p.chmod(0o600)


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('leftovers', [('-shm',), ('-wal',), ('-wal', '-shm')], ids='+'.join)
def test_unused_shm_stays_beside_a_rollback_store(tmp_path, name, target, key, leftovers):
    # Plain SQLite never opens -wal/-shm outside WAL mode (an empty -wal does not enter it), so
    # leftovers stay exactly as found while the store itself is upgraded (no POSIX modes needed:
    # runs on every platform).
    path = tmp_path / key
    seed(path, name)
    sides = [Path(f'{path}{suffix}') for suffix in leftovers]
    for side in sides:
        side.write_bytes(b'' if side.name.endswith('-wal') else b'leftover shared-memory file')
    before, original = [physical(side) for side in sides], path.read_bytes()
    assert execute(tmp_path, name, target) == ()
    assert [physical(side) for side in sides] == before
    assert path.read_bytes() != original
    assert path.read_bytes()[18:20] == b'\x01\x01'


@pytest.mark.parametrize('name,target,key', CASES[:1])
def test_inactive_companion_must_stay_the_entry_the_stage_saw(tmp_path, monkeypatch, name, target, key):
    # The rollback-mode decision rests on the empty -wal; if it changes before COMMIT_INTENT the
    # pair is not published (verification), and the family stays as found.
    path = tmp_path / key
    seed(path, name)
    wal = Path(f'{path}-wal')
    wal.write_bytes(b'')
    verify = staging.Overlay.check_companions

    def changed(overlay):
        fresh = wal.with_name(wal.name + '.new')
        fresh.write_bytes(b'')
        fresh.replace(wal)  # another empty entry under the same name
        verify(overlay)

    monkeypatch.setattr(staging.Overlay, 'check_companions', changed)
    original = path.read_bytes()
    with pytest.raises(MigrationRolledBackError, match='store companion changed during the upgrade'):
        execute(tmp_path, name, target)
    assert path.read_bytes() == original


def link(path, target):
    try:
        path.symlink_to(target)
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('kind', ['empty', 'bytes', 'loop'])
def test_symlinked_journal_is_a_failed_opener_of_every_store(tmp_path, name, target, key, kind):
    # GWB-02-TYPE-LINK: every first write opens -journal, and SQLite never follows a link there.
    bad, good = tmp_path / key, tmp_path / 'profiles/healthy' / key
    seed(bad, name)
    seed(good, name)
    original_good = good.read_bytes()
    side, data = Path(f'{bad}-journal'), tmp_path / 'link-target'
    data.write_bytes(b'x' * 600 if kind == 'bytes' else b'')
    link(side, side.name if kind == 'loop' else data)
    before = physical(bad), side.lstat().st_ino, side.readlink(), physical(data)
    owed = execute(tmp_path, name, target)
    assert [o.message for o in owed] == [
        f'other-store-open: {key}: stored -journal is not a regular file.']
    assert (physical(bad), side.lstat().st_ino, side.readlink(), physical(data)) == before
    assert good.read_bytes() != original_good


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('suffix', ['-wal', '-shm'])
@pytest.mark.parametrize('kind', ['dangling', 'loop'])
def test_unused_symlinked_companion_does_not_stop_any_store(tmp_path, name, target, key, suffix, kind):
    # SQLite opens neither beside a store in rollback mode; its VFS reports such a -wal as absent.
    path = tmp_path / key
    seed(path, name)
    original = path.read_bytes()
    side = Path(f'{path}{suffix}')
    link(side, side.name if kind == 'loop' else 'missing')
    before = side.lstat().st_ino, side.readlink()
    assert not execute(tmp_path, name, target)
    assert path.read_bytes() != original
    assert (side.lstat().st_ino, side.readlink()) == before


@pytest.mark.parametrize('name,target,key', CASES)
def test_companion_link_beside_the_link_of_a_main_refuses_the_store(tmp_path, name, target, key):
    # Whether SQLite uses the entries beside the link depends on its VFS: a -journal there that is
    # not a clean file refuses the store before staging, once; the healthy profile upgrades.
    if name == 'responses-open':
        pytest.skip('a response store outside the home has no known owner')
    root, real = tmp_path / 'home', tmp_path / 'data/real.db'
    path, good = root / key, root / 'profiles/healthy' / key
    path.parent.mkdir(parents=True)
    seed(real, name)
    seed(good, name)
    original, original_good = real.read_bytes(), good.read_bytes()
    Path(f'{real}-journal').write_bytes(b'')
    link(path, real)
    link(Path(f'{path}-journal'), f'{real}-journal')
    owed, = execute(root, name, target)
    assert (owed.home, owed.kind) == ('root', 'damaged')
    assert owed.message.startswith(f'other-store-open: {key}: the database is reached through a link, and ')
    assert real.read_bytes() == original and good.read_bytes() != original_good
    assert path.is_symlink() and Path(f'{path}-journal').is_symlink()


@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize('suffix', ['-wal', '-shm', '-journal'])
@pytest.mark.parametrize('kind', ['link', 'directory'])
def test_non_file_companion_of_a_main_linked_out_of_the_home(tmp_path, name, target, key, suffix, kind):
    # GWB-02-TYPE-LINK-EXTERNAL: the companions are those of the database the link names, wherever it
    # is. The member is refused before staging with one report; the healthy profile upgrades.
    if name == 'responses-open':
        pytest.skip('a response store outside the home has no known owner; see test_wal_transition.py')
    root, real = tmp_path / 'home', tmp_path / 'storage/real.db'
    path, good = root / key, root / 'profiles/healthy' / key
    path.parent.mkdir(parents=True)
    seed(good, name)
    original_good = good.read_bytes()
    if suffix == '-journal':
        seed(real, name)
    else:
        wal_family(real, name)
        Path(f'{real}-wal').unlink()
    side, data = Path(f'{real}{suffix}'), real.with_name('link-target')
    data.write_bytes(b'')
    link(path, real)
    if kind == 'link':
        link(side, data.name)
    else:
        side.mkdir()
        (side / 'keep.txt').write_bytes(b'keep this fixture')
    before = physical(real), physical(data), side.lstat().st_ino
    owed = execute(root, name, target)
    if os.name != 'nt':
        assert [o.message for o in owed] == [
            f'other-store-open: {key}: stored {suffix} is not a regular file.']
    elif suffix == '-shm':
        assert not owed  # beside the link on Windows: this one is not SQLite's, and holds no data
    else:
        (report,) = owed
        assert f'{key}: the database is reached through a link, and real.db{suffix} beside' in report.message
    if owed:
        assert (physical(real), physical(data)) == before[:2]
    assert side.lstat().st_ino == before[2]
    assert path.is_symlink() and (side.is_symlink() if kind == 'link' else (side / 'keep.txt').is_file())
    assert good.read_bytes() != original_good


@pytest.mark.skipif(os.name == 'nt', reason='requires POSIX modes')
@pytest.mark.parametrize('name,target,key', CASES)
@pytest.mark.parametrize(('denied', 'bits', 'reason'), [
    ('directory', 0o500, 'stored permissions prevent opening for write'),
    ('directory', 0, 'stored permissions prevent opening'),
    ('ancestor', 0, 'stored permissions prevent opening'),
    ('alias-directory', 0o500, None),
])
def test_modes_of_the_directory_a_linked_main_names_decide(tmp_path, name, target, key, denied, bits, reason):
    # SQLite creates the companions beside the database, so that directory's modes decide, not those
    # of the directory that holds the link.
    if name == 'responses-open':
        pytest.skip('a response store outside the home has no known owner')
    root, real = tmp_path / 'home', tmp_path / 'outer/storage/real.db'
    path, good = root / 'profiles/linked' / key, root / 'profiles/healthy' / key
    path.parent.mkdir(parents=True)
    seed(real, name)
    seed(good, name)
    original, original_good = physical(real), good.read_bytes()
    link(path, real)
    directory = {'directory': real.parent, 'ancestor': real.parent.parent,
                 'alias-directory': path.parent}[denied]
    directory.chmod(bits)
    try:
        owed = [o.message for o in execute(root, name, target)]
    finally:
        directory.chmod(0o755)
    assert good.read_bytes() != original_good and path.is_symlink()
    if reason is None:
        assert owed == [] and physical(real) != original
    elif name == 'holographic-open' and bits == 0:
        # Its member enumeration asks whether the store exists; nothing below can be looked up.
        assert owed == [] and physical(real) == original
    else:
        assert owed == [f'other-store-open: {key}: {reason}.'] and physical(real) == original
