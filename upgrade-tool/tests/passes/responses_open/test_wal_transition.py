"""GWB-02: companions take part from the opener's switch to WAL, not only from the initial open.

The reached 1.0.2 response store opener runs the shared WAL setup (v1.0.2 sqlite_support.py:94-101,
397-456) before its first DDL (v1.0.2 gateway/platforms/api_server_response_store.py:63-73). From
that switch SQLite opens ``-wal`` and maps ``-shm`` even beside a rollback-mode main file: a readable
leftover is reused and removed on the last close, a denied one makes the first write fail
("unable to open database file"), so the store gets the failed-opener outcome. A store that stays
in rollback mode keeps its companions exactly as found (test_store_boundaries.py).
"""

import os
import sqlite3
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock

import pytest

from hermes_upgrade import RELEASES
from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Evidence, Migration, Reporter, Step
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import rollback, run
from hermes_upgrade.lib import envfile
from hermes_upgrade.passes import launch, registry
from hermes_upgrade.passes.machine import Machine

KEY = 'response_store.db'
REFUSED = [('damaged', f'other-store-open: {KEY}: stored permissions prevent opening for write.')]
LEFTOVER = b'old shared-memory bytes'
# id -> (companion suffix, bytes, mode); a mode-000 companion is denied to its owner too.
FIXTURES = {
    'readable-empty-wal': ('-wal', b'', 0o600),
    'denied-empty-wal': ('-wal', b'', 0),
    'readable-orphan-shm': ('-shm', LEFTOVER, 0o600),
    'denied-orphan-shm': ('-shm', LEFTOVER, 0),
}
POSIX = pytest.mark.skipif(os.name == 'nt', reason='requires POSIX modes')


def authored_environment(home, target, machine):
    # As test_responses_open.py: the fixture's .env layer is the launch home's environment.
    if not home.is_file('.env'):
        return {}
    return {entry.name: entry.resolved for entry in envfile.bindings(home.read_bytes('.env'), target)
            if entry.resolved is not None}


@pytest.fixture(autouse=True)
def local_wal_home(monkeypatch):
    monkeypatch.setattr(launch, '_authored_env', authored_environment)
    monkeypatch.setattr('hermes_upgrade.passes.responses_open_memory.api_dependency_available',
                        lambda target, home, machine: True, raising=False)
    # A WAL-capable local filesystem and a SQLite build the tagged gate keeps WAL on.
    machine = replace(Machine.current(), mount_type=lambda path: 'ext4', sqlite_version=(3, 54, 1))
    monkeypatch.setattr(Machine, 'current', classmethod(lambda cls: machine))


def started(root, *, journal=None):
    """Stored evidence that the gateway ran with a usable API server key (the reached start)."""
    (root / 'sessions').mkdir(exist_ok=True)
    (root / 'sessions/sessions.json').write_text(
        '{"route":{"session_key":"route","session_id":"s",'
        '"created_at":"2026-01-01T00:00:00","updated_at":"2026-01-01T00:00:00"}}', encoding='utf-8')
    config = 'platforms: {api_server: {enabled: true}}\n'
    if journal:
        config += f'database: {{journal_mode: {journal}}}\n'
    (root / 'config.yaml').write_text(config, encoding='utf-8')
    (root / '.env').write_text('API_SERVER_KEY=synthetic-fixture-only\n', encoding='utf-8')


def execute(root, target='1.0.2'):
    m = registry.migration(RELEASES[RELEASES.index(target) - 1], target)
    (step,) = [s for s in m.steps if s.id == 'responses-open']
    installation = discover(root)
    return tuple((o.kind, o.message) for o in run(
        installation, [Migration(m.source, target, (step,))], reporter=Mock(spec=Reporter),
        evidence=detect(installation)).owed)


def fixture(root, case, *, existing=True):
    suffix, data, bits = FIXTURES[case]
    path = root / KEY
    if existing:
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('CREATE TABLE unrelated(n)')
        path.chmod(0o600)
        assert path.read_bytes()[18:20] == b'\x01\x01'
    side = Path(f'{path}{suffix}')
    side.write_bytes(data)
    side.chmod(bits)
    return path, side


def entry(path):
    # Identity without opening the entry: a mode-000 companion cannot be read by its owner either.
    info = path.lstat()
    return info.st_ino, info.st_mode, info.st_size, info.st_mtime_ns


def tables(path):
    with closing(sqlite3.connect(path.as_uri() + '?immutable=1', uri=True)) as db:
        return {name for (name,) in db.execute("SELECT name FROM sqlite_schema WHERE type='table'")}


def oracle(root, case, *, existing=True):
    """Plain SQLite through the tagged opener sequence on an identical fixture."""
    path, side = fixture(root, case, existing=existing)
    with closing(sqlite3.connect(path)) as db:
        try:
            assert db.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
            db.execute('CREATE TABLE IF NOT EXISTS responses ('
                       'response_id TEXT PRIMARY KEY, data TEXT NOT NULL, accessed_at REAL NOT NULL)')
            db.commit()
            failed = False
        except sqlite3.OperationalError as exc:
            assert 'unable to open database file' in str(exc)
            failed = True
    created = 'responses' in tables(path)
    present = side.exists()
    if present:
        side.chmod(0o600)
    return failed, created, present


@pytest.mark.parametrize('existing', [True, False], ids=['rollback-main', 'absent-main'])
@pytest.mark.parametrize('case', [pytest.param(case, marks=() if bits else POSIX)
                                  for case, (_, _, bits) in FIXTURES.items()])
def test_companions_join_at_the_switch_to_wal(tmp_path, case, existing):
    readable = FIXTURES[case][2] != 0
    # The oracle first: SQLite itself reuses and removes a readable companion, and fails on a
    # denied one, once the opener has switched the store to WAL.
    (tmp_path / 'oracle').mkdir()
    expected = (False, True, False) if readable else (True, False, True)
    assert oracle(tmp_path / 'oracle', case, existing=existing) == expected
    root = tmp_path / 'home'
    root.mkdir()
    started(root)
    path, side = fixture(root, case, existing=existing)
    before = {p: entry(p) for p in (path, side) if p.exists()}
    original = path.read_bytes() if existing else None
    try:
        owed = execute(root)
        if readable:
            assert owed == ()
            assert path.read_bytes()[18:20] == b'\x02\x02'
            assert {'responses', 'conversations', 'response_keys'} <= tables(path)
            # SQLite's last close removes the companion it used; so does the commit.
            assert not side.exists()
            assert not Path(f'{path}-wal').exists() and not Path(f'{path}-shm').exists()
        else:
            # The failed-opener rule: the family is left exactly as found and reported once,
            # never a success because the private stage had no companion.
            assert list(owed) == REFUSED
            assert {p: entry(p) for p in before} == before
            assert path.exists() == existing
            if existing:
                assert path.read_bytes() == original
    finally:
        if side.exists():
            side.chmod(0o600)


@pytest.mark.parametrize('case', ['readable-empty-wal', 'readable-orphan-shm'])
def test_rollback_restores_the_companion_the_switch_removed(tmp_path, case):
    # No POSIX modes needed: runs on every platform.
    started(tmp_path)
    path, side = fixture(tmp_path, case)
    before = {p: (p.read_bytes(), p.lstat().st_ino) for p in (path, side)}
    assert execute(tmp_path) == ()
    assert not side.exists() and path.read_bytes()[18:20] == b'\x02\x02'
    rollback(discover(tmp_path), reporter=Mock(spec=Reporter))
    assert {p: (p.read_bytes(), p.lstat().st_ino) for p in (path, side)} == before


@pytest.mark.parametrize('case', FIXTURES)
@pytest.mark.parametrize('control', ['no-start', 'journal-delete'])
def test_no_switch_keeps_companions_as_found(tmp_path, case, control):
    # Controls: without a reached start, or with the configured rollback journal, the store stays
    # in rollback mode, SQLite never opens -wal/-shm, and the companions are not the opener's.
    if os.name == 'nt' and FIXTURES[case][2] == 0:
        pytest.skip('requires POSIX modes')
    if control == 'journal-delete':
        started(tmp_path, journal='delete')
    path, side = fixture(tmp_path, case)
    before, original = entry(side), path.read_bytes()
    try:
        assert execute(tmp_path) == ()
        assert path.read_bytes() != original
        assert path.read_bytes()[18:20] == b'\x01\x01'
        assert {'responses', 'conversations'} <= tables(path)
        ino, mode, size, mtime = before
        if control == 'journal-delete' and os.name != 'nt':
            # The reached constructor still tightens every present companion (v1.0.2
            # api_server_response_store.py:116-125): same entry, owner-only mode.
            mode = mode & ~0o7777 | 0o600
        assert entry(side) == (ino, mode, size, mtime)
    finally:
        side.chmod(0o600)


@POSIX
def test_engine_refuses_to_publish_a_switch_past_a_denied_companion(tmp_path, monkeypatch):
    # The boundary refuses this member before staging; should a caller not, the engine still never
    # publishes a WAL switch beside a companion SQLite could not open (no silent success).
    from hermes_upgrade.engine.runner import MigrationRolledBackError
    from hermes_upgrade.passes import other_store_boundary

    companions = other_store_boundary._companions
    monkeypatch.setattr(other_store_boundary, '_companions',
                        lambda home, key, switch=False: companions(home, key))
    started(tmp_path)
    path, side = fixture(tmp_path, 'denied-empty-wal')
    before, original = entry(side), path.read_bytes()
    try:
        with pytest.raises(MigrationRolledBackError, match='beside a companion SQLite cannot open'):
            execute(tmp_path)
        assert path.read_bytes() == original and entry(side) == before
    finally:
        side.chmod(0o600)


def test_companion_replaced_before_the_switch_is_published_rolls_back(tmp_path, monkeypatch):
    # The switch's disposition rests on the companion the stage saw; a different entry under the
    # same name before COMMIT_INTENT is not removed in its place.
    from hermes_upgrade.engine import staging
    from hermes_upgrade.engine.runner import MigrationRolledBackError

    started(tmp_path)
    path, side = fixture(tmp_path, 'readable-orphan-shm')
    settle = staging.Overlay.switched_companions

    def replaced(overlay):
        fresh = side.with_name(side.name + '.new')
        fresh.write_bytes(LEFTOVER)
        fresh.replace(side)
        settle(overlay)

    monkeypatch.setattr(staging.Overlay, 'switched_companions', replaced)
    original = path.read_bytes()
    with pytest.raises(MigrationRolledBackError, match='store companion changed during the upgrade'):
        execute(tmp_path)
    assert path.read_bytes() == original and side.read_bytes() == LEFTOVER


def sibling(root):
    """A healthy profile beside the failed member: its own reached start and rollback-mode store."""
    home = root / 'profiles/healthy'
    home.mkdir(parents=True)
    started(home)
    path = home / KEY
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE unrelated(n)')
    path.chmod(0o600)
    return path


def upgraded(path):
    return {'responses', 'conversations', 'response_keys'} <= tables(path)


@POSIX
def test_unreadable_main_is_refused_before_the_switch_is_inspected(tmp_path):
    # GWB-02-ORDER: the switch decision reads the main file's header. A mode-000 main is the
    # member's own failed opener (plain SQLite cannot open it either), refused before that read:
    # reported once, untouched, and a healthy sibling still upgrades.
    started(tmp_path)
    path, side = fixture(tmp_path, 'denied-orphan-shm')
    healthy = sibling(tmp_path)
    original = path.read_bytes()
    path.chmod(0)
    before = {p: entry(p) for p in (path, side)}
    try:
        with pytest.raises(sqlite3.OperationalError, match='unable to open database file'), \
                closing(sqlite3.connect(path)) as db:
            db.execute('PRAGMA journal_mode=WAL')
        owed = execute(tmp_path)
        assert list(owed) == [('damaged', f'other-store-open: {KEY}: stored permissions prevent opening.')]
        assert {p: entry(p) for p in before} == before
    finally:
        path.chmod(0o600)
        side.chmod(0o600)
    assert path.read_bytes() == original
    assert upgraded(healthy)


def directory(root, suffix, *, existing=True):
    path = root / KEY
    if existing:
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('CREATE TABLE unrelated(n)')
        path.chmod(0o600)
    side = Path(f'{path}{suffix}')
    side.mkdir(mode=0o700)
    (side / 'keep.txt').write_bytes(b'keep this fixture')
    return path, side


@pytest.mark.parametrize('existing', [True, False], ids=['rollback-main', 'absent-main'])
@pytest.mark.parametrize('suffix', ['-shm', '-wal', '-journal'])
def test_directory_companion_is_a_failed_opener(tmp_path, suffix, existing):
    # GWB-02-TYPE: SQLite opens a used companion as a file; a directory there (here populated)
    # fails the opener, so the member is refused before staging: main and directory as found,
    # one report, siblings continue. -shm takes part from the switch, -journal always, and a
    # non-regular -wal is present to SQLite's VFS whatever its size.
    started(tmp_path)
    path, side = directory(tmp_path, suffix, existing=existing)
    healthy = sibling(tmp_path)
    original = path.read_bytes() if existing else None
    before = {p: entry(p) for p in (path, side) if p.exists()}
    owed = execute(tmp_path)
    assert list(owed) == [('damaged', f'other-store-open: {KEY}: stored {suffix} is not a regular file.')]
    assert {p: entry(p) for p in before} == before
    assert path.exists() == existing and (not existing or path.read_bytes() == original)
    assert (side / 'keep.txt').read_bytes() == b'keep this fixture'
    assert upgraded(healthy)


def test_unused_directory_companion_is_left_as_found(tmp_path):
    # Control: without a reached start the store stays in rollback mode and SQLite never opens
    # -shm, so a directory there decides nothing and is not the opener's to remove.
    path, side = directory(tmp_path, '-shm')
    before = entry(side)
    assert execute(tmp_path) == ()
    assert path.read_bytes()[18:20] == b'\x01\x01' and {'responses', 'conversations'} <= tables(path)
    assert entry(side) == before and (side / 'keep.txt').read_bytes() == b'keep this fixture'


def test_engine_never_schedules_deletion_of_a_non_file_companion(tmp_path, monkeypatch):
    # The boundary refuses this member before staging; should a caller not, the engine's
    # companion removal rejects the directory instead of deleting it with its content.
    from hermes_upgrade.engine.runner import MigrationRolledBackError
    from hermes_upgrade.passes import other_store_boundary

    companions = other_store_boundary._companions
    monkeypatch.setattr(other_store_boundary, '_companions',
                        lambda home, key, switch=False: companions(home, key))
    monkeypatch.setattr(other_store_boundary, '_not_file', lambda *args: None)  # nor in a later round
    started(tmp_path)
    path, side = directory(tmp_path, '-shm')
    before, original = entry(side), path.read_bytes()
    with pytest.raises(MigrationRolledBackError, match='beside a companion that is not a regular file'):
        execute(tmp_path)
    assert path.read_bytes() == original and entry(side) == before
    assert (side / 'keep.txt').read_bytes() == b'keep this fixture'


LINKED = {'empty': b'', 'bytes': b'x' * 600, 'dangling': None, 'loop': None}


def linked(root, suffix, target, *, existing=True, journal='delete'):
    """A store whose companion is a symlink; the entry it names (if any) lies in the same home."""
    path = root / KEY
    if existing:
        with closing(sqlite3.connect(path)) as db, db:
            db.execute(f'PRAGMA journal_mode={journal}')
            db.execute('CREATE TABLE unrelated(n)')
        path.chmod(0o600)
    side, data = Path(f'{path}{suffix}'), root / 'link-target'
    if LINKED[target] is not None:
        data.write_bytes(LINKED[target])
        data.chmod(0o600)
    try:
        side.symlink_to(side.name if target == 'loop' else data.name)
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')
    return path, side


def family(path, side):
    data = path.with_name('link-target')
    return {p: (entry(p), side.readlink() if p == side else p.read_bytes())
            for p in (path, side, data) if p.exists(follow_symlinks=False)}


def sqlite_opener(path):
    """Whether plain SQLite completes the tagged opener sequence (switch to WAL, then DDL)."""
    with closing(sqlite3.connect(path)) as db:
        try:
            db.execute('PRAGMA journal_mode=WAL').fetchone()
            db.execute('CREATE TABLE IF NOT EXISTS responses(n)')
        except sqlite3.OperationalError as exc:
            assert 'unable to open database file' in str(exc)
            return False
    return True


def refused_link(suffix):
    return [('damaged', f'other-store-open: {KEY}: stored {suffix} is not a regular file.')]


def linked_fault(name, where, state):
    """The report of the rule for a database reached through a link (engine.home.linked_fault)."""
    outcome = ('it can hold changes that are not in the database, so nothing was changed' if os.name != 'nt'
               else 'the database may not be closed cleanly, so nothing was changed. Close Hermes, then open '
               'and close the database once or replace the link with the database itself, and run the '
               'upgrade again')
    return [('damaged', f'other-store-open: {KEY}: the database is reached through a link, and {name} '
             f'beside {where} {state}; {outcome}.')]


@pytest.mark.parametrize('existing', [True, False], ids=['rollback-main', 'absent-main'])
@pytest.mark.parametrize('target', LINKED)
@pytest.mark.parametrize('suffix', ['-shm', '-wal', '-journal'])
def test_symlinked_companion_is_a_failed_opener(tmp_path, suffix, target, existing):
    # GWB-02-TYPE-LINK: SQLite opens a used companion with O_NOFOLLOW, so a link there fails the
    # opener whatever it names. The member is refused before staging: main, link and the file it
    # names as found, one report, siblings continue.
    root = tmp_path / 'home'
    root.mkdir()
    started(root)
    path, side = linked(root, suffix, target, existing=existing)
    if os.name != 'nt':
        (tmp_path / 'oracle').mkdir()
        control, link = linked(tmp_path / 'oracle', suffix, target, existing=existing)
        # The one exception: beside an empty main SQLite unlinks a nonempty -wal/-journal as the
        # remnant of a deleted store. The upgrade does not remove a user's link; it reports it.
        remnant = not existing and target == 'bytes' and suffix != '-shm'
        assert sqlite_opener(control) is remnant
        assert link.is_symlink() is not remnant
    healthy = sibling(root)
    before = family(path, side)
    assert list(execute(root)) == refused_link(suffix)
    assert family(path, side) == before
    assert path.exists() == existing
    assert upgraded(healthy)


@pytest.mark.parametrize('target', LINKED)
@pytest.mark.parametrize('suffix', ['-shm', '-wal', '-journal'])
def test_symlinked_companion_of_a_wal_store_is_a_failed_opener(tmp_path, suffix, target):
    # A WAL-mode store uses its companions from the first read: refused before the reader copies.
    started(tmp_path)
    path, side = linked(tmp_path, suffix, target, journal='wal')
    healthy = sibling(tmp_path)
    before = family(path, side)
    assert list(execute(tmp_path)) == refused_link(suffix)
    assert family(path, side) == before
    assert upgraded(healthy)


@pytest.mark.parametrize('target', ['empty', 'dangling', 'loop'])
@pytest.mark.parametrize('suffix', ['-shm', '-wal'])
@pytest.mark.parametrize('control', ['no-start', 'journal-delete'])
def test_unused_symlinked_companion_is_left_as_found(tmp_path, suffix, target, control):
    # Control: without a reached start, or with the configured rollback journal, the store stays in
    # rollback mode. SQLite never opens -shm, and its VFS reports a -wal link to an empty or missing
    # file as absent; the constructor's chmod skips a link that leads nowhere (v1.0.2
    # api_server_response_store.py:116-125).
    if control == 'journal-delete':
        started(tmp_path, journal='delete')
    path, side = linked(tmp_path, suffix, target)
    before = family(path, side)
    assert execute(tmp_path) == ()
    assert path.read_bytes()[18:20] == b'\x01\x01' and {'responses', 'conversations'} <= tables(path)
    after = family(path, side)
    assert {p: v for p, v in after.items() if p != path} == {p: v for p, v in before.items() if p != path}


@pytest.mark.parametrize('suffix', ['-wal', '-shm', '-journal'])
@pytest.mark.parametrize('start', [True, False], ids=['switch', 'no-switch'])
def test_entries_beside_the_link_of_a_linked_main(tmp_path, start, suffix):
    # Which side SQLite uses depends on its VFS, so a -wal or -journal beside the link that is not a
    # clean file refuses the store on every platform. A -shm holds no data: it is left in place, but
    # on Windows any companion of a linked database refuses.
    if start:
        started(tmp_path)
    real = tmp_path / 'real.db'
    with closing(sqlite3.connect(real)) as db, db:
        db.execute('CREATE TABLE unrelated(n)')
    real.chmod(0o600)
    path = tmp_path / KEY
    side = Path(f'{path}{suffix}')
    (tmp_path / 'other').write_bytes(b'x' * 600)
    try:
        path.symlink_to('real.db')
        side.symlink_to('other')
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')
    original, before = real.read_bytes(), [entry(p) for p in (path, side, real, tmp_path / 'other')]
    owed = list(execute(tmp_path))
    if suffix == '-shm' and os.name != 'nt':
        assert owed == [] and {'responses', 'conversations'} <= tables(real)
        assert path.is_symlink() and side.is_symlink()
    else:
        assert owed == linked_fault(side.name, 'the link', 'is not a regular file')
        assert real.read_bytes() == original
        assert [entry(p) for p in (path, side, real, tmp_path / 'other')] == before


def test_symlinked_companion_beside_the_file_a_linked_main_names(tmp_path):
    started(tmp_path)
    path, side = linked(tmp_path, '-journal', 'empty')
    real, journal = tmp_path / 'real.db', tmp_path / 'real.db-journal'
    path.rename(real)
    side.rename(journal)
    path.symlink_to(real.name)
    healthy = sibling(tmp_path)
    before = family(real, journal)
    assert list(execute(tmp_path)) == (
        refused_link('-journal') if os.name != 'nt'
        else linked_fault('real.db-journal', 'the database it names', 'is not a regular file'))
    assert family(real, journal) == before and path.is_symlink()
    assert upgraded(healthy)


@pytest.mark.parametrize(('suffix', 'journal'), [('-journal', 'delete'), ('-journal', 'wal'),
                                                 ('-wal', 'wal'), ('-shm', 'wal')])
@pytest.mark.parametrize('target', LINKED)
def test_engine_never_copies_or_removes_a_symlinked_companion(tmp_path, suffix, journal, target):
    # The boundary refuses this member before staging; a caller without it gets a failed stage,
    # never a stage recovered through the link and a commit that removes the link.
    from hermes_upgrade.engine.runner import MigrationRolledBackError

    path, side = linked(tmp_path, suffix, target, journal=journal)
    before = family(path, side)

    def upgrade(ctx):
        ctx.home.store(KEY).execute('CREATE TABLE added(n)')

    step = Step('open', 'open', 'root', lambda ctx: True, upgrade)
    with pytest.raises(MigrationRolledBackError, match='store companion is not a regular file'):
        run(discover(tmp_path), [Migration('1.0.1', '1.0.2', (step,))], reporter=Mock(spec=Reporter),
            evidence=Mock(spec=Evidence))
    assert family(path, side) == before


# GWB-02-TYPE-LINK-EXTERNAL. The last target whose opener takes a response store outside the home.
EXTERNAL_TARGET = '0.22.0'
ENTRIES = {'absent': None, 'regular': None, 'directory': None, 'link-empty': 'empty', 'link-bytes': 'bytes',
           'link-dangling': 'dangling', 'link-loop': 'loop'}


def outside(base, spelling, suffix, kind, *, main='delete'):
    """``base/home`` whose store path is a link; the database and its companion lie elsewhere.

    ``main``: the journal mode of the database, or ``None`` when the link dangles.
    Returns (alias, real, companion).
    """
    root = base / 'home'
    storage = root / 'profiles/other' if spelling == 'other-home' else base / 'storage'
    storage.mkdir(parents=True)
    entry_kind = ENTRIES[kind]
    path, side = linked(storage, suffix, entry_kind or 'empty', existing=main is not None,
                        journal=main or 'delete')
    if entry_kind is None:
        side.unlink()
        (storage / 'link-target').unlink()
    if kind == 'regular':
        side.write_bytes(LEFTOVER if suffix == '-shm' else b'')
        side.chmod(0o600)
    elif kind == 'directory':
        side.mkdir(mode=0o700)
        (side / 'keep.txt').write_bytes(b'keep this fixture')
    real = path.with_name('real.db')
    if main is not None:
        path.rename(real)
    renamed = Path(f'{real}{suffix}')
    if side.exists(follow_symlinks=False):
        side.rename(renamed)
        if kind == 'link-loop':
            renamed.unlink()
            renamed.symlink_to(renamed.name)
    alias, target = root / KEY, real
    if spelling == 'relative':
        target = Path(os.path.relpath(real, root))
    elif spelling == 'chain':
        # absolute -> relative -> the database, each in another directory
        (base / 'middle').mkdir()
        (base / 'middle/hop.db').symlink_to(Path('..') / 'storage' / 'last.db')
        (storage / 'last.db').symlink_to(real.name)
        target = base / 'middle/hop.db'
    alias.symlink_to(target)
    return alias, real, renamed


def opens(path):
    """Whether plain SQLite completes the tagged opener sequence, whatever error it fails with."""
    try:
        with closing(sqlite3.connect(path)) as db:
            db.execute('PRAGMA journal_mode=WAL').fetchone()
            db.execute('CREATE TABLE IF NOT EXISTS responses(n)')
    except sqlite3.OperationalError:
        return False
    return True


def snapshot(base):
    """Every entry below a directory: identity, mode, size, times, link text or bytes."""
    return {p: (entry(p), p.readlink() if p.is_symlink() else p.read_bytes() if p.is_file() else None)
            for p in sorted(base.rglob('*'))}


def outside_home(tmp_path, *args, **options):
    (tmp_path / 'home').mkdir()
    started(tmp_path / 'home')
    alias, real, side = outside(tmp_path, *args, **options)
    return tmp_path / 'home', alias, real, side


@pytest.mark.parametrize('main', ['delete', 'wal', None], ids=['rollback-main', 'wal-main', 'dangling-main'])
@pytest.mark.parametrize('kind', ENTRIES)
@pytest.mark.parametrize('suffix', ['-shm', '-wal', '-journal'])
@pytest.mark.parametrize('spelling', ['direct', 'relative', 'chain', 'other-home'])
def test_companions_of_a_main_linked_out_of_the_home(tmp_path, spelling, suffix, kind, main):
    # SQLite resolves the main link (each hop, relative to its own directory) and pairs the database
    # it opens with the entries beside it. The boundary classifies those same entries, so a
    # non-file one refuses this member before staging and never rolls the pair back.
    probe = tmp_path / 'probe'
    probe.mkdir()
    try:
        (probe / 'link').symlink_to('x')
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')
    root, alias, real, side = outside_home(tmp_path, spelling, suffix, kind, main=main)
    healthy = sibling(root)
    used = kind not in ('absent', 'regular')
    if os.name != 'nt':
        (tmp_path / 'oracle').mkdir()
        (tmp_path / 'oracle/home').mkdir()
        control, control_real, control_side = outside(tmp_path / 'oracle', spelling, suffix, kind, main=main)
        # The tool's own rule: SQLite would unlink a remnant beside an absent main, or ignore a
        # -journal link to nothing beside a WAL-mode main; the tool reports the user's link.
        stricter = (main is None and kind == 'link-bytes' and suffix != '-shm') or (
            main == 'wal' and suffix == '-journal' and kind in ('link-empty', 'link-dangling', 'link-loop'))
        opened = opens(control)
        assert opened is (not used or stricter)
        assert control_real.exists() or not opened
    before, link = snapshot(real.parent), alias.readlink()
    owed = list(execute(root, EXTERNAL_TARGET))
    assert alias.is_symlink() and alias.readlink() == link
    assert 'responses' in tables(healthy)
    if used or (os.name == 'nt' and kind == 'regular'):
        # On Windows any companion, on either side, refuses a linked database.
        assert owed == (refused_link(suffix) if os.name != 'nt' else linked_fault(
            f'real.db{suffix}', 'the database it names',
            'is not a regular file' if used else 'is not empty' if suffix == '-shm' else 'exists'))
        assert {p: v for p, v in snapshot(real.parent).items() if '.hermes-upgrade-' not in str(p)} == before
    else:
        assert owed == []
        assert 'responses' in tables(real) and real.read_bytes()[18:20] == b'\x02\x02'
        if os.name != 'nt' and (main, suffix) != ('wal', '-journal'):
            # (The stage recovers from a regular -journal in any mode and the commit removes it;
            # SQLite leaves an empty one beside a WAL-mode main.)
            assert side.exists() == control_side.exists()


@pytest.mark.parametrize('where', ['inside', 'outside'])
@pytest.mark.parametrize(('shape', 'reason'), [
    ('loop', 'stored link does not lead to a file'),
    ('missing-directory', 'stored link names a file in a missing directory'),
    ('below-file', 'stored link names a file in a missing directory'),
    ('directory', 'stored main is not a regular file'),
])
@pytest.mark.parametrize('target', [EXTERNAL_TARGET, '1.0.2'])
def test_main_link_sqlite_cannot_open_is_a_failed_opener(tmp_path, target, shape, reason, where):
    root = tmp_path / 'home'
    root.mkdir()
    started(root)
    storage = root / 'storage' if where == 'inside' else tmp_path / 'storage'
    storage.mkdir()
    (storage / 'file').write_bytes(b'x')
    alias = root / KEY
    try:
        alias.symlink_to({'loop': alias, 'missing-directory': storage / 'none/real.db',
                          'below-file': storage / 'file/real.db', 'directory': storage}[shape])
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')
    if os.name != 'nt':
        assert not opens(alias)
    healthy = sibling(root)
    before, link = snapshot(storage), alias.readlink()
    assert list(execute(root, target)) == [('damaged', f'other-store-open: {KEY}: {reason}.')]
    assert snapshot(storage) == before and alias.readlink() == link
    assert 'responses' in tables(healthy)


def test_boundary_and_stage_share_the_companion_derivation(tmp_path, monkeypatch):
    # One function names the companions for the view (the boundary's questions), the read-only
    # probe and the stage: a different derivation reaches all of them. The entries beside the link
    # are only examined for the both-sides rule, never staged.
    from hermes_upgrade.engine import home as engine_home
    from hermes_upgrade.engine import staging

    assert staging.companion is engine_home.companion
    root, alias, real, _ = outside_home(tmp_path, 'direct', '-journal', 'absent')
    seen = []
    derive = engine_home.companion

    def recorded(main, suffix):
        seen.append(main)
        return derive(main, suffix)

    monkeypatch.setattr(engine_home, 'companion', recorded)
    monkeypatch.setattr(staging, 'companion', recorded)
    assert execute(root, EXTERNAL_TARGET) == ()
    assert real.resolve() in seen and alias in seen


# GWB-WIN-ALIAS-WAL: committed frames in the -wal of a database reached through a link.
ROWS = [(n,) for n in range(50)]


def measure(path):
    with closing(sqlite3.connect(path)) as db:
        return (db.execute('PRAGMA integrity_check').fetchall(),
                db.execute('SELECT n FROM witness ORDER BY n').fetchall())


def recovered(base, main, wal):
    """What SQLite recovers from the two files as one family, without touching them."""
    copy = base / 'recovered.db'
    copy.write_bytes(main.read_bytes())
    Path(f'{copy}-wal').write_bytes(wal.read_bytes())
    return measure(copy)


@pytest.mark.parametrize('target', [EXTERNAL_TARGET, '1.0.2'])
@pytest.mark.parametrize('where', ['inside', 'outside'])
@pytest.mark.parametrize('frames', ['none', 'sqlite', 'link'])
def test_committed_frames_of_a_linked_main_survive(tmp_path, frames, where, target):
    # ``sqlite``: the 50 committed rows are wherever this platform's SQLite puts them when it opens
    # the link (beside the database on POSIX, beside the link on Windows). ``link``: beside the link
    # on every platform. Whatever the outcome, the rows are recoverable and the store opens.
    if where == 'outside' and target != EXTERNAL_TARGET:
        pytest.skip('a response store outside the home has no known owner at this target')
    root = tmp_path / 'home'
    root.mkdir()
    started(root)
    # From 1.0.x only a database directly in the home has a known owner.
    storage = root if target != EXTERNAL_TARGET else (root if where == 'inside' else tmp_path) / 'storage'
    storage.mkdir(exist_ok=True)
    real, alias = storage / 'real.db', root / KEY
    with closing(sqlite3.connect(real)) as db, db:
        assert db.execute('PRAGMA journal_mode=WAL').fetchone() == ('wal',)
        db.execute('CREATE TABLE witness(n PRIMARY KEY)')
    try:
        alias.symlink_to(real)
    except (OSError, NotImplementedError):
        pytest.skip('requires symlinks')
    beside_link, beside_main = Path(f'{alias}-wal'), Path(f'{real}-wal')
    wal = None
    if frames != 'none':
        with closing(sqlite3.connect(alias)) as db:
            db.execute('PRAGMA wal_autocheckpoint=0')
            db.executemany('INSERT INTO witness VALUES (?)', ROWS)
            db.commit()
            wal = beside_link if beside_link.exists() else beside_main
            assert (wal == beside_link) == (os.name == 'nt')  # the platform difference as observed
            family = real.read_bytes(), wal.read_bytes()
        # A stopped store whose frames are not checkpointed yet.
        real.write_bytes(family[0])
        wal = beside_link if frames == 'link' else wal
        wal.write_bytes(family[1])
        real.chmod(0o600)
        assert recovered(tmp_path, real, wal) == ([('ok',)], ROWS)
    healthy = sibling(root)
    before, link = {p: entry(p) for p in (alias, real, wal) if p}, alias.readlink()
    original = real.read_bytes()
    owed = list(execute(root, target))
    assert 'responses' in tables(healthy) and alias.is_symlink() and alias.readlink() == link
    if wal == beside_link:
        assert owed == linked_fault(f'{KEY}-wal', 'the link', 'is not empty')
        assert {p: entry(p) for p in before} == before
        assert (real.read_bytes(), wal.read_bytes()) == (original, family[1])
        assert recovered(tmp_path, real, wal) == ([('ok',)], ROWS)
    else:
        assert owed == [] and 'responses' in tables(real) and not (wal and wal.exists())
    seen = ROWS if frames == 'sqlite' or (frames == 'link' and os.name == 'nt') else []
    assert measure(alias) == ([('ok',)], seen)
