"""Behaviour contracts from engine review 14b (rulings R14b-1..R14b-16)."""

import sqlite3
import time
from contextlib import closing

import pytest
from driver import Reporter, rolled_back
from test_family_regression import family, migrate, rows, seed

from hermes_upgrade.engine.api import Migration, Step, StoreFamilyError, UpgradeError, VerificationError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run

DENIED = r'too many attached databases|not authorized|authorization denied'


def plain_store(root, name='x.db'):
    with closing(sqlite3.connect(root / name, autocommit=True)) as db:
        db.executescript('CREATE TABLE t(x); INSERT INTO t VALUES (1)')
    return root / name


def snapshot(root):
    return {p.relative_to(root).as_posix(): (p.read_bytes() if p.is_file() else None, p.lstat().st_ino)
            for p in sorted(root.rglob('*')) if '.upgrade' not in p.parts}


# R14b-1: no connection handed to a step can reach another file.

@pytest.mark.parametrize('source', ['before', 'reader', 'writer'])
@pytest.mark.parametrize('statement', ['attach', 'vacuum'])
def test_step_connections_cannot_attach_or_vacuum_into(tmp_path, source, statement):
    plain_store(tmp_path, 's.db')
    plain_store(tmp_path, 'other.db')
    before = snapshot(tmp_path)
    errors = []

    def step(c):
        conn = {'before': lambda: c.home.before().store_reader('s.db'),
                'reader': lambda: c.home.store_reader('s.db'),
                'writer': lambda: c.home.store('s.db')}[source]()
        sql = (f"ATTACH 'file:{tmp_path / 'other.db'}?mode=rw' AS o" if statement == 'attach'
               else f"VACUUM INTO '{tmp_path / 'escaped.db'}'")
        with pytest.raises(sqlite3.DatabaseError, match=DENIED) as caught:
            conn.execute(sql)
        errors.append(caught.value)

    migrate(tmp_path, step)
    assert errors
    assert not (tmp_path / 'escaped.db').exists()
    after = snapshot(tmp_path)
    assert after['other.db'] == before['other.db']


def test_store_writer_keeps_vacuum_and_the_guard_survives_a_step_authorizer(tmp_path):
    plain_store(tmp_path, 's.db')
    plain_store(tmp_path, 'other.db')
    before = (tmp_path / 'other.db').read_bytes()

    def step(c):
        db = c.home.store('s.db')
        db.execute('DELETE FROM t')
        db.execute('VACUUM')  # plain VACUUM uses SQLite's own unnamed temporary attachment
        db.set_authorizer(lambda *args: sqlite3.SQLITE_OK)
        with pytest.raises(sqlite3.DatabaseError, match='not authorized'):
            db.execute(f"ATTACH '{tmp_path / 'other.db'}' AS o")
        db.set_authorizer(None)
        with pytest.raises(sqlite3.DatabaseError, match=r'not authorized|authorization denied'):
            db.execute(f"VACUUM INTO '{tmp_path / 'escaped.db'}'")

    migrate(tmp_path, step)
    assert (tmp_path / 'other.db').read_bytes() == before
    assert not (tmp_path / 'escaped.db').exists()
    with closing(sqlite3.connect(tmp_path / 's.db')) as db:
        assert rows(db) == []


# R14b-2: a view kept past its pair cannot open new SQLite resources.

def test_kept_before_view_refuses_readers_in_the_next_pair(tmp_path):
    seed(tmp_path)
    kept = []

    def first(c):
        kept.append(c.home.before())
        c.home.write_bytes('marker', b'1')

    def second(c):
        with pytest.raises(UpgradeError, match='after its release pair ended'):
            kept[0].store_reader('db')
        with pytest.raises(UpgradeError, match='after its release pair ended'):
            kept[0].before()
        c.home.write_bytes('marker', b'2')

    pairs = (Migration('a', 'b', (Step('one', 'one', 'root', lambda c: True, first),)),
             Migration('b', 'c', (Step('two', 'two', 'root', lambda c: True, second),)))
    run(discover(tmp_path), pairs, reporter=Reporter(), evidence=None)
    assert (tmp_path / 'marker').read_bytes() == b'2'
    assert not list((tmp_path / '.upgrade').rglob('hermes-upgrade-probe-*'))


# R14b-3: the verbatim exemption follows its source.

def test_copy_of_a_discarded_invalid_document_is_parse_checked(tmp_path):
    def step(c):
        c.home.write_bytes('a.json', b'{not json')
        c.home.copy('a.json', 'b.json')
        c.home.discard('a.json')

    with rolled_back(VerificationError):
        migrate(tmp_path, step)
    assert not (tmp_path / 'b.json').exists()


def test_verbatim_copy_of_a_malformed_original_still_publishes(tmp_path):
    (tmp_path / 'a.json').write_bytes(b'{user data, not json')
    migrate(tmp_path, lambda c: c.home.copy('a.json', 'b.json'))
    assert (tmp_path / 'b.json').read_bytes() == b'{user data, not json'


# EF3: the exemption covers the revision copied, not whatever the source stage holds later.

@pytest.mark.parametrize('edit', ['rewrite', 'in-place'])
def test_copy_of_a_stage_edited_after_the_copy_is_parse_checked(tmp_path, edit):
    def step(c):
        c.home.write_bytes('src.json', b'{')
        c.home.copy('src.json', 'out.json')
        if edit == 'rewrite':
            c.home.write_bytes('src.json', b'{}')
        else:
            c.home.writable('src.json').write_bytes(b'{}')  # same stage, edited in place

    with rolled_back(VerificationError):
        migrate(tmp_path, step)
    assert not (tmp_path / 'out.json').exists() and not (tmp_path / 'src.json').exists()


@pytest.mark.parametrize('again', [False, True])
def test_copy_of_an_unchanged_or_identically_rewritten_stage_publishes(tmp_path, again):
    def step(c):
        c.home.write_bytes('src.json', b'{"a": 1}')
        c.home.copy('src.json', 'out.json')
        if again:
            c.home.write_bytes('src.json', b'{"a": 1}')  # the same revision: still verified with the source

    migrate(tmp_path, step)
    assert (tmp_path / 'out.json').read_bytes() == b'{"a": 1}'


def test_copy_chain_from_a_malformed_original_still_publishes(tmp_path):
    (tmp_path / 'a.json').write_bytes(b'{user data, not json')

    def step(c):
        c.home.copy('a.json', 'b.json')
        c.home.copy('b.json', 'c.json')  # a stage holding the original's unchanged bytes

    migrate(tmp_path, step)
    assert (tmp_path / 'c.json').read_bytes() == b'{user data, not json'


# R14b-4: a directory created by the pair does not make the edits below it dependent.

def test_discard_below_a_created_directory_keeps_the_directory(tmp_path):
    def step(c):
        c.home.mkdir('dnew')
        c.home.write_bytes('dnew/f', b'f')
        c.home.write_bytes('dnew/g', b'g')
        c.home.discard('dnew/f')

    migrate(tmp_path, step)
    assert sorted(p.name for p in (tmp_path / 'dnew').iterdir()) == ['g']


# R14b-5..8: fail_pair causes.

def test_fail_pair_none_raises_and_rolls_back(tmp_path):
    seen = []

    def step(c):
        c.home.write_bytes('never', b'x')
        with pytest.raises(TypeError):
            c.fail_pair(None)
        seen.append(True)

    with pytest.raises(MigrationRolledBackError, match='invalid fail_pair cause: None'):
        migrate(tmp_path, step)
    assert seen and not (tmp_path / 'never').exists()


def test_first_cause_wins_when_the_step_raises_afterwards(tmp_path):
    def step(c):
        c.fail_pair('latched first')
        raise RuntimeError('raised second')

    with pytest.raises(MigrationRolledBackError, match='rolled back: latched first') as caught:
        migrate(tmp_path, step)
    assert 'raised second' in caught.value.cause.__notes__


@pytest.mark.parametrize('cause', [ValueError(), KeyboardInterrupt(), ''])
def test_user_visible_reason_is_never_empty(tmp_path, cause):
    with pytest.raises(MigrationRolledBackError) as caught:
        migrate(tmp_path, lambda c: c.fail_pair(cause))
    assert not str(caught.value).endswith('rolled back: ')


def test_same_cause_twice_adds_no_note(tmp_path):
    cause = ValueError('same')

    def step(c):
        c.fail_pair(cause)
        c.fail_pair(cause)

    with pytest.raises(MigrationRolledBackError):
        migrate(tmp_path, step)
    assert getattr(cause, '__notes__', []) == []


# R14b-10..15: companion names.

@pytest.mark.parametrize('suffix', ['-journal', '-wal'])
@pytest.mark.parametrize('entry', ['create', 'write', 'mkdir', 'copy', 'move'])
def test_no_entry_point_creates_a_directory_named_like_a_companion(tmp_path, suffix, entry):
    plain_store(tmp_path)
    (tmp_path / 'src').write_bytes(b'src')
    target = f'x.db{suffix}/child'
    before = snapshot(tmp_path)

    def step(c):
        with pytest.raises(StoreFamilyError):
            {'create': lambda: c.home.create(target),
             'write': lambda: c.home.write_bytes(target, b'junk'),
             'mkdir': lambda: c.home.mkdir(target),
             'copy': lambda: c.home.copy('src', target),
             'move': lambda: c.home.move('src', target)}[entry]()

    migrate(tmp_path, step)
    assert snapshot(tmp_path) == before


@pytest.mark.parametrize('call', ['store', 'copy_store'])
@pytest.mark.parametrize('suffix', ['-wal', '-journal', '-WAL'])
def test_store_entry_points_refuse_a_companion_name(tmp_path, call, suffix):
    plain_store(tmp_path)
    plain_store(tmp_path, 'other.db')

    def step(c):
        with pytest.raises(StoreFamilyError):
            if call == 'store':
                c.home.store('x.db' + suffix)
            else:
                c.home.copy_store('other.db', 'x.db' + suffix)

    migrate(tmp_path, step)
    assert not (tmp_path / ('x.db' + suffix)).exists()


def test_main_written_as_plain_file_beside_live_wal_is_refused(tmp_path):
    p = seed(tmp_path)
    before = family(p)
    replacement = plain_store(tmp_path, 'new.db').read_bytes()

    def step(c):
        with pytest.raises(StoreFamilyError, match='use store'):
            c.home.write_bytes('db', replacement)

    migrate(tmp_path, step)
    assert family(p) == before


def test_main_changed_through_writable_beside_live_wal_rolls_back(tmp_path):
    p = seed(tmp_path)
    before = family(p)

    def step(c):
        c.home.writable('db').write_bytes(b'SQLite format 3\0' + b'\0' * 100)

    with rolled_back(StoreFamilyError, match='plain file'):
        migrate(tmp_path, step)
    assert family(p) == before


def test_main_read_through_writable_beside_live_wal_publishes_nothing(tmp_path):
    p = seed(tmp_path)
    before = family(p)
    migrate(tmp_path, lambda c: c.home.writable('db').read_bytes())
    assert family(p) == before
    with closing(sqlite3.connect(p)) as db:
        assert rows(db) == [(1,), (2,)]


@pytest.mark.parametrize('slot', ['-shm', '-journal'])
def test_raw_move_keeps_each_member_in_its_own_slot(tmp_path, slot):
    p = seed(tmp_path)
    before = family(p)

    def step(c):
        with pytest.raises(StoreFamilyError, match='own suffix'):
            c.home.move_store_raw('db', 'db2', companions={'-wal': 'db2' + slot, '-shm': None})

    migrate(tmp_path, step)
    assert family(p) == before


def test_companion_mode_cannot_drop_owner_access(tmp_path):
    p = seed(tmp_path)

    def step(c):
        with pytest.raises(StoreFamilyError, match='readable and writable'):
            c.home.chmod('db-shm', 0o000)
        c.home.chmod('db-shm', 0o600)

    migrate(tmp_path, step)
    with closing(sqlite3.connect(p)) as db:
        assert rows(db) == [(1,), (2,)]


# R14b-16: closed and busy store connections at stage close.

def test_store_connection_closed_by_the_step_still_publishes(tmp_path):
    plain_store(tmp_path)

    def step(c):
        with closing(c.home.store('x.db')) as db:
            db.execute('INSERT INTO t VALUES (9)')

    migrate(tmp_path, step)
    with closing(sqlite3.connect(tmp_path / 'x.db')) as db:
        assert rows(db) == [(1,), (9,)]


def test_busy_family_at_stage_close_is_reported_without_waiting(tmp_path):
    plain_store(tmp_path)
    held = []

    def step(c):
        db = c.home.store('x.db')
        db.execute('PRAGMA journal_mode=WAL').close()
        db.execute('INSERT INTO t VALUES (2)')
        path = db.execute('PRAGMA database_list').fetchone()[2]
        foreign = sqlite3.connect(path, autocommit=False)
        foreign.execute('SELECT * FROM t').fetchall()  # an open read transaction
        held.append(foreign)

    started = time.monotonic()
    try:
        with rolled_back(StoreFamilyError):
            migrate(tmp_path, step)
    finally:
        for conn in held:
            conn.close()
    assert time.monotonic() - started < 4
    with closing(sqlite3.connect(tmp_path / 'x.db')) as db:
        assert rows(db) == [(1,)]
