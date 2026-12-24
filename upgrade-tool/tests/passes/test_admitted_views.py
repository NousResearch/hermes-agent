"""Which views a binding's callbacks get: selection is read-only, writes go to declared stores only."""

import sqlite3
import sys
from contextlib import closing, contextmanager, suppress
from dataclasses import replace
from unittest.mock import Mock

import pytest

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Migration, Reporter, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes.api import Binding, Group, MachineMembers, Member, Pass, Registry, Slot, Variant
from hermes_upgrade.passes.machine import Machine

SOURCE, TARGET = '0.20.0', '0.20.1'
FIRST, SECOND = 'first.db', 'second.db'
ROW = ('N', 'toy', TARGET, TARGET, '(a)', 'Text.')


@contextmanager
def opened(ctx, member, write, machine):
    yield (member.home.store(member.key) if write else member.home.store_reader(member.key)), None


def pending(db, state):
    return not db.execute('SELECT 1 FROM events').fetchone()


def insert(db, state):
    db.execute("INSERT INTO events VALUES ('done')")


def upgrade(root, binding, action=insert, needs=pending, *, before_run=lambda: None, **catalogue):
    registry = Registry(
        {TARGET: {'toy': (Slot('write', None, TARGET),)}},
        {'toy': Pass('toy', 'each-home', 'sqlite connection', 'family', '*')},
        {'toy': replace(binding, groups={TARGET: (Group('write', 'write', 'autocommit', 'toy'),)})},
        (Variant('write', TARGET, needs, run=action),), **catalogue,
    )
    migration = Migration(SOURCE, TARGET, registry.steps(TARGET))
    before_run()
    install = discover(root)
    return run(install, [migration], reporter=Mock(spec=Reporter), evidence=detect(install)).owed


def events(path):
    with closing(sqlite3.connect(path)) as db:
        return db.execute('SELECT name FROM events').fetchall()


@pytest.fixture
def root(tmp_path):
    for name in (FIRST, SECOND):
        with closing(sqlite3.connect(tmp_path / name)) as db, db:
            db.execute('CREATE TABLE events(name)')
    return tmp_path


@pytest.mark.parametrize('swallow', [False, True])
@pytest.mark.parametrize('with_machine', [False, True])
def test_a_write_from_member_selection_fails_the_pair(root, swallow, with_machine):
    def select(ctx, *machine):
        with suppress(*(UpgradeError,) * swallow):
            ctx.home.write_text('leak', 'x')
        yield Member(ctx.home, FIRST)

    before = (root / FIRST).read_bytes()
    with pytest.raises(MigrationRolledBackError, match='Member selection is read-only'):
        upgrade(root, Binding(opened, members=MachineMembers(select) if with_machine else select))
    assert not (root / 'leak').exists() and (root / FIRST).read_bytes() == before


@pytest.mark.parametrize('swallow', [False, True])
def test_a_write_from_the_member_selection_of_apply_fails_the_pair(root, swallow):
    attempts = []

    def select(ctx):
        frame, names = sys._getframe(), set()
        while frame is not None:
            names.add(frame.f_code.co_name)
            frame = frame.f_back
        if 'apply' in names:
            attempts.append(True)
            with suppress(*(UpgradeError,) * swallow):
                ctx.home.write_text('leak', 'x')
        yield Member(ctx.home, FIRST)

    before = (root / FIRST).read_bytes()
    with pytest.raises(MigrationRolledBackError, match='Member selection is read-only'):
        upgrade(root, Binding(opened, members=select))
    assert attempts and not (root / 'leak').exists() and (root / FIRST).read_bytes() == before


@pytest.mark.parametrize('declared', [True, False])
def test_a_second_store_is_writable_only_when_declared(root, declared):
    def transfer(db, state):
        insert(db, state)
        state.home.store(SECOND).execute("INSERT INTO events VALUES ('moved')")

    binding = Binding(opened, members=lambda ctx: (Member(ctx.home, FIRST),),
                      writes=(lambda ctx, m: (Member(m.home, SECOND),)) if declared else None)
    if declared:
        assert upgrade(root, binding, transfer) == ()
        assert (events(root / FIRST), events(root / SECOND)) == ([('done',)], [('moved',)])
        return
    with pytest.raises(MigrationRolledBackError, match='Writable store outside member'):
        upgrade(root, binding, transfer)
    assert events(root / FIRST) == events(root / SECOND) == []


def test_the_machine_is_read_when_the_pair_runs(root, monkeypatch):
    seen = []

    @contextmanager
    def work(ctx, member, write, machine):
        seen.append(machine)
        with opened(ctx, member, write, machine) as result:
            yield result

    later = replace(Machine.current(), umask=0o077)
    upgrade(root, Binding(work, members=lambda ctx: (Member(ctx.home, FIRST),)),
            before_run=lambda: monkeypatch.setattr(Machine, 'current', lambda: later))
    assert seen and all(machine is later for machine in seen)


@pytest.mark.parametrize(('caught', 'after_caught', 'given'), [
    (False, False, True), (True, False, False), (True, True, True),
])
def test_result_notice_after_an_error_the_release_catches(root, caught, after_caught, given):
    def action(db, state):
        insert(db, state)
        if caught:
            with state.suppressed(sqlite3.DatabaseError, source='toy'):
                db.execute('SELECT 1 FROM missing')

    def save(db, state, stopped):
        state.notice('result', after_caught=after_caught)

    owed = upgrade(
        root, Binding(opened, members=lambda ctx: (Member(ctx.home, FIRST),), save=save,
                      result_notice_ids=('result',)),
        action, notice_rows={'result': ROW}, notice_triggers={'result': 'save-result'},
    )
    assert [o.message for o in owed] == ['Text.'] * given
    assert events(root / FIRST) == [('done',)]


def test_damage_beside_convertible_data_is_reported_without_a_veto(root):
    def admit(db, state):
        state.hold('D01', 'One entry is damaged.', blocks=())
        return True

    binding = Binding(opened, members=lambda ctx: (Member(ctx.home, FIRST),), admit=admit)
    for rerun in (False, True):  # nothing left to write on the second run: still reported
        (owed,) = upgrade(root, binding)
        assert (owed.kind, 'One entry is damaged.' in owed.message) == ('damaged', True), rerun
        assert events(root / FIRST) == [('done',)]


def test_a_declined_row_never_discards_its_siblings_store(root):
    # Members `store#row` share one database; a declined one cannot be undone apart from the others.
    @contextmanager
    def row(ctx, member, write, machine):
        key, _, name = member.key.partition('#')
        yield (member.home.store(key) if write else member.home.store_reader(key)), name

    binding = Binding(row, members=lambda ctx: [Member(ctx.home, f'{FIRST}#{name}') for name in 'ab'],
                      writes=lambda ctx, m: (Member(m.home, FIRST),))

    def missing(db, state):
        return not db.execute('SELECT 1 FROM events WHERE name=?', (state.extra,)).fetchone()

    def add(db, state):
        db.execute('INSERT INTO events VALUES (?)', (state.extra,))

    before = (root / FIRST).read_bytes()
    with pytest.raises(MigrationRolledBackError, match=r'a declined row shares first\.db'):
        upgrade(root, replace(binding, admit=lambda db, state: state.extra != 'b'), add, missing)
    assert (root / FIRST).read_bytes() == before
    assert upgrade(root, binding, add, missing) == ()
    assert events(root / FIRST) == [('a',), ('b',)]
