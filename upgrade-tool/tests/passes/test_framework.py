"""Binding behavior independent of any release, including a failure between phases."""

import sqlite3
from contextlib import closing, contextmanager, suppress
from dataclasses import replace
from unittest.mock import Mock, call

import pytest

from hermes_upgrade.detect import detect
from hermes_upgrade.engine.api import Hold, Migration, StepContext, UpgradeError
from hermes_upgrade.engine.home import discover
from hermes_upgrade.engine.runner import MigrationRolledBackError, run
from hermes_upgrade.passes.api import (
    Binding,
    Deviation,
    Group,
    Member,
    Pass,
    Registry,
    RollbackGroup,
    Settings,
    Slot,
    StopMember,
    Variant,
)


@pytest.fixture
def context():
    ctx = Mock(spec=StepContext)
    ctx.held = frozenset()
    ctx.home.id = "root"
    ctx.homes = (ctx.home,)
    ctx.root = ctx.home
    ctx.evidence.later_than.return_value = False
    ctx.evidence.ambiguous_stamps = ()
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute("create table events(name)")
        ctx.home.store.return_value = ctx.home.store_reader.return_value = db
        yield ctx


@contextmanager
def work(ctx, member, write, machine):
    yield (member.home.store(member.key) if write else member.home.store_reader(member.key)), None


SLOTS = (Slot("stage", "first", "t"), Slot("stamp", None, "t"), Slot("stage", "last", "t"))
SPEC = {"toy": Pass("toy", "each-home", "sqlite connection", "fixed", "test.db")}
GROUPS = {
    "t": (
        Group("stage/first", "stage/first", "autocommit", "t:toy:1"),
        Group("stamp", "stage/last", "atomic", "t:toy:2"),
    )
}
BINDING = Binding(work, groups=GROUPS)


def variants(action):
    def phase(name):
        return lambda db, state: action(name, db, state)

    return (
        Variant(
            "stage",
            "t",
            {"first": lambda db, state: False, "last": lambda db, state: True},
            phases={"first": phase("first"), "last": phase("last")},
            convergence="coordinated",
            requires=("stamp",),
        ),
        Variant("stamp", "t", lambda db, state: False, run=phase("stamp"), publishes=True),
    )


def build(items, binding=BINDING):
    return Registry(
        {"t": {"toy": SLOTS}}, SPEC, {"toy": binding}, items, {"toy": (Hold("x", lambda h: None),)}
    )


@pytest.mark.parametrize('stamp', ['test.db', 'test.db#room1'])
def test_ambiguous_store_is_never_opened(context, stamp):
    context.evidence.ambiguous_stamps = (('root', stamp),)
    (step,) = build(variants(Mock(side_effect=AssertionError))).steps('t')
    assert not step.needed(context)
    step.apply(context)
    context.home.store.assert_not_called()


def test_rollback_only_open_group(context):
    def action(name, db, state):
        assert db.in_transaction == (name != "first")
        db.execute("insert into events values(?)", (name,))
        if name == "last":
            raise RuntimeError("interrupted")

    (step,) = build(variants(action)).steps("t")
    assert step.needed(context)
    with pytest.raises(RuntimeError, match="interrupted"):
        step.apply(context)
    db = context.home.store.return_value
    assert not db.in_transaction
    assert db.execute("select * from events").fetchall() == [("first",)]


def test_weighted_progress_and_hold(context):
    def action(name, db, state):
        if name == "first":
            for _ in range(2):
                state.hold("S07", "bad cursor")
        else:
            assert name == "last" and state.held
        state.progress(1, 2)
        state.progress(0, 2)

    weights = Mock(return_value={"stage/first": 8, "stage/last": 4})
    (step,) = build(variants(action), replace(BINDING, weights=weights)).steps("t")
    step.apply(context)
    weights.assert_called_once()
    context.owe.assert_called_once_with("damaged", "S07: bad cursor")
    assert context.progress.call_args_list == [call(4, 12), call(8, 12), call(10, 12), call(12, 12)]


def test_primary_veto_even_with_writes(context):
    binding = replace(
        BINDING, writes=Mock(side_effect=AssertionError), members=Mock(side_effect=AssertionError)
    )
    (step,) = build(variants(Mock()), binding).steps("t")
    context.evidence.later_than.return_value = True
    assert step.datum == "test.db" and not step.needed(context)
    step.apply(context)
    context.home.store.assert_not_called()


def test_stop_and_settings(context):
    calls = []

    def action(name, db, state):
        calls.append((name, db.execute("pragma foreign_keys").fetchone()[0]))
        with state.suppressed(sqlite3.OperationalError, source="t:toy:4"):
            db.execute("select * from absent")
        db.execute("insert into events values(?)", (name,))
        if name == "stamp":
            with state.suppressed(Exception, source="t:toy:6"):
                state.stop("S07", "bad cursor")

    first, last = GROUPS["t"]
    binding = replace(
        BINDING,
        settings={"t": Settings(True, "t:toy:2")},
        groups={"t": (first, replace(last, settings=Settings(False, "t:toy:3")))},
    )
    build(variants(action), binding).steps("t")[0].apply(context)
    db = context.home.store.return_value
    assert calls == [("first", 1), ("stamp", 0)]
    assert db.execute("pragma foreign_keys").fetchone() == (1,)
    assert db.execute("select name from events").fetchall() == [("first",)]
    # The caught errors are the release's normal path: the stop is the only report.
    assert context.owe.call_args_list == [call("damaged", "S07: bad cursor")]


@pytest.mark.parametrize(("write", "count"), [(True, 4), (False, 1)])
def test_bounded_unsettled(context, write, count):
    seen = []

    def action(name, db, state):
        if name == "first":
            seen.append(state)
            if write:
                db.execute("insert into events values(1)")

    build(variants(action)).steps("t")[0].apply(context)
    assert len({id(state) for state in seen}) == count
    context.owe.assert_called_once_with("damaged", "toy: Unsettled slots: stage/last")


def test_invalid_callbacks():
    with pytest.raises(ValueError):
        Variant("stamp", "t", lambda db, state: False, run=False)
    with pytest.raises(ValueError):
        Binding(None)
    with pytest.raises(ValueError):
        Deviation("S07", "what", "why", "")


def test_incomplete_or_unplanned():
    stage, stamp = variants(Mock())
    partial = build([stage])
    assert partial.complete_steps("t") == partial.holds("t") == ()
    assert partial.coverage()["t"].missing_slots == (SLOTS[1],)
    with pytest.raises(UpgradeError, match="unplanned"):
        build([stage, stamp, replace(stamp, since="unused")])
    with pytest.raises(UpgradeError, match="unplanned"):
        build([replace(stage, phases={"other": Mock()}, pending=Mock())])
    with pytest.raises(ValueError, match="match phases"):
        replace(stage, pending={"first": Mock()})
    with pytest.raises(UpgradeError, match="later slots"):
        Registry(
            {"t": {"toy": SLOTS}, "u": {"toy": (SLOTS[1], SLOTS[0], SLOTS[2])}}, SPEC, {}, [stage, stamp]
        )
    with pytest.raises(UpgradeError, match="uncovered"):
        build([stage, stamp], replace(BINDING, groups={}))


@pytest.mark.parametrize("missing", ["groups", "settings"])
def test_carried_variant_requires_complete_target_binding(missing):
    groups = {target: GROUPS["t"] for target in ("t", "u")}
    settings = {target: Settings(False, "toy:1") for target in ("t", "u")}
    (groups if missing == "groups" else settings).pop("u")
    binding = replace(BINDING, groups=groups, settings=settings)
    with pytest.raises(UpgradeError, match=r"toy: .* at u"):
        Registry({target: {"toy": SLOTS} for target in ("t", "u")}, SPEC, {"toy": binding}, variants(Mock()))


def test_per_target_holds_publish_only_with_complete_pass():
    hold = Hold("x", lambda home: None)
    other = Slot("missing", None, "u")
    binding = replace(BINDING, groups={"t": GROUPS["t"], "v": GROUPS["t"]})
    built = Registry(
        {"t": {"toy": SLOTS}, "u": {"toy": (*SLOTS, other)}, "v": {"toy": SLOTS}},
        SPEC, {"toy": binding}, variants(Mock()), {"toy": {"t": (hold,), "u": (hold,)}},
    )
    assert built.holds("t") == (hold,)
    assert built.holds("u") == built.holds("v") == built.complete_steps("u") == ()
    assert built.steps("t") == built.complete_steps("t")
    assert len(built.complete_steps("v")) == 1


def test_scoped_hold_closes_dependencies_and_atomic_group(context):
    seen = []

    def first(db, state):
        state.hold("S07", "bad cursor", blocks={"stamp"})
        assert state.blocked_slots == {"stamp", "stage/first", "stage/last"}
        seen.append(state.blocked_slots)
        return True

    stage, stamp = variants(Mock(side_effect=AssertionError))
    (step,) = build([stage, stamp], replace(BINDING, admit=first)).steps("t")
    step.apply(context)
    assert len(seen) == 1 and count(context.home.store.return_value) == 0
    context.owe.assert_called_once_with("damaged", "S07: bad cursor")


def count(db):
    return db.execute("select count(*) from events").fetchone()[0]


def test_scoped_hold_rejects_unknown_slot(context):
    def action(db, state):
        state.hold("S07", "bad cursor", blocks=["typo"])
        return True

    (step,) = build(variants(Mock(side_effect=AssertionError)), replace(BINDING, admit=action)).steps("t")
    with pytest.raises(UpgradeError, match="typo"):
        step.apply(context)
    context.owe.assert_not_called()


def test_second_run_skips_blocked_slot_and_reports_once(context):
    def first(db, state):
        state.hold("S07", "bad cursor", blocks={"stamp", "stage/last"})
        return True

    stage, stamp = variants(Mock(side_effect=AssertionError))
    stamp = replace(stamp, pending=lambda db, state: True)
    (step,) = build([stage, stamp], replace(BINDING, admit=first)).steps("t")
    for _ in range(2):
        context.owe.reset_mock()
        step.apply(context)
        context.owe.assert_called_once_with("damaged", "S07: bad cursor")


def test_legacy_rollback_continues_later_transaction_groups(context):
    def skip_stamp(db, state):
        state.hold("S07", "bad cursor")
        raise RollbackGroup

    def publish(db, state):
        if count(db) == 0:
            db.execute("insert into events values ('published')")

    stage, stamp = variants(Mock(side_effect=AssertionError))
    stage = replace(
        stage, pending={"first": lambda db, state: False, "last": lambda db, state: count(db) == 0},
        phases={"first": lambda db, state: None, "last": publish}, publishes=False,
        convergence='standalone', requires=(),
    )
    stamp = replace(stamp, pending=lambda db, state: True, run=skip_stamp)
    groups = {"t": tuple(Group(s, s, "atomic", "tag:toy:1") for s in ("stage/first", "stamp", "stage/last"))}
    (step,) = build([stage, stamp], replace(BINDING, groups=groups)).steps("t")
    step.apply(context)
    assert context.home.store.return_value.execute("select name from events").fetchall() == [("published",)]
    context.owe.assert_called_once_with("damaged", "S07: bad cursor")


def test_scoped_save_preserves_withheld_stamp_and_is_idempotent(tmp_path):
    target = '0.20.1'
    data = tmp_path / 'test.txt'
    data.write_bytes(b'old')
    (tmp_path / 'stamp.txt').write_bytes(b'old stamp')

    @contextmanager
    def opener(ctx, member, write, machine):
        yield bytearray(member.home.read_bytes(member.key)), None

    def admit(work, state):
        state.hold('damage', 'bad cursor', blocks={'stamp'})
        return True

    def save(work, state, stopped):
        assert state.blocked_slots == {'stamp'}
        if work != state.home.read_bytes(state.key):
            state.home.write_bytes(state.key, bytes(work))

    def change(work, state):
        work[:] = b'new'

    items = (
        Variant('stamp', target, lambda w, s: True, run=Mock(side_effect=AssertionError)),
        Variant('change', target, lambda w, s: w != b'new', run=change),
    )
    binding = Binding(opener, save=save, progress_key=bytes, admit=admit,
                      writes=lambda ctx, m: (Member(m.home, 'stamp.txt'),))
    spec = {'toy': Pass('toy', 'each-home', 'text', 'fixed', 'test.txt')}
    reg = Registry({target: {'toy': tuple(Slot(v.routine, None, target) for v in items)}},
                   spec, {'toy': binding}, items, {})
    migration = Migration('0.20.0', target, reg.steps(target))
    install = discover(tmp_path)

    def upgrade():
        return run(install, [migration], reporter=Mock(), evidence=detect(install))

    first = upgrade()
    assert data.read_bytes() == b'new'
    before = (data.read_bytes(), data.stat().st_mtime_ns)
    second = upgrade()
    assert (data.read_bytes(), data.stat().st_mtime_ns) == before
    assert [o.message for o in first.owed] == [o.message for o in second.owed] == ['damage: bad cursor']
    assert (tmp_path / 'stamp.txt').read_bytes() == b'old stamp'


@pytest.mark.parametrize('scenario', ['family', 'late', 'bare', 'preserve'])
def test_scoped_admission_with_real_sqlite_members(tmp_path, scenario):
    target = '0.20.1'
    store = tmp_path / 'state.db'
    side = tmp_path / 'sibling.db'
    (tmp_path / 'config.yaml').write_text('_config_version: 33', encoding='utf-8')
    for path in (store, side):
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            db.execute('CREATE TABLE events(seq INTEGER)')
            if path == store and scenario == 'family':
                db.executescript('CREATE TABLE schema_version(version integer);'
                                 'INSERT INTO schema_version VALUES (25), (35);')
    before = store.read_bytes(), side.read_bytes()

    @contextmanager
    def opener(ctx, member, write, machine):
        if scenario == 'family' and member.key == 'state.db':
            pytest.fail('family opened a held physical store through a component key')
        yield (member.home.store(member.key) if write else member.home.store_reader(member.key)), None

    def admit(db, state):
        if scenario == 'preserve' and state.key == 'state.db':
            state.hold('damage', 'withheld', blocks={'write'})
        return True

    def guard(db, state):
        if scenario == 'bare':
            state.hold('damage', 'withheld')
        if scenario == 'late' and count(db):
            state.hold('damage', 'late', blocks={'write'})

    def publish(db, state):
        db.execute('INSERT INTO events VALUES (1)')

    def finish(db, state):
        if scenario == 'bare':
            raise RollbackGroup

    variants = (
        Variant('guard', target, lambda db, s: False, run=guard),
        Variant('write', target, lambda db, s: count(db) < (2 if scenario == 'late' else 1), run=publish),
        Variant('finish', target, lambda db, s: False, run=finish),
    )
    groups = {target: tuple(Group(v.routine, v.routine, 'atomic', 'ruling F-3') for v in variants)}
    binding = Binding(opener, groups=groups, admit=admit, members=lambda ctx: (
        Member(ctx.home, 'state.db', 'state.db#component'), Member(ctx.home, 'sibling.db'),
    ))
    spec = {'toy': Pass('toy', 'each-home', 'sqlite connection', 'family', '*.db')}
    reg = Registry({target: {'toy': tuple(Slot(v.routine, None, target) for v in variants)}},
                   spec, {'toy': binding}, variants, {})
    migration = Migration('0.20.0', target, reg.steps(target))
    install = discover(tmp_path)

    def upgrade():
        return run(install, [migration], reporter=Mock(), evidence=detect(install))

    if scenario in ('late', 'bare'):
        match = 'Scoped hold outside read-only admission' if scenario == 'late' else 'rolled back'
        with pytest.raises(MigrationRolledBackError, match=match):
            upgrade()
        assert (store.read_bytes(), side.read_bytes()) == before
    else:
        first = upgrade()
        assert store.read_bytes() == before[0]
        with closing(sqlite3.connect(side)) as db:
            assert db.execute('SELECT seq FROM events').fetchall() == [(1,)]
        stable = side.read_bytes()
        second = upgrade()
        assert (store.read_bytes(), side.read_bytes()) == (before[0], stable)
        expected = ['damage: withheld'] if scenario == 'preserve' else []
        assert [o.message for o in first.owed] == [o.message for o in second.owed] == expected


def test_damage_id_is_once_across_slots_reopens_and_per_member(tmp_path, monkeypatch):
    from hermes_upgrade.engine.txn import Context

    seen = []
    owe = Context.owe

    def record(ctx, kind, message):
        seen.append((kind, message))
        owe(ctx, kind, message)

    monkeypatch.setattr(Context, 'owe', record)
    paths = ('one.txt', 'two.txt')
    for key in paths:
        (tmp_path / key).write_bytes(b'')

    @contextmanager
    def opener(ctx, member, write, machine):
        yield bytearray(member.home.read_bytes(member.key)), None

    def audit(work, state):
        state.hold('same-id', f'opaque input in {state.key}')

    def increment(work, state):
        if len(work) < 2:
            work.extend(b'xx')

    def save(work, state, stopped):
        state.home.write_bytes(state.key, bytes(work))

    target = '0.20.1'
    variants = (
        Variant('audit-one', target, lambda w, s: False, run=audit),
        Variant('audit-two', target, lambda w, s: False, run=audit),
        Variant('veto', target, lambda w, s: False, run=Mock(side_effect=AssertionError), publishes=True),
        Variant('increment', target, lambda w, s: len(w) < 2, run=increment),
    )
    binding = Binding(
        opener, save=save, progress_key=bytes,
        members=lambda ctx: (Member(ctx.home, key) for key in paths),
    )
    family = {'toy': Pass('toy', 'each-home', 'text', 'family', '*.txt')}
    reg = Registry({target: {'toy': tuple(Slot(v.routine, None, target) for v in variants)}},
                   family, {'toy': binding}, variants, {})
    install = discover(tmp_path)
    migration = Migration('0.20.0', target, reg.steps(target))
    reporter = Mock()
    result = run(install, [migration], reporter=reporter, evidence=detect(install))
    assert [(tmp_path / key).read_bytes() for key in paths] == [b'xx', b'xx']
    messages = [f'same-id: opaque input in {key}' for key in paths]
    assert [o.message for o in result.owed] == messages
    assert seen == [('damaged', message) for message in messages]


@pytest.mark.parametrize('operation', ['BEGIN', 'COMMIT'])
@pytest.mark.parametrize('handling', ['stop', 'suppress', 'fatal'])
def test_tagged_transaction_boundary(tmp_path, operation, handling):
    paths = [tmp_path / f'{name}.db' for name in ('bad', 'sibling')]
    for path in paths:
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            db.execute('CREATE TABLE events(seq INTEGER)')
    errors = []

    @contextmanager
    def opener(ctx, member, write, machine):
        db = member.home.store(member.key) if write else member.home.store_reader(member.key)
        if write and member.key == 'bad.db':
            db.set_authorizer(lambda event, arg, *_: (
                sqlite3.SQLITE_DENY if event == sqlite3.SQLITE_TRANSACTION and arg == operation
                else sqlite3.SQLITE_OK
            ))
        try:
            yield db, None
        finally:
            if write:
                db.set_authorizer(None)

    def insert(n):
        return lambda db, state: db.execute('INSERT INTO events VALUES (?)', (n,))

    def handle(state, error):
        errors.append((type(error), error.sqlite_errorcode))
        if handling == 'stop':
            state.stop('fixture', 'transaction refused')
        with state.suppressed(sqlite3.DatabaseError, source='tagged fixture'):
            raise error

    target = '0.20.1'
    variant = tuple(Variant(name, target, lambda db, s, n=n: db.execute(
        'SELECT 1 FROM events WHERE seq=?', (n,)).fetchone() is None, run=insert(n))
                    for n, name in enumerate(('prefix', 'body', 'last', 'tail'), 1))
    handler = handle if handling != 'fatal' else None
    binding = Binding(opener, groups={target: (
        Group('prefix', 'prefix', 'autocommit', 'fixture'),
        Group('body', 'last', 'atomic', 'fixture', on_transaction_error=handler),
        Group('tail', 'tail', 'autocommit', 'fixture'),
    )}, members=lambda ctx: (Member(ctx.home, path.name) for path in paths))
    family = {'toy': Pass('toy', 'each-home', 'sqlite connection', 'family', '*.db')}
    reg = Registry({target: {'toy': tuple(Slot(v.routine, None, target) for v in variant)}},
                   family, {'toy': binding}, variant, {})
    install = discover(tmp_path)
    migration = Migration('0.20.0', target, reg.steps(target))

    def upgrade():
        return run(install, [migration], reporter=Mock(), evidence=detect(install))

    if handling == 'fatal':
        with pytest.raises(MigrationRolledBackError, match='not authorized'):
            upgrade()
        expected = [[], []]
    else:
        result = upgrade()
        assert errors == [(sqlite3.DatabaseError, sqlite3.SQLITE_AUTH)]
        assert len(result.owed) == 1 and result.owed[0].kind == 'damaged'
        expected = [[1] if handling == 'stop' else [1, 4], [1, 2, 3, 4]]
    for path, values in zip(paths, expected, strict=True):
        with closing(sqlite3.connect(path)) as db:
            assert db.execute('SELECT seq FROM events ORDER BY seq').fetchall() == [(n,) for n in values]


@pytest.mark.parametrize('record_stop', [True, False])
def test_autocommit_exception_across_opener_records_stop_or_rolls_back(tmp_path, record_stop):
    paths = [tmp_path / f'{name}.db' for name in ('bad', 'sibling')]
    for path in paths:
        with closing(sqlite3.connect(path, autocommit=True)) as db:
            db.execute('CREATE TABLE events(seq INTEGER)')
            if path == paths[0]:
                db.execute('CREATE TRIGGER broken BEFORE INSERT ON events WHEN NEW.seq=2 '
                           "BEGIN SELECT RAISE(ABORT, 'fixture'); END")

    @contextmanager
    def opener(ctx, member, write, machine):
        state_ref = []
        try:
            db = member.home.store(member.key) if write else member.home.store_reader(member.key)
            yield db, state_ref
        except sqlite3.IntegrityError:
            if record_stop:
                with suppress(StopMember):
                    state_ref[0].stop('broken', 'member stopped')

    def statement(db, state):
        state.extra.append(state)
        db.execute('INSERT INTO events VALUES (1)')
        db.execute('INSERT INTO events VALUES (2)')

    target = '0.20.1'
    action = Variant('write', target, lambda db, s: not count(db), run=statement)
    family = {'toy': Pass('toy', 'each-home', 'sqlite connection', 'family', '*.db')}
    binding = Binding(opener, members=lambda ctx: (Member(ctx.home, p.name) for p in paths),
                      groups={target: (Group('write', 'write', 'autocommit', 'fixture'),)})
    reg = Registry({target: {'toy': (Slot('write', None, target),)}}, family, {'toy': binding}, (action,), {})
    install = discover(tmp_path)
    migration = Migration('0.20.0', target, reg.steps(target))
    if record_stop:
        result = run(install, [migration], reporter=Mock(), evidence=detect(install))
        assert [o.message for o in result.owed] == ['broken: member stopped']
    else:
        with pytest.raises(MigrationRolledBackError, match='without stop or suppression'):
            run(install, [migration], reporter=Mock(), evidence=detect(install))
    for path, expected in zip(paths, (1, 2) if record_stop else (0, 0), strict=True):
        with closing(sqlite3.connect(path)) as db:
            assert count(db) == expected
