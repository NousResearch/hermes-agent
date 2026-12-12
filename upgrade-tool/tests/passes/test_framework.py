"""Binding behavior independent of any release, including a failure between phases."""

import sqlite3
from contextlib import closing, contextmanager
from dataclasses import replace
from unittest.mock import Mock, call

import pytest

from hermes_upgrade.engine.api import Hold, StepContext, UpgradeError
from hermes_upgrade.passes.api import (
    Binding,
    Deviation,
    Group,
    Pass,
    Registry,
    RollbackGroup,
    Settings,
    Slot,
    Variant,
)


@pytest.fixture
def context():
    ctx = Mock(spec=StepContext)
    ctx.held = frozenset()
    ctx.home.id = "root"
    ctx.evidence.later_than.return_value = False
    with closing(sqlite3.connect(":memory:", autocommit=True)) as db:
        db.execute("create table events(name)")
        ctx.home.store.return_value = db
        yield ctx


@contextmanager
def work(ctx, member, write, machine):
    yield member.home.store(member.key), None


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


def test_scoped_hold_survives_reopens_and_preserves_other_publications(context):
    rounds = []

    def first(db, state):
        rounds.append(state.blocked("stamp"))
        if len(rounds) == 1:
            state.hold("S07", "bad cursor", blocks={"stamp"})

    def publish(db, state):
        assert not state.held and state.blocked("stamp")
        db.execute("insert into events values ('published')")

    stage, stamp = variants(Mock(side_effect=AssertionError))
    stage = replace(
        stage,
        pending={"first": lambda db, state: False, "last": lambda db, state: count(db) < 2},
        phases={"first": first, "last": publish},
        publishes=True,
    )
    stamp = replace(stamp, pending=lambda db, state: True)
    save = Mock()
    (step,) = build([stage, stamp], replace(BINDING, save=save)).steps("t")
    step.apply(context)
    assert rounds == [False, True]
    assert count(context.home.store.return_value) == 2
    assert save.call_count == 2
    context.owe.assert_called_once_with("damaged", "S07: bad cursor")


def count(db):
    return db.execute("select count(*) from events").fetchone()[0]


def test_scoped_hold_rejects_unknown_slot(context):
    def action(name, db, state):
        state.hold("S07", "bad cursor", blocks=["typo"])

    (step,) = build(variants(action)).steps("t")
    with pytest.raises(UpgradeError, match="typo"):
        step.apply(context)
    context.owe.assert_not_called()


def test_second_run_skips_blocked_slot_and_reports_once(context):
    def first(name, db, state):
        assert name == "first"
        state.hold("S07", "bad cursor", blocks={"stamp", "stage/last"})

    stage, stamp = variants(first)
    stamp = replace(stamp, pending=lambda db, state: True)
    (step,) = build([stage, stamp]).steps("t")
    for _ in range(2):
        context.owe.reset_mock()
        step.apply(context)
        context.owe.assert_called_once_with("damaged", "S07: bad cursor")


def test_scoped_rollback_continues_later_transaction_groups(context):
    def skip_stamp(db, state):
        db.execute("insert into events values ('rolled back')")
        state.hold("S07", "bad cursor", blocks={"stamp"})
        raise RollbackGroup

    def publish(db, state):
        if count(db) == 0:
            db.execute("insert into events values ('published')")

    stage, stamp = variants(Mock(side_effect=AssertionError))
    stage = replace(
        stage, pending={"first": lambda db, state: False, "last": lambda db, state: count(db) == 0},
        phases={"first": lambda db, state: None, "last": publish}, publishes=True,
    )
    stamp = replace(stamp, pending=lambda db, state: True, run=skip_stamp)
    groups = {"t": tuple(Group(s, s, "atomic", "tag:toy:1") for s in ("stage/first", "stamp", "stage/last"))}
    (step,) = build([stage, stamp], replace(BINDING, groups=groups)).steps("t")
    step.apply(context)
    assert context.home.store.return_value.execute("select name from events").fetchall() == [("published",)]
    context.owe.assert_called_once_with("damaged", "S07: bad cursor")
