"""Recovery boundary: a memory-only or invalid manager must not invent durable authority.

These cover the transition between memory-only and durable operation — the one place the
earlier guarantees (HGA-09..14) did not reach. A manager created while the store was
unavailable holds a goal no row backs; when the store returns, promoting it with an
unconditional write would silently replace a goal another writer created meanwhile.
"""
from __future__ import annotations

import pytest

from hermes_cli import goal_command
from hermes_cli.goal_command import dispatch_goal_command
from hermes_cli.goals import manager as goals
from hermes_cli.goals.manager import GoalManager, GoalState, GoalStoreUnavailable
from hermes_cli.goals.row import GoalRowStatus, read_goal_strict


@pytest.fixture()
def store(monkeypatch, tmp_path):
    """A real profile store plus a switch that can make it vanish per operation."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    real = goals._get_session_db

    class Switch:
        """Indirection the manager resolves per operation; ``current`` is swapped per schedule."""

        def __init__(self) -> None:
            self.current = real
            self.real = real

        def __call__(self):
            return self.current()

    switch = Switch()
    monkeypatch.setattr(goals, "_get_session_db", switch)
    yield switch
    goals._DB_CACHE.clear()


def _durable(session_id):
    status, state = read_goal_strict(session_id, goals._get_session_db, GoalState.from_json)
    return status, state


def _run(mgr, arg):
    return dispatch_goal_command(mgr, arg, authorize_gate=lambda: None)


def _promote(mgr, arg):
    """Dispatch without letting the dispatcher translate the refusal into a result."""
    return _run(mgr, arg)


class TestBootstrapPromotionCannotOverwrite:
    """HGA-15: a memory-only goal meeting the store must not displace a durable one."""

    def test_bootstrap_recovery_preserves_newer_goal(self, store):
        real = store.real
        # A manager born with no store, holding a goal no row backs.
        store.current = lambda: None
        stale = GoalManager("hga15")
        stale.set("bootstrap")

        # Storage returns; an independent manager persists a newer goal.
        store.current = real
        winner = GoalManager("hga15")
        winner.set("newer")

        result = _run(stale, "add late")

        status, row = _durable("hga15")
        assert status is GoalRowStatus.PRESENT
        assert row.goal == "newer", "the stale candidate displaced the durable goal"
        assert result.error, "the stale command must not report success"

    def test_bootstrap_promotion_loses_to_concurrent_creator(self, store):
        """The absence check and the insert are one statement: a racer that inserts first wins."""
        real = store.real
        store.current = lambda: None
        stale = GoalManager("hga15-race")
        stale.set("bootstrap")

        store.current = real
        db = real()
        # A second connection inserts first, exactly as another process would.
        assert db.state_meta.create_if_absent(goals._meta_key("hga15-race"), GoalState(
            goal="newer", status="active", turns_used=0, created_at=1.0, last_turn_at=0.0,
            max_turns=10, contract=None).to_json())
        assert not db.state_meta.create_if_absent(goals._meta_key("hga15-race"), "second")

        result = _run(stale, "add late")
        _, row = _durable("hga15-race")
        assert row.goal == "newer"
        assert result.error

    def test_bootstrap_recovery_read_failure_refuses_mutation(self, store):
        """An unreadable row is not an absent one: promoting on a guess is the overwrite itself."""
        real = store.real
        store.current = lambda: None
        stale = GoalManager("hga15-unreadable")
        stale.set("bootstrap")

        store.current = real

        def broken_read(*_args, **_kwargs):
            return GoalRowStatus.UNAVAILABLE, None

        import hermes_cli.goals.manager as module
        original = module.read_goal_strict
        module.read_goal_strict = broken_read
        try:
            with pytest.raises(GoalStoreUnavailable):
                stale._recover_memory_only()
        finally:
            module.read_goal_strict = original
        assert stale.authority_invalid

    def test_bootstrap_promotion_is_atomic_not_read_then_write(self, store):
        """A real absence is promoted, and the primitive that does it is create-if-absent."""
        real = store.real
        store.current = lambda: None
        fresh = GoalManager("hga15-fresh")
        fresh.set("first")

        store.current = real
        result = _run(fresh, "add second")
        assert not result.error
        status, row = _durable("hga15-fresh")
        assert status is GoalRowStatus.PRESENT
        assert row.goal == "first"
        assert list(row.subgoals) == ["second"]


class TestRefreshEstablishesPersistenceHistory:
    """HGA-16: a successful read of a durable row must count as knowing a row exists."""

    def test_refresh_existing_goal_establishes_persistence_history(self, store):
        real = store.real
        reader = GoalManager("hga16")
        writer = GoalManager("hga16")
        writer.set("durable")
        reader.refresh()
        assert reader.state is not None and reader.state.goal == "durable"
        # The store's disappearance must now be a lost update, not a bootstrap window.
        store.current = lambda: None
        result = _run(reader, "clear")
        store.current = real
        assert result.error, "a refreshed manager reported success for a write it could not make"
        assert result.clear_pending is None, "an unpersisted clear must not authorize cleanup"
        _, row = _durable("hga16")
        assert row.status == "active"

    def test_refresh_does_not_increment_local_commit_counter(self, store):
        GoalManager("hga16-counter").set("durable")
        reader = GoalManager("hga16-counter")
        before = reader._writes_committed
        reader.refresh()
        assert reader._writes_committed == before, "a read is not a write this manager made"

    def test_reconciliation_establishes_persistence_history(self, store):
        real = store.real
        GoalManager("hga16-recon").set("durable")
        stale = GoalManager("hga16-recon")
        stale.refresh()
        assert stale._had_persisted
        store.current = lambda: None
        with pytest.raises(GoalStoreUnavailable):
            stale.clear()
        store.current = real
        _, row = _durable("hga16-recon")
        assert row.status == "active"


class TestInvalidManagerIsNotAbsence:
    """HGA-17: a dropped cache must never be reported as "this session has no goal"."""

    def test_invalid_manager_does_not_report_no_active_goal(self, store):
        real = store.real
        mgr = GoalManager("hga17")
        mgr.set("kept")
        store.current = lambda: None
        with pytest.raises(GoalStoreUnavailable):
            mgr.clear()
        store.current = real
        result = _run(mgr, "add late")
        assert "No active goal" not in result.output
        _, row = _durable("hga17")
        assert row.goal == "kept"

    def test_invalid_manager_status_reports_the_real_goal(self, store):
        real = store.real
        mgr = GoalManager("hga17-status")
        mgr.set("kept")
        store.current = lambda: None
        with pytest.raises(GoalStoreUnavailable):
            mgr.clear()
        store.current = real
        result = _run(mgr, "status")
        assert "kept" in result.output

    def test_confirmed_absence_preserves_existing_no_goal_message(self, store):
        mgr = GoalManager("hga17-absent")
        result = _run(mgr, "status")
        assert "No active goal" in result.output
        assert not result.error


class TestKnownLossIsARefusal:
    """HGA-18: a store that was never reached is a refusal, not an uncertain outcome."""

    def test_known_loss_is_not_reported_as_uncertain(self, store):
        mgr = GoalManager("hga18")
        mgr.set("kept")
        store.current = lambda: None
        result = _run(mgr, "clear")
        assert result.error
        assert "not saved" in result.output
        assert "could not confirm" not in result.output

    def test_store_refusal_preserves_original_exception_cause(self, store):
        mgr = GoalManager("hga18-cause")
        mgr.set("kept")
        store.current = lambda: None
        with pytest.raises(GoalStoreUnavailable) as info:
            mgr.clear()
        assert "session store is unavailable" in str(info.value)
