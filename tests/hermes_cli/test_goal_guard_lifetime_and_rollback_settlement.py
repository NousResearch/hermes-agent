"""HGA-22 and HGA-23: the two residuals the R7 review reconfirmed.

HGA-22 — guard lifetime. The outermost ``unless_replaced`` exit carried its judged identity into
every later command, so an unguarded save took the conditional path against a snapshot it never
took and a stale comparison refused a mutation that was not stale at all.

HGA-23 — failed-rollback settlement. A rollback that itself failed settled nothing either way, but
the classification was derived from whether an optional reporter was registered, and the lock-retry
then replayed the attempt. The replay's second BEGIN failed on the still-open transaction, never
started ``fn``, and reported a false noncommit that replaced the first attempt's honest unknown.
"""
from __future__ import annotations

import sqlite3

import pytest

from hermes_cli.goal_command import dispatch_goal_command
from hermes_cli.goals import manager as goals
from hermes_cli.goals.manager import GoalManager
import persistence.sqlite._holder as holder_module


def _gate():
    return lambda: None


@pytest.fixture()
def hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    yield tmp_path
    goals._DB_CACHE.clear()


@pytest.fixture()
def holder(hermes_home, monkeypatch):
    goals._DB_CACHE.clear()
    db = goals._get_session_db()
    h = db.state_meta._store.holder()
    monkeypatch.setattr(holder_module.StoreHolder, "_raise_if_db_replaced", lambda self: None)
    monkeypatch.setattr(holder_module.StoreHolder, "_raise_if_db_corrupt", lambda self, **k: None)
    monkeypatch.setattr(holder_module, "writer_mutex_until", lambda *a, **k: _NullMutex())
    return h


class _NullMutex:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


class TestGuardLifetime:
    """HGA-22: a COMPLETED guard must not outlive its block."""

    def test_completed_guarded_mutation_does_not_leak_judged_identity(self, hermes_home):
        mgr = GoalManager("g1")
        mgr.set("A")
        with mgr.unless_replaced():
            dispatch_goal_command(mgr, "B", authorize_gate=_gate())
        assert mgr._judged is None, "the completed guard leaked its judged identity"

    def test_completed_guard_does_not_poison_a_later_replacement(self, hermes_home):
        mgr = GoalManager("g2")
        mgr.set("A")
        with mgr.unless_replaced():
            dispatch_goal_command(mgr, "B", authorize_gate=_gate())
        result = dispatch_goal_command(mgr, "C", authorize_gate=_gate())
        assert result.error is False
        assert result.kickoff is True
        assert result.prompt == "C"
        assert GoalManager("g2").state is not None
        assert GoalManager("g2").state.goal == "C"

    def test_nested_completed_guard_does_not_poison_a_later_replacement(self, hermes_home):
        mgr = GoalManager("g3")
        mgr.set("A")
        with mgr.unless_replaced():
            with mgr.unless_replaced():
                dispatch_goal_command(mgr, "B", authorize_gate=_gate())
        result = dispatch_goal_command(mgr, "C", authorize_gate=_gate())
        assert result.error is False
        assert GoalManager("g3").state is not None
        assert GoalManager("g3").state.goal == "C"

    def test_still_open_guard_continues_rejecting_superseded_candidates(self, hermes_home):
        mgr = GoalManager("g4")
        mgr.set("A")
        with mgr.unless_replaced():
            GoalManager("g4").set("B")
            result = dispatch_goal_command(mgr, "C", authorize_gate=_gate())
        assert result.error is True
        assert result.kickoff is False
        assert result.prompt is None
        assert mgr.state is not None and mgr.state.goal == "B"
        assert GoalManager("g4").state is not None
        assert GoalManager("g4").state.goal == "B"

    def test_later_add_after_stale_cache_refuses_then_recovers_on_refresh(self, hermes_home):
        mgr = GoalManager("g5")
        mgr.set("A")
        with mgr.unless_replaced():
            dispatch_goal_command(mgr, "B", authorize_gate=_gate())
        GoalManager("g5").set("C")  # an independent writer moves the row
        refused = dispatch_goal_command(mgr, "add late", authorize_gate=_gate())
        assert refused.error is True
        mgr.refresh()
        recovered = dispatch_goal_command(mgr, "add late", authorize_gate=_gate())
        assert recovered.error is False
        durable = GoalManager("g5").state
        assert durable is not None and durable.subgoals == ["late"]


class TestFailedRollbackSettlement:
    """HGA-23: an unprovable rollback must not become a noncommit, whatever the observers do."""

    @staticmethod
    def _bad_rollback_connection(conn):
        class BadRollback:
            def __init__(self, inner):
                self._inner = inner
                self.in_transaction = True

            def execute(self, *a, **k):
                result = self._inner.execute(*a, **k)
                self.in_transaction = self._inner.in_transaction
                return result

            def commit(self):
                return self._inner.commit()

            def rollback(self):
                raise sqlite3.OperationalError("rollback api failed")

        return BadRollback(conn)

    @pytest.mark.parametrize("register_observer", [True, False])
    def test_failed_rollback_terminates_the_logical_write(
        self, holder, monkeypatch, register_observer
    ):
        """The write is not replayed after an unprovable rollback, in either observer mode."""
        real = holder._conn
        monkeypatch.setattr(holder, "_conn", self._bad_rollback_connection(real))
        writes: list[int] = []
        callbacks: list[int] = []
        terminal: list[bool] = []

        def fn(conn):
            writes.append(1)
            conn.execute("CREATE TABLE IF NOT EXISTS _hga23_probe (x)")
            raise sqlite3.OperationalError("database is locked")  # retryable

        try:
            with pytest.raises(sqlite3.OperationalError):
                holder._execute_write(
                    fn,
                    on_rolled_back=(lambda: callbacks.append(1)) if register_observer else None,
                    on_attempt_settled=terminal.append,
                    patience_s=0.2,
                )
        finally:
            holder._conn = real
            if real.in_transaction:
                real.rollback()

        assert len(writes) == 1, "an unprovable attempt was replayed"
        assert terminal == [False], "an unprovable settlement was reported as a certain noncommit"
        if register_observer:
            assert callbacks == [], "a failed rollback must not be reported as a rollback"

    @pytest.mark.parametrize("register_observer", [True, False])
    def test_unknown_outcome_is_independent_of_observer_registration(
        self, holder, monkeypatch, register_observer
    ):
        """The classification is a fact about the transaction, not about who is listening."""
        real = holder._conn
        monkeypatch.setattr(holder, "_conn", self._bad_rollback_connection(real))
        terminal: list[bool] = []

        def fn(conn):
            conn.execute("CREATE TABLE IF NOT EXISTS _hga23_probe2 (x)")
            raise sqlite3.OperationalError("database is locked")

        try:
            with pytest.raises(sqlite3.OperationalError):
                holder._execute_write(
                    fn,
                    on_rolled_back=(lambda: None) if register_observer else None,
                    on_attempt_settled=terminal.append,
                    patience_s=0.2,
                )
        finally:
            holder._conn = real
            if real.in_transaction:
                real.rollback()

        assert terminal == [False]

    def test_successful_rollback_retry_still_reports_and_commits(self, holder):
        """The safe path is unchanged: a proved rollback reports, the retry commits, terminal is False."""
        calls: list[int] = []
        terminal: list[bool] = []
        attempts = {"n": 0}
        marker = "database is locked"

        def sometimes(conn):
            attempts["n"] += 1
            if attempts["n"] < 2:
                conn.execute("CREATE TABLE IF NOT EXISTS _hga23_ok (x)")
                raise sqlite3.OperationalError(marker)
            return "ok"

        result = holder._execute_write(
            sometimes,
            on_rolled_back=lambda: calls.append(1),
            on_attempt_settled=terminal.append,
            patience_s=5.0,
        )
        assert result == "ok"
        assert attempts["n"] == 2
        assert calls == [1]
        assert terminal == [False]

    def test_terminal_refusal_is_reported_when_patience_expires(self, holder):
        """A genuinely exhausted lock wait is still a refusal, not an unknown."""
        terminal: list[bool] = []

        def fn(conn):
            conn.execute("CREATE TABLE IF NOT EXISTS _hga23_lock (x)")
            raise sqlite3.OperationalError("database is locked")

        with pytest.raises(sqlite3.OperationalError):
            holder._execute_write(fn, on_attempt_settled=terminal.append, patience_s=0.1)
        assert terminal == [True]
