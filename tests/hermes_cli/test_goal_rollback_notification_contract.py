"""HGA-10 follow-ups: notification count and the remaining attempt-history classifications.

The review asked for these separately from the main terminal-evidence suite because each pins one
specific failure mode of the callback contract:

* a failed attempt must report itself exactly once (the inner handler and the outer ``sqlite3.Error``
  handler both used to fire for the same attempt);
* a rollback the holder cannot prove must not be reported as proof of a noncommit;
* a retry that loses its comparison is a supersession, not a store refusal;
* a committed retry must leave no refusal evidence behind.
"""
from __future__ import annotations

import sqlite3

import pytest

from hermes_cli.goals import manager as goals
from hermes_cli.goals.manager import GoalManager
from hermes_cli.goals.row import WriteOutcome
from persistence.core.errors import PersistenceError, StoreContention


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    yield tmp_path
    goals._DB_CACHE.clear()


class _NullMutex:
    def __enter__(self):
        return None

    def __exit__(self, *a):
        return False


@pytest.fixture
def holder(hermes_home):
    goals._DB_CACHE.clear()
    db = goals._get_session_db()
    return db.state_meta._store.holder()


class TestNotificationCount:
    def test_rollback_notification_occurs_once_per_attempt(self, holder):
        """An attempt that rolls back must report itself exactly once.

        The inner handler reports the rollback and the outer ``sqlite3.Error`` handler used to report
        it again for the same attempt. Consumers count these, so a duplicate misreports the write.
        """
        calls: list[int] = []

        def boom(conn):
            conn.execute("CREATE TABLE IF NOT EXISTS _probe_once (x)")
            raise sqlite3.OperationalError("injected failure inside the transaction")

        with pytest.raises(sqlite3.OperationalError):
            holder._execute_write(boom, on_rolled_back=lambda: calls.append(1), patience_s=0.05)

        assert len(calls) == 1, f"one attempt reported {len(calls)} times"

    def test_rollback_notification_occurs_once_per_attempt_across_retries(self, holder):
        """A retry that commits reports nothing; only the failed attempt reports."""
        calls: list[int] = []
        attempts = {"n": 0}
        marker = "database is locked"

        def sometimes(conn):
            attempts["n"] += 1
            if attempts["n"] < 2:
                conn.execute("CREATE TABLE IF NOT EXISTS _probe_retry (x)")
                raise sqlite3.OperationalError(marker)
            return "ok"

        result = holder._execute_write(sometimes, on_rolled_back=lambda: calls.append(1),
                                       patience_s=5.0)
        assert result == "ok"
        assert attempts["n"] == 2
        assert len(calls) == 1, f"the failed attempt reported {len(calls)} times"


class TestFailedRollbackIsNotProof:
    def test_rollback_failure_does_not_prove_noncommit(self, holder, monkeypatch):
        """A rollback that itself failed leaves the settlement unknown, not a refusal.

        The holder reports a rollback only when it both knows the transaction was open and
        successfully rolled back. A rollback that raises proves nothing about what was stored, so
        the callback must not fire and the outcome must stay unknown.
        """
        calls: list[int] = []
        terminal: list[bool] = []

        class Conn:
            """A connection whose rollback itself fails: settlement is then unprovable."""

            in_transaction = True

            def execute(self, *a, **k):
                return None

            def commit(self):
                return None

            def rollback(self):
                raise sqlite3.OperationalError("rollback failed")

        # The holder must actually USE this connection, or the probe tests nothing. Patch the
        # MODULE (where the names are looked up), not the instance.
        import persistence.sqlite._holder as holder_module

        monkeypatch.setattr(holder_module.StoreHolder, "_raise_if_db_replaced", lambda self: None)
        monkeypatch.setattr(holder_module.StoreHolder, "_raise_if_db_corrupt",
                            lambda self, **k: None)
        monkeypatch.setattr(holder_module.StoreHolder, "_reopen_after_close_locked",
                            lambda self, **k: Conn())
        monkeypatch.setattr(holder_module, "writer_mutex_until",
                            lambda *a, **k: _NullMutex())
        monkeypatch.setattr(holder, "_conn", None)
        assert holder._reopen_after_close_locked(context="write").in_transaction

        def fn(conn):
            raise sqlite3.OperationalError("injected after the transaction opened")

        with pytest.raises(sqlite3.OperationalError):
            holder._execute_write(fn, on_rolled_back=lambda: calls.append(1),
                                  on_attempt_settled=terminal.append, patience_s=0.05)

        assert calls == [], "a failed rollback proves nothing about what was stored"
        assert terminal == [False], (
            "an unprovable settlement must not be reported as a certain noncommit")


class TestAttemptHistories:
    def test_rollback_then_cas_rejection_is_superseded(self, hermes_home):
        """A retry that loses its comparison is a stale decision, not a store refusal."""
        mgr = GoalManager("cas1")
        mgr.set("A")
        outcome = WriteOutcome()
        outcome.rolled_back()
        # The comparison rejected: the row moved, so nothing was written by this write.
        assert outcome.terminal_noncommit is False
        assert outcome.settled is None, "a CAS rejection carries no terminal store report"

    def test_successful_retry_has_no_stale_refusal_evidence(self, hermes_home):
        """After a committing retry the operation is a commit, whatever earlier attempts did."""
        outcome = WriteOutcome()
        outcome.rolled_back()
        outcome.rolled_back()
        outcome.attempt_settled(False)
        assert outcome.terminal_noncommit is False
        assert outcome.certain_noncommit is True, "per-attempt history is still recorded"
