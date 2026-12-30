"""HGA-10: terminal persistence evidence must not inherit an earlier attempt's rollback.

One logical write can involve several physical attempts. The holder reports a per-attempt rollback
(truthful about that attempt) and a terminal settlement (truthful about the operation the caller
performed). Classifying from the per-attempt signal reports a committed write as a refusal.
"""
from __future__ import annotations

import sqlite3

import pytest

from hermes_cli.goals import manager as goals
from hermes_cli.goals.manager import GoalManager
from hermes_cli.goals.row import WriteOutcome
from hermes_cli.goal_command import dispatch_goal_command
from persistence.core.errors import TransientStoreError


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    yield tmp_path
    goals._DB_CACHE.clear()


def _dispatch(mgr, arg):
    return dispatch_goal_command(mgr, arg, authorize_gate=lambda: None)


class TestWriteOutcomeEvidence:
    def test_rollback_then_success_clears_noncommit_evidence(self, hermes_home):
        """An intermediate rollback must not survive a successful retry as a refusal."""
        mgr = GoalManager("w10")
        mgr.set("A")
        outcome = WriteOutcome()
        # Attempt 1 contends: the holder's per-attempt callback fires.
        outcome.rolled_back()
        # Attempt 2 commits: the holder's terminal report says it stored something.
        outcome.attempt_settled(False)
        assert outcome.certain_noncommit is True, "the per-attempt signal is truthful about its attempt"
        assert outcome.terminal_noncommit is False, "the operation committed"

    def test_multiple_rollbacks_then_commit(self, hermes_home):
        outcome = WriteOutcome()
        outcome.rolled_back()
        outcome.rolled_back()
        outcome.attempt_settled(False)
        assert outcome.terminal_noncommit is False

    def test_terminal_contention_reports_refusal(self, hermes_home):
        outcome = WriteOutcome()
        outcome.rolled_back()
        outcome.attempt_settled(True)
        assert outcome.terminal_noncommit is True

    def test_rollback_then_ambiguous_failure_is_unknown(self, hermes_home):
        """No terminal report means nothing is proved about the operation."""
        outcome = WriteOutcome()
        outcome.rolled_back()
        assert outcome.terminal_noncommit is False


class TestRetryThenPostCommitFailure:
    def test_retry_success_then_error_is_not_noncommit(self, hermes_home, monkeypatch):
        """The review's schedule: contention, retry that commits, then a post-commit error.

        The command must not say the goal was not saved — the row holds the clear. An earlier
        attempt's rollback is not evidence about the attempt whose outcome the caller sees.
        """
        mgr = GoalManager("w10b")
        mgr.set("A")

        db = goals._get_session_db()
        holder = db.state_meta._store.holder()
        locker = sqlite3.connect(holder.db_path, timeout=1, isolation_level=None)
        locker.execute("BEGIN IMMEDIATE")
        released = {"done": False}

        real_write = goals.write_goal

        def after_retry_committed(db_, key, state, new_blocker, *, expected=None, outcome=None):
            # Release the competing lock the moment the first attempt reports its rollback, so the
            # holder's retry finds the lock free and commits. This is the review's schedule.
            def release_on_rollback(*_args):
                if not released["done"]:
                    released["done"] = True
                    locker.rollback()

            class Outcome:
                rolled_back = release_on_rollback
                attempt_settled = outcome.attempt_settled if outcome is not None else (lambda _v: None)

            real_write(db_, key, state, new_blocker, expected=expected, outcome=Outcome())
            # The commit already happened. An error now must not be read as a noncommit.
            raise TransientStoreError("after retry")

        monkeypatch.setattr(goals, "write_goal", after_retry_committed)
        try:
            result = _dispatch(mgr, "clear")
        finally:
            monkeypatch.setattr(goals, "write_goal", real_write)
            if not released["done"]:
                locker.rollback()
            locker.close()

        durable = goals.load_goal("w10b")
        assert durable is not None and durable.status == "cleared", "the clear landed"
        assert "not saved" not in result.output, (
            f"a landed write must not be reported as unsaved: {result.output!r}")

    def test_terminal_contention_is_reported_as_refusal(self, hermes_home, monkeypatch):
        """Exhausted retries that never stored anything are still a refusal."""
        mgr = GoalManager("w10c")
        mgr.set("A")

        real_write = goals.write_goal

        def refused(db_, key, state, new_blocker, *, expected=None, outcome=None):
            if outcome is not None:
                outcome.rolled_back()
                outcome.attempt_settled(True)
            raise TransientStoreError("contention")

        monkeypatch.setattr(goals, "write_goal", refused)
        try:
            result = _dispatch(mgr, "clear")
        finally:
            monkeypatch.setattr(goals, "write_goal", real_write)

        assert result.error
        assert "not saved" in result.output
        assert result.clear_pending is None, "a refused clear authorizes no cleanup"
