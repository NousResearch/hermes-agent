"""HGA-11: an ambiguous replacement must not leave the previous goal as the cached authority.

`set()` persisted a candidate while the working state still held the old goal, which is right for a
proven refusal. For an UNCERTAIN outcome the old goal is not provably authoritative either — the
candidate may have committed. Restoring it leaves the cache naming a goal the store no longer holds,
so the next mutation judges itself against a row that is not the row.

Settlement therefore reconciles: adopt what the row holds, or invalidate the manager if it cannot be
read. It never replays the replacement.
"""
from __future__ import annotations

import pytest

from hermes_cli.goals import manager as goals
from hermes_cli.goals.manager import GoalManager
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


class TestAmbiguousReplacement:
    def test_ambiguous_replacement_reconciles_to_committed_candidate(self, hermes_home, monkeypatch):
        mgr = GoalManager("a11a")
        mgr.set("A")
        real = goals.write_goal

        def commit_then_fail(db, key, state, new_blocker, *, expected=None, outcome=None):
            real(db, key, state, new_blocker, expected=expected, outcome=outcome)
            raise TransientStoreError("after commit")

        monkeypatch.setattr(goals, "write_goal", commit_then_fail)
        try:
            result = _dispatch(mgr, "B")
        finally:
            monkeypatch.setattr(goals, "write_goal", real)

        assert result.error, "an unconfirmed outcome is not reported as success"
        assert result.kickoff is False
        assert mgr.state is not None and mgr.state.goal == "B", (
            f"the cache must adopt the committed row, not the stale goal: {mgr.state!r}")
        assert goals.load_goal("a11a").goal == "B"

    def test_ambiguous_replacement_does_not_leave_old_cache_authoritative(self, hermes_home, monkeypatch):
        """The defect: cache said A while the row said B, and authority stayed valid."""
        mgr = GoalManager("a11b")
        mgr.set("A")
        real = goals.write_goal

        def commit_then_fail(db, key, state, new_blocker, *, expected=None, outcome=None):
            real(db, key, state, new_blocker, expected=expected, outcome=outcome)
            raise TransientStoreError("after commit")

        monkeypatch.setattr(goals, "write_goal", commit_then_fail)
        try:
            _dispatch(mgr, "B")
        finally:
            monkeypatch.setattr(goals, "write_goal", real)

        assert mgr.state is not None and mgr.state.goal == "B"
        assert goals.load_goal("a11b").goal == "B", "cache and row must agree"

    def test_ambiguous_replacement_preserves_actual_existing_row(self, hermes_home, monkeypatch):
        """The candidate did NOT land: reconciliation adopts the row that stands."""
        mgr = GoalManager("a11c")
        mgr.set("A")
        real = goals.write_goal

        def fail_before_write(db, key, state, new_blocker, *, expected=None, outcome=None):
            raise TransientStoreError("never written")

        monkeypatch.setattr(goals, "write_goal", fail_before_write)
        try:
            result = _dispatch(mgr, "B")
        finally:
            monkeypatch.setattr(goals, "write_goal", real)

        assert result.error
        assert goals.load_goal("a11c").goal == "A"
        assert mgr.state is not None and mgr.state.goal == "A", (
            "a write that never happened must not be adopted")

    def test_ambiguous_replacement_read_failure_invalidates_manager(self, hermes_home, monkeypatch):
        mgr = GoalManager("a11d")
        mgr.set("A")
        real_write = goals.write_goal

        def commit_then_fail(db, key, state, new_blocker, *, expected=None, outcome=None):
            real_write(db, key, state, new_blocker, expected=expected, outcome=outcome)
            raise TransientStoreError("after commit")

        real_read = goals.read_goal_strict
        unreadable = {"on": False}

        def commit_then_unreadable(db, key, state, new_blocker, *, expected=None, outcome=None):
            real_write(db, key, state, new_blocker, expected=expected, outcome=outcome)
            unreadable["on"] = True  # the write landed; the read that follows cannot see it
            raise TransientStoreError("after commit")

        def unavailable(*args, **kwargs):
            return goals.GoalRowStatus.UNAVAILABLE, None

        monkeypatch.setattr(goals, "write_goal", commit_then_unreadable)
        try:
            # Only the reconciliation read is made unavailable: the write itself must proceed.
            monkeypatch.setattr(goals, "read_goal_strict",
                                lambda *a, **k: unavailable() if unreadable["on"] else real_read(*a, **k))
            result = _dispatch(mgr, "B")
        finally:
            monkeypatch.setattr(goals, "write_goal", real_write)
            monkeypatch.setattr(goals, "read_goal_strict", real_read)

        assert result.error
        assert mgr._authority_invalid is True, "an unreadable row must not leave stale authority"

    def test_replacement_after_invalid_authority_requires_recovery(self, hermes_home, monkeypatch):
        mgr = GoalManager("a11e")
        mgr.set("A")
        real = goals.write_goal

        def commit_then_fail(db, key, state, new_blocker, *, expected=None, outcome=None):
            real(db, key, state, new_blocker, expected=expected, outcome=outcome)
            raise TransientStoreError("after commit")

        real_read = goals.read_goal_strict
        unreadable = {"on": False}

        def commit_then_unreadable(db, key, state, new_blocker, *, expected=None, outcome=None):
            real(db, key, state, new_blocker, expected=expected, outcome=outcome)
            unreadable["on"] = True
            raise TransientStoreError("after commit")

        monkeypatch.setattr(goals, "write_goal", commit_then_unreadable)
        try:
            monkeypatch.setattr(goals, "read_goal_strict",
                                lambda *a, **k: (goals.GoalRowStatus.UNAVAILABLE, None)
                                if unreadable["on"] else real_read(*a, **k))
            _dispatch(mgr, "B")
        finally:
            monkeypatch.setattr(goals, "write_goal", real)
            monkeypatch.setattr(goals, "read_goal_strict", real_read)
        assert mgr._authority_invalid is True

        # A recovery read restores usable authority.
        mgr.refresh()
        assert mgr._authority_invalid is False
        assert mgr.state is not None and mgr.state.goal == "B"

    def test_ambiguous_replacement_does_not_retry(self, hermes_home, monkeypatch):
        mgr = GoalManager("a11f")
        mgr.set("A")
        calls = {"n": 0}
        real = goals.write_goal

        def commit_then_fail(db, key, state, new_blocker, *, expected=None, outcome=None):
            calls["n"] += 1
            real(db, key, state, new_blocker, expected=expected, outcome=outcome)
            raise TransientStoreError("after commit")

        monkeypatch.setattr(goals, "write_goal", commit_then_fail)
        try:
            _dispatch(mgr, "B")
        finally:
            monkeypatch.setattr(goals, "write_goal", real)

        assert calls["n"] == 1, "an ambiguous outcome must not be replayed"

    def test_ambiguous_replacement_emits_no_kickoff(self, hermes_home, monkeypatch):
        mgr = GoalManager("a11g")
        mgr.set("A")
        real = goals.write_goal

        def commit_then_fail(db, key, state, new_blocker, *, expected=None, outcome=None):
            real(db, key, state, new_blocker, expected=expected, outcome=outcome)
            raise TransientStoreError("after commit")

        monkeypatch.setattr(goals, "write_goal", commit_then_fail)
        try:
            result = _dispatch(mgr, "B")
        finally:
            monkeypatch.setattr(goals, "write_goal", real)

        assert result.kickoff is False

    def test_subsequent_status_reflects_reconciled_state(self, hermes_home, monkeypatch):
        mgr = GoalManager("a11h")
        mgr.set("A")
        real = goals.write_goal

        def commit_then_fail(db, key, state, new_blocker, *, expected=None, outcome=None):
            real(db, key, state, new_blocker, expected=expected, outcome=outcome)
            raise TransientStoreError("after commit")

        monkeypatch.setattr(goals, "write_goal", commit_then_fail)
        try:
            _dispatch(mgr, "B")
        finally:
            monkeypatch.setattr(goals, "write_goal", real)

        reopened = GoalManager("a11h")
        assert reopened.state is not None and reopened.state.goal == "B"
