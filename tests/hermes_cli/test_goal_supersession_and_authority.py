"""Regression coverage for the final recovery corrections on PR #149859.

HGA-19: a replacement whose conditional write lost to another writer must not publish its
candidate, request a kickoff, or return a prompt — the database already refused it.

HGA-20: a manager that cannot re-establish the row must not be presented as having no goal,
because that invites the user to replace a goal that may still exist.

The negative schedules keep the store unavailable for the whole command, which is what the
review reproduced; restoring access before dispatch would miss it.
"""

from __future__ import annotations

import pytest

from hermes_cli.goal_command import dispatch_goal_command
from hermes_cli.goals.manager import GoalManager


@pytest.fixture()
def store(tmp_path, monkeypatch):
    """An isolated Hermes profile plus a handle on the real session store."""
    import hermes_cli.goals.manager as manager_module

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(manager_module, "_warn_dropped_write", lambda *a, **k: None, raising=False)
    manager_module._home = str(tmp_path)
    return manager_module


def _gate():
    return lambda: None


class TestSupersededReplacement:
    """HGA-19: the conditional write's rejection must reach the command result."""

    def test_guarded_replacement_rejects_concurrent_replacement(self, store):
        a = GoalManager("x")
        a.set("A")
        with a.unless_replaced():
            GoalManager("x").set("B")
            result = dispatch_goal_command(a, "C", authorize_gate=_gate())
        assert result.error is True

    def test_guarded_replacement_requests_no_kickoff(self, store):
        a = GoalManager("x")
        a.set("A")
        with a.unless_replaced():
            GoalManager("x").set("B")
            result = dispatch_goal_command(a, "C", authorize_gate=_gate())
        assert result.kickoff is False
        assert result.prompt is None

    def test_guarded_replacement_does_not_publish_rejected_candidate(self, store):
        a = GoalManager("x")
        a.set("A")
        with a.unless_replaced():
            GoalManager("x").set("B")
            dispatch_goal_command(a, "C", authorize_gate=_gate())
        assert a.state is not None
        assert a.state.goal == "B"

    def test_guarded_replacement_preserves_newer_durable_goal(self, store):
        a = GoalManager("x")
        a.set("A")
        with a.unless_replaced():
            GoalManager("x").set("B")
            dispatch_goal_command(a, "C", authorize_gate=_gate())
        durable = GoalManager("x").state
        assert durable is not None and durable.goal == "B"

    def test_rejected_replacement_cannot_land_via_later_add(self, store):
        a = GoalManager("x")
        a.set("A")
        with a.unless_replaced():
            GoalManager("x").set("B")
            dispatch_goal_command(a, "C", authorize_gate=_gate())
        dispatch_goal_command(a, "add late", authorize_gate=_gate())
        durable = GoalManager("x").state
        assert durable is not None and durable.goal == "B"

    def test_successful_guarded_replacement_still_works(self, store):
        a = GoalManager("x")
        a.set("A")
        with a.unless_replaced():
            result = dispatch_goal_command(a, "B", authorize_gate=_gate())
        assert result.error is False
        assert a.state.goal == "B"
        durable = GoalManager("x").state
        assert durable is not None and durable.goal == "B"

    def test_previous_supersession_does_not_poison_fresh_replacement(self, store):
        a = GoalManager("x")
        a.set("A")
        with a.unless_replaced():
            GoalManager("x").set("B")
            dispatch_goal_command(a, "C", authorize_gate=_gate())
        assert dispatch_goal_command(a, "D", authorize_gate=_gate()).error is False
        durable = GoalManager("x").state
        assert durable is not None and durable.goal == "D"


class TestUnavailableStoreIsNotAbsence:
    """HGA-20: an unreachable store must not read as "no active goal"."""

    @pytest.fixture()
    def manager(self, store, monkeypatch):
        """A manager that has seen the row, then loses the store and cannot re-read it."""
        GoalManager("y").set("A")
        mgr = GoalManager("y")
        mgr.refresh()
        monkeypatch.setattr(store, "_get_session_db", lambda: None)
        dispatch_goal_command(mgr, "clear", authorize_gate=_gate())
        assert mgr.authority_invalid
        return mgr

    @pytest.mark.parametrize("command", ["status", "show", "subgoals", "add late"])
    def test_command_refuses_persistent_store_unavailability(self, manager, command):
        result = dispatch_goal_command(manager, command, authorize_gate=_gate())
        assert result.error is True
        assert "No active goal" not in result.output
        assert result.prompt is None

    def test_invalid_manager_returns_no_cleanup(self, manager):
        result = dispatch_goal_command(manager, "clear", authorize_gate=_gate())
        assert result.clear_pending is None

    def test_confirmed_absence_still_returns_no_active_goal(self, store):
        result = dispatch_goal_command(GoalManager("empty"), "status", authorize_gate=_gate())
        assert result.error is False
        assert "No active goal" in result.output

    def test_status_recovers_when_database_returns(self, store, monkeypatch):
        GoalManager("z").set("A")
        mgr = GoalManager("z")
        real = store._get_session_db
        monkeypatch.setattr(store, "_get_session_db", lambda: None)
        assert dispatch_goal_command(mgr, "clear", authorize_gate=_gate()).error is True
        monkeypatch.setattr(store, "_get_session_db", real)
        result = dispatch_goal_command(mgr, "status", authorize_gate=_gate())
        assert result.error is False
        assert "No active goal" not in result.output
