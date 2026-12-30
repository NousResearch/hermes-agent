"""HGA-09: a store that disappears must not be reported as a successful mutation.

`_get_session_db()` returning None used to mean "bootstrap window": the write was dropped with a
warning and the command still reported success, authorized cleanup and requested a kickoff. When a
row already exists, that is a lost update — the goal the user was told was cleared is still active,
and a later unrelated write commits the rejected replacement.

The bootstrap window is preserved; losing an established store is not.
"""
from __future__ import annotations

import pytest

from hermes_cli.goals import manager as goals
from hermes_cli.goals.manager import GoalManager
from hermes_cli.goal_command import dispatch_goal_command


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    yield tmp_path
    goals._DB_CACHE.clear()


def _dispatch(mgr, arg):
    return dispatch_goal_command(mgr, arg, authorize_gate=lambda: None)


class TestEstablishedStoreLost:
    def test_database_loss_during_clear_does_not_report_success(self, hermes_home, monkeypatch):
        mgr = GoalManager("db1")
        mgr.set("A")
        real = goals._get_session_db
        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        try:
            result = _dispatch(mgr, "clear")
        finally:
            monkeypatch.setattr(goals, "_get_session_db", real)

        assert result.error, "a clear that could not persist is not a success"
        assert goals.load_goal("db1").status == "active", "the durable goal is untouched"

    def test_database_loss_during_clear_emits_no_cleanup(self, hermes_home, monkeypatch):
        mgr = GoalManager("db2")
        mgr.set("A")
        real = goals._get_session_db
        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        try:
            result = _dispatch(mgr, "clear")
        finally:
            monkeypatch.setattr(goals, "_get_session_db", real)

        assert result.clear_pending is None, "an unpersisted clear authorizes no continuation removal"
        assert result.target_round is None

    def test_database_loss_during_pause_emits_no_cleanup(self, hermes_home, monkeypatch):
        mgr = GoalManager("db3")
        mgr.set("A")
        real = goals._get_session_db
        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        try:
            result = _dispatch(mgr, "pause")
        finally:
            monkeypatch.setattr(goals, "_get_session_db", real)

        assert result.error
        assert result.clear_pending is None
        assert goals.load_goal("db3").status == "active"

    def test_database_loss_during_add_preserves_durable_state(self, hermes_home, monkeypatch):
        mgr = GoalManager("db4")
        mgr.set("A")
        real = goals._get_session_db
        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        try:
            result = _dispatch(mgr, "add late")
        finally:
            monkeypatch.setattr(goals, "_get_session_db", real)

        assert result.error
        durable = goals.load_goal("db4")
        assert durable.subgoals == [], "an unpersisted addition must not become durable later"

    def test_database_loss_during_replacement_emits_no_kickoff(self, hermes_home, monkeypatch):
        mgr = GoalManager("db5")
        mgr.set("A")
        real = goals._get_session_db
        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        try:
            result = _dispatch(mgr, "B")
        finally:
            monkeypatch.setattr(goals, "_get_session_db", real)

        assert result.error
        assert result.kickoff is False, "an unpersisted replacement must not start a round"

    def test_database_loss_replacement_cannot_land_via_later_add(self, hermes_home, monkeypatch):
        """The exact review sequence: refused replacement, then an unrelated add."""
        mgr = GoalManager("db6")
        mgr.set("A")
        real = goals._get_session_db
        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        try:
            _dispatch(mgr, "B")
        finally:
            monkeypatch.setattr(goals, "_get_session_db", real)
        assert mgr.state.goal == "A", "the refused candidate must not sit in the working state"

        mgr2 = GoalManager("db6")
        mgr2.set("A")
        _dispatch(mgr2, "add late")
        assert goals.load_goal("db6").goal == "A", (
            "the rejected replacement must not become durable through a later command")

    def test_database_loss_does_not_contaminate_working_state(self, hermes_home, monkeypatch):
        mgr = GoalManager("db7")
        mgr.set("A")
        real = goals._get_session_db
        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        try:
            _dispatch(mgr, "B")
        finally:
            monkeypatch.setattr(goals, "_get_session_db", real)
        assert mgr.state.goal == "A"
        assert goals.load_goal("db7").goal == "A"


class TestRecovery:
    def test_database_recovery_reconciles_before_mutation(self, hermes_home, monkeypatch):
        """After the store returns, the manager re-reads before trusting its own cache.

        A mutation attempted while the store was gone is refused, and the cache must not be taken
        as truth once the store answers again: a goal another writer changed meanwhile is adopted.
        """
        mgr = GoalManager("rec1")
        mgr.set("A")
        real = goals._get_session_db

        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        try:
            assert _dispatch(mgr, "B").error
        finally:
            monkeypatch.setattr(goals, "_get_session_db", real)

        # Another writer replaces the goal while our store was unreachable.
        other = GoalManager("rec1")
        other.set("C")

        mgr.refresh()
        assert mgr.state is not None and mgr.state.goal == "C", (
            "recovery must adopt the durable row, not the stale cache")
        assert mgr._authority_invalid is False

        result = _dispatch(mgr, "add late")
        assert not result.error
        assert goals.load_goal("rec1").goal == "C"
        assert goals.load_goal("rec1").subgoals == ["late"]


class TestBootstrapWindowPreserved:
    def test_explicit_memory_only_mode_preserves_supported_behavior(self, hermes_home, monkeypatch):
        """No row has ever existed: the write is dropped and the in-memory goal still works."""
        real = goals._get_session_db
        monkeypatch.setattr(goals, "_get_session_db", lambda: None)
        try:
            mgr = GoalManager("boot1")
            result = _dispatch(mgr, "A")
        finally:
            monkeypatch.setattr(goals, "_get_session_db", real)

        assert not result.error, "a bootstrap-window write is the supported memory-only mode"
        assert mgr.state.goal == "A", "the in-memory goal is still usable"
