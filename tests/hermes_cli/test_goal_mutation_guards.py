"""Guarantees for every guarded mutation, not only the one that was reported.

The independent reviewer reported `/goal clear`. The same defect class — a
rejected write whose rejection never reaches the result — existed in
`remove_subgoal`, `remove_gate`, `clear_subgoals` and `clear_gates`, because
they all funnelled through `_pop_item` / `_clear_items`, which called
`_save()` unguarded.

These tests pin all five, and then assert the property that makes the fix safe
on EVERY surface rather than only on the one that was tested: a rejected
mutation leaves `clear_pending`, `prompt` and `kickoff` unset, so no consumer
(gateway, CLI, TUI, RPC) can purge continuations or enqueue a turn.
"""

from __future__ import annotations

import pytest


@pytest.fixture
def hermes_home(tmp_path, monkeypatch):
    """Isolated HERMES_HOME so state_meta writes don't clobber the real one."""
    from pathlib import Path

    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HERMES_HOME", str(home))

    from hermes_cli.goals import manager as goals
    goals._DB_CACHE.clear()
    yield home
    goals._DB_CACHE.clear()


def _dispatch(mgr, command: str):
    from hermes_cli.goal_command import dispatch_goal_command

    return dispatch_goal_command(mgr, command, authorize_gate=lambda: None)


class TestEveryGuardedMutationRejectsAStaleWriter:
    """The guard is a property of the persistence layer, not of one command."""

    def test_remove_subgoal_rejects_a_stale_writer(self, hermes_home):
        from hermes_cli.goals import GoalManager

        sid = "stale-remove-subgoal"
        mgr = GoalManager(sid)
        mgr.set("objective")
        mgr.add_subgoal("keep me")
        stale = GoalManager(sid)

        GoalManager(sid).add_subgoal("newer criterion")

        with pytest.raises(RuntimeError):
            stale.remove_subgoal(1)

        persisted = GoalManager(sid)
        assert persisted.state is not None
        assert "keep me" in persisted.state.subgoals, "a stale writer must not mutate newer subgoals"

    def test_clear_subgoals_rejects_a_stale_writer(self, hermes_home):
        from hermes_cli.goals import GoalManager

        sid = "stale-clear-subgoals"
        mgr = GoalManager(sid)
        mgr.set("objective")
        mgr.add_subgoal("keep me")
        stale = GoalManager(sid)

        GoalManager(sid).add_subgoal("newer criterion")

        with pytest.raises(RuntimeError):
            stale.clear_subgoals()

        persisted = GoalManager(sid)
        assert persisted.state is not None
        assert persisted.state.subgoals, "a stale writer must not wipe newer subgoals"

    def test_remove_gate_rejects_a_stale_writer(self, hermes_home):
        from hermes_cli.goals import GoalManager

        sid = "stale-remove-gate"
        mgr = GoalManager(sid)
        mgr.set("objective")
        mgr.add_gate("echo keep")
        stale = GoalManager(sid)

        GoalManager(sid).add_subgoal("newer criterion")

        with pytest.raises(RuntimeError):
            stale.remove_gate(1)

        persisted = GoalManager(sid)
        assert persisted.state is not None
        assert persisted.state.gates, "a stale writer must not remove newer gates"

    def test_clear_gates_rejects_a_stale_writer(self, hermes_home):
        from hermes_cli.goals import GoalManager

        sid = "stale-clear-gates"
        mgr = GoalManager(sid)
        mgr.set("objective")
        mgr.add_gate("echo keep")
        stale = GoalManager(sid)

        GoalManager(sid).add_subgoal("newer criterion")

        with pytest.raises(RuntimeError):
            stale.clear_gates()

        persisted = GoalManager(sid)
        assert persisted.state is not None
        assert persisted.state.gates, "a stale writer must not wipe newer gates"


class TestRejectionLeavesNoDownstreamEffect:
    """Safety at the boundary, independent of which surface consumes the result.

    All four surfaces read `result.clear_pending` and `result.prompt`. If both
    are unset, none of them can purge continuations or enqueue a turn — that is
    the property that makes the fix hold regardless of calling interface.
    """

    # Real command verbs, not method names: `gate clear` and `subgoals remove 1`
    # are the user-facing forms. `clear_subgoals` has NO command verb at all --
    # `/goal subgoals` only accepts add/remove -- so it is covered at the
    # manager level in TestEveryGuardedMutationRejectsAStaleWriter instead.
    CASES = [
        ("clear", "clear"),
        ("remove_subgoal", "remove 1"),
        ("remove_gate", "gate remove 1"),
        ("clear_gates", "gate clear"),
    ]

    @pytest.mark.parametrize("label,command", CASES)
    def test_rejected_mutation_requests_nothing(self, hermes_home, label, command):
        from hermes_cli.goals import GoalManager

        sid = f"no-side-effect-{label}"
        mgr = GoalManager(sid)
        mgr.set("objective")
        mgr.add_subgoal("criterion")
        mgr.add_gate("echo gate")

        stale = GoalManager(sid)
        GoalManager(sid).add_subgoal("newer criterion")

        result = _dispatch(stale, command)

        assert result.error, f"{command!r} on a stale manager must be an error result: {result.output!r}"
        assert result.clear_pending is None, f"{command!r} must not request continuation purging"
        assert result.prompt is None, f"{command!r} must not enqueue a continuation"
        assert result.kickoff is False, f"{command!r} must not request a kickoff"

    @pytest.mark.parametrize("label,command", CASES)
    def test_accepted_mutation_is_still_usable(self, hermes_home, label, command):
        """Control: the guard must not turn every mutation into a failure."""
        from hermes_cli.goals import GoalManager

        sid = f"control-{label}"
        mgr = GoalManager(sid)
        mgr.set("objective")
        mgr.add_subgoal("criterion")
        mgr.add_gate("echo gate")

        result = _dispatch(mgr, command)

        assert not result.error, f"{command!r} on a fresh manager must not error: {result.output!r}"
