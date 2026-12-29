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


class TestEveryRemainingMutationRejectsAStaleWriter:
    """The rest of the class the reported bug belonged to.

    A stale ``pause`` did not merely fail to pause: it wrote the stale manager's
    whole in-memory state, reverting the objective to the OLD text. Same for
    ``resume``, ``set_contract``, ``add_gate``, ``wait_on`` and ``mark_done``.
    Each now refuses, and the newer goal survives.
    """

    def _stale(self, session_id: str):
        """A manager holding generation-1 state, with generation-2 live on disk."""
        from hermes_cli.goals import GoalManager

        GoalManager(session_id).set("objective A")
        stale = GoalManager(session_id)
        GoalManager(session_id).set("objective B")
        return stale

    def _assert_preserved(self, session_id: str) -> None:
        from hermes_cli.goals import load_goal

        durable = load_goal(session_id)
        assert durable is not None
        assert durable.goal == "objective B", (
            f"a stale writer reverted the objective to {durable.goal!r}"
        )

    def test_stale_pause_does_not_revert_the_objective(self, hermes_home):
        stale = self._stale("stale-pause")
        with pytest.raises(RuntimeError):
            stale.pause()
        self._assert_preserved("stale-pause")

    def test_stale_resume_does_not_revert_the_objective(self, hermes_home):
        stale = self._stale("stale-resume")
        with pytest.raises(RuntimeError):
            stale.resume()
        self._assert_preserved("stale-resume")

    def test_stale_set_contract_does_not_revert_the_objective(self, hermes_home):
        from hermes_cli.goals.manager import GoalContract

        stale = self._stale("stale-contract")
        with pytest.raises(RuntimeError):
            stale.set_contract(GoalContract())
        self._assert_preserved("stale-contract")

    def test_stale_add_gate_does_not_revert_the_objective(self, hermes_home):
        stale = self._stale("stale-add-gate")
        with pytest.raises(RuntimeError):
            stale.add_gate("echo gate")
        self._assert_preserved("stale-add-gate")

    def test_stale_wait_on_does_not_revert_the_objective(self, hermes_home):
        import os

        stale = self._stale("stale-wait")
        with pytest.raises(RuntimeError):
            stale.wait_on(os.getpid(), reason="stale barrier")
        self._assert_preserved("stale-wait")

    def test_stale_mark_done_reports_superseded_without_raising(self, hermes_home):
        """Internal settlement keeps its silent contract, but still refuses."""
        stale = self._stale("stale-done")
        stale.mark_done("stale settlement")
        assert stale.superseded, "a stale mark_done must record that it lost"
        self._assert_preserved("stale-done")

    def test_unpersisted_advances_still_land_on_a_clean_manager(self, hermes_home):
        """The guard must not reject a manager's own in-memory advances."""
        from hermes_cli.goals import GoalManager, load_goal

        mgr = GoalManager("clean-pause-advances")
        mgr.set("objective", max_turns=10)
        mgr.state.turns_used = 4          # in memory only, not yet persisted

        mgr.pause()

        durable = load_goal("clean-pause-advances")
        assert durable is not None and durable.status == "paused"
        assert durable.turns_used == 4, (
            "the manager's own unpersisted advance must not be mistaken for a "
            f"competing writer; got turns_used={durable.turns_used}"
        )
