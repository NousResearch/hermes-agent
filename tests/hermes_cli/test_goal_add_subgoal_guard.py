"""A stale manager's ``/goal add`` must not land its whole cached state.

Review finding on PR #149859
(https://github.com/NousResearch/hermes-agent/pull/149859#issuecomment-8173131573):

    ``add_subgoal`` explicitly passed ``guarded=False``, while the shared
    dispatcher supplies only the subgoal text. Without an outer guard the
    persisted-snapshot comparison was skipped, so a stale manager's add wrote
    its entire in-memory state — reverting a concurrent pause, a concurrent
    criterion, and even the row's ``created_at``.

The tests below put the STALE manager on the writing side (the reviewer's
schedule), not merely on the observing side. Each asserts both the command
result and the independently reopened durable row.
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


def _durable(session_id: str):
    from hermes_cli.goals import load_goal

    return load_goal(session_id)


class TestStaleManagerAsTheWriter:
    def test_a_stale_add_does_not_revert_a_concurrent_pause(self, hermes_home):
        from hermes_cli.goals import GoalManager

        sid = "add-stale-pause"
        GoalManager(sid).set("objective")
        stale = GoalManager(sid)          # loaded while active
        GoalManager(sid).pause()          # concurrent writer pauses it

        result = _dispatch(stale, "add late")

        assert result.error, f"a stale add must not report success: {result.output!r}"
        durable = _durable(sid)
        assert durable is not None
        assert durable.status == "paused", "the stale add reverted the pause"
        assert durable.subgoals == []

    def test_a_stale_add_does_not_clobber_a_concurrent_criterion(self, hermes_home):
        from hermes_cli.goals import GoalManager

        sid = "add-stale-criterion"
        GoalManager(sid).set("objective")
        stale = GoalManager(sid)
        GoalManager(sid).add_subgoal("newer criterion")

        result = _dispatch(stale, "add late")

        assert result.error, result.output
        durable = _durable(sid)
        assert durable is not None
        assert durable.subgoals == ["newer criterion"], (
            f"the stale add rewrote the criteria to {durable.subgoals!r}")

    def test_a_stale_add_does_not_revert_a_replacement_objective(self, hermes_home):
        from hermes_cli.goals import GoalManager

        sid = "add-stale-replacement"
        GoalManager(sid).set("objective A")
        stale = GoalManager(sid)
        GoalManager(sid).set("objective B")

        result = _dispatch(stale, "add late")

        assert result.error, result.output
        durable = _durable(sid)
        assert durable is not None
        assert durable.goal == "objective B", f"the stale add reverted the objective to {durable.goal!r}"
        assert durable.subgoals == []

    def test_a_stale_add_does_not_restore_the_replaced_rows_lineage(self, hermes_home):
        """Same title, new row: the replacement's ``created_at`` must survive."""
        from hermes_cli.goals import GoalManager

        sid = "add-stale-lineage"
        first = GoalManager(sid)
        first.set("objective")
        stale = GoalManager(sid)
        replacement = GoalManager(sid)
        replacement.set("objective")  # identical text, new row identity
        assert replacement.state is not None
        assert stale.state is not None
        assert replacement.state.created_at != stale.state.created_at

        result = _dispatch(stale, "add late")

        assert result.error, result.output
        durable = _durable(sid)
        assert durable is not None
        assert durable.created_at == replacement.state.created_at, (
            "the stale add restored the replaced row's creation time")
        assert durable.subgoals == []


class TestUncontestedAddStillWorks:
    def test_a_fresh_manager_adds_normally(self, hermes_home):
        from hermes_cli.goals import GoalManager

        sid = "add-fresh"
        mgr = GoalManager(sid)
        mgr.set("objective")

        result = _dispatch(mgr, "add first criterion")

        assert not result.error, result.output
        durable = _durable(sid)
        assert durable is not None
        assert durable.subgoals == ["first criterion"]

    def test_a_managers_own_unpersisted_progress_is_not_mistaken_for_a_replacement(self, hermes_home):
        """The guard judges against the persisted snapshot, so local deltas still land."""
        from hermes_cli.goals import GoalManager

        sid = "add-own-progress"
        mgr = GoalManager(sid)
        mgr.set("objective")
        # A turn spent in memory, not yet persisted: the manager's own advance.
        assert mgr.state is not None
        mgr.state.turns_used += 1

        result = _dispatch(mgr, "add criterion")

        assert not result.error, result.output
        durable = _durable(sid)
        assert durable is not None
        assert durable.subgoals == ["criterion"]
        assert durable.turns_used == 1, "the manager's own unpersisted advance must survive"

    def test_nested_guarded_operations_keep_the_outer_snapshot(self, hermes_home):
        """An outer guard establishes the state a decision was made about.

        Two properties: the inner guard does not REPLACE the outer snapshot, and a
        nested write that lands does not leave a later nested write comparing
        against a row that is known to be gone.
        """
        from hermes_cli.goals import GoalManager

        sid = "add-nested"
        mgr = GoalManager(sid)
        mgr.set("objective")

        with mgr.unless_replaced():
            outer = mgr._judged
            assert outer is not None
            mgr.add_subgoal("inner criterion")
            # The write landed, so the snapshot must follow it — not the pre-write row.
            assert mgr._judged == mgr._persisted_identity
            assert mgr._judged != outer
            mgr.add_subgoal("second criterion")  # would be refused against the stale outer snapshot

        durable = _durable(sid)
        assert durable is not None
        assert durable.subgoals == ["inner criterion", "second criterion"]

    def test_an_inner_guard_alone_does_not_replace_the_outer_snapshot(self, hermes_home):
        """Nothing persisted inside the inner block: the outer snapshot stands."""
        from hermes_cli.goals import GoalManager

        sid = "add-nested-no-write"
        mgr = GoalManager(sid)
        mgr.set("objective")

        with mgr.unless_replaced():
            outer = mgr._judged
            with mgr.unless_replaced():
                pass  # a read-only nested guard
            assert mgr._judged == outer, "a read-only nested guard replaced the outer snapshot"
            mgr.add_subgoal("criterion")

        durable = _durable(sid)
        assert durable is not None and durable.subgoals == ["criterion"]

    def test_the_editor_guard_still_refuses_a_different_objective(self, hermes_home):
        """``expected_title`` remains the extra check for callers with a stale view."""
        from hermes_cli.goals import GoalManager

        sid = "add-editor-guard"
        mgr = GoalManager(sid)
        mgr.set("Ship it")

        with pytest.raises(ValueError):
            mgr.add_subgoal("late", expected_title="A different goal")
        assert _durable(sid).subgoals == []
