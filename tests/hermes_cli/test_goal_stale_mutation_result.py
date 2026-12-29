"""A rejected stale mutation must never be reported as a successful one.

Regression reported by the independent reviewer of PR #149859
(https://github.com/NousResearch/hermes-agent/pull/149859#issuecomment-7012437641):

    1. Create goal A.
    2. Instantiate two independent GoalManagers for the same session.
    3. Have one manager persist a subgoal mutation, advancing the revision.
    4. Execute `/goal clear` through the STALE manager.
    5. Observe the command response and independently reload persisted state.

The persistence fence correctly rejects the stale write, but the command
reported ``'✓ Goal cleared.'`` with ``error=False`` while the durable row was
still ``active``.

Invariant under test:

    No externally observable successful mutation result may be emitted unless
    the corresponding authoritative state transition has successfully
    committed.

The control case proves a *fresh* manager still clears durably, so a green
result here cannot be satisfied by making clear a no-op.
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


class TestStaleClearResultSemantics:
    """The reviewer's regression, plus the control that keeps it honest."""

    def test_rejected_stale_clear_is_not_reported_as_success(self, hermes_home):
        """A stale writer's rejected clear must not claim success."""
        from hermes_cli.goals import GoalManager, load_goal

        session_id = "synthetic-clear-conflict"

        initial = GoalManager(session_id)
        initial.set("synthetic objective")

        # A second, independent manager loads the SAME generation.
        stale = GoalManager(session_id)

        # A third writer mutates, advancing the durable state.
        GoalManager(session_id).add_subgoal("new synthetic criterion")

        result = _dispatch(stale, "clear")
        persisted = load_goal(session_id)

        assert persisted is not None, "the goal must not be destroyed by a stale writer"
        assert persisted.status != "cleared", (
            "a stale clear must not stamp 'cleared' onto a newer goal"
        )
        assert result.error, (
            "a rejected clear must surface as an error result, not '✓ Goal cleared.'; "
            f"got output={result.output!r} error={result.error}"
        )
        assert "cleared" not in result.output.lower(), (
            f"a rejected clear must not render a success message; got {result.output!r}"
        )
        assert result.clear_pending is None, (
            "a rejected clear must not request continuation purging"
        )

    def test_fresh_manager_clear_commits_and_reads_back(self, hermes_home):
        """Control: a clear with no competing writer still works."""
        from hermes_cli.goals import GoalManager, load_goal

        session_id = "synthetic-clear-control"

        manager = GoalManager(session_id)
        manager.set("synthetic objective")

        result = _dispatch(manager, "clear")
        persisted = load_goal(session_id)

        assert not result.error, f"a clean clear must not error; got {result.output!r}"
        assert persisted is None or persisted.status == "cleared", (
            f"a clean clear must commit; durable status={getattr(persisted, 'status', None)}"
        )

    def test_rejected_clear_does_not_purge_pending_continuations(self, hermes_home):
        """`clear_pending` is a downstream side effect; a rejected write must not request it."""
        from hermes_cli.goals import GoalManager

        session_id = "synthetic-clear-pending"

        GoalManager(session_id).set("synthetic objective")
        stale = GoalManager(session_id)
        GoalManager(session_id).add_subgoal("newer criterion")

        result = _dispatch(stale, "clear")

        assert result.error
        assert result.clear_pending is None
