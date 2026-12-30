"""A command may only delete continuations belonging to a goal it actually ended.

Review finding P2-1 on PR #149859 (https://github.com/NousResearch/hermes-agent/pull/149859#pullrequestreview-6539266442):

    Protecting the persisted goal ROW does not protect downstream continuation
    cleanup. The dispatcher emitted ``clear_pending="clear"`` even when the
    command returned without mutating anything, and the gateway purged by
    route, dropping any synthetic goal event for that session — including the
    continuation of a goal that replaced the one being cleared.

These tests drive the real dispatcher and the real FIFO removal functions
(``_clear_goal_pending_continuations``), not mocks of them, so the schedule is
the production schedule. The durable row is read back through a fresh manager
each time.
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


class _Adapter:
    """Just enough adapter for the FIFO helpers: the pending slot they read and write."""

    def __init__(self) -> None:
        self._pending_messages: dict = {}


def _runner():
    from gateway.config import GatewayConfig
    from gateway.run import GatewayRunner

    runner = object.__new__(GatewayRunner)
    runner.config = GatewayConfig()
    runner.adapters = {}
    return runner


def _wake(text: str, round_key: str | None = None):
    from gateway.platforms.event import MessageEvent, MessageType

    event = MessageEvent(text=text, message_type=MessageType.TEXT)
    if round_key:
        event._goal_round = round_key
    return event


def _goal_wake(goal_text: str, round_key: str):
    return _wake(f"[Continuing toward your standing goal]\nGoal: {goal_text}\n\n", round_key)


def _ordinary():
    from gateway.platforms.event import MessageEvent, MessageType

    return MessageEvent(text="please keep me", message_type=MessageType.TEXT)


def _clear(mgr, command: str = "clear"):
    from hermes_cli.goal_command import dispatch_goal_command

    return dispatch_goal_command(mgr, command, authorize_gate=lambda: None)


def _purge(runner, adapter, key, result):
    """The gateway's effect-consumption boundary, as it now runs."""
    if not result.clear_pending or not result.target_round:
        return 0
    return runner._clear_goal_pending_continuations(key, adapter, result.target_round)


def _queued(adapter, key, runner):
    """Every event still queued for the session: the slot plus its overflow."""
    slot = adapter._pending_messages.get(key)
    return ([slot] if slot is not None else []) + list(runner._overflow_queue(key) or ())


class TestCleanupIsScopedToTheCommittedGoal:
    """The reviewer's two schedules, plus the controls that keep the fix honest."""

    def test_an_absent_target_authorizes_no_cleanup(self, hermes_home):
        """Empty manager → B created and queued → clear: B and its continuation survive."""
        from hermes_cli.goals import GoalManager
        from session_rules.automation import goal_round_key

        sid = "cleanup-empty"
        mgr = GoalManager(sid)  # no goal at all

        b = GoalManager(sid)
        b.set("objective B")
        b_wake = _goal_wake("objective B", goal_round_key(b.state))
        ordinary = _ordinary()
        runner, adapter, key = _runner(), _Adapter(), "slack:U1:C1"
        runner._enqueue_fifo(key, b_wake, adapter)
        runner._enqueue_fifo(key, ordinary, adapter)

        result = _clear(mgr)
        assert not result.error
        assert result.clear_pending is None, "nothing was cleared, so no cleanup was authorized"
        assert result.target_round is None
        assert _purge(runner, adapter, key, result) == 0
        assert set(map(id, _queued(adapter, key, runner))) >= {id(b_wake), id(ordinary)}

    def test_a_clear_of_A_does_not_reach_the_goal_that_replaced_it(self, hermes_home):
        """A cleared successfully → B created and queued before effect consumption.

        This schedule is independent of the stale-CAS rejection: the operation
        committed against the correct old target, and its deferred side effect
        must still not reach the new one.
        """
        from hermes_cli.goals import GoalManager, load_goal
        from session_rules.automation import goal_round_key

        sid = "cleanup-replaced"
        a = GoalManager(sid)
        a.set("objective A")
        a_wake = _goal_wake("objective A", goal_round_key(a.state))
        runner, adapter, key = _runner(), _Adapter(), "slack:U1:C1"
        runner._enqueue_fifo(key, a_wake, adapter)

        result = _clear(a)  # A ends, durably
        assert not result.error, result.output
        durable = load_goal(sid)
        assert durable is not None and durable.status == "cleared"

        # B exists by the time the deferred effect is consumed.
        b = GoalManager(sid)
        b.set("objective B")
        b_wake = _goal_wake("objective B", goal_round_key(b.state))
        ordinary = _ordinary()
        runner._enqueue_fifo(key, b_wake, adapter)
        runner._enqueue_fifo(key, ordinary, adapter)

        assert _purge(runner, adapter, key, result) == 1, "A's own wake is still A's to remove"
        still_queued = _queued(adapter, key, runner)
        assert b_wake in still_queued, "B's continuation must survive A's cleanup"
        assert ordinary in still_queued, "ordinary queued input must survive"
        durable = load_goal(sid)
        assert durable is not None and durable.goal == "objective B"

    def test_a_stale_clear_authorizes_no_cleanup(self, hermes_home):
        """Stale A → B created and queued → clear: conflict, B and its wake survive."""
        from hermes_cli.goals import GoalManager, load_goal
        from session_rules.automation import goal_round_key

        sid = "cleanup-stale"
        GoalManager(sid).set("objective A")
        stale = GoalManager(sid)

        b = GoalManager(sid)
        b.set("objective B")
        b_wake = _goal_wake("objective B", goal_round_key(b.state))
        runner, adapter, key = _runner(), _Adapter(), "slack:U1:C1"
        runner._enqueue_fifo(key, b_wake, adapter)

        result = _clear(stale)

        assert result.error
        assert result.clear_pending is None
        assert result.target_round is None
        assert _purge(runner, adapter, key, result) == 0
        assert b_wake in _queued(adapter, key, runner)
        durable = load_goal(sid)
        assert durable is not None
        assert durable.goal == "objective B" and durable.status == "active"

    def test_a_fresh_clear_still_removes_its_own_continuation(self, hermes_home):
        """Control: the scoping must not turn cleanup into a no-op."""
        from hermes_cli.goals import GoalManager
        from session_rules.automation import goal_round_key

        sid = "cleanup-fresh"
        mgr = GoalManager(sid)
        mgr.set("objective A")
        a_wake = _goal_wake("objective A", goal_round_key(mgr.state))
        ordinary = _ordinary()
        runner, adapter, key = _runner(), _Adapter(), "slack:U1:C1"
        runner._enqueue_fifo(key, a_wake, adapter)
        runner._enqueue_fifo(key, ordinary, adapter)

        result = _clear(mgr)

        assert not result.error, result.output
        assert result.target_round == goal_round_key(mgr.state) if mgr.state else True
        assert _purge(runner, adapter, key, result) == 1
        still_queued = _queued(adapter, key, runner)
        assert a_wake not in still_queued
        assert ordinary in still_queued, "the real queued message must survive"

    def test_a_mixed_queue_keeps_every_unrelated_entry(self, hermes_home):
        """Only the authorized round's events are removed; ordering is preserved."""
        from hermes_cli.goals import GoalManager
        from session_rules.automation import goal_round_key

        sid = "cleanup-mixed"
        mgr = GoalManager(sid)
        mgr.set("objective A")
        a_wake = _goal_wake("objective A", goal_round_key(mgr.state))
        runner, adapter, key = _runner(), _Adapter(), "slack:U1:C1"
        runner._enqueue_fifo(key, a_wake, adapter)
        before = [_ordinary() for _ in range(2)]
        for event in before:
            runner._enqueue_fifo(key, event, adapter)

        result = _clear(mgr)
        assert _purge(runner, adapter, key, result) == 1

        still_queued = _queued(adapter, key, runner)
        assert still_queued == before, "only the authorized round's event may be dropped, in order"

    def test_consuming_the_same_cleanup_twice_is_idempotent(self, hermes_home):
        from hermes_cli.goals import GoalManager
        from session_rules.automation import goal_round_key

        sid = "cleanup-twice"
        mgr = GoalManager(sid)
        mgr.set("objective A")
        a_wake = _goal_wake("objective A", goal_round_key(mgr.state))
        runner, adapter, key = _runner(), _Adapter(), "slack:U1:C1"
        runner._enqueue_fifo(key, a_wake, adapter)

        result = _clear(mgr)
        assert _purge(runner, adapter, key, result) == 1
        assert _purge(runner, adapter, key, result) == 0

        b = GoalManager(sid)
        b.set("objective B")
        b_wake = _goal_wake("objective B", goal_round_key(b.state))
        runner._enqueue_fifo(key, b_wake, adapter)
        assert _purge(runner, adapter, key, result) == 0, "a stale receipt must not reach B"
        assert b_wake in _queued(adapter, key, runner)

    def test_a_missing_round_authorizes_no_deletion(self, hermes_home):
        """A malformed/absent receipt must not fall back to a route-wide purge."""
        from hermes_cli.goals import GoalManager

        sid = "cleanup-no-round"
        mgr = GoalManager(sid)
        mgr.set("objective A")
        runner, adapter, key = _runner(), _Adapter(), "slack:U1:C1"
        stray = _goal_wake("objective A", "some-round")
        runner._enqueue_fifo(key, stray, adapter)

        assert runner._clear_goal_pending_continuations(key, adapter, None) == 0
        assert stray in _queued(adapter, key, runner)


class TestPauseScopesItsOwnCleanup:
    """``/goal pause`` carries the same deferred effect and the same authority."""

    def test_pause_cleanup_is_scoped_to_the_paused_round(self, hermes_home):
        from hermes_cli.goals import GoalManager
        from session_rules.automation import goal_round_key

        sid = "cleanup-pause"
        mgr = GoalManager(sid)
        mgr.set("objective A")
        a_round = goal_round_key(mgr.state)

        result = _clear(mgr, "pause")

        assert not result.error, result.output
        assert result.clear_pending == "pause"
        assert result.target_round == a_round

        # A resume starts a NEW round; its continuation is not the paused round's.
        resumed = GoalManager(sid)
        resumed.resume()
        new_round = goal_round_key(resumed.state)
        assert new_round != a_round
        runner, adapter, key = _runner(), _Adapter(), "slack:U1:C1"
        new_wake = _goal_wake("objective A", new_round)
        runner._enqueue_fifo(key, new_wake, adapter)

        assert _purge(runner, adapter, key, result) == 0
        assert new_wake in _queued(adapter, key, runner)
