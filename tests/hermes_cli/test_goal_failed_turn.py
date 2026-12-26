"""A /goal turn that fails on a temporary provider error is retried later; any other failure pauses the goal."""
import time

import pytest

from hermes_cli.goals import manager as goals
from hermes_cli.goals.parked import RETRY_DELAYS
from hermes_cli.loops import goal_blocks_loop_tick


@pytest.fixture
def mgr(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    goals._DB_CACHE.clear()
    manager = goals.GoalManager(session_id="outage")
    manager.set("ship it")
    yield manager
    goals._DB_CACHE.clear()


def _fail(mgr, reason, **extra):
    mgr.state.waiting_until = 0.0  # the previous wait is over
    return mgr.after_failed_turn({"failed": True, "failure_reason": reason, **extra})


def _wait(mgr):
    return round(mgr.state.waiting_until - time.time(), -1) if mgr.state.waiting_until else None


def test_temporary_failures_back_off_then_pause_and_a_judged_turn_starts_over(mgr, monkeypatch):
    for delay in RETRY_DELAYS:
        assert "server_error" in _fail(mgr, "server_error")
        assert (mgr.state.status, _wait(mgr)) == ("active", delay)
    # The user's message got an answer before the timer ran out: the outage is over, so the turn is judged.
    monkeypatch.setattr(goals, "judge_goal", lambda *a, **k: ("continue", "more to do", False, None, False))
    assert mgr.evaluate_after_turn("progress")["should_continue"] is True
    assert (mgr.state.outage_retries, mgr.state.waiting_until) == (0, 0.0)
    for _ in RETRY_DELAYS:
        _fail(mgr, "timeout")
    assert "/goal resume" in _fail(mgr, "timeout")
    assert (mgr.state.status, mgr.state.paused_reason) == ("paused", "turn failed (timeout)")


@pytest.mark.parametrize("reason,reset_in,status,wait", [
    ("billing", 7200, "active", 7230),        # a plan limit that says when it ends
    ("rate_limit", 7 * 86400, "paused", None),  # a weekly limit
    ("billing", None, "paused", None),
    ("auth", None, "paused", None),
    ("interpreter_shutdown", None, "active", None),  # Hermes is closing: the goal is untouched
    ("workspace_unavailable", None, "active", None),  # refused before it ran
    ("invalid_response", None, "active", 60),  # only empty replies
])
def test_the_cause_decides_between_waiting_pausing_and_leaving_the_goal_alone(mgr, reason, reset_in, status, wait):
    extra = {"failure_resets_at": time.time() + reset_in} if reset_in else {}
    _fail(mgr, reason, **extra)
    assert (mgr.state.status, _wait(mgr)) == (status, wait)


def test_a_message_sent_during_the_wait_keeps_the_retry_or_pauses_with_the_new_cause(mgr):
    _fail(mgr, "overloaded")
    planned = mgr.state.waiting_until
    assert mgr.after_failed_turn({"failed": True, "failure_reason": "overloaded"}) == ""
    assert (mgr.state.waiting_until, mgr.state.outage_retries) == (planned, 1)
    assert mgr.after_failed_turn({"failed": True, "failure_reason": "auth"})
    assert (mgr.state.status, mgr.state.paused_reason) == ("paused", "turn failed (auth)")


def test_a_due_loop_does_not_swallow_the_goals_own_wakeup(mgr):
    mgr.wait_for_seconds(60)
    assert goal_blocks_loop_tick("outage") is False
    mgr.state.waiting_until = time.time() - 1
    mgr._save()
    assert goal_blocks_loop_tick("outage") is True
    assert goals.load_goal("outage").parked()
