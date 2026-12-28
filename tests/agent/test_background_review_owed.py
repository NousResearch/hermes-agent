"""A background review that the next message stops is due again, not lost; Stop and session end cancel it for good."""
import types

import pytest

import run_agent
from agent.background_review import cancel_background_review_for_live_turn, finish_background_review_run
from agent.review_signals import memory_review_due, owe_superseded_review, skill_review_due


@pytest.fixture
def agent(monkeypatch):
    """A parent whose counters were just restarted because a review is being spawned."""
    monkeypatch.setattr(run_agent, "_review_should_defer", lambda *_: False)
    monkeypatch.setattr("agent.background_review.spawn_background_review_thread", lambda *a, **k: ((lambda: None), ""))
    monkeypatch.setattr(run_agent.threading, "Thread", lambda **_: types.SimpleNamespace(start=lambda: None))
    return types.SimpleNamespace(
        _iters_since_skill=0, _skill_nudge_interval=10, _turns_since_memory=0, _memory_nudge_interval=10,
        valid_tool_names={"memory", "skill_manage"}, _memory_store=object(), _maybe_requeue_preempted_review=None)


def _spawn(agent, **kwargs):
    """Start a review whose request phase ends the moment it is cancelled."""
    run_agent.AIAgent._spawn_background_review_now(agent, [], **kwargs)
    agent._background_review_run.request_done.set()
    return agent._background_review_run


def _due(agent):
    return memory_review_due(agent), skill_review_due(agent)


def test_a_review_the_next_message_stops_is_due_again_until_one_gets_through(agent):
    for _ in range(3):
        agent._iters_since_skill = 0
        _spawn(agent, review_skills=True)
        owe_superseded_review(agent, cancel_background_review_for_live_turn(agent))
        assert _due(agent) == (False, True)
        agent._background_review_run = None
    # A user who always answers first does not pay for an attempt on every turn forever.
    agent._iters_since_skill = 0
    _spawn(agent, review_skills=True)
    owe_superseded_review(agent, cancel_background_review_for_live_turn(agent))
    assert _due(agent) == (False, False)

    agent._superseded_reviews = 2
    agent._background_review_run = None
    run = _spawn(agent, review_memory=True)
    run.examined = True
    finish_background_review_run(agent, run)
    assert agent._superseded_reviews == 0 and _due(agent) == (False, False)


def test_stop_and_a_switch_to_another_chat_end_the_debt(agent, monkeypatch):
    """Even when the stopped review has not let go yet, so the next message still finds its run."""
    monkeypatch.setattr("agent.background_review._BACKGROUND_REVIEW_CANCEL_TIMEOUT_SECONDS", 0.01)
    agent.session_id = "first"
    _spawn(agent, review_memory=True, review_skills=True).request_done.clear()
    cancel_background_review_for_live_turn(agent, for_good=True)
    owe_superseded_review(agent, cancel_background_review_for_live_turn(agent))
    assert _due(agent) == (False, False)

    agent._background_review_run = None
    _spawn(agent, review_memory=True, review_skills=True)
    agent.session_id = "second"  # /new
    owe_superseded_review(agent, cancel_background_review_for_live_turn(agent))
    assert _due(agent) == (False, False)


@pytest.mark.parametrize("kwargs", [{"focus": "x"}, {"explicit": True}])
def test_only_automatic_reviews_are_owed(agent, kwargs):
    _spawn(agent, review_memory=True, review_skills=True, **kwargs)
    owe_superseded_review(agent, cancel_background_review_for_live_turn(agent))
    assert _due(agent) == (False, False)
