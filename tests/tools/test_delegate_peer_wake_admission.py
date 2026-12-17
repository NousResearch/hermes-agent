"""A peer wake is admitted only as detached background work, and an owner stop after its durable claim wins.

The drain runs on a timer thread, not in the owner's turn: a wake that cannot detach (pool saturated, owner session
closed) must be refused with its claim handed back, never run inline. Real registry, ledger, async pool, session
fence and control plane; only the model is scripted.
"""

import json
from unittest.mock import patch

import pytest

from tests.tools.test_delegate_continue import (  # _empty_completion_queue: the autouse fixture drains completions
    _completion, _empty_completion_queue, _parent,
)
from tests.tools.test_delegate_peer_wake import _config, _dispatch, _PeerModel
from tests.tools.test_delegate_resumable import _db_rows
from tests.waiting import wait_until


def _peer_wake(parent, reviewer):
    from agent.subagents.continuation import continue_subagent
    return json.loads(continue_subagent(reviewer, "question 1 from a peer", parent, background=True, peer_hops=1,
                                        only="completed"))


@pytest.mark.parametrize("blocked", ["saturated", "closed"])
def test_a_peer_wake_that_cannot_detach_is_refused_not_run_inline(blocked):
    from agent.subagents import background
    from agent.subagents.registry import _active_subagents
    from hermes_constants import get_hermes_home
    (get_hermes_home() / "config.yaml").write_text("delegation:\n  max_concurrent_children: 1\n", encoding="utf-8")
    model, parent = _PeerModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        (reviewer,), first = _dispatch(parent, "review the parser")
        _completion(first)
        holder = None
        if blocked == "saturated":  # the one background slot is busy
            (busy,), holder = _dispatch(parent, "stoppable busy")
            wait_until(lambda: busy in _active_subagents, what="the busy child running")
        else:  # the owner's conversation was closed (exit or /new): no new background work
            background.refuse_for_session("closed-owner", parent_session_ids=[parent.session_id])
        try:
            woke = _peer_wake(parent, reviewer)
        finally:
            background.allow_for_session("closed-owner")
            model.stop_go.set()
        if holder:
            _completion(holder)
    assert "Not continued" in woke.get("error", ""), woke
    assert [t for t in model.turns if "peer" in t["message"]] == []  # nothing ran, inline or otherwise
    assert _db_rows(parent)[reviewer][0] == "completed"  # the claim was handed back


def test_an_owner_stop_after_the_claim_and_before_admission_refuses_the_wake():
    """The stop lands while the wake rebuilds the reviewer (claimed, not yet admitted): it is recorded on the claim,
    the wake never runs and the reviewer ends stopped, so later peer asks stay refused."""
    from agent.subagents.spawn import delegate_task
    _config_home_default()
    model, parent = _PeerModel(), _parent()
    stops = []
    with patch("run_agent.AIAgent", side_effect=model):
        (reviewer,), first = _dispatch(parent, "review the parser")
        _completion(first)
        build = model.__call__

        def build_then_stop(**kw):
            child = build(**kw)
            if kw.get("session_id") == model.turns[0]["session_id"]:  # the wake's rebuild of the reviewer
                stops.append(json.loads(delegate_task(action="stop", subagent_id=reviewer, parent_agent=parent)))
            return child

        with patch("run_agent.AIAgent", side_effect=build_then_stop):
            woke = _peer_wake(parent, reviewer)
    assert stops and stops[0].get("status") == "stop_recorded", stops
    assert "error" in woke and "stop" in woke["error"], woke
    assert [t for t in model.turns if "peer" in t["message"]] == []
    assert _db_rows(parent)[reviewer][0] == "stopped"
    again = _peer_wake(parent, reviewer)
    assert "stopped, not completed" in again.get("error", ""), again


def _config_home_default():
    from hermes_constants import get_hermes_home
    _config(get_hermes_home(), coalesce_seconds=0.2)
