"""Bounded peer wakes: siblings ask a finished reviewer follow-ups through their owner.

Real peer activity: the asking children call ``delegate_task(action='ask_peer')`` from inside their own runs; registry,
durable ledger, owner continue, dispatch and completion delivery are the real ones. Only the model is scripted.
"""

import json
import sqlite3
import threading
from unittest.mock import patch

import hermes_yaml as yaml
import pytest

from tests.tools.test_delegate_continue import (  # _empty_completion_queue: the autouse fixture drains completions
    _completion, _empty_completion_queue, _parent, _ScriptedModel,
)
from tests.tools.test_delegate_resumable import _db_rows
from tests.waiting import wait_until


class _PeerModel(_ScriptedModel):
    """Children whose goal starts with ``ask:<n>`` wait for ``go`` and then ask the reviewer question ``n``;
    a goal ``stoppable`` waits for ``go`` and reports interrupted once its owner stopped it."""

    def __init__(self):
        super().__init__()
        self.go, self.target, self.asks = threading.Event(), None, []

    def __call__(self, **kw):
        child = super().__call__(**kw)
        inner = child.run_conversation.side_effect

        def run_conversation(user_message, conversation_history=None, **rest):
            from agent.subagents.spawn import delegate_task
            if "ask:" in user_message or "stoppable" in user_message:
                assert self.go.wait(10)
            if "ask:" in user_message:
                question = "question " + user_message.rsplit("ask:", 1)[1].strip()
                self.asks.append(json.loads(delegate_task(action="ask_peer", subagent_id=self.target,
                                                          message=question, parent_agent=child)))
            if "stoppable" in user_message and getattr(child, "_delegate_stop_requested", False) is True:
                return {"final_response": "", "interrupted": True, "completed": False, "api_calls": 1}
            return inner(user_message, conversation_history, **rest)

        child.run_conversation.side_effect = run_conversation
        return child


def _config(home, **peer_wake):
    (home / "config.yaml").write_text(yaml.safe_dump({"delegation": {"peer_wake": peer_wake}}), encoding="utf-8")


def _dispatch(parent, *goals):
    from agent.subagents.spawn import delegate_task
    out = json.loads(delegate_task(tasks=[{"goal": g} for g in goals], background=True, parent_agent=parent))
    assert out["status"] == "dispatched", out
    return out["subagent_ids"], out["delegation_id"]


def _ask_both(parent, model, reviewer):
    from agent.subagents.spawn import delegate_task
    model.target = reviewer
    from agent.subagents.registry import _active_subagents
    (a, b), deleg = _dispatch(parent, "peer ask:1", "peer ask:2")
    wait_until(lambda: a in _active_subagents and b in _active_subagents, what="both askers running")
    approved = json.loads(delegate_task(action="approve_peer", subagent_id=reviewer, message=f"{a}, {b}",
                                        parent_agent=parent))
    assert approved.get("status") == "approved", approved
    model.go.set()
    _completion(deleg)
    return a, b


def test_two_peers_asking_an_idle_reviewer_get_one_follow_up_with_both_questions():
    from hermes_constants import get_hermes_home
    _config(get_hermes_home(), coalesce_seconds=1.0)
    model, parent = _PeerModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        (reviewer,), first = _dispatch(parent, "review the parser")
        _completion(first)
        a, b = _ask_both(parent, model, reviewer)
        assert sorted(x["status"] for x in model.asks) == ["queued", "queued"], model.asks
        wait_until(lambda: len(model.turns) == 4, what="the reviewer's follow-up turn")
        wait_until(lambda: _db_rows(parent)[reviewer][0] == "completed", what="the follow-up's finish")

    follow_ups = [t for t in model.turns if t["session_id"] == model.turns[0]["session_id"]][1:]
    assert len(follow_ups) == 1, [t["message"] for t in follow_ups]
    text = follow_ups[0]["message"]
    assert "question 1" in text and "question 2" in text and a in text and b in text
    assert follow_ups[0]["history"][0]["content"].endswith("review the parser")  # its own conversation resumed
    # The woken reviewer is one hop down the chain: with the default max_hops=1 it cannot wake anyone itself.
    assert model.builds[-1]["session_id"] == model.turns[0]["session_id"]


@pytest.mark.parametrize("closed", ["stopped", "expired"])
def test_a_stopped_or_expired_reviewer_stays_closed(closed):
    from agent.subagents.spawn import delegate_task
    from hermes_constants import get_hermes_home
    _config(get_hermes_home(), coalesce_seconds=0.2)
    model, parent = _PeerModel(), _parent()
    with patch("run_agent.AIAgent", side_effect=model):
        if closed == "stopped":
            (reviewer,), first = _dispatch(parent, "stoppable review")
            from agent.subagents.registry import _active_subagents
            wait_until(lambda: reviewer in _active_subagents, what="the reviewer running")
            stopped = json.loads(delegate_task(action="stop", subagent_id=reviewer, parent_agent=parent))
            assert stopped.get("status") == "interrupt_requested", stopped
            model.go.set()
            _completion(first)
            model.go.clear()
        else:
            (reviewer,), first = _dispatch(parent, "review the parser")
            _completion(first)
            conn = sqlite3.connect(get_hermes_home() / "state.db")  # health: allow HX015 -- test ages the record
            with conn:  # its retention window is over
                conn.execute("UPDATE resumable_subagents SET expires_at=1 WHERE subagent_id=?", (reviewer,))
            conn.close()
        turns_before = len(model.turns)
        _ask_both(parent, model, reviewer)
    assert [x.get("status") for x in model.asks] == [None, None], model.asks
    assert all(("stopped" in x["error"]) if closed == "stopped" else ("no longer retained" in x["error"])
               for x in model.asks), model.asks
    reviewer_turns = [t for t in model.turns[turns_before:] if "question" in t["message"]]
    assert reviewer_turns == []
