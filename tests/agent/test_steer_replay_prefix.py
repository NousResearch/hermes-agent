"""A /steer never makes the next request diverge from the one before it.

The provider prompt cache only hits when each request starts with the bytes of the previous one.
The live transcript is flushed append-only to state.db and the next turn is rebuilt from there, so
a steer row placed anywhere but the live tail (before an earlier turn's final answer, or behind a
redirect correction) makes the rebuilt request differ from the last live request. Each case runs a
real agent against a real SessionDB, reloads the session from the store, runs the next turn, and
requires that turn's first request to start with the previous turn's last request, row for row.
"""

from __future__ import annotations

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from agent.prompt_builder import STEER_MARKER_OPEN
from hermes_state import SessionDB
from run_agent import AIAgent
from tests.agent.test_run_agent import _mock_response
from tools.registry import registry

_TOOL = "steer_replay_prefix_probe"
_TOOL_SCHEMA = {
    "name": _TOOL,
    "description": "probe tool for the steer replay-prefix tests",
    "parameters": {"type": "object", "properties": {}, "required": []},
}
registry.register(
    name=_TOOL, toolset="utility", schema=_TOOL_SCHEMA,
    handler=lambda args, **_kw: "probe ok", override=True,
)

SESSION = "steer-replay-prefix"
STEER = "STEER_NOTE_TEXT"
REDIRECT = "REDIRECT_NOTE_TEXT"


def _agent(db: SessionDB) -> AIAgent:
    with (
        patch("model_tools.get_tool_definitions", return_value=[{"type": "function", "function": _TOOL_SCHEMA}]),
        patch("model_tools.check_toolset_requirements", return_value={}),
        patch("agent.process_bootstrap.OpenAI"),
        patch("agent.model_metadata.fetch_model_metadata", return_value={}),
    ):
        agent = AIAgent(
            api_key="test-key-1234567890", base_url="https://openrouter.ai/api/v1", model="test/model",
            quiet_mode=True, skip_context_files=True, skip_memory=True, session_db=db, session_id=SESSION,
        )
    agent.client = MagicMock()
    agent._disable_streaming = True
    agent._cached_system_prompt = "You are helpful."
    agent._use_prompt_caching = False
    agent.tool_delay = 0
    agent.compression_enabled = False
    agent.save_trajectories = False
    # A redirect earns a background review: its thread would outlive the test, waiting hours for a network it never gets.
    agent._spawn_background_review = MagicMock()
    return agent


def _tool_call_response(call_id: str):
    call = SimpleNamespace(id=call_id, type="function", function=SimpleNamespace(name=_TOOL, arguments="{}"))
    return _mock_response(content=None, finish_reason="tool_calls", tool_calls=[call])


def _scripted(agent: AIAgent, script):
    """Record every request's messages; ``script(n, agent)`` returns (or raises) reply ``n``."""
    requests: list[list[dict]] = []

    def call(api_kwargs):
        requests.append(deepcopy(api_kwargs["messages"]))
        return script(len(requests), agent)

    agent._interruptible_api_call = call
    return requests


def _model_facing(rows):
    return [
        {k: m.get(k) for k in ("role", "content", "tool_calls", "tool_call_id")}
        for m in rows
    ]


def _steer_rows(rows) -> int:
    return sum(1 for m in rows if STEER in str(m.get("content") or ""))


def _new_turn_uses_tool(n, _agent):
    return _tool_call_response("call_2") if n == 1 else _mock_response(content="answer two")


def _new_turn_text_only(_n, _agent):
    return _mock_response(content="answer two")


def _redirect_mid_turn(n, agent):
    if n == 1:
        return _tool_call_response("call_2")
    if n == 2:
        # The steer is accepted first, then the redirect cancels the in-flight request.
        assert agent.steer(STEER) is True
        assert agent.redirect(REDIRECT) is True
        raise InterruptedError("redirect cancelled the in-flight request")
    return _mock_response(content="rebuilt answer")


CASES = {
    # (script for the steered turn, steer before that turn starts?, steer delivered in a request?)
    "steer-before-tool-turn": (_new_turn_uses_tool, True, True),
    "steer-before-text-only-turn": (_new_turn_text_only, True, False),
    "steer-pending-at-redirect": (_redirect_mid_turn, False, True),
}


@pytest.mark.parametrize("case", list(CASES))
def test_next_turn_replays_the_previous_request_as_its_prefix(tmp_path, case):
    script, steer_first, delivered = CASES[case]
    db = SessionDB(tmp_path / "state.db")
    try:
        agent = _agent(db)
        # Previous turn used a tool, so its tool row is the newest tool row in the transcript.
        _scripted(agent, lambda n, _a: _tool_call_response("call_1") if n == 1 else _mock_response(content="answer one"))
        first = agent.run_conversation("first task")
        assert first["completed"] is True

        if steer_first:
            assert agent.steer(STEER) is True
        steered_requests = _scripted(agent, script)
        second = agent.run_conversation("second task", conversation_history=first["messages"])
        assert second["completed"] is True

        # Reload from the store, as a host does for the next turn, and run it on a fresh agent.
        reloaded = db.get_messages_as_conversation(SESSION)
        next_agent = _agent(db)
        next_requests = _scripted(next_agent, lambda _n, _a: _mock_response(content="answer three"))
        third = next_agent.run_conversation("third task", conversation_history=reloaded)
        assert third["completed"] is True

        last = _model_facing(steered_requests[-1])
        replay = _model_facing(next_requests[0])
        assert replay[: len(last)] == last

        # Delivered exactly once: as a row the model saw, or handed back to the host.
        handed_back = sum(STEER in (r.get("pending_steer") or "") for r in (second, third))
        assert (_steer_rows(next_requests[0]), handed_back) == ((1, 0) if delivered else (0, 1))
        if not delivered:
            assert second["pending_steer"] == STEER
    finally:
        db.close()
