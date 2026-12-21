"""An ACP session runs a /steer the turn handed back unplaced (``result["pending_steer"]``) as its
next prompt turn, as literal text: ``/help`` is the user's words, never the slash command. After
the user's own cancel the steer is not run; it comes back to the client as a visible message.

These drive the real ``HermesACPAgent.prompt``; only the agent's turn is scripted.
"""

from __future__ import annotations

import threading
from unittest.mock import AsyncMock, MagicMock

import pytest

import acp
from acp.schema import TextContentBlock
from acp_adapter.server import HermesACPAgent
from acp_adapter.session import SessionManager


@pytest.fixture()
def server():
    manager = SessionManager(agent_factory=lambda: MagicMock(name="MockAIAgent"))
    return HermesACPAgent(session_manager=manager), manager


def _wire(server, state, script):
    seen: list = []
    events: list = []
    script = list(script)

    def run_conversation(**kwargs):
        seen.append(kwargs["user_message"])
        result = script.pop(0) if script else {"final_response": "done", "messages": []}
        return result(state) if callable(result) else result

    state.agent.run_conversation = run_conversation
    state.agent.model, state.agent.provider = "test-model", "openrouter"
    conn = MagicMock(spec=acp.Client)

    async def _record(_sid, update):
        events.append(update)

    conn.session_update = AsyncMock(side_effect=_record)
    server._conn = conn
    return seen, events


def _texts(events):
    return [getattr(getattr(update, "content", None), "text", "") for update in events]


@pytest.mark.asyncio
@pytest.mark.parametrize("steer", ["/help", "also check the tests"])
async def test_handed_back_steer_runs_as_the_next_literal_prompt(server, steer):
    server, manager = server
    resp = await server.new_session(cwd=".")
    state = manager.get_session(resp.session_id)
    seen, _events = _wire(server, state, [
        {"final_response": "first", "messages": [], "pending_steer": steer},
        {"final_response": "second", "messages": []},
    ])

    await server.prompt(prompt=[TextContentBlock(type="text", text="hi")], session_id=resp.session_id)

    assert seen == ["hi", steer], "the handed-back steer was not run as the next turn, as text"
    assert state.queued_prompts == []
    assert state.is_running is False


@pytest.mark.asyncio
async def test_a_steer_handed_back_by_a_stopped_turn_is_returned_visibly(server):
    server, manager = server
    resp = await server.new_session(cwd=".")
    state = manager.get_session(resp.session_id)
    state.cancel_event = threading.Event()

    def stopped_turn(st):
        st.cancel_event.set()  # the user's Stop arrived while the turn ran
        return {"final_response": None, "messages": [], "interrupted": True, "pending_steer": "late steer"}

    seen, events = _wire(server, state, [stopped_turn])
    response = await server.prompt(prompt=[TextContentBlock(type="text", text="hi")], session_id=resp.session_id)

    assert response.stop_reason == "cancelled"
    assert seen == ["hi"], "a new turn started after the user's Stop"
    assert any("late steer" in text for text in _texts(events)), "the steer vanished without a trace"


@pytest.mark.asyncio
async def test_a_cancel_while_the_final_reply_is_sent_keeps_the_steer_from_running(server):
    """The user's Stop can land while ``_finish_turn`` awaits the final-reply update: the steer
    handed back by that turn must not start a turn, and comes back visibly instead."""
    server, manager = server
    resp = await server.new_session(cwd=".")
    state = manager.get_session(resp.session_id)
    state.cancel_event = threading.Event()
    seen, events = _wire(server, state, [
        {"final_response": "first reply", "messages": [], "pending_steer": "my steer"},
    ])
    record = server._conn.session_update.side_effect

    async def stop_during_final_reply(sid, update):
        await record(sid, update)
        if getattr(getattr(update, "content", None), "text", None) == "first reply":
            assert state.is_running
            await server.cancel(sid)

    server._conn.session_update = AsyncMock(side_effect=stop_during_final_reply)
    await server.prompt(prompt=[TextContentBlock(type="text", text="first")], session_id=resp.session_id)

    assert seen == ["first"], "the steer started a turn after the user's Stop"
    assert state.queued_prompts == []
    assert any("my steer" in text for text in _texts(events)), "the steer vanished without a trace"
