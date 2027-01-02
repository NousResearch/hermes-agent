"""A turn that waits for its provider (a 429 with ``retry-after: 75``) tells the editor, outside the answer, and
only while it waits."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from agent.status_output import StatusOutputMixin
from agent.turn_recovery import compute_error_backoff
from agent.turn_recovery_autorecover import _announce_wait
from gateway.config import Platform

WAIT = "⏳ rate limited — resets in ~1m, retrying in 75s (attempt 1/3)"


def _gateway_turn():
    """An agent wired as the gateway wires a viewer's turn, and the events its callbacks publish."""
    from gateway import local_viewer_events
    published = []
    turn = SimpleNamespace(_ctx=SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL), user_config={}),
                           _publish_execution=lambda kind, payload: published.append((kind, payload)))
    agent = MagicMock()
    for name in ("_emit_diagnostic_wait", "_emit_wait_notice", "_call_callback"):
        setattr(agent, name, getattr(StatusOutputMixin, name).__get__(agent))
    local_viewer_events.wire(turn, agent)
    return agent, published


def _rate_limited(agent, retry_after):
    error = Exception("HTTP 429")
    error.response = SimpleNamespace(headers={"retry-after": str(retry_after)})
    compute_error_backoff(agent, error, retry_count=1, max_retries=3, is_rate_limited=True, is_zai_coding_overload=False,
                          base_url="https://example.test/v1", model="test/model")


@pytest.mark.asyncio
@pytest.mark.parametrize("capabilities", [{}, {"session": {"notices": {}}}], ids=["any-client", "notices"])
async def test_a_provider_wait_is_shown_outside_the_answer_and_spinner_text_is_not(monkeypatch, capabilities):
    real_sleep = asyncio.sleep
    gateway_agent, published = _gateway_turn()
    acp_agent, wire = GatewayACPAgent(), AsyncMock()
    acp_agent._snapshots["s"] = {}
    acp_agent._conn = SimpleNamespace(session_update=wire.session_update, _conn=wire)
    acp_agent._observe_client_message(SimpleNamespace(direction="incoming", message={
        "method": "initialize", "params": {"clientCapabilities": capabilities}}))

    async def project(kind, payload):
        await acp_agent._project({"session_id": "s", "admission_id": "a", "type": kind, "payload": payload})

    async def shown(*ending):
        """What the editor gets for the agent's newest lines, then ``ending``, once hours have passed."""
        for frame in [*published, *ending]:
            await project(*frame)
        published.clear()
        for _ in range(20):
            await real_sleep(0)
        updates = [call.kwargs["update"].model_dump(by_alias=True) for call in wire.session_update.await_args_list]
        updates = [call.args[1]["update"] for call in wire.send_notification.await_args_list] + updates
        wire.reset_mock()
        return updates

    monkeypatch.setattr(asyncio, "sleep", lambda _seconds: real_sleep(0))
    gateway_agent.thinking_callback("(◕‿◕) pondering...")
    _rate_limited(gateway_agent, 75)
    waiting = await shown()
    assert len(waiting) == 2, waiting  # the wait and one refresh, then the retry runs; never the spinner
    if capabilities:
        assert waiting[0] == {"sessionUpdate": "notice", "severity": "info", "title": WAIT}
    else:
        assert waiting[0]["sessionUpdate"] == "agent_thought_chunk" and waiting[0]["content"]["text"] == WAIT + "\n"

    # A wait that is over says nothing, however long the model then takes to answer.
    _rate_limited(gateway_agent, 2)
    assert await shown() == []
    for over in (("status.update", {"kind": "lifecycle", "text": "🌐 Network back after 3s — continuing."}),
                 ("error", {"message": "boom"}), ("session.replay_gap", {})):
        _announce_wait(gateway_agent, ("api.example.test", 443), 3600, 0)
        acp_agent._gateway = AsyncMock()
        acp_agent._gateway.rpc.return_value = {"pending": [], "prompts": [], "wait_notice": None}
        assert await shown(over) == [], over

    answer = await shown(("message.delta", {"text": "ANSWER"}),
                         ("message.complete", {"text": "ANSWER", "outcome": "completed"}))
    assert [(update["sessionUpdate"], update["content"]["text"]) for update in answer] == [
        ("agent_message_chunk", "ANSWER")]
    assert answer[0]["messageId"] != waiting[0].get("messageId")
