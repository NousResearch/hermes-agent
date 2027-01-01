"""A turn that waits for its provider (a 429 with ``retry-after: 75``) tells the editor, outside the answer."""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from acp_adapter.gateway_server import GatewayACPAgent
from gateway.config import Platform
from gateway.warning_notifications import DiagnosticText

WAIT = "⏳ waiting on provider — retrying in 75s (attempt 1/3)"


def _gateway_turn():
    """An agent wired as the gateway wires a viewer's turn, and the events its callbacks publish."""
    from gateway import local_viewer_events
    published = []
    turn = SimpleNamespace(_ctx=SimpleNamespace(source=SimpleNamespace(platform=Platform.LOCAL), user_config={}),
                           _publish_execution=lambda kind, payload: published.append((kind, payload)))
    agent = SimpleNamespace()
    local_viewer_events.wire(turn, agent)
    return agent, published


@pytest.mark.asyncio
@pytest.mark.parametrize("capabilities", [{}, {"session": {"notices": {}}}], ids=["any-client", "notices"])
async def test_a_provider_wait_is_shown_outside_the_answer_and_spinner_text_is_not(monkeypatch, capabilities):
    real_sleep, slept = asyncio.sleep, []

    async def sleep(seconds):  # the announcement and one refresh come at once; then the wait lasts
        slept.append(seconds)
        await real_sleep(0 if len(slept) < 3 else 3600)

    gateway_agent, published = _gateway_turn()
    gateway_agent.thinking_callback("(◕‿◕) pondering...")
    gateway_agent.thinking_callback(DiagnosticText(WAIT))
    acp_agent, wire = GatewayACPAgent(), AsyncMock()
    acp_agent._snapshots["s"] = {}
    acp_agent._conn = SimpleNamespace(session_update=wire.session_update, _conn=wire)
    acp_agent._observe_client_message(SimpleNamespace(direction="incoming", message={
        "method": "initialize", "params": {"clientCapabilities": capabilities}}))

    async def project(kind, payload):
        await acp_agent._project({"session_id": "s", "admission_id": "a", "type": kind, "payload": payload})

    def sent():
        updates = [call.kwargs["update"].model_dump(by_alias=True) for call in wire.session_update.await_args_list]
        return [call.args[1]["update"] for call in wire.send_notification.await_args_list] + updates

    monkeypatch.setattr(asyncio, "sleep", sleep)
    for kind, payload in published:
        await project(kind, payload)
    for _ in range(20):
        await real_sleep(0)
    shown = sent()
    assert len(shown) == 2, shown  # the wait and one refresh; never the spinner
    if capabilities:
        assert shown[0] == {"sessionUpdate": "notice", "severity": "info", "title": WAIT}
    else:
        assert shown[0]["sessionUpdate"] == "agent_thought_chunk" and shown[0]["content"]["text"] == WAIT + "\n"
    await project("message.delta", {"text": "ANSWER"})
    await project("message.complete", {"text": "ANSWER", "outcome": "completed"})
    for _ in range(20):
        await real_sleep(0)
    answer = sent()[2:]
    assert [(update["sessionUpdate"], update["content"]["text"]) for update in answer] == [
        ("agent_message_chunk", "ANSWER")]
    assert answer[0]["messageId"] != shown[0].get("messageId")
