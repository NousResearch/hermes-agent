"""A local (Desktop/TUI) long-running turn gets its heartbeat as a thinking.delta wait line.

``LocalSessionAdapter.send()`` only acknowledges — ``TurnRunner`` owns the canonical event
stream — so the gateway's messaging "still working" heartbeat never reached local viewers.
For ``Platform.LOCAL`` the heartbeat is now published as the canonical wait line
(``thinking.delta``); messaging routes keep the adapter send/edit path unchanged.
"""
import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from gateway.config import Platform
from gateway.run import GatewayRunner
from gateway.turn_context import TurnContext


def _setup(source, adapter, *, with_turn_runner=True):
    runner = object.__new__(GatewayRunner)
    runner._running_agents = {}
    runner._draining = runner._restart_requested = False
    runner._delivery_adapter_for = lambda source: adapter
    runner._agent_activity_summary = staticmethod(lambda agent: None)
    agent = MagicMock()
    runner._running_agents["sess"] = agent
    runner._sessions = {"sess": SimpleNamespace(turn=SimpleNamespace(agent=agent))}
    disp = MagicMock()
    disp._display_surface_mode.return_value = "on"
    disp.resolve_display_setting.return_value = False
    ctx = TurnContext(source=source, session_key="sess")
    ctx.agent_holder[0] = agent
    turn_runner = MagicMock() if with_turn_runner else None
    return runner, disp, ctx, agent, turn_runner


@pytest.mark.asyncio
async def test_local_long_running_heartbeat_publishes_thinking_delta(monkeypatch):
    monkeypatch.setenv("HERMES_AGENT_NOTIFY_INTERVAL", "0.01")
    adapter = MagicMock()
    adapter.send = AsyncMock(return_value=SimpleNamespace(success=True, message_id="hb-1"))
    adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True))
    source = SimpleNamespace(chat_id="local-chat", platform=Platform.LOCAL)
    runner, disp, ctx, _agent, turn_runner = _setup(source, adapter)

    published = []

    def publish(event_type, payload):
        published.append((event_type, payload))
        runner._restart_requested = True  # one heartbeat is enough

    turn_runner._publish_execution.side_effect = publish

    await asyncio.wait_for(
        runner._run_agent_notify_long_running(disp, ctx, [None], turn_runner), 5
    )

    assert len(published) == 1
    event_type, payload = published[0]
    assert event_type == "thinking.delta"
    assert payload["text"].startswith("⏳ still waiting on agent — ")
    adapter.send.assert_not_awaited()
    adapter.edit_message.assert_not_awaited()


@pytest.mark.asyncio
async def test_messaging_heartbeat_still_uses_the_adapter(monkeypatch):
    monkeypatch.setenv("HERMES_AGENT_NOTIFY_INTERVAL", "0.01")
    adapter = MagicMock()

    async def send_then_stop(chat_id, text, **kw):
        runner._restart_requested = True
        return SimpleNamespace(success=True, message_id="hb-1")

    adapter.send = AsyncMock(side_effect=send_then_stop)
    adapter.edit_message = AsyncMock(return_value=SimpleNamespace(success=True))
    source = SimpleNamespace(chat_id="c", platform=Platform.TELEGRAM)
    runner, disp, ctx, _agent, turn_runner = _setup(source, adapter)

    await asyncio.wait_for(
        runner._run_agent_notify_long_running(disp, ctx, [None], turn_runner), 5
    )

    assert adapter.send.await_count == 1
    turn_runner._publish_execution.assert_not_called()
