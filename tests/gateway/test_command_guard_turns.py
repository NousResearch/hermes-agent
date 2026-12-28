"""#176036: until /stop, /new or /reset has sent its reply, the guard it put on the session is set. The turn it ended must see that (it also
cuts off streaming speech); the next queued turn, which can be running by then, must not."""
import asyncio
from unittest.mock import MagicMock

import pytest

from gateway.run import GatewayRunner
from gateway.turn_context import TurnContext
from tests.gateway.test_active_session_command_authz import OWNER, _busy_session, _send_and_settle


async def _interrupted(adapter, key, *, current):
    """One look of the gateway's interrupt check for a turn: (its agent was interrupted, its speech was cut off)."""
    gateway, agent, speech = object.__new__(GatewayRunner), MagicMock(), MagicMock()
    gateway._delivery_adapter_for = lambda _source: adapter
    turn = TurnContext(session_key=key, agent_holder=[agent], streaming_tts_consumer_holder=[speech], _run_still_current=lambda: current)
    await gateway._run_agent_backup_interrupt_check(turn, asyncio.Event(), MagicMock())
    return agent.interrupt.called, speech.abort.called


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/stop", "/new", "/reset"])
async def test_a_replying_command_stops_the_turn_it_ended_and_not_the_next(command):
    adapter, runner, key, _task = await _busy_session()
    seen = {}

    async def handle(event):
        reply = await runner.handle(event)
        await adapter.interrupt_session_activity(key, "!room:hs")  # as GatewayRunner._interrupt_and_clear_session does
        seen["ended"] = await _interrupted(adapter, key, current=False)
        seen["next"] = await _interrupted(adapter, key, current=True)
        return reply
    adapter.set_message_handler(handle)
    await _send_and_settle(adapter, runner, OWNER, command)
    assert seen == {"ended": (True, True), "next": (False, False)}
