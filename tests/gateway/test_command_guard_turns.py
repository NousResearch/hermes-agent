"""#176036: until /stop, /new or /reset has sent its reply, the guard it put on the session is set. The turn it ended must see that (its monitor
also cuts off streaming speech); the next queued turn, which can be running by then, must not."""
import asyncio
from unittest.mock import MagicMock

import pytest

from gateway.run import GatewayRunner
from gateway.turn_context import TurnContext
from tests.gateway.test_active_session_command_authz import MEMBER, OWNER, _Adapter, _busy_session, _event, _send_and_settle
from tests.waiting import async_wait_until

ROOM = "!room:hs"


async def _interrupted(adapter, key, *, current, seconds=0.5):
    """Run the gateway's interrupt monitor for a turn: (its agent was interrupted, its speech was cut off)."""
    gateway, agent, speech = object.__new__(GatewayRunner), MagicMock(), MagicMock()
    gateway._delivery_adapter_for = lambda _source: adapter
    turn = TurnContext(session_key=key, agent_holder=[agent], streaming_tts_consumer_holder=[speech], _run_still_current=lambda: current)
    monitor = asyncio.create_task(gateway._run_agent_monitor_for_interrupt(turn, asyncio.Event()))
    await asyncio.sleep(seconds)  # it looks every 0.2 s  # health: allow HX013 -- the monitor polls on a 0.2 s timer; the fixed window is the poll window under test
    monitor.cancel()
    await asyncio.gather(monitor, return_exceptions=True)
    return agent.interrupt.called, speech.abort.called


@pytest.mark.asyncio
@pytest.mark.parametrize("command", ["/stop", "/new", "/reset"])
async def test_a_replying_command_stops_the_turn_it_ended_and_not_the_next(command):
    adapter, runner, key, _task = await _busy_session()
    seen = {}

    async def handle(event):
        reply = await runner.handle(event)
        await adapter.interrupt_session_activity(key, ROOM)  # as GatewayRunner._interrupt_and_clear_session does
        seen["ended"], seen["next"] = await asyncio.gather(
            _interrupted(adapter, key, current=False), _interrupted(adapter, key, current=True))
        return reply
    adapter.set_message_handler(handle)
    await _send_and_settle(adapter, runner, OWNER, command)
    assert seen == {"ended": (True, True), "next": (False, False)}


@pytest.mark.asyncio
async def test_an_interrupt_without_a_command_still_reaches_the_running_turn():
    adapter, _runner, key, task = await _busy_session()
    await adapter.interrupt_session_activity(key, ROOM)  # a relay's /stop has only this path
    assert await _interrupted(adapter, key, current=True) == (True, True)
    task.cancel()


@pytest.mark.asyncio
async def test_an_interrupt_during_a_refused_command_still_reaches_the_running_turn():
    adapter, runner, key, task = await _busy_session()

    async def handle(event):
        reply = await runner.handle(event)  # a member who may not run /stop is told no
        await adapter.interrupt_session_activity(key, ROOM)
        await asyncio.sleep(0.5)  # health: allow HX013 -- keep the refusal reply in flight while the monitor's 0.2 s poll observes the interrupt
        return reply
    adapter.set_message_handler(handle)
    interrupted, _ = await asyncio.gather(
        _interrupted(adapter, key, current=True, seconds=1.2), _send_and_settle(adapter, runner, MEMBER, "/stop"))
    assert interrupted == (True, True) and not task.done()
    task.cancel()


@pytest.mark.asyncio
async def test_a_message_parked_by_the_command_runs_as_a_turn_nobody_interrupted():
    adapter, started, stopped, key = _Adapter(), asyncio.Event(), asyncio.Event(), []

    async def handle(event):
        if event.text == "/stop":
            await adapter.interrupt_session_activity(key[0], ROOM)
            adapter._pending_messages[key[0]] = _event(OWNER, "parked")  # _interrupt_and_clear_session keeps a wake (#114456)
            event.accept_interrupt()
            return "stopped"
        if event.text == "first":
            started.set()
            await asyncio.Event().wait()
        if event.text == "parked":
            await stopped.wait()
            adapter._pending_messages[key[0]] = _event(OWNER, "one more")
        return f"answer to {event.text}"
    adapter.set_message_handler(handle)
    adapter.set_authorization_check(lambda *_a, **_kw: True)
    await adapter.handle_message(_event(OWNER, "first"))
    await asyncio.wait_for(started.wait(), 5)
    key.append(next(iter(adapter._session_tasks)))
    await adapter.handle_message(_event(OWNER, "/stop"))
    stopped.set()
    await async_wait_until(lambda: "answer to one more" in adapter.sent and not adapter._background_tasks, timeout=10)
    assert adapter.sent == ["stopped", "answer to parked", "answer to one more"]
