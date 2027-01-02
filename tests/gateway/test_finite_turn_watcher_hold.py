"""A finite turn (``chat -q`` / ``-z``) takes its own process completion; the gateway watcher for the
same process holds off until that turn ends, then delivers only a completion the turn did not take.
Without the hold the watcher's follow-up and the turn's own copy deliver one exit twice; without
the watcher a completion that lands after the client exits is lost."""

import asyncio
import contextvars
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent.completion_notices import rendering
from gateway.session_finite import finite_turn_scope, held_for_finite_turn, hold_for_finite_turn
from terminal_backends.process_registry import process_registry


def _runner():
    from gateway.run import GatewayRunner
    runner = object.__new__(GatewayRunner)
    runner._load_background_notifications_mode = lambda: "concise"
    runner._build_process_completion_event = lambda watcher, session, session_id: {"type": "completion", "session_id": session_id}
    runner._launching_turn_active = AsyncMock(return_value=False)
    runner._enqueue_process_completion_notification = AsyncMock(return_value=True)
    return runner


@pytest.fixture
def exited(monkeypatch):
    """One exited notify process; ``ticks`` is set once the watcher has looked at it three times."""
    session = SimpleNamespace(id="proc_held", exited=True, exit_code=0, output_buffer="done",
                              owner_task_id="", task_id="")
    ticks = asyncio.Event()
    seen = [0]

    def get(session_id):
        seen[0] += 1
        if seen[0] >= 3:
            ticks.set()
        return session if session_id == session.id else None

    monkeypatch.setattr(process_registry, "get", get)
    monkeypatch.setattr(process_registry, "is_completion_consumed", lambda sid: sid in consumed)
    monkeypatch.setattr(rendering, "should_surface_notification", lambda _evt: True)
    monkeypatch.setattr(rendering, "format_process_notification", lambda _evt: "[IMPORTANT: done]")
    consumed = set()
    return SimpleNamespace(session=session, ticks=ticks, consumed=consumed)


def _watcher(session):
    return {"session_id": session.id, "check_interval": 0.01, "platform": "local", "chat_id": "c1",
            "thread_id": "", "session_key": "agent:main:local:dm:c1", "notify_on_complete": True}


@pytest.mark.asyncio
async def test_a_held_completion_waits_for_the_turn_and_is_delivered_once_after(exited):
    runner = _runner()
    with finite_turn_scope(True):
        hold_for_finite_turn(exited.session)
        task = asyncio.create_task(runner._watch_process(_watcher(exited.session)))
        await asyncio.wait_for(exited.ticks.wait(), 10)
        runner._enqueue_process_completion_notification.assert_not_awaited()
    await asyncio.wait_for(task, 10)  # the turn ended without taking it: the watcher writes it
    runner._enqueue_process_completion_notification.assert_awaited_once()


@pytest.mark.asyncio
async def test_a_completion_the_turn_took_is_never_delivered_again(exited):
    runner = _runner()
    with finite_turn_scope(True):
        hold_for_finite_turn(exited.session)
        task = asyncio.create_task(runner._watch_process(_watcher(exited.session)))
        await asyncio.wait_for(exited.ticks.wait(), 10)
        exited.consumed.add(exited.session.id)  # the finite stop gate drained it
    await asyncio.wait_for(task, 10)
    runner._enqueue_process_completion_notification.assert_not_awaited()


@pytest.mark.asyncio
async def test_the_gateway_keeps_running_while_a_completion_is_masked(exited):
    """Masking a build's 200,000 characters takes about 0.2 s; on the event loop every chat stood still for it."""
    runner, loop, running = _runner(), asyncio.get_running_loop(), threading.Event()

    def build(watcher, session, session_id):
        loop.call_soon_threadsafe(running.set)
        assert running.wait(10), "the event loop stood still while the output was masked"
        return {"type": "completion", "session_id": session_id}

    runner._build_process_completion_event = build
    await asyncio.wait_for(runner._watch_process(_watcher(exited.session)), 30)
    runner._enqueue_process_completion_notification.assert_awaited_once()


@pytest.mark.asyncio
async def test_completions_of_one_chat_masked_at_once_are_ready_together():
    """A short output waits for a long one of its chat, or the agent runs an extra turn; other chats do not wait."""
    from agent.completion_notices.offload import built_with_siblings
    from tests.waiting import async_wait_until
    builds, release, ready = {}, threading.Event(), []

    def build(name):
        assert name != "long" or release.wait(30)
        return {"name": name}

    async def masked(name, chat):
        ready.append((await built_with_siblings(builds, chat, build, name))["name"])

    async with asyncio.TaskGroup() as group:
        for name, chat in (("long", "c1"), ("short", "c1"), ("other chat", "c2")):
            group.create_task(masked(name, chat))
        await async_wait_until(lambda: ready and len(builds) == 1, what="only the long output still being masked")
        assert ready == ["other chat"]
        release.set()
    assert sorted(ready[1:]) == ["long", "short"] and not builds


@pytest.mark.asyncio
async def test_a_result_the_agent_reads_while_it_is_masked_is_not_delivered_again(exited):
    runner = _runner()

    def build(watcher, session, session_id):
        exited.consumed.add(session_id)
        return {"type": "completion", "session_id": session_id}

    runner._build_process_completion_event = build
    await asyncio.wait_for(runner._watch_process(_watcher(exited.session)), 30)
    runner._enqueue_process_completion_notification.assert_not_awaited()


def test_a_worker_that_outlives_its_turn_cannot_hold_the_watcher():
    """A tool worker the executor left running past its grace period may register the hold after
    the turn ended; nothing would release it, so the closed turn refuses it."""
    late = SimpleNamespace(id="proc_late")
    with finite_turn_scope(True):
        worker_context = contextvars.copy_context()  # what a tool worker thread inherits
    worker_context.run(hold_for_finite_turn, late)
    assert not held_for_finite_turn(late.id)


def test_the_gateway_drain_leaves_a_held_completion_for_its_turn():
    """The gateway's periodic queue drain drops process completions (the per-process watcher owns
    them). A one-shot turn's own process exiting while the model is still thinking must survive that
    drain, or the stop gate finds nothing to deliver and the answer goes out without the result."""
    from queue import Queue

    from gateway.run import _drain_gateway_watch_events
    held, other = SimpleNamespace(id="proc_turn_owned"), SimpleNamespace(id="proc_unheld")
    queue = Queue()
    for sid in (held.id, other.id):
        queue.put({"type": "completion", "session_id": sid})
    with finite_turn_scope(True):
        hold_for_finite_turn(held)
        assert _drain_gateway_watch_events(queue) == []
        assert [evt["session_id"] for evt in list(queue.queue)] == [held.id]
    _drain_gateway_watch_events(queue)  # the turn ended: the watcher owns it again
    assert queue.empty()


def test_a_completion_the_drain_puts_back_never_reads_as_gone(monkeypatch):
    """The stop gate runs on the agent's thread while the gateway drains the queue. An event the drain
    hands back must count as pending the whole time, or the gate ends the one-shot without it."""
    from terminal_backends import hosted_scope
    from agent.completion_notices.awaiting import awaits_notification
    from gateway.run import _drain_gateway_watch_events
    from terminal_backends.process_registry import ProcessRegistry

    registry = ProcessRegistry()
    registry.completion_queue.put({"type": "completion", "session_id": "proc_turn", "owner_task_id": "owner_turn"})
    seen = []

    def gate_reads_mid_drain(_evt):
        seen.append(awaits_notification(registry, ["owner_turn"]))
        return True

    monkeypatch.setattr(hosted_scope, "event_visible", gate_reads_mid_drain)
    with finite_turn_scope(True):
        hold_for_finite_turn(SimpleNamespace(id="proc_turn"))
        _drain_gateway_watch_events(registry.completion_queue)
    assert seen == [True]
    assert awaits_notification(registry, ["owner_turn"])  # back on the queue
