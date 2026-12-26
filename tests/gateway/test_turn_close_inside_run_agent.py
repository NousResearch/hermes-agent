"""GC closing a turn suspended inside the real ``_run_agent`` is an abandonment, not a failed turn.

Its cleanup awaited background tasks, so the close became a RuntimeError (and a queued follow-up's
ContextVar reset a ValueError) that reached the failure hook and the warning-display lookup, which
can wait on plugin discovery from inside a registry lock.
"""

import asyncio
import threading
from collections import OrderedDict

import pytest

from gateway.platforms.base import MessageEvent, MessageType
from tests.gateway.test_queued_followup_processing_hooks import (
    SESSION_KEY, HookRecordingAdapter, _install_fake_agent, _make_runner, _source)


async def _drive_until(coro, done) -> None:
    """Step *coro* like a Task would, without leaving a pending Task that owns it once closed."""
    while not done():
        future = coro.send(None)
        if future is not None:
            future._asyncio_future_blocking = False
            await asyncio.wait({future}, timeout=0.05)


@pytest.mark.parametrize("queued", [False, True, "preparing"])
def test_closing_turn_inside_run_agent_is_not_a_failure(monkeypatch, tmp_path, queued):
    entered, release, calls = threading.Event(), threading.Event(), []

    class _BlockingAgent:
        def __init__(self, **kwargs):
            self.tools = []

        def run_conversation(self, message, conversation_history=None, task_id=None, **_kwargs):
            calls.append(message)
            if not (queued and len(calls) == 1):
                entered.set()
                release.wait(30)
            return {"final_response": message, "messages": [], "api_calls": 1}

    _install_fake_agent(monkeypatch, tmp_path, _BlockingAgent)
    adapter = HookRecordingAdapter()
    runner = _make_runner(adapter)
    notices = []

    async def _notice(event, exc):
        notices.append(repr(exc))

    adapter._notify_turn_error = _notice
    async def handle(event):
        return await runner._run_agent(
            message=event.text, context_prompt="", history=[], source=event.source,
            session_id="sid", session_key=SESSION_KEY)

    adapter._message_handler = runner._standalone_scoped(handle)
    if queued == "preparing":
        from contextvars import ContextVar
        scope = ContextVar("followup")

        async def prepare(**kwargs):
            token = scope.set("preparing")
            try:
                entered.set()
                await asyncio.Event().wait()
            finally:
                scope.reset(token)  # a foreign-context close masks GeneratorExit

        runner._prepare_inbound_message_text = prepare
    if queued:
        runner._handle_message = handle
        adapter._message_handler = runner._make_default_profile_message_handler()
        adapter._pending_messages[SESSION_KEY] = MessageEvent(
            text="follow-up", message_type=MessageType.TEXT, source=_source(), message_id="queued")
    turn = adapter._process_message_in_task(
        MessageEvent(text="first", message_type=MessageType.TEXT, source=_source(), message_id="first"),
        SESSION_KEY)
    loop = asyncio.new_event_loop()
    loop.set_debug(True)
    try:
        loop.run_until_complete(asyncio.wait_for(_drive_until(turn, entered.is_set), 30))
        turn.close()  # what GC does to an abandoned turn: no running loop, no Task stepping it
        assert notices == []
        assert adapter.completed == []
        loop.run_until_complete(asyncio.sleep(0))  # the slot drop runs on the owning loop
        assert SESSION_KEY not in runner._running_agents
    finally:
        release.set()
        loop.run_until_complete(asyncio.sleep(0))  # run callbacks enqueued by the closing thread
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.wait(pending, timeout=5))
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()


@pytest.mark.parametrize("newer_run", [False, True])
def test_closed_turn_stops_its_agent_before_the_session_can_reuse_it(monkeypatch, tmp_path, newer_run):
    """A closed turn whose worker is still inside run_conversation must not hand its slot (and its
    cached agent) to the next message: the agent is interrupted, and slot + cache drop together on
    the owning loop, only while the closed run's generation is still current."""
    entered, release, agents, interrupts = threading.Event(), threading.Event(), [], []
    from hermes_constants import get_hermes_home, reset_hermes_home_override, set_hermes_home_override
    active, peak, homes = {}, {}, []

    class _Agent:
        def __init__(self, **kwargs):
            self.tools = []
            agents.append(self)

        def hard_interrupt(self, message=None):
            homes.append(get_hermes_home())
            interrupts.append((self, message))  # a wedged tool ignores it: the worker keeps running

        def run_conversation(self, message, conversation_history=None, task_id=None, **_kwargs):
            active[self] = active.get(self, 0) + 1
            peak[self] = max(peak.get(self, 0), active[self])
            try:
                if message == "first":
                    entered.set()
                    release.wait(30)
                return {"final_response": message, "messages": [], "api_calls": 1}
            finally:
                active[self] -= 1

    _install_fake_agent(monkeypatch, tmp_path, _Agent)
    adapter = HookRecordingAdapter()
    runner = _make_runner(adapter)
    runner._agent_cache, runner._agent_cache_lock = OrderedDict(), threading.Lock()

    async def handle(event):  # claims a run generation, as _handle_message does
        return await runner._run_agent(
            message=event.text, context_prompt="", history=[], source=event.source, session_id="sid",
            session_key=SESSION_KEY, run_generation=runner._begin_session_run_generation(SESSION_KEY))

    adapter._message_handler = runner._standalone_scoped(handle)
    turn = adapter._process_message_in_task(
        MessageEvent(text="first", message_type=MessageType.TEXT, source=_source(), message_id="first"),
        SESSION_KEY)
    loop = asyncio.new_event_loop()
    try:
        loop.run_until_complete(asyncio.wait_for(_drive_until(turn, entered.is_set), 30))
        cached = runner._agent_cache.get(SESSION_KEY)
        assert cached is not None and cached[0] is agents[0]
        token = set_hermes_home_override(tmp_path / "foreign")
        try:
            turn.close()  # off-loop finalizer must not invoke agent code or acquire cache locks
        finally:
            reset_hermes_home_override(token)
        assert interrupts == []
        assert SESSION_KEY in runner._running_agents  # held until the cache drop runs on the loop
        if newer_run:  # /stop or /new took the session before the loop ran the drop
            runner._begin_session_run_generation(SESSION_KEY)
            newer = runner._running_agents[SESSION_KEY] = object()
        loop.run_until_complete(asyncio.sleep(0))
        assert interrupts == [(agents[0], "Session ended while the turn was running")]
        assert homes == [get_hermes_home()]
        if newer_run:
            assert runner._running_agents[SESSION_KEY] is newer
            assert runner._agent_cache[SESSION_KEY] is cached
            return
        assert SESSION_KEY not in runner._running_agents and SESSION_KEY not in runner._agent_cache
        second = MessageEvent(text="second", message_type=MessageType.TEXT, source=_source(), message_id="2")
        result = loop.run_until_complete(asyncio.wait_for(handle(second), 30))
        assert result["final_response"] == "second"
        assert entered.is_set() and not release.is_set()  # the closed run was still blocked throughout
        assert len(agents) == 2 and agents[1] is not agents[0]
        assert set(peak.values()) == {1}  # no agent ever ran two conversations at once
    finally:
        release.set()
        loop.run_until_complete(asyncio.sleep(0))
        pending = asyncio.all_tasks(loop)
        for task in pending:
            task.cancel()
        if pending:
            loop.run_until_complete(asyncio.wait(pending, timeout=5))
        loop.run_until_complete(loop.shutdown_default_executor())
        loop.close()
