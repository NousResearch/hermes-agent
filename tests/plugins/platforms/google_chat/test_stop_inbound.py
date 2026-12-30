"""Drain-time inbound stop: the drain ends the Pub/Sub pull first, and no acked message is lost.

Regression for #180050.
"""

import asyncio
import concurrent.futures
import contextlib
import json
import threading
from types import SimpleNamespace

import pytest

from gateway.config import PlatformConfig
from gateway.run_runtime import drain_gateway_runtime
from plugins.platforms.google_chat import adapter as google_chat


class _Stream(concurrent.futures.Future):
    """StreamingPullFuture's contract: cancel() only starts the shutdown, and the future resolves later.
    It waits for running callbacks only with ``await_callbacks_on_shutdown``."""

    def __init__(self, await_callbacks_on_shutdown=False):
        super().__init__()
        self._awaits_callbacks = await_callbacks_on_shutdown
        self.callbacks = []

    def _shut_down(self):
        if self._awaits_callbacks:
            concurrent.futures.wait(self.callbacks)
        self.set_result(True)

    def cancel(self):
        if not self.done():
            threading.Thread(target=self._shut_down, daemon=True).start()
        return True


class _Message:
    attributes: dict[str, str] = {}

    def __init__(self, text):
        self.settled = []
        self.data = json.dumps({"chat": {"messagePayload": {"message": {
            "name": f"spaces/S/messages/{text}", "text": text,
            "sender": {"name": "users/1", "email": "u@example.com", "type": "HUMAN"},
            "thread": {"name": "spaces/S/threads/T"},
            "space": {"name": "spaces/S", "spaceType": "DIRECT_MESSAGE"}}}}}).encode()

    def ack(self):
        self.settled.append("ack")

    def nack(self):
        self.settled.append("nack")


@pytest.fixture
def pulling(monkeypatch):
    """A connected adapter with a live pull, a recording handler, and the runner that drains it."""
    monkeypatch.setattr(google_chat, "pubsub_v1", SimpleNamespace(types=SimpleNamespace(FlowControl=dict)))
    monkeypatch.setattr(google_chat, "gax_exceptions", SimpleNamespace(
        Unauthenticated=type("Unauthenticated", (Exception,), {}),
        PermissionDenied=type("PermissionDenied", (Exception,), {})))
    adapter = google_chat.GoogleChatAdapter(PlatformConfig(enabled=True))
    streams, admitted = [], []

    def _subscribe(*_args, await_callbacks_on_shutdown=False, **_kwargs):
        streams.append(_Stream(await_callbacks_on_shutdown))
        return streams[-1]

    async def _handler(event):
        admitted.append(event.text)

    adapter._subscriber = SimpleNamespace(subscribe=_subscribe, close=lambda: None)
    adapter.set_message_handler(_handler)
    runner = SimpleNamespace(session_runtime_descriptor={"state": "running"}, adapters={"google_chat": adapter})
    return SimpleNamespace(adapter=adapter, runner=runner, streams=streams, admitted=admitted)


@contextlib.asynccontextmanager
async def _running(pulling):
    pulling.adapter._loop = asyncio.get_running_loop()
    pulling.adapter._supervisor_task = asyncio.create_task(pulling.adapter._run_supervisor())
    await asyncio.sleep(0)
    assert len(pulling.streams) == 1
    try:
        yield
    finally:
        await pulling.adapter.disconnect()


@pytest.mark.asyncio
async def test_drain_returns_late_messages_to_pubsub_and_keeps_the_stream_closed(pulling):
    async with _running(pulling):
        await drain_gateway_runtime(pulling.runner)

        late = _Message("late")
        await asyncio.to_thread(pulling.adapter._on_pubsub_message, late)
        assert late.settled == ["nack"]  # acked here, it would reach no handler and never come back
        await asyncio.wait_for(pulling.adapter._supervisor_task, 5)
        assert pulling.streams[0].done()
        await pulling.adapter.stop_inbound()  # a second stop is a no-op
    assert len(pulling.streams) == 1


@pytest.mark.asyncio
async def test_drain_admits_a_message_acked_just_before_the_stop(pulling, monkeypatch):
    """The callback acks before the loop has built the event (an attachment download can take a while)."""
    building, release = asyncio.Event(), asyncio.Event()
    build = pulling.adapter._build_message_event

    async def _slow_build(*args):
        building.set()
        await release.wait()
        return await build(*args)

    monkeypatch.setattr(pulling.adapter, "_build_message_event", _slow_build)
    async with _running(pulling):
        acked = _Message("acked")
        await asyncio.to_thread(pulling.adapter._on_pubsub_message, acked)
        await asyncio.wait_for(building.wait(), 5)
        assert acked.settled == ["ack"]

        drain = asyncio.create_task(drain_gateway_runtime(pulling.runner))
        await asyncio.wait({drain}, timeout=1)  # a drain that does not wait withdraws the handler here
        release.set()
        await asyncio.wait_for(drain, 5)
    assert pulling.admitted == ["acked"]


@pytest.mark.asyncio
async def test_drain_admits_a_message_whose_callback_is_still_running(pulling, monkeypatch):
    """The callback passed the shutdown check before the stop, so it acks after it."""
    parsing, release = threading.Event(), threading.Event()
    prepare = pulling.adapter._prepare_inbound

    def _slow_prepare(*args):
        parsing.set()
        assert release.wait(10)
        return prepare(*args)

    monkeypatch.setattr(pulling.adapter, "_prepare_inbound", _slow_prepare)
    with concurrent.futures.ThreadPoolExecutor(1) as pubsub_thread:
        async with _running(pulling):
            running = _Message("running")
            callback = pubsub_thread.submit(pulling.adapter._on_pubsub_message, running)
            pulling.streams[0].callbacks.append(callback)
            assert await asyncio.to_thread(parsing.wait, 5)

            drain = asyncio.create_task(drain_gateway_runtime(pulling.runner))
            await asyncio.wait({drain}, timeout=1)  # a drain that does not wait withdraws the handler here
            release.set()
            await asyncio.wait_for(drain, 5)
            await asyncio.wait_for(asyncio.wrap_future(callback), 5)
    assert running.settled == ["ack"]
    assert pulling.admitted == ["running"]
