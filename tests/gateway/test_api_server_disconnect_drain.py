"""API-server disconnect closes its stores only after admitted work stops using them (#165801)."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import threading
from types import SimpleNamespace

import pytest

from gateway.config import PlatformConfig
from gateway.platforms import api_server_drain as drain
from gateway.platforms import api_server_runs as api_runs
from gateway.platforms.api_server import APIServerAdapter
from persistence.core.aio import AwaitableStore


class _Store:
    def __init__(self):
        self.events, self.closed = [], threading.Event()

    def write(self):
        if self.closed.is_set():
            raise RuntimeError("store is closed")
        self.events.append("write")

    def close(self):
        self.events.append("close")
        self.closed.set()


class _AioSessionStore(_Store):
    """Minimal store exposing ``store.aio`` via ``AwaitableStore`` on its own executor, like ``SQLiteStore``."""

    def __init__(self, on_write):
        super().__init__()
        self.executor = ThreadPoolExecutor(max_workers=2, thread_name_prefix="test-aio-store")
        self.sessions = SimpleNamespace(write=on_write)
        self.aio = AwaitableStore(self)

    def ready(self):
        return None

    def close(self):
        super().close()
        self.executor.shutdown(wait=False)


def _turn_worker(adapter, fn):
    return api_runs._submit_api_worker(asyncio.get_running_loop(), fn, drain_gate=drain.drain_gate(adapter))


def _blocking_call(adapter, fn):
    return drain.drain_gate(adapter).to_thread(fn)


@pytest.mark.asyncio
@pytest.mark.parametrize("submit", [_turn_worker, _blocking_call], ids=["turn-worker", "to-thread"])
async def test_a_cancelled_handlers_worker_finishes_its_write_before_the_stores_close(monkeypatch, submit):
    monkeypatch.setattr(drain, "STORE_CLOSE_WAIT_S", 0.0)  # hand the closes to the background closer at once
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._response_store.close()
    response_store, session_store = _Store(), _Store()
    adapter._response_store = response_store
    adapter._home_stores["home"] = session_store
    started, release = threading.Event(), threading.Event()

    def _work():
        started.set()
        release.wait(10)
        response_store.write()
        session_store.write()

    handler = asyncio.ensure_future(submit(adapter, _work))
    assert await asyncio.to_thread(started.wait, 10)
    handler.cancel()  # the handler goes away; its worker thread does not
    await adapter.disconnect()
    assert not response_store.closed.is_set() and not session_store.closed.is_set()
    release.set()
    for store in (response_store, session_store):
        assert await asyncio.to_thread(store.closed.wait, 10)
        assert store.events == ["write", "close"]


@pytest.mark.asyncio
async def test_cancelled_store_aio_handler_finishes_before_disconnect_closes_session_store(monkeypatch):
    """A cancelled ``store.aio`` call stays counted until its executor worker exits (#165801)."""
    from hermes_constants import get_hermes_home

    monkeypatch.setattr(drain, "STORE_CLOSE_WAIT_S", 0.0)
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._response_store.close()
    response_store = _Store()
    adapter._response_store = response_store
    started, release = threading.Event(), threading.Event()

    def _aio_write():
        started.set()
        release.wait(10)
        session_store.write()

    session_store = _AioSessionStore(_aio_write)
    adapter._home_stores[str(get_hermes_home())] = session_store

    wrapped = adapter._store_beside(await adapter._ensure_store_async())
    handler = asyncio.ensure_future(wrapped.aio.sessions.write())
    assert await asyncio.to_thread(started.wait, 10)
    handler.cancel()
    await adapter.disconnect()
    assert not session_store.closed.is_set()
    release.set()
    assert await asyncio.to_thread(session_store.closed.wait, 10)
    assert session_store.events == ["write", "close"]


@pytest.mark.asyncio
async def test_cancelled_disconnect_still_seals_memory_sessions_and_closes_stores(monkeypatch):
    """Cancelling ``disconnect`` before its first await still seals memory sessions and closes stores (#165801)."""
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter._response_store.close()
    response_store, session_store = _Store(), _Store()
    adapter._response_store = response_store
    adapter._home_stores["home"] = session_store

    parked_closed = threading.Event()

    class _ParkedManager:
        def flush_pending(self, timeout=None):
            return True

        def shutdown_all(self):
            parked_closed.set()

    adapter._memory_sessions.checkin(SimpleNamespace(_memory_manager=_ParkedManager(), session_id="sess-cancel"))

    async def _cancel_immediately(*_args, **_kwargs):
        raise asyncio.CancelledError

    with monkeypatch.context() as mp:
        mp.setattr(drain.asyncio, "to_thread", _cancel_immediately)
        with pytest.raises(asyncio.CancelledError):
            await adapter.disconnect()

    assert await asyncio.to_thread(parked_closed.wait, 10)
    assert await asyncio.to_thread(response_store.closed.wait, 10)
    assert await asyncio.to_thread(session_store.closed.wait, 10)

    late_closed = threading.Event()

    class _LateManager:
        def flush_pending(self, timeout=None):
            return True

        def shutdown_all(self):
            late_closed.set()

    adapter._memory_sessions.checkin(SimpleNamespace(_memory_manager=_LateManager(), session_id="sess-late"))
    assert late_closed.is_set()


@pytest.mark.asyncio
async def test_busy_replacement_adapter_does_not_block_retiring_adapter_store_close():
    """A busy replacement adapter never delays a disconnected adapter's own store close (#165801)."""
    old = APIServerAdapter(PlatformConfig(enabled=True))
    replacement = APIServerAdapter(PlatformConfig(enabled=True))
    old._response_store.close()
    old_response, old_session = _Store(), _Store()
    old._response_store = old_response
    old._home_stores["home"] = old_session

    turn_started, call_started, store_started = threading.Event(), threading.Event(), threading.Event()
    release = threading.Event()

    def _block(flag):
        flag.set()
        release.wait(10)

    turn_task = asyncio.ensure_future(_turn_worker(replacement, lambda: _block(turn_started)))
    call_task = asyncio.ensure_future(_blocking_call(replacement, lambda: _block(call_started)))
    store_task = asyncio.ensure_future(replacement._response_store.off_loop(_block, store_started))
    try:
        assert await asyncio.to_thread(turn_started.wait, 10)
        assert await asyncio.to_thread(call_started.wait, 10)
        assert await asyncio.to_thread(store_started.wait, 10)
        assert api_runs.api_worker_live_count() >= 1

        await old.disconnect()
        assert old_response.closed.is_set()
        assert old_session.closed.is_set()
        assert api_runs.api_worker_live_count() >= 1
    finally:
        release.set()
        await asyncio.gather(turn_task, call_task, store_task, return_exceptions=True)
        await replacement.disconnect()


class _RecordingAgent:
    def __init__(self):
        self.calls = []

    def interrupt(self, message=None, *, tool_reason=None):
        self.calls.append((message, tool_reason))


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("interrupt_message", "tool_reason"),
    [
        ("SSE client disconnected", "sse client disconnected"),
        ("SSE task cancelled", "sse task cancelled"),
    ],
)
async def test_sse_disconnect_interrupt_is_a_system_stop(interrupt_message, tool_reason):
    """A dropped SSE stream or cancelled SSE task is not the user's Stop."""
    adapter = object.__new__(APIServerAdapter)
    agent = _RecordingAgent()
    adapter._active_run_agents = {"run-1": agent}
    task = asyncio.ensure_future(asyncio.sleep(0))
    await task

    await adapter._drain_session_stream_task_on_disconnect(
        "run-1", task, interrupt_message=interrupt_message, shield_wait=False,
        tool_reason=tool_reason,
    )

    assert agent.calls == [(interrupt_message, tool_reason)]
