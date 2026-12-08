"""API-server disconnect closes its stores only after admitted work stops using them (#165801)."""

import asyncio
import threading

import pytest

from gateway.config import PlatformConfig
from gateway.platforms import api_server_runs as api_runs
from gateway.platforms.api_server import APIServerAdapter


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


def _turn_worker(fn):
    return api_runs._submit_api_worker(asyncio.get_running_loop(), fn)


def _blocking_call(fn):
    from gateway.platforms.api_server_drain import to_thread
    return to_thread(fn)


@pytest.mark.asyncio
@pytest.mark.parametrize("submit", [_turn_worker, _blocking_call], ids=["turn-worker", "to-thread"])
async def test_a_cancelled_handlers_worker_finishes_its_write_before_the_stores_close(monkeypatch, submit):
    import gateway.platforms.api_server_drain as drain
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

    handler = asyncio.ensure_future(submit(_work))
    assert await asyncio.to_thread(started.wait, 10)
    handler.cancel()  # the handler goes away; its worker thread does not
    await adapter.disconnect()
    assert not response_store.closed.is_set() and not session_store.closed.is_set()
    release.set()
    for store in (response_store, session_store):
        assert await asyncio.to_thread(store.closed.wait, 10)
        assert store.events == ["write", "close"]
