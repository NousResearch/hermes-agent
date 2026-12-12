"""API-server agent turns must not occupy asyncio's default executor (#144362).

The session handlers do their SessionDB work with ``asyncio.to_thread`` (the default pool). If live
turns hold that pool, every /api/sessions read queues behind a whole turn.
"""

import asyncio
import os
import threading

import pytest

from gateway.platforms import api_server_runs as api_runs
from tests.waiting import wait_until


def _default_pool_size() -> int:
    return min(32, (os.cpu_count() or 1) + 4)


@pytest.mark.asyncio
async def test_live_api_turns_leave_the_default_pool_to_session_reads():
    loop = asyncio.get_running_loop()
    release = threading.Event()
    started = threading.Semaphore(0)
    n = _default_pool_size() + 2

    def _turn():
        started.release()
        release.wait(10)

    turns = [api_runs._submit_api_worker(loop, _turn) for _ in range(n)]
    try:
        session_read = asyncio.ensure_future(asyncio.to_thread(lambda: "row"))
        assert await asyncio.wait_for(session_read, 3) == "row", "session read queued behind live turns"
        await asyncio.wait_for(asyncio.to_thread(lambda: [started.acquire(timeout=5) for _ in range(n)]), 8)
        assert api_runs.api_worker_live_count() >= n
    finally:
        release.set()
        await asyncio.gather(*turns)


@pytest.mark.asyncio
async def test_cron_fire_body_keeps_contextvars_off_the_default_pool():
    import contextvars

    var = contextvars.ContextVar("probe_scope", default="unset")
    var.set("profile-a")
    seen = {}

    def _fire(job, *, adapters, loop):
        seen.update(job=job, scope=var.get(), adapters=adapters)
        return "fired"

    out = await api_runs.on_turn_executor(_fire, "job-1", adapters={"a": 1}, loop=asyncio.get_running_loop())
    assert out == "fired"
    assert seen["scope"] == "profile-a" and seen["job"] == "job-1" and seen["adapters"] == {"a": 1}


@pytest.mark.asyncio
async def test_adapter_disconnect_leaves_no_api_turn_thread_behind():
    from gateway.config import PlatformConfig
    from gateway.platforms.api_server import APIServerAdapter

    loop = asyncio.get_running_loop()
    ran_on = []
    await api_runs._submit_api_worker(loop, lambda: ran_on.append(threading.current_thread()))
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    await adapter.disconnect()
    ran_on[0].join(5)
    assert not ran_on[0].is_alive(), "an idle API turn thread outlived the adapter's disconnect"
    assert await api_runs._submit_api_worker(loop, lambda: "ran") == "ran", "no API turn ran after it"


class _StartedThenPausedExecutor(api_runs._UnboundedThreadExecutor):
    """Its worker marks the item RUNNING, then waits on ``gate`` before calling it: a worker that has
    taken the item but not yet entered it, the window a handler cancellation can land in."""

    def __init__(self) -> None:
        super().__init__(thread_name_prefix="probe-paused")
        self.started, self.gate = threading.Event(), threading.Event()

    def submit(self, fn, /, *args, **kwargs):
        def _paused():
            self.started.set()
            self.gate.wait(10)
            return fn(*args, **kwargs)

        return super().submit(_paused)


@pytest.mark.asyncio
async def test_cancel_as_the_worker_starts_keeps_its_live_count(monkeypatch):
    executor = _StartedThenPausedExecutor()
    monkeypatch.setattr(api_runs, "_API_TURN_EXECUTOR", executor)
    before = api_runs.api_worker_live_count()
    ran = threading.Event()
    turn = api_runs._submit_api_worker(asyncio.get_running_loop(), ran.set)
    try:
        assert await asyncio.to_thread(executor.started.wait, 5)
        turn.cancel()  # the handler goes away while the worker is about to run the turn
        with pytest.raises(asyncio.CancelledError):
            await turn
        for _ in range(3):  # a settled future raises without yielding: let its done callbacks run
            await asyncio.sleep(0)
        assert api_runs.api_worker_live_count() == before + 1, "a starting worker read as gone: shutdown would close its SessionDB"
    finally:
        executor.gate.set()
    assert await asyncio.to_thread(ran.wait, 5)
    wait_until(lambda: api_runs.api_worker_live_count() == before, timeout=5, what="the worker released its count")
    executor.shutdown(wait=True)
