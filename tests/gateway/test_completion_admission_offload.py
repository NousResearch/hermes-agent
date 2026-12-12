"""Completion admission reads the ledger off the event loop (#167319).

The async-delegation delivery path used to run ``admissions.list ->
list_session_admissions`` synchronously on the gateway loop. Under host IO pressure that read
could stall every profile's loop past the liveness-watchdog threshold; the watchdog then
restarted the gateway. The admission coroutine must hand the store read to a worker thread.
"""
import asyncio
import contextlib
import time

import pytest


@pytest.mark.asyncio
async def test_completion_admission_runs_the_ledger_read_off_the_loop(monkeypatch):
    from gateway import session_automation

    ticks = 0

    async def ticker():
        nonlocal ticks
        while True:
            await asyncio.sleep(0.005)
            ticks += 1

    def slow_sync(runner, event):
        time.sleep(0.2)  # stand-in for a slow SQLite read on a contended host
        return {"admission_id": "admitted"}

    monkeypatch.setattr(session_automation, "_completion_admission_sync", slow_sync)

    tick_task = asyncio.create_task(ticker())
    try:
        result = await session_automation.completion_admission(object(), {})
    finally:
        tick_task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await tick_task

    assert result == {"admission_id": "admitted"}
    # While the blocking read ran ~0.2s in its thread, the loop kept scheduling this ticker.
    assert ticks >= 5, ticks
