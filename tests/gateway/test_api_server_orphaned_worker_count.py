"""A cancelled API handler's executor thread still counts as active work until it exits.

Cancelling the ``_run_agent`` handler (a client that hangs up, a timeout around the call) cannot stop the
executor thread running the turn. The handler's own in-flight count legitimately drops in its ``finally``,
so before the orphan count the adapter reported no work, and the gateway read idle (a restart waited for
nothing, ``active-work`` said ``0``) while the turn was still running tools and writing memory.
"""

import asyncio
import concurrent.futures
import threading
from unittest.mock import patch

import pytest

from gateway.config import Platform, PlatformConfig
from gateway.platforms import api_server_runs as _api_runs
from gateway.platforms.api_server import APIServerAdapter
from tests.gateway.restart_test_helpers import make_restart_runner
from tests.gateway.test_api_server_active_work_drain import _TURN_UNBLOCK_TIMEOUT, _parked_agent


async def _wait_until(predicate, attempts: int = 300) -> bool:
    for _ in range(attempts):
        if predicate():
            return True
        await asyncio.sleep(0.01)
    return predicate()


def _wired():
    runner, _ = make_restart_runner()
    runner._running_agents = {}
    runner._active_cron_job_count = lambda: 0
    runner._active_deferred_agent_worker_count = lambda: 0
    adapter = APIServerAdapter(PlatformConfig(enabled=True))
    adapter.gateway_runner = runner
    runner.adapters[Platform.API_SERVER] = adapter
    return runner, adapter


@pytest.mark.asyncio
async def test_cancelled_handler_keeps_active_work_until_the_turn_exits():
    runner, adapter = _wired()
    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), threading.Event()
    agent = _parked_agent(loop, started, release)
    agent.interrupt.side_effect = None

    with patch.object(adapter, "_create_agent", return_value=agent):
        task = asyncio.ensure_future(
            adapter._run_agent(user_message="hello", conversation_history=[], session_id="s1"))
        await asyncio.wait_for(started.wait(), _TURN_UNBLOCK_TIMEOUT)
        assert adapter.active_agent_work_count() == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        assert adapter._inflight_agent_runs == 0
        assert adapter.active_agent_work_count() == 1, "the turn is still running on its executor thread"
        assert runner._active_work_count() == 1
        assert runner._awaitable_work_count() == 1
        assert adapter._orphaned_api_workers == 1

        release.set()
        assert await _wait_until(lambda: adapter.active_agent_work_count() == 0)
        assert adapter._orphaned_api_workers == 0
    assert adapter.active_agent_work_count() == 0
    assert runner._active_work_count() == 0


@pytest.mark.asyncio
async def test_handler_cancelled_before_its_turn_starts_does_not_stay_counted(monkeypatch):
    """The worker never runs (cancelled while queued): nothing is left to report finished."""
    _runner, adapter = _wired()
    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), threading.Event()
    agent = _parked_agent(loop, started, release)
    one_thread = concurrent.futures.ThreadPoolExecutor(max_workers=1)
    monkeypatch.setattr(_api_runs, "api_turn_executor", lambda: one_thread)
    blocker_running = threading.Event()
    blocker = one_thread.submit(lambda: (blocker_running.set(), release.wait(_TURN_UNBLOCK_TIMEOUT)))
    assert await asyncio.to_thread(blocker_running.wait, 5)

    try:
        with patch.object(adapter, "_create_agent", return_value=agent):
            task = asyncio.ensure_future(
                adapter._run_agent(user_message="hello", conversation_history=[], session_id="s1"))
            assert await _wait_until(lambda: adapter._inflight_agent_runs == 1)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert await _wait_until(lambda: adapter.active_agent_work_count() == 0), (
            "a worker that never ran left the cancelled handler counted forever")
        agent.run_conversation.assert_not_called()
    finally:
        release.set()
        blocker.result(timeout=5)
        one_thread.shutdown(wait=True)


@pytest.mark.asyncio
async def test_a_turn_that_finishes_normally_leaves_no_orphan_count():
    _runner, adapter = _wired()
    loop = asyncio.get_running_loop()
    started, release = asyncio.Event(), threading.Event()
    agent = _parked_agent(loop, started, release)
    release.set()

    with patch.object(adapter, "_create_agent", return_value=agent):
        await adapter._run_agent(user_message="hello", conversation_history=[], session_id="s1")

    await asyncio.sleep(0.05)
    assert adapter._orphaned_api_workers == 0
    assert adapter.active_agent_work_count() == 0
