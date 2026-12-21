"""#5 regression: _session_has_compression_in_flight must offload both blocking sources to thread pool."""
import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


def _make_runner(holder_value=None, record_thread=False, thread_sink=None):
    from gateway.run import GatewayRunner
    runner = GatewayRunner.__new__(GatewayRunner)

    store = MagicMock()
    store._lock = threading.Lock()
    store._loaded = True
    store._entries = {"k": MagicMock(session_id="sess-123")}
    store._ensure_loaded_locked = lambda: None
    runner.session_store = store

    coordination = MagicMock()
    if record_thread and thread_sink is not None:
        def _holder(*, session_id):
            thread_sink["thread"] = threading.get_ident()
            return holder_value
        coordination.get_compression_lock_holder = _holder
    else:
        coordination.get_compression_lock_holder = MagicMock(return_value=holder_value)

    # The runner's storage handle is borrowed from its session store.
    store.persistence = SimpleNamespace(coordination=coordination)
    return runner


@pytest.mark.asyncio
async def test_returns_false_when_no_session_store():
    from gateway.run import GatewayRunner
    runner = GatewayRunner.__new__(GatewayRunner)
    runner.session_store = None
    runner._session_db = MagicMock()
    assert await runner._session_has_compression_in_flight("k") is False


@pytest.mark.asyncio
async def test_returns_false_when_holder_is_not_a_string():
    """Lock holders are session-id strings. A MagicMock auto-attr must not
    look like an in-flight compression and skip hygiene (#96953)."""
    runner = _make_runner(holder_value=MagicMock())
    assert await runner._session_has_compression_in_flight("k") is False
    runner = _make_runner(holder_value=True)
    assert await runner._session_has_compression_in_flight("k") is False
    runner = _make_runner(holder_value="")
    assert await runner._session_has_compression_in_flight("k") is False
    runner = _make_runner(holder_value="agent-1")
    assert await runner._session_has_compression_in_flight("k") is True


@pytest.mark.asyncio
async def test_db_call_runs_off_event_loop():
    """Regression core: get_compression_lock_holder MUST execute in non-event-loop thread."""
    sink = {}
    runner = _make_runner(holder_value="agent-1", record_thread=True, thread_sink=sink)
    loop_thread = threading.get_ident()
    await runner._session_has_compression_in_flight("k")
    assert "thread" in sink, "underlying db.get_compression_lock_holder was not called"
    assert sink["thread"] != loop_thread, (
        "DB call still on event loop thread — #5 NOT fixed (to_thread not applied)"
    )

@pytest.mark.asyncio
async def test_compression_hold_observes_lock_then_release_despite_background_load():
    from gateway.run_compression_hold import hold_for_inflight_compression
    from tests.gateway.test_authority_store_pool import _saturated_default_pool

    runner = _make_runner()
    holder = runner.session_store.persistence.coordination.get_compression_lock_holder
    holder.side_effect = ["agent-1", None]
    runner._hygiene_turn_hold_budget = lambda: 5.0
    runner._is_session_run_current = lambda *_: True
    try:
        async with _saturated_default_pool():
            assert await asyncio.wait_for(hold_for_inflight_compression(runner, "k", 1), 4)
            assert holder.call_count == 2
    finally:
        runner._shutdown_executor(drain_timeout=5)


@pytest.mark.asyncio
async def test_setup_fence_does_not_orphan_the_compression_check():
    from gateway.run_compression_hold import hold_for_inflight_compression

    runner = _make_runner()
    runner._get_turn_setup_executor()
    runner._shutdown_executor()
    check = asyncio.create_task(asyncio.Event().wait())
    runner._session_has_compression_in_flight = lambda _: check
    with pytest.raises(RuntimeError, match="shutting down"):
        await hold_for_inflight_compression(runner, "k", 1)
    assert check.cancelled()


@pytest.mark.asyncio
@pytest.mark.parametrize("stopped", [False, True])
async def test_busy_setup_pool_cannot_hide_stop_or_hold_deadline(stopped):
    from gateway.run_compression_hold import hold_for_inflight_compression

    runner = _make_runner()
    pool = runner._get_turn_setup_executor()
    release = threading.Event()
    runner._hygiene_default_settings = lambda: SimpleNamespace(max_turn_hold_seconds=10 if stopped else 0.05)
    runner._is_session_run_current = lambda *_: not stopped
    check = asyncio.create_task(asyncio.Event().wait())
    runner._session_has_compression_in_flight = lambda _: check
    try:
        for _ in range(pool._max_workers):
            pool.submit(release.wait, 5)
        result = await asyncio.wait_for(hold_for_inflight_compression(runner, "k", 1), 2)
        assert result is not stopped
        assert check.cancelled()
        from gateway.run_compression_hold import compression_active_for_decision
        del runner._session_has_compression_in_flight
        # Busy interrupt and hygiene callers do not have the fresh turn's outer deadline.
        assert await asyncio.wait_for(compression_active_for_decision(runner, "k"), 3) is True
    finally:
        release.set()
        runner._shutdown_executor(drain_timeout=5)


@pytest.mark.asyncio
async def test_stop_during_stalled_compression_recheck_drops_turn():
    from gateway.run_compression_hold import hold_for_inflight_compression

    runner = _make_runner()
    runner._hygiene_turn_hold_budget = lambda: 10.0
    generation = runner._begin_session_run_generation("k")
    checking = asyncio.Event()
    joined = asyncio.Event()

    async def probe(_key):
        if not checking.is_set():
            checking.set()
            return True
        joined.set()
        await asyncio.Event().wait()

    runner._session_has_compression_in_flight = probe
    turn = asyncio.create_task(hold_for_inflight_compression(runner, "k", generation))
    try:
        await asyncio.wait_for(joined.wait(), 3)
        runner._begin_session_run_generation("k")
        assert await asyncio.wait_for(turn, 2) is False
    finally:
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        runner._shutdown_executor(drain_timeout=5)


@pytest.mark.asyncio
async def test_fresh_turn_does_not_retry_a_slow_clear_probe():
    from gateway.run_compression_hold import hold_for_inflight_compression

    runner = _make_runner()
    runner._hygiene_turn_hold_budget = lambda: 5.0
    generation = runner._begin_session_run_generation("k")
    release = threading.Event()
    holder = runner.session_store.persistence.coordination.get_compression_lock_holder
    holder.side_effect = lambda **_: release.wait(1.2) or None
    try:
        assert await asyncio.wait_for(hold_for_inflight_compression(runner, "k", generation), 4)
        assert holder.call_count == 1
    finally:
        release.set()
        runner._shutdown_executor(drain_timeout=5)
