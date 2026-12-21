"""#5 regression: _session_has_compression_in_flight must offload both blocking sources to thread pool."""
import asyncio
import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tests.gateway.pool_helpers import _park_pool, _saturated_default_pool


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
async def test_stop_during_stalled_budget_read_drops_turn():
    from gateway.run_compression_hold import hold_for_inflight_compression

    runner = _make_runner()
    release = threading.Event()
    runner._hygiene_default_settings = lambda: SimpleNamespace(max_turn_hold_seconds=10)
    runner._is_session_run_current = lambda *_: False
    check = asyncio.create_task(asyncio.Event().wait())
    runner._session_has_compression_in_flight = lambda _: check
    try:
        _park_pool(runner._get_hold_budget_executor(), release)
        assert await asyncio.wait_for(hold_for_inflight_compression(runner, "k", 1), 2) is False
        assert check.cancelled()
    finally:
        release.set()
        runner._shutdown_executor(drain_timeout=5)


@pytest.mark.asyncio
async def test_unanswered_lock_cannot_expire_on_an_unconfirmed_budget():
    from gateway.run_compression_hold import hold_for_inflight_compression

    runner = _make_runner()
    release = threading.Event()
    reading = threading.Event()
    runner._hygiene_default_settings = lambda: SimpleNamespace(max_turn_hold_seconds=0.0)

    def budget():
        reading.set()
        release.wait(15)
        return 30.0

    runner._hygiene_turn_hold_budget = budget
    generation = runner._begin_session_run_generation("k")
    check = asyncio.create_task(asyncio.Event().wait())
    runner._session_has_compression_in_flight = lambda _: check
    turn = asyncio.create_task(hold_for_inflight_compression(runner, "k", generation))
    try:
        assert await asyncio.to_thread(reading.wait, 5)
        done, _ = await asyncio.wait({turn}, timeout=2)
        assert not done, "an unobserved lock must not expire on the guessed default"
        release.set()
        runner._begin_session_run_generation("k")
        assert await asyncio.wait_for(turn, 2) is False
        assert check.cancelled()
    finally:
        release.set()
        turn.cancel()
        check.cancel()
        await asyncio.gather(turn, check, return_exceptions=True)
        runner._shutdown_executor(drain_timeout=5)


@pytest.mark.asyncio
async def test_stuck_config_read_does_not_delay_clear():
    from gateway.run_compression_hold import hold_for_inflight_compression

    runner = _make_runner()
    release = threading.Event()
    generation = runner._begin_session_run_generation("k")
    try:
        _park_pool(runner._get_hold_budget_executor(), release, timeout=10)
        assert await asyncio.wait_for(hold_for_inflight_compression(runner, "k", generation), 2)
    finally:
        release.set()
        runner._shutdown_executor(drain_timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("clear", [True, False])
async def test_held_lock_rechecked_before_budget_arrives(clear):
    from gateway.run_compression_hold import hold_for_inflight_compression

    runner = _make_runner()
    release = threading.Event()
    again = asyncio.Event()
    runner._hygiene_default_settings = lambda: SimpleNamespace(max_turn_hold_seconds=8 if clear else 0.1)
    runner._hygiene_turn_hold_budget = lambda: release.wait(10) and 30.0
    first = True

    async def probe(_key):
        nonlocal first
        if first:
            first = False
            return True
        again.set()
        return not clear

    runner._session_has_compression_in_flight = probe
    generation = runner._begin_session_run_generation("k")
    turn = asyncio.create_task(hold_for_inflight_compression(runner, "k", generation))
    try:
        await asyncio.wait_for(again.wait(), 2)
        if not clear:
            assert not turn.done(), "a confirmed lock must not expire on a guessed budget"
            release.set()
            runner._begin_session_run_generation("k")
        assert await asyncio.wait_for(turn, 2) is clear
    finally:
        release.set()
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        runner._shutdown_executor(drain_timeout=5)


@pytest.mark.asyncio
async def test_two_abandoned_fresh_reads_do_not_queue_an_unrelated_turn():
    from gateway.run_compression_hold import hold_for_inflight_compression

    runner = _make_runner()
    runner._hygiene_turn_hold_budget = lambda: 8.0
    release = threading.Event()
    pool = runner._get_compression_probe_executor()
    try:
        _park_pool(pool, release, count=2, timeout=10)
        generation = runner._begin_session_run_generation("k")
        assert await asyncio.wait_for(hold_for_inflight_compression(runner, "k", generation), 2)
        runner.persistence.coordination.get_compression_lock_holder.assert_called_once_with(session_id="sess-123")
    finally:
        release.set()
        runner._shutdown_executor(drain_timeout=5)


@pytest.mark.asyncio
@pytest.mark.parametrize("stall", ["fresh", "other_config"])
async def test_stalled_reads_cannot_shorten_configured_hold(stall):
    from gateway.run_compression_hold import hold_for_inflight_compression

    runner = _make_runner(holder_value="owner")
    release = threading.Event()
    configured = threading.Event()
    runner._hygiene_default_settings = lambda: SimpleNamespace(max_turn_hold_seconds=3.0)

    def budget():
        configured.set()
        return 30.0

    runner._hygiene_turn_hold_budget = budget
    generation = runner._begin_session_run_generation("k")
    if stall == "fresh":
        _park_pool(runner._get_compression_probe_executor(), release, timeout=30)
    else:
        _park_pool(runner._get_hold_budget_executor(), release, count=1, timeout=30)
    turn = asyncio.create_task(hold_for_inflight_compression(runner, "k", generation))
    try:
        assert await asyncio.to_thread(configured.wait, 5), "budget read queued behind stalled work"
        done, _ = await asyncio.wait({turn}, timeout=4.0)  # past fallback, inside configured hold
        assert not done, "fresh turn started before the configured hold elapsed"
        runner._begin_session_run_generation("k")
        assert await asyncio.wait_for(turn, 2) is False
    finally:
        release.set()
        turn.cancel()
        await asyncio.gather(turn, return_exceptions=True)
        runner._shutdown_executor(drain_timeout=5)


@pytest.mark.asyncio
async def test_decision_check_times_out_as_active_on_stalled_probe_pool(caplog):
    """Busy interrupt and hygiene callers have no outer deadline: an unknown lock is active."""
    from gateway.run_compression_hold import compression_active_for_decision

    runner = _make_runner()
    release = threading.Event()
    try:
        _park_pool(runner._get_compression_probe_executor(decision=True), release)
        assert await asyncio.wait_for(compression_active_for_decision(runner, "private-chat-key"), 3) is True
        assert "session=" in caplog.text and "private-chat-key" not in caplog.text
    finally:
        release.set()
        runner._shutdown_executor(drain_timeout=5)


@pytest.mark.asyncio
async def test_hold_reads_are_not_queued_behind_a_saturated_setup_pool():
    from gateway.run_compression_hold import hold_for_inflight_compression

    runner = _make_runner(holder_value=None)
    runner._hygiene_turn_hold_budget = lambda: 5.0
    runner._is_session_run_current = lambda *_: True
    release = threading.Event()
    try:
        _park_pool(runner._get_turn_setup_executor(), release)
        assert await asyncio.wait_for(hold_for_inflight_compression(runner, "k", 1), 2) is True
        assert await asyncio.wait_for(runner._session_has_compression_in_flight("k"), 2) is False
    finally:
        release.set()
        runner._shutdown_executor(drain_timeout=5)


@pytest.mark.asyncio
async def test_clear_probe_with_slow_budget_read_starts_without_hold_limit_log(caplog):
    """A probe that read "no lock" is a clean start, even past the default deadline, and a
    minimal runner double without ``_hygiene_default_settings`` still gets the default limit."""
    from gateway.run_compression_hold import hold_for_inflight_compression

    clear = threading.Event()

    async def no_lock(_key):
        clear.set()
        return False

    def slow_budget():
        assert clear.wait(2)
        return 0.0  # Budget already exhausted when the clear result is consumed.

    runner = SimpleNamespace(
        _session_has_compression_in_flight=no_lock,
        _hygiene_turn_hold_budget=slow_budget,
        _is_session_run_current=lambda *_: True,
    )
    with caplog.at_level(logging.INFO, logger="gateway.run_compression_hold"):
        assert await asyncio.wait_for(hold_for_inflight_compression(runner, "k", 1), 3) is True
    assert [r.getMessage() for r in caplog.records] == []


@pytest.mark.asyncio
async def test_shutdown_fence_is_not_misread_as_active_compression():
    from gateway.turn_setup_io import ExecutorShutdownError

    runner = _make_runner(holder_value=None)
    runner._get_compression_probe_executor()
    runner._shutdown_executor()
    with pytest.raises(ExecutorShutdownError, match="shutting down"):
        await runner._session_has_compression_in_flight("k")


@pytest.mark.asyncio
async def test_stop_during_probe_cancellation_still_drops_turn():
    from gateway.run_compression_hold import hold_for_inflight_compression

    runner = _make_runner()
    runner._hygiene_turn_hold_budget = lambda: 0.0
    generation = runner._begin_session_run_generation("k")

    async def probe(_key):
        try:
            await asyncio.Event().wait()
        finally:
            runner._begin_session_run_generation("k")

    runner._session_has_compression_in_flight = probe
    try:
        assert await asyncio.wait_for(hold_for_inflight_compression(runner, "k", generation), 2) is False
    finally:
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


@pytest.mark.asyncio
async def test_timed_out_compression_checks_do_not_starve_foreground_setup():
    """Bear P1: after the decision timeout returns, the abandoned compression reads keep their
    workers. Every compression worker blocked must still leave unrelated turn setup running."""
    import gateway.run as run_mod
    from gateway.run_compression_hold import compression_active_for_decision
    from gateway.turn_setup_io import run_setup_io

    runner = _make_runner()
    release = threading.Event()
    blocked = []

    def stalled_load():
        blocked.append(threading.current_thread().name)
        release.wait(10)

    runner.session_store._ensure_loaded = stalled_load
    checks = run_mod._TURN_SETUP_MAX_WORKERS
    try:
        decisions = await asyncio.wait_for(
            asyncio.gather(*(compression_active_for_decision(runner, "k") for _ in range(checks))), 3
        )
        assert decisions == [True] * checks
        assert len(blocked) == runner._get_compression_probe_executor(decision=True)._max_workers
        # Only the already-running calls stay stuck. A new session can read its own state.
        from gateway.run_compression_hold import hold_for_inflight_compression

        runner.session_store._ensure_loaded = lambda: None
        runner.session_store._entries["other"] = SimpleNamespace(session_id="unrelated")
        runner._hygiene_turn_hold_budget = lambda: 5.0
        generation = runner._begin_session_run_generation("other")
        assert await asyncio.wait_for(hold_for_inflight_compression(runner, "other", generation), 2)
        runner.persistence.coordination.get_compression_lock_holder.assert_called_once_with(session_id="unrelated")
        assert await asyncio.wait_for(run_setup_io(runner, lambda: "foreground"), 2) == "foreground"
        assert all(name.startswith("hermes-gateway-compress") for name in blocked), blocked
    finally:
        release.set()
        runner._shutdown_executor(drain_timeout=5)
