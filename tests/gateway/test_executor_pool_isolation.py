"""Best-effort session housekeeping must not be able to starve agent turn bodies.

``_finalize_session_off_loop``, ``_cleanup_agent_resources_off_loop`` and
``_cleanup_old_agent_for_reset`` each bound their await with ``asyncio.wait_for`` and, on
timeout, log "the worker thread is left to finish on its own" and proceed.

``asyncio.wait_for`` bounds the AWAIT but not the OCCUPANCY: a ``concurrent.futures`` work item
that has already begun executing is not cancellable, so the abandoned worker keeps its pool slot
until its blocking call returns. While those callers shared the turn pool, N abandonments retired
N turn slots for ANY N, and a saturated pool then delayed the turn body of every subsequent
message with nothing in the logs naming the wait. The turn pool is now unbounded, so housekeeping
keeps its own bounded pool to cap its thread growth; the pin is that it never lands on the turn pool.

The runner here is a real ``GatewayRunner`` instance (``__new__``, no ``__init__``) carrying only
the executor attributes.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
import time

import pytest

from gateway.run import GatewayRunner
from gateway.turn_setup_io import GATEWAY_POOLS, ExecutorShutdownError, run_compression_probe_io, run_setup_io
from tests.gateway.pool_helpers import _park_pool


def _runner(cleanup=None, *, cleanup_timeout=0.5):
    runner = GatewayRunner.__new__(GatewayRunner)
    runner._executor_lock = threading.Lock()
    for attr in GATEWAY_POOLS:
        setattr(runner, attr, None)
    runner._executor_closing = False
    runner._CLEANUP_TIMEOUT_S = cleanup_timeout
    if cleanup is not None:
        runner._cleanup_agent_resources = cleanup
    return runner


async def _abandon_housekeeping(runner, count, timeout):
    """Submit ``count`` wedged housekeeping items, abandoning each like the real callers do."""

    async def one():
        try:
            await asyncio.wait_for(
                runner._run_housekeeping_in_executor(runner._cleanup_agent_resources, object()),
                timeout=timeout,
            )
        except TimeoutError:
            pass  # exactly what the production callers do

    await asyncio.gather(*(one() for _ in range(count)))


def test_abandoned_housekeeping_stays_off_the_turn_pool():
    """The regression pin: wedged, abandoned housekeeping occupies the housekeeping pool only."""
    wedge = threading.Event()
    ran_on: list[str] = []

    def wedged_cleanup(agent):
        ran_on.append(threading.current_thread().name)
        assert wedge.wait(60), "wedge never released"

    runner = _runner(wedged_cleanup)
    try:
        asyncio.run(_abandon_housekeeping(runner, 3, runner._CLEANUP_TIMEOUT_S))
        assert ran_on, "no housekeeping item started"
        assert all(name.startswith("hermes-gateway-hk") for name in ran_on), ran_on
        assert runner._executor is None, "housekeeping created or used the turn pool"
    finally:
        wedge.set()
        runner._shutdown_executor()


_CV = contextvars.ContextVar("_setup_cv", default="unset")


def test_setup_io_preserves_context_and_kwargs_on_its_own_pool():
    runner = _runner()

    def probe(a, *, b):
        return a, b, _CV.get(), threading.current_thread().name

    async def main():
        _CV.set("session-1")
        return await run_setup_io(runner, probe, 1, b=2)

    try:
        a, b, cv, name = asyncio.run(main())
        assert (a, b, cv) == (1, 2, "session-1")
        assert name.startswith("hermes-gateway-setup"), name
        assert runner._executor is None and runner._housekeeping_executor is None
        assert runner._turn_setup_executor._max_workers == 8
    finally:
        runner._shutdown_executor()


def test_setup_io_falls_back_for_doubles_without_the_pool_method():
    class Double:
        pass

    async def main():
        _CV.set("dbl")
        return await run_setup_io(Double(), lambda *, k: (k, _CV.get()), k="v")

    assert asyncio.run(main()) == ("v", "dbl")


def test_wedged_setup_pool_does_not_block_turn_or_housekeeping():
    wedge = threading.Event()
    runner = _runner()
    setup = runner._get_turn_setup_executor()
    try:
        _park_pool(setup, wedge, timeout=60)

        async def main():
            turn = await asyncio.wait_for(runner._run_in_executor_with_context(lambda: "turn"), 5)
            hk = await asyncio.wait_for(runner._run_housekeeping_in_executor(lambda: "hk"), 5)
            return turn, hk

        assert asyncio.run(main()) == ("turn", "hk")
        assert runner._get_executor() is not setup
        assert runner._get_housekeeping_executor() is not setup
    finally:
        wedge.set()
        runner._shutdown_executor()


def test_wedged_compression_probe_pool_does_not_block_setup_turn_or_housekeeping():
    wedge = threading.Event()
    runner = _runner()
    probes = runner._get_compression_probe_executor()
    try:
        _park_pool(probes, wedge, timeout=60)

        async def main():
            setup = await asyncio.wait_for(run_setup_io(runner, lambda: "setup"), 5)
            turn = await asyncio.wait_for(runner._run_in_executor_with_context(lambda: "turn"), 5)
            hk = await asyncio.wait_for(runner._run_housekeeping_in_executor(lambda: "hk"), 5)
            return setup, turn, hk

        assert asyncio.run(main()) == ("setup", "turn", "hk")
        assert probes not in (runner._get_turn_setup_executor(), runner._get_executor())
    finally:
        wedge.set()
        runner._shutdown_executor()


def test_compression_probe_io_preserves_context_on_its_own_pool():
    runner = _runner()

    def probe(*, b):
        return b, _CV.get(), threading.current_thread().name

    async def main():
        _CV.set("session-2")
        return await run_compression_probe_io(runner, probe, b=3)

    try:
        b, cv, name = asyncio.run(main())
        assert (b, cv) == (3, "session-2")
        assert name.startswith("hermes-gateway-compress"), name
        assert runner._turn_setup_executor is None
    finally:
        runner._shutdown_executor()


@pytest.mark.parametrize("attr,getter,kwargs", [
    ("_housekeeping_executor", "_get_housekeeping_executor", {}),
    ("_turn_setup_executor", "_get_turn_setup_executor", {}),
    ("_compression_probe_executor", "_get_compression_probe_executor", {}),
    ("_compression_decision_executor", "_get_compression_probe_executor", {"decision": True}),
    ("_hold_budget_executor", "_get_hold_budget_executor", {}),
])
def test_shutdown_drains_and_fences_each_bounded_pool(attr, getter, kwargs):
    """Live workers must count towards the SessionDB skip-close decision (#101093)."""
    runner = _runner()
    get_pool = getattr(runner, getter)
    pool = get_pool(**kwargs)
    assert getattr(runner, attr) is pool
    wedge = threading.Event()
    try:
        _park_pool(pool, wedge, timeout=60)
        queued = pool.submit(lambda: None)
        started = time.monotonic()
        live = runner._shutdown_executor(drain_timeout=0.2)
        elapsed = time.monotonic() - started
    finally:
        wedge.set()
    assert live == pool._max_workers and elapsed < 5
    assert queued.cancelled()
    assert pool._shutdown and getattr(runner, attr) is None
    with pytest.raises(RuntimeError):
        pool.submit(lambda: None)
    with pytest.raises(ExecutorShutdownError):
        get_pool(**kwargs)


@pytest.mark.parametrize("offload", [run_setup_io, run_compression_probe_io])
def test_offload_after_shutdown_cannot_reopen_pool(offload):
    runner = _runner()
    runner._shutdown_executor()
    with pytest.raises(ExecutorShutdownError):
        asyncio.run(offload(runner, lambda: None))


def test_submit_to_a_pool_shut_down_under_the_caller_is_a_shutdown_error():
    from concurrent.futures import ThreadPoolExecutor

    from gateway.turn_setup_io import run_pool_io

    pool = ThreadPoolExecutor(max_workers=1)
    pool.shutdown()

    async def main():
        await run_pool_io(pool, lambda: None)

    with pytest.raises(ExecutorShutdownError):
        asyncio.run(main())
