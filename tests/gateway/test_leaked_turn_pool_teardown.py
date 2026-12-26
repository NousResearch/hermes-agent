"""tests/_fixtures/turn_pool_teardown.py::_shut_down_pools_started_since: shut runner pools, never process singletons.

Self-contained: each test snapshots threads, starts its own pools, and calls the helper the
autouse ``_shut_down_leaked_turn_executors`` teardown calls.
"""

import threading

import pytest

from gateway.turn_executor import _UnboundedThreadExecutor
from tests._fixtures.turn_pool_teardown import LeakedTurnPoolWedgedWarning, _shut_down_pools_started_since


def test_teardown_shuts_a_runner_pool_and_leaves_a_singleton_pool_usable():
    before = set(threading.enumerate())
    runner = _UnboundedThreadExecutor(thread_name_prefix="hermes-gateway")
    singleton = _UnboundedThreadExecutor(thread_name_prefix="hermes-api-turn")
    try:
        assert runner.submit(lambda: 1).result(timeout=5) == 1
        _shut_down_pools_started_since(before)
        runner._starter.join(timeout=5)
        assert runner._shutdown and not runner._starter.is_alive()
        assert not singleton._shutdown
        assert singleton.submit(lambda: 2).result(timeout=5) == 2
    finally:
        runner.shutdown(wait=True)
        singleton.shutdown(wait=True)


def test_a_wedged_runner_pool_is_warned_not_dropped_silently():
    before = set(threading.enumerate())
    runner = _UnboundedThreadExecutor(thread_name_prefix="hermes-gateway")
    runner._lock.acquire()  # the reviewer's repro: hold the pool lock through teardown
    try:
        with pytest.warns(LeakedTurnPoolWedgedWarning, match="hermes-gateway_starter"):
            _shut_down_pools_started_since(before, timeout=0.2)
        assert runner._starter.is_alive()
    finally:
        runner._lock.release()
        runner.shutdown(wait=True)
    assert not runner._starter.is_alive()
