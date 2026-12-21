"""tests/conftest.py::_shut_down_leaked_turn_executors: shut runner pools, never process singletons.

The two tests run in file order: the first leaves both pools running, the second reads what the
autouse teardown between them did.
"""

from gateway.turn_executor import _UnboundedThreadExecutor

_left_running: dict = {}


def test_leave_a_runner_pool_and_a_process_singleton_running():
    _left_running["runner"] = _UnboundedThreadExecutor(thread_name_prefix="hermes-gateway")
    _left_running["singleton"] = _UnboundedThreadExecutor(thread_name_prefix="hermes-api-turn")
    assert _left_running["runner"].submit(lambda: 1).result(timeout=5) == 1


def test_teardown_shut_the_runner_pool_and_left_the_singleton_usable():
    runner, singleton = _left_running.pop("runner"), _left_running.pop("singleton")
    runner._starter.join(timeout=5)
    assert not runner._starter.is_alive()
    try:
        assert singleton.submit(lambda: 2).result(timeout=5) == 2
    finally:
        singleton.shutdown(wait=True)
