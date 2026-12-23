"""Concurrent provider attempts must not collapse into the same hook gate."""
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from hermes_cli.plugins import PluginManager


@pytest.mark.parametrize("hook_name", [
    "pre_api_request", "post_api_request", "api_request_error",
    "pre_auxiliary_call", "post_auxiliary_call",
])
@pytest.mark.parametrize("with_request_id", [True, False])
def test_distinct_provider_attempts_run_concurrently(hook_name, with_request_id):
    manager = PluginManager()
    entered = threading.Event()
    release = threading.Event()
    seen = []

    def callback(**payload):
        seen.append(payload["attempt"])
        if payload["attempt"] == 1:
            entered.set()
            assert release.wait(5)

    first = {"turn_id": "shared", "attempt": 1}
    second = {"turn_id": "shared", "attempt": 2}
    if with_request_id:
        first["api_request_id"] = "request-1"
        second["api_request_id"] = "request-2"
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(manager._run_hook_callback_bounded, hook_name, callback, first, 5)
        try:
            assert entered.wait(5)
            manager._run_hook_callback_bounded(hook_name, callback, second, 5)
            assert seen == [1, 2]
        finally:
            release.set()
            future.result(timeout=5)


def test_duplicate_request_suppressed_while_distinct_tool_calls_survive():
    manager = PluginManager()
    entered = threading.Event()
    release = threading.Event()
    seen = []

    def callback(**payload):
        seen.append(payload["attempt"])
        if payload["attempt"] == 1:
            entered.set()
            assert release.wait(5)

    def run_pair(hook_name, first, second, expected):
        entered.clear()
        release.clear()
        seen.clear()
        with ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(manager._run_hook_callback_bounded, hook_name, callback, first, 5)
            try:
                assert entered.wait(5)
                manager._run_hook_callback_bounded(hook_name, callback, second, 5)
                assert seen == expected
            finally:
                release.set()
                future.result(timeout=5)

    run_pair("pre_api_request",
             {"api_request_id": "same", "attempt": 1},
             {"api_request_id": "same", "attempt": 2}, [1])
    run_pair("pre_tool_call",
             {"api_request_id": "same", "tool_call_id": "tool-1", "attempt": 1},
             {"api_request_id": "same", "tool_call_id": "tool-2", "attempt": 2}, [1, 2])
