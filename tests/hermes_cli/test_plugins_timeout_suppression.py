"""Hook timeout suppression ends as soon as the timed-out callback returns."""

from __future__ import annotations

import threading
import time

from hermes_cli.plugins import PluginManager, _PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE


def test_slow_pre_tool_call_guard_recovers_when_it_returns(monkeypatch):
    """One timeout must not fail later tool calls closed once the slow callback returns."""
    monkeypatch.setattr(
        "hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.1
    )
    release = threading.Event()
    calls: list[int] = []

    def guard(**_kwargs):
        calls.append(1)
        if len(calls) == 1:
            release.wait(timeout=10.0)  # slow once, then fast

    mgr = PluginManager()
    mgr._hook_timeout_suppression_seconds = 60.0  # production window
    mgr._hooks["pre_tool_call"] = [guard]

    blocked = [{"action": "block", "message": _PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE}]
    assert mgr.invoke_hook("pre_tool_call", tool_name="terminal", tool_call_id="a") == blocked
    assert mgr.invoke_hook("pre_tool_call", tool_name="terminal", tool_call_id="b") == blocked  # still running
    release.set()
    deadline = time.monotonic() + 5.0
    while mgr._hook_abandoned and time.monotonic() < deadline:
        time.sleep(0.01)
    assert mgr.invoke_hook("pre_tool_call", tool_name="terminal", tool_call_id="c") == []
    assert mgr.invoke_hook("pre_tool_call", tool_name="read_file", tool_call_id="d") == []
    assert len(calls) == 3


def test_slow_fail_open_hook_recovers_when_it_returns(monkeypatch):
    """Fail-open hooks must stop being skipped once their slow worker returns."""
    monkeypatch.setattr(
        "hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.1
    )
    release = threading.Event()
    calls: list[int] = []

    def observer(**_kwargs):
        calls.append(1)
        if len(calls) == 1:
            release.wait(timeout=10.0)

    mgr = PluginManager()
    mgr._hook_timeout_suppression_seconds = 60.0
    mgr._hooks["post_tool_call"] = [observer]

    mgr.invoke_hook("post_tool_call", tool_name="read_file", tool_call_id="a")
    mgr.invoke_hook("post_tool_call", tool_name="read_file", tool_call_id="b")  # suppressed while running
    assert len(calls) == 1
    release.set()
    deadline = time.monotonic() + 5.0
    while mgr._hook_abandoned and time.monotonic() < deadline:
        time.sleep(0.01)
    mgr.invoke_hook("post_tool_call", tool_name="read_file", tool_call_id="c")
    assert len(calls) == 2


def test_worker_finishing_at_timeout_does_not_leave_phantom_suppression(monkeypatch):
    """If the worker completes between wait expiry and the timeout lock, no worker remains
    to clear suppression, so no suppression window may be armed."""
    import hermes_cli.plugins_dispatch as dispatch

    class _RacingEvent(threading.Event):
        def wait(self, timeout=None):
            super().wait(timeout=10.0)
            return False

    class _Threading:
        Event = _RacingEvent

        def __getattr__(self, name):
            return getattr(threading, name)

    monkeypatch.setattr(dispatch, "threading", _Threading())
    monkeypatch.setattr(
        "hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.1
    )
    starts: list[int] = []

    def quick(**_kwargs):
        starts.append(1)

    mgr = PluginManager()
    mgr._hook_timeout_suppression_seconds = 60.0
    mgr._hooks["post_tool_call"] = [quick]

    mgr.invoke_hook("post_tool_call", tool_name="read_file", tool_call_id="call-a")
    assert mgr._hook_abandoned == {}
    assert mgr._hook_timeout_suppressed_until == {}
    mgr.invoke_hook("post_tool_call", tool_name="read_file", tool_call_id="call-b")
    assert len(starts) == 2
