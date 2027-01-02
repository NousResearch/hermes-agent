"""The sandbox and browser cleanup threads wait on their stop signal, not on ``time.sleep``.

A test that fakes ``time.sleep`` fakes it for the whole process, so a cleanup thread left by an earlier test
stopped pausing and spun: 19 million calls in one 80 s turn that takes 0.5 s, up to a killed CI batch.
"""

from __future__ import annotations

import threading
import time

import pytest

from browser import session as browser_session
from browser import session_lifecycle
from tools import terminal_tool


@pytest.mark.parametrize("module, start, stop, passes", [
    (terminal_tool, terminal_tool._start_cleanup_thread, terminal_tool._stop_cleanup_thread,
     [(terminal_tool, "_cleanup_inactive_envs")]),
    (browser_session, session_lifecycle.start_cleanup_thread, session_lifecycle.stop_cleanup_thread,
     [(session_lifecycle, "reap_orphaned_browser_sessions"), (session_lifecycle, "cleanup_inactive_sessions")]),
], ids=["sandboxes", "browser"])
def test_a_waiting_cleanup_thread_ignores_time_sleep_and_stops_at_once(monkeypatch, module, start, stop, passes) -> None:
    stop()  # one left by an earlier test
    swept, slept = threading.Event(), threading.Event()
    for owner, name in passes:
        monkeypatch.setattr(owner, name, lambda *_a: swept.set())
    monkeypatch.setattr(module, "_cleanup_thread", None)
    monkeypatch.setattr(module, "_cleanup_running", False)
    monkeypatch.setattr(time, "sleep",
                        lambda _s: threading.current_thread() is module._cleanup_thread and slept.set())
    start()
    thread = module._cleanup_thread
    try:
        assert swept.wait(20)
        assert not slept.wait(0.5)
    finally:
        stop()
    assert not thread.is_alive()
