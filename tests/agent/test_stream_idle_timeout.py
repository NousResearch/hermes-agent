"""Tests for the per-attempt stream idle abort (issue #171839).

A stream that opens headers but emits no chunks must be killed before the full
stale budget expires, so the retry loop moves on to the next model instead of
waiting to the stale watchdog.
"""

import threading
import time
import unittest
from types import SimpleNamespace

from agent.chat_completion_helpers import _StreamingCall
from agent.chat_completion_stream_monitor import StreamingWaitMonitor


class FakeAgent:
    """Minimal stand-in for an AIAgent slice used by the idle-watchdog paths."""

    def __init__(self, provider="openai", model="test-model", base_url="https://api.openai.com/v1"):
        self.provider = provider
        self.model = model
        self.base_url = base_url
        self.cfg = {"agent": {"stream_idle_timeout": 45.0}}
        self._interrupt_requested = False
        self._stream_idle_kills = []
        self._stale_streak = 0
        self._consecutive_stale_streams = 0
        self.clients = SimpleNamespace(diag={}, close_once=lambda reason: None)
        self._stop_monitor = threading.Event()

    # ---------- surface the monitor touches ----------
    def _buffer_diagnostic_status(self, msg):
        pass

    def _touch_activity(self, msg):
        # First idle/stale kill stops the monitor loop so the test doesn't hang.
        if not self._stop_monitor.is_set() and "reconnecting" in str(msg):
            self._stop_monitor.set()

    def _emit_diagnostic_wait(self, msg):
        pass

    def _stream_diag_capture_response(self, diag, response):
        pass

    def _bump_stale_streak(self):
        self._stale_streak += 1


class TestIdleTimeoutResolver(unittest.TestCase):
    def test_env_wins_over_config(self):
        import os
        os.environ["HERMES_STREAM_IDLE_TIMEOUT"] = "30"
        try:
            agent = FakeAgent()
            call = _StreamingCall(agent, {"model": agent.model}, lambda: None)
            call._resolve_stream_idle_timeout()
            self.assertEqual(call.stream_idle_timeout, 30.0)
        finally:
            del os.environ["HERMES_STREAM_IDLE_TIMEOUT"]

    def test_config_fallback(self):
        import os
        if "HERMES_STREAM_IDLE_TIMEOUT" in os.environ:
            del os.environ["HERMES_STREAM_IDLE_TIMEOUT"]
        agent = FakeAgent()
        call = _StreamingCall(agent, {"model": agent.model}, lambda: None)
        call._resolve_stream_idle_timeout()
        self.assertEqual(call.stream_idle_timeout, 45.0)

    def test_default_disabled(self):
        import os
        if "HERMES_STREAM_IDLE_TIMEOUT" in os.environ:
            del os.environ["HERMES_STREAM_IDLE_TIMEOUT"]
        agent = FakeAgent()
        agent.cfg = {"agent": {}}
        call = _StreamingCall(agent, {"model": agent.model}, lambda: None)
        call._resolve_stream_idle_timeout()
        self.assertEqual(call.stream_idle_timeout, 0.0)


class TestIdleAbortTriggers(unittest.TestCase):
    def test_idle_kill_bumps_streak(self):
        agent = FakeAgent()
        call = _StreamingCall(agent, {"model": agent.model}, lambda: None)
        call.stream_attempt_state = {"current": 1, "cancelled": set()}
        call.stream_idle_timeout = 45.0
        call._stream_opened_at = time.time() - 50.0
        call.last_chunk_time["t"] = time.time() - 50.0
        call._attempt_stream_response = SimpleNamespace()
        call._kill_idle_stream(46.0)
        self.assertEqual(agent._consecutive_stale_streams, 1)


class TestMonitorIdleAbort(unittest.TestCase):
    def test_poll_loop_triggers_idle_kill(self):
        """_poll_until_done fires the idle kill instead of waiting to stale."""
        agent = FakeAgent()
        monitor = StreamingWaitMonitor.__new__(StreamingWaitMonitor)
        monitor.agent = agent
        monitor.api_kwargs = {"model": agent.model}
        monitor.clients = agent.clients
        monitor.stream_attempt_lock = threading.Lock()
        monitor.stream_attempt_state = {"current": 1, "cancelled": set()}
        monitor._attempt_stream_response = SimpleNamespace()
        monitor._stream_stale_timeout = 180.0
        monitor.stream_idle_timeout = 45.0
        monitor.last_chunk_time = {"t": time.time() - 50.0}
        monitor._stream_opened_at = time.time() - 50.0
        monitor._call_done = agent._stop_monitor  # set by _touch_activity after the kill
        monitor._mon = SimpleNamespace(last_heartbeat=0.0, wait_notice_started_ts=None, wait_notice=SimpleNamespace(reset=lambda: None))

        killed = []

        def _kill_idle_stream(elapsed):
            killed.append(elapsed)
            # Mirror real teardown: _kill_idle_stream -> _rearm_or_abandon_after_kill -> _touch_activity
            agent._touch_activity(f"stale stream detected after {elapsed}s, reconnecting")
        monitor._kill_idle_stream = _kill_idle_stream
        monitor._check_stream_lifetime = lambda: None

        monitor._poll_until_done()

        self.assertEqual(len(killed), 1)
        self.assertGreater(killed[0], 45.0)


if __name__ == "__main__":
    unittest.main()
