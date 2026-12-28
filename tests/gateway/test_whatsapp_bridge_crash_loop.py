"""Crash-loop breaker for the WhatsApp bridge.

The gateway reconnect lane retries a failed bridge forever (30s→5min backoff). A deterministic crash
(revoked session, missing creds) therefore spawns+exits the bridge hundreds of times a day with only a
"retrying" status. After ``_BRIDGE_CRASH_LIMIT`` crash exits inside ``_BRIDGE_CRASH_WINDOW_SECS`` the
adapter must report a NON-retryable fatal so the lane parks the platform, and a successful attach must
clear the record so transient crashes never accumulate toward the limit.
"""

import asyncio
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from gateway.config import Platform
from plugins.platforms.whatsapp import adapter as wa


def _adapter(tmp_path: Path):
    a = wa.WhatsAppAdapter.__new__(wa.WhatsAppAdapter)
    a.platform = Platform.WHATSAPP
    a.config = MagicMock()
    a._session_path = tmp_path / "platforms" / "whatsapp" / "session"
    a._session_path.mkdir(parents=True)
    a._bridge_process = None
    a._bridge_log = a._session_path.parent / "bridge.log"
    a._bridge_log_fh = None
    a._bridge_token = ""
    a._write_runtime_status_safe = lambda *args, **kwargs: None
    return a


def test_record_prunes_outside_window(tmp_path):
    session = tmp_path / "platforms" / "whatsapp" / "session"
    session.mkdir(parents=True)
    now = 10_000.0
    for offset in (5_000, 2_000):  # outside the 1800 s window
        wa._record_bridge_crash(session, now - offset)
    count, spanned, parked = wa._record_bridge_crash(session, now)
    assert count == 1
    assert spanned == 0
    assert parked is False


def test_record_parks_at_limit(tmp_path):
    session = tmp_path / "platforms" / "whatsapp" / "session"
    session.mkdir(parents=True)
    now = 50_000.0
    results = [wa._record_bridge_crash(session, now + i * 10)[2] for i in range(wa._BRIDGE_CRASH_LIMIT)]
    assert results == [False] * (wa._BRIDGE_CRASH_LIMIT - 1) + [True]


def test_bridge_died_parks_platform_on_crash_loop(tmp_path):
    a = _adapter(tmp_path)
    for _ in range(wa._BRIDGE_CRASH_LIMIT - 1):
        assert a._bridge_died("Bridge process died (exit code 1)") is False
        assert a._fatal_error_retryable is True
        assert a._fatal_error_code == "whatsapp_bridge_exited"

    assert a._bridge_died("Bridge process died (exit code 1)") is False
    assert a._fatal_error_code == "whatsapp_bridge_crash_loop"
    assert a._fatal_error_retryable is False  # reconnect lane parks the platform instead of respawning
    assert "restart loop stopped" in a._fatal_error_message
    assert a._fatal_error_message.count("Bridge process died") == 1  # the last error line, not nested


def test_successful_attach_clears_crash_record(tmp_path, monkeypatch):
    a = _adapter(tmp_path)
    for _ in range(wa._BRIDGE_CRASH_LIMIT):
        wa._record_bridge_crash(a._session_path, 1_000.0)
    assert wa._bridge_crash_record_path(a._session_path).exists()

    async def attach():
        a._attach_to_bridge(None)  # adopted bridge: record must not carry over to the next failure
        a._poll_task.cancel()
        await a._http_session.close()

    monkeypatch.setattr(a, "_poll_messages", lambda: asyncio.sleep(0))
    asyncio.run(attach())
    assert not wa._bridge_crash_record_path(a._session_path).exists()
    assert wa._record_bridge_crash(a._session_path, 1_100.0)[0] == 1


def test_bridge_died_without_session_dir_still_reports_fatal(tmp_path):
    """A missing session parent never breaks the error path (status must still be set)."""
    a = _adapter(tmp_path)
    a._session_path = tmp_path / "gone" / "session"
    assert a._bridge_died("boom") is False
    assert a._fatal_error_code == "whatsapp_bridge_exited"
    assert a._fatal_error_retryable is True
