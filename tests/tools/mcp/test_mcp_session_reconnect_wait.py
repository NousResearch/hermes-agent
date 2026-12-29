"""Session-expired reconnect must outlast a server restart, and a parked server
must come back quickly — together these decide how long an agent stays blind to a
server that restarts on deploy (measured control-plane outage: 14-17s per merge).
"""
from __future__ import annotations

import inspect

import pytest

from tools.mcp import handlers
from tools.mcp import models as mcp_models

_OBSERVED_DEPLOY_OUTAGE_S = 17.0   # stop 09:08:09 -> ready 09:08:26


class _SessionExpired(Exception):
    """Carries the 404 shape an expired streamable-HTTP session is classified by."""

    def __init__(self) -> None:
        super().__init__("session not found")
        self.error = type("Err", (), {"code": 404})()


@pytest.fixture
def reconnect_calls(monkeypatch):
    """Record reconnect waits; stub the retry and the server lookup."""
    calls: list[dict] = []

    def fake_wait(server_name, srv, *, op_description=None, timeout=None, stop_on_failure=False):
        calls.append({"server": server_name, "timeout": timeout, "stop_on_failure": stop_on_failure})
        return True

    srv = type("Srv", (), {"_is_http": lambda self: True, "_config": {"url": "http://127.0.0.1:9/mcp"}})()
    monkeypatch.setattr(handlers._loop, "_signal_reconnect_and_wait", fake_wait, raising=False)
    monkeypatch.setattr(handlers, "_lookup_reconnectable_server", lambda name, **kw: srv, raising=False)
    monkeypatch.setattr(handlers, "_reset_server_error", lambda name: None, raising=False)
    monkeypatch.setattr(handlers, "_bump_server_error", lambda name: None, raising=False)
    monkeypatch.setattr(handlers, "_retry_once", lambda *a, **kw: "RETRIED", raising=False)
    return calls


def test_reconnect_window_outlasts_a_deploy_restart():
    assert mcp_models._SESSION_RECONNECT_WAIT_SEC > _OBSERVED_DEPLOY_OUTAGE_S, (
        "the reconnect wait must outlast a server restart, or the first call after a "
        "deploy fails as session-expired instead of reconnecting"
    )


def test_parked_server_is_reprobed_within_a_minute_and_a_five_minute_ceiling():
    assert mcp_models._PARKED_RETRY_INTERVAL <= 60
    assert mcp_models._PARKED_PROBE_BACKOFF_MAX <= 300
    assert mcp_models._PARKED_PROBE_BACKOFF_MAX >= mcp_models._PARKED_RETRY_INTERVAL


def test_read_path_waits_the_module_window_then_retries_once(reconnect_calls):
    out = handlers._handle_session_expired_and_retry(
        "demo", _SessionExpired(), lambda: "ok", "read op",
        call_may_have_side_effects=False, swallowed_404=lambda: True)
    assert out == "RETRIED"
    assert reconnect_calls and reconnect_calls[-1]["timeout"] == mcp_models._SESSION_RECONNECT_WAIT_SEC
    assert reconnect_calls[-1]["stop_on_failure"] is False


def test_write_path_waits_the_same_window_but_never_reruns(reconnect_calls):
    out = handlers._handle_session_expired_and_retry(
        "demo", _SessionExpired(), lambda: "ok", "write op",
        call_may_have_side_effects=True, swallowed_404=lambda: True)
    assert reconnect_calls and reconnect_calls[-1]["timeout"] == mcp_models._SESSION_RECONNECT_WAIT_SEC
    assert reconnect_calls[-1]["stop_on_failure"] is True
    assert out is not None, "a write-capable call reports outcome_uncertain instead of retrying"


def test_session_expired_path_has_no_hardcoded_timeout():
    src = inspect.getsource(handlers._handle_session_expired_and_retry)
    assert "_SESSION_RECONNECT_WAIT_SEC" in src
    assert "timeout=15" not in src, "the hardcoded 15s reconnect window must not come back"
