"""Slack publishes runtime status on connect and disconnect (#161175).

``SlackAdapter`` used to flip ``_running`` directly on a successful connect and never
called ``_mark_disconnected()``, so the multiplexer's ``gateway_state.json`` had no
``<profile>:slack`` entry and the Messaging page showed "Restart to apply" forever.
"""

from __future__ import annotations

import os
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from gateway import status


import plugins.platforms.slack.adapter as _slack_mod

_slack_mod.SLACK_AVAILABLE = True

from gateway.config import PlatformConfig
from plugins.platforms.slack.adapter import SlackAdapter


def _noop_decorator(*_args, **_kwargs):
    def decorator(fn):
        return fn
    return decorator


async def _connect(adapter: SlackAdapter) -> bool:
    """Run ``connect()`` against a fake AsyncApp and workspace."""
    mock_app = MagicMock()
    mock_app.event = _noop_decorator
    mock_app.command = _noop_decorator
    mock_app.action = _noop_decorator
    mock_app.client = AsyncMock()

    mock_web_client = AsyncMock()
    mock_web_client.auth_test = AsyncMock(return_value={
        "user_id": "U_BOT",
        "user": "testbot",
        "bot_id": "B_FAKE",
        "team_id": "T_FAKE",
        "team": "FakeTeam",
    })

    with patch.object(_slack_mod, "AsyncApp", return_value=mock_app), \
         patch.object(_slack_mod, "AsyncWebClient", return_value=mock_web_client), \
         patch.dict(os.environ, {"SLACK_APP_TOKEN": "xapp-fake"}), \
         patch("gateway.status.acquire_scoped_lock", return_value=(True, None)), \
         patch("gateway.status_scoped_locks.release_scoped_lock"), \
         patch.object(adapter, "_start_socket_mode_handler"), \
         patch.object(adapter, "_ensure_socket_watchdog"):
        return await adapter.connect()


@pytest.mark.asyncio
async def test_connect_publishes_connected_and_clears_a_stale_fatal(tmp_path, monkeypatch):
    """Connecting after a fatal error must clear the stamp and report connected."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
    adapter._runtime_status_platform_key = "dev:slack"
    adapter._set_fatal_error("slack_connect_error", "boom", retryable=True)
    assert adapter.has_fatal_error is True

    assert await _connect(adapter) is True
    assert status.flush_runtime_status(timeout=2.0)
    entry = status.read_runtime_status()["platforms"]["dev:slack"]

    assert entry["state"] == "connected"
    assert adapter.has_fatal_error is False


@pytest.mark.asyncio
async def test_disconnect_publishes_disconnected(tmp_path, monkeypatch):
    """Final teardown must not leave a connected record behind."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
    adapter._runtime_status_platform_key = "dev:slack"
    assert await _connect(adapter) is True
    assert status.flush_runtime_status(timeout=2.0)

    with patch.object(adapter, "_stop_socket_mode_handler", AsyncMock()), \
         patch.object(adapter, "_cancel_socket_watchdog", AsyncMock()):
        await adapter.disconnect()

    assert status.flush_runtime_status(timeout=2.0)
    entry = status.read_runtime_status()["platforms"]["dev:slack"]
    assert entry["state"] == "disconnected"


@pytest.mark.asyncio
async def test_a_failed_start_does_not_publish_connected(tmp_path, monkeypatch):
    """A failed start must not report connected or clear the fatal record."""
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    adapter = SlackAdapter(PlatformConfig(enabled=True, token="xoxb-fake"))
    adapter._runtime_status_platform_key = "dev:slack"
    adapter._set_fatal_error("slack_connect_error", "boom", retryable=True)

    with patch.object(adapter, "_authenticate_workspace",
                      AsyncMock(side_effect=RuntimeError("auth failed"))):
        assert await _connect(adapter) is False

    assert status.flush_runtime_status(timeout=2.0)
    entry = status.read_runtime_status()["platforms"]["dev:slack"]
    assert entry["state"] == "fatal"
    assert adapter.has_fatal_error is True
    assert adapter._running is False
