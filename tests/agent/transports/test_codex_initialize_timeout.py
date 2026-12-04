"""``agent.codex_app_server_initialize_timeout`` raises the app-server handshake budget.

Unset, the handshake stays at 10s, which is the historical hardcoded default.
"""

from __future__ import annotations

from unittest.mock import Mock

import pytest

from agent.transports.codex_app_server import CodexAppServerClient, _initialize_timeout


def _config(value):
    return lambda: {"agent": {"codex_app_server_initialize_timeout": value}}


def test_unset_config_keeps_the_ten_second_default(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", dict)
    assert _initialize_timeout() == 10.0


def test_positive_config_raises_the_budget(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", _config(45))
    assert _initialize_timeout() == 45.0
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", _config(12.5))
    assert _initialize_timeout() == 12.5


@pytest.mark.parametrize("raw", [0, -1, True, False, "60", None, "slow"])
def test_non_positive_or_non_numeric_config_keeps_the_default(monkeypatch, raw):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", _config(raw))
    assert _initialize_timeout() == 10.0


def test_failed_config_read_keeps_the_default(monkeypatch):
    def _boom():
        raise OSError("config unreadable")

    monkeypatch.setattr("hermes_cli.config.load_config_readonly", _boom)
    assert _initialize_timeout() == 10.0


def _client() -> CodexAppServerClient:
    client = object.__new__(CodexAppServerClient)
    client._initialized = False
    client.request = Mock(return_value={"ok": True})
    client.notify = Mock()
    return client


def test_initialize_uses_config_when_timeout_is_omitted(monkeypatch):
    monkeypatch.setattr("hermes_cli.config.load_config_readonly", _config(25))
    client = _client()
    assert client.initialize() == {"ok": True}
    assert client.request.call_args.kwargs["timeout"] == 25.0
    client.notify.assert_called_once_with("initialized")


def test_explicit_timeout_skips_config(monkeypatch):
    def _boom():
        raise AssertionError("config must not be read when timeout is explicit")

    monkeypatch.setattr("hermes_cli.config.load_config_readonly", _boom)
    client = _client()
    client.initialize(timeout=3.5)
    assert client.request.call_args.kwargs["timeout"] == 3.5
