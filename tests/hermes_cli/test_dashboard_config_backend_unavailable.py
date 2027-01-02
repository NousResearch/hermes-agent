"""Regression tests for #178260: ConfigBackendUnavailable (SystemExit) at dashboard boundaries."""
from __future__ import annotations

import pytest
from starlette.testclient import WebSocketDenialResponse
from starlette.websockets import WebSocketDisconnect

import sqlite_support
from hermes_cli import config as config_mod
from hermes_cli import env_loader
from hermes_cli import web_server_dashboard as dashboard
from hermes_cli.config_backend import ConfigBackendUnavailable
from tests.hermes_cli import test_plugin_api_consent_gate as consent_gate

daemon = consent_gate.daemon
_install, _plugins = consent_gate._install, consent_gate._plugins
NAME = "beta-only"
PING = f"/api/plugins/{NAME}/ping"
EVENTS = f"/api/plugins/{NAME}/events"
SECRET_LEAK = "https://internal-config-plane.local:8443/token=secret123"


def _setup_beta(daemon, *, enabled: bool = True) -> None:
    _install(daemon.beta, NAME)
    _plugins(daemon.beta, enabled=[NAME] if enabled else [], isolation="in_process")
    _plugins(daemon.launch)


def test_plugin_api_gate_secondary_profile_config_outage_returns_sanitized_503(daemon, monkeypatch):
    _setup_beta(daemon, enabled=True)

    # Healthy control first: secondary profile succeeds when config backend is reachable.
    ok = daemon.client.get(PING, params={"profile": "beta"}, headers=daemon.owner)
    assert ok.status_code == 200
    assert ok.json() == {"hosted": True}

    def _boom(_home):
        raise ConfigBackendUnavailable(f"remote backend 503 at {SECRET_LEAK}")

    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", _boom)

    resp = daemon.client.get(PING, params={"profile": "beta"}, headers=daemon.owner)
    assert resp.status_code == 503
    body = resp.json()
    assert body.get("code") == "config_backend_unavailable"
    assert SECRET_LEAK not in resp.text


def test_plugin_api_gate_disabled_control_still_404(daemon):
    _setup_beta(daemon, enabled=False)
    resp = daemon.client.get(PING, params={"profile": "beta"}, headers=daemon.owner)
    assert resp.status_code == 404


def test_plugin_ws_gate_secondary_profile_config_outage_closes_cleanly(daemon, monkeypatch):
    _setup_beta(daemon, enabled=True)

    def _boom(_home):
        raise ConfigBackendUnavailable(f"remote backend 503 at {SECRET_LEAK}")

    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", _boom)

    with pytest.raises((WebSocketDisconnect, WebSocketDenialResponse)) as exc_info:
        with daemon.client.websocket_connect(f"{EVENTS}?profile=beta", headers=daemon.owner):
            pass
    assert SECRET_LEAK not in str(exc_info.value)


def test_plugins_hub_secondary_profile_config_outage_returns_sanitized_503(daemon, monkeypatch):
    _setup_beta(daemon, enabled=True)

    ok = daemon.client.get("/api/dashboard/plugins/hub", params={"profile": "beta"}, headers=daemon.owner)
    assert ok.status_code == 200

    def _boom(_home):
        raise ConfigBackendUnavailable(f"remote backend 503 at {SECRET_LEAK}")

    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", _boom)

    resp = daemon.client.get("/api/dashboard/plugins/hub", params={"profile": "beta"}, headers=daemon.owner)
    assert resp.status_code == 503
    body = resp.json()
    assert body.get("code") == "config_backend_unavailable"
    assert SECRET_LEAK not in resp.text


def test_plugin_enable_sets_here_propagates_config_backend_unavailable(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise ConfigBackendUnavailable(f"remote backend 503 at {SECRET_LEAK}")

    monkeypatch.setattr(config_mod, "load_config_readonly", _boom)
    with pytest.raises(ConfigBackendUnavailable):
        dashboard._plugin_enable_sets_here()


def test_plugin_enable_sets_here_does_not_swallow_plain_system_exit(monkeypatch):
    def _exit(*_args, **_kwargs):
        raise SystemExit(7)

    monkeypatch.setattr(config_mod, "load_config_readonly", _exit)
    with pytest.raises(SystemExit) as exc_info:
        dashboard._plugin_enable_sets_here()
    assert exc_info.value.code == 7


def test_resolve_journal_mode_falls_back_to_wal_on_config_backend_unavailable(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise ConfigBackendUnavailable(f"remote backend 503 at {SECRET_LEAK}")

    monkeypatch.setattr(config_mod, "load_config_readonly", _boom)
    assert sqlite_support.resolve_journal_mode() == "wal"


def test_resolve_journal_mode_does_not_swallow_plain_system_exit(monkeypatch):
    def _exit(*_args, **_kwargs):
        raise SystemExit(9)

    monkeypatch.setattr(config_mod, "load_config_readonly", _exit)
    with pytest.raises(SystemExit) as exc_info:
        sqlite_support.resolve_journal_mode()
    assert exc_info.value.code == 9


@pytest.mark.asyncio
async def test_plugin_api_hot_mount_returns_sanitized_503_on_config_backend_unavailable(daemon, monkeypatch):
    _setup_beta(daemon, enabled=True)

    def _boom(_home):
        raise ConfigBackendUnavailable(f"remote backend 503 at {SECRET_LEAK}")

    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", _boom)

    sent: list[dict] = []

    async def _send(msg: dict) -> None:
        sent.append(msg)

    async def _receive() -> dict:
        return {"type": "http.request", "body": b""}

    scope = {
        "type": "http",
        "method": "GET",
        "path": PING,
        "query_string": b"profile=beta",
        "headers": [],
        "path_params": {"name": NAME},
    }
    await dashboard._PluginApiHotMount()(scope, _receive, _send)

    start = next(m for m in sent if m["type"] == "http.response.start")
    body = b"".join(m.get("body", b"") for m in sent if m["type"] == "http.response.body").decode()
    assert start["status"] == 503
    assert "config_backend_unavailable" in body
    assert SECRET_LEAK not in body


@pytest.mark.asyncio
async def test_plugin_route_secret_scope_converts_config_backend_unavailable(daemon, monkeypatch):
    from fastapi import HTTPException, WebSocketException
    from starlette.requests import HTTPConnection

    _setup_beta(daemon, enabled=True)

    def _boom(_home):
        raise ConfigBackendUnavailable(f"remote backend 503 at {SECRET_LEAK}")

    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", _boom)

    http_conn = HTTPConnection({
        "type": "http",
        "method": "GET",
        "path": PING,
        "query_string": b"profile=beta",
        "headers": [],
        "state": {},
    })
    gen = dashboard._plugin_route_secret_scope(http_conn, profile="beta")
    with pytest.raises(HTTPException) as http_exc:
        await gen.__anext__()
    assert http_exc.value.status_code == 503
    assert http_exc.value.detail == {"code": "config_backend_unavailable", "message": "Configuration backend unavailable"}
    assert SECRET_LEAK not in str(http_exc.value.detail)

    ws_conn = HTTPConnection({
        "type": "websocket",
        "path": EVENTS,
        "query_string": b"profile=beta",
        "headers": [],
        "state": {},
    })
    ws_gen = dashboard._plugin_route_secret_scope(ws_conn, profile="beta")
    with pytest.raises(WebSocketException) as ws_exc:
        await ws_gen.__anext__()
    assert ws_exc.value.code == 1011
    assert ws_exc.value.reason == "config_backend_unavailable"
    assert SECRET_LEAK not in str(ws_exc.value)


def test_journal_mode_explicitly_configured_fails_closed_on_config_backend_unavailable(monkeypatch):
    def _boom(*_args, **_kwargs):
        raise ConfigBackendUnavailable(f"remote backend 503 at {SECRET_LEAK}")

    monkeypatch.setattr(config_mod, "read_raw_config_readonly", _boom)
    assert sqlite_support._journal_mode_explicitly_configured() is True


def test_journal_mode_explicitly_configured_does_not_swallow_plain_system_exit(monkeypatch):
    def _exit(*_args, **_kwargs):
        raise SystemExit(11)

    monkeypatch.setattr(config_mod, "read_raw_config_readonly", _exit)
    with pytest.raises(SystemExit) as exc_info:
        sqlite_support._journal_mode_explicitly_configured()
    assert exc_info.value.code == 11


@pytest.mark.asyncio
async def test_plugin_ws_gate_suppresses_double_close_runtime_error(daemon, monkeypatch):
    from hermes_cli import web_server

    _setup_beta(daemon, enabled=True)

    def _boom(_home):
        raise ConfigBackendUnavailable(f"remote backend 503 at {SECRET_LEAK}")

    monkeypatch.setattr(env_loader, "hydrate_profile_secret_sources", _boom)

    closed_msgs: list[dict] = []

    async def _already_closed_send(msg: dict) -> None:
        closed_msgs.append(msg)
        raise RuntimeError("Unexpected ASGI message 'websocket.close', after sending 'websocket.close'.")

    async def _receive() -> dict:
        return {"type": "websocket.connect"}

    async def _dummy_app(_scope, _receive, _send) -> None:
        return None

    gate = dashboard.PluginApiWebSocketGate(_dummy_app)
    scope = {
        "type": "websocket",
        "path": EVENTS,
        "query_string": f"token={web_server._SESSION_TOKEN}&profile=beta".encode(),
        "scheme": "ws",
        "server": ("testserver", 80),
        "client": ("127.0.0.1", 50000),
        "headers": [(b"host", b"testserver")],
        "subprotocols": [],
        "state": {},
    }
    await gate(scope, _receive, _already_closed_send)
    assert closed_msgs == [{
        "type": "websocket.close",
        "code": 1011,
        "reason": "config_backend_unavailable",
    }]
