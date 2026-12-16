"""``/api/status`` gives a caller on this machine a read-only snapshot of the gate it relies on.

A supervisor that fronts a loopback-bound listener with a tunnel must confirm three things without
signing in: the listener bound loopback, the gate is on, and which Nous client id is in effect.
``bound_host`` and ``auth_provider_issuers`` answer the first and last; they are non-secret and
served only to a loopback peer that also names a loopback Host, so a tunnel's callers (loopback peer,
public Host) and LAN callers (``Host: localhost`` from a LAN peer) never see them.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.dashboard_auth import clear_providers, register_provider
from plugins.dashboard_auth.nous import NousDashboardAuthProvider
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider

PUBLIC_HOST = "k7p2x9qm4t8d.proxy.example.com"
CLIENT_ID = "agent:hs_9f2c41d7e0a84b13"
_SNAPSHOT_KEYS = {"bound_host", "auth_provider_issuers"}
_STATE_KEYS = ("bound_host", "bound_port", "auth_required", "trusted_public_hosts", "ui_surface")


@pytest.fixture
def listener():
    """The app state of a gated listener bound to loopback behind a public hostname (a tunnel)."""
    state = web_server.app.state
    saved = {key: getattr(state, key) for key in _STATE_KEYS if hasattr(state, key)}
    clear_providers()
    register_provider(NousDashboardAuthProvider(client_id=CLIENT_ID, portal_url="https://portal.example.com"))
    register_provider(StubAuthProvider())
    state.bound_host, state.bound_port, state.auth_required = "127.0.0.1", 9120, True
    state.trusted_public_hosts = frozenset({PUBLIC_HOST})
    yield state
    clear_providers()
    for key in _STATE_KEYS:
        if key in saved:
            setattr(state, key, saved[key])
        elif hasattr(state, key):
            delattr(state, key)


def _status(base_url: str, client=("127.0.0.1", 51000)) -> dict:
    response = TestClient(web_server.app, base_url=base_url, client=client).get("/api/status")
    assert response.status_code == 200
    return response.json()


@pytest.mark.parametrize("host", ["127.0.0.1:9120", "localhost:9120", "[::1]:9120"])
def test_loopback_caller_gets_bound_host_and_effective_client_id(listener, host):
    body = _status(f"http://{host}")

    assert body["auth_required"] is True
    assert body["bound_host"] == "127.0.0.1"
    assert body["auth_provider_issuers"] == {"nous": CLIENT_ID, "stub": None}


def test_tunnel_caller_with_public_host_gets_no_snapshot(listener):
    # cloudflared on this machine: loopback peer, the public hostname as Host.
    body = _status(f"https://{PUBLIC_HOST}")

    assert body["auth_required"] is True
    assert not _SNAPSHOT_KEYS & body.keys()


def test_lan_caller_naming_localhost_gets_no_snapshot(listener):
    listener.bound_host = "0.0.0.0"
    body = _status("http://localhost:9120", client=("192.168.1.23", 51000))

    assert not _SNAPSHOT_KEYS & body.keys()


def test_signed_out_webapp_caller_on_loopback_keeps_the_snapshot(listener):
    # The Webapp trims an unverified caller's body to a short allowlist; the snapshot survives it.
    listener.ui_surface = "webapp"
    body = _status("http://127.0.0.1:9120")

    assert body["bound_host"] == "127.0.0.1"
    assert body["auth_provider_issuers"]["nous"] == CLIENT_ID
    assert "hermes_home" not in body

