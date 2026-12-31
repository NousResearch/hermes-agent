"""``/api/status`` gives a caller on this machine a read-only snapshot of the gate it relies on.

A supervisor that fronts a loopback-bound listener with a tunnel must confirm three things without
signing in: the listener bound loopback, the gate is on, and which Nous client id is in effect.
``bound_host`` and ``auth_provider_issuers`` answer the first and last; they are non-secret and
served only to a direct local connection (loopback peer, loopback Host, no forwarding headers), so a
tunnel's callers (loopback peer with the public Host, or a rewritten Host plus forwarding headers) and
LAN callers (``Host: localhost`` from a LAN peer) never see them.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.dashboard_auth import clear_providers, register_provider
from hermes_cli.dashboard_auth.peer_pass import peer_access_contract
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


def _status(base_url: str, client=("127.0.0.1", 51000), headers=None, app=None) -> dict:
    response = TestClient(app or web_server.app, base_url=base_url, client=client,
                          raise_server_exceptions=False).get("/api/status", headers=headers)
    assert response.status_code == 200
    return response.json()


def _with_socket_peer(peer):
    """The app behind the gateway listener's wrapper, which saves the raw socket peer before
    uvicorn's trusted-proxy normalisation rewrites ``scope["client"]``."""
    async def app(scope, receive, send):
        if scope["type"] in {"http", "websocket"}:
            scope["hermes.gateway_socket_peer"] = peer
        await web_server.app(scope, receive, send)
    return app


@pytest.mark.parametrize("host", ["127.0.0.1:9120", "localhost:9120", "[::1]:9120"])
def test_loopback_caller_gets_bound_host_and_effective_client_id(listener, host):
    body = _status(f"http://{host}")

    assert body["auth_required"] is True
    assert body["bound_host"] == "127.0.0.1"
    assert body["auth_provider_issuers"] == {"nous": CLIENT_ID, "stub": None}


@pytest.mark.parametrize("host", ["127.0.0.1", "localhost"])
def test_dual_stack_listener_reports_snapshot_for_ipv4_loopback(listener, host):
    listener.bound_host = "::"
    body = _status(f"http://{host}:9120", client=("::ffff:127.0.0.1", 51000))

    assert body["bound_host"] == "::"
    assert body["auth_provider_issuers"] == {"nous": CLIENT_ID, "stub": None}


def test_dual_stack_listener_withholds_snapshot_for_mapped_lan_peer(listener):
    listener.bound_host = "::"
    body = _status("http://localhost:9120", client=("::ffff:10.0.0.5", 51000))

    assert not _SNAPSHOT_KEYS & body.keys()


def test_duplicate_host_headers_get_no_snapshot(listener):
    body = _status("http://localhost:9120", headers=[("Host", "localhost"), ("Host", "evil.example.com")])

    assert not _SNAPSHOT_KEYS & body.keys()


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


def test_signed_out_webapp_caller_learns_whether_peer_passes_are_taken(listener):
    """The pass issuer asks from outside, signed out, and the Webapp may be the only listener."""
    listener.ui_surface = "webapp"
    assert _status(f"https://{PUBLIC_HOST}")["peer_access"] == peer_access_contract() > 0

    clear_providers()
    register_provider(StubAuthProvider())
    assert _status(f"https://{PUBLIC_HOST}")["peer_access"] == 0


# A reverse proxy on this machine that rewrites Host to localhost: loopback peer, loopback Host,
# plus the relay markers it adds. Each marker alone is enough to withhold the snapshot.
_RELAY_HEADERS = [
    {"X-Forwarded-For": "203.0.113.8"}, {"X-Forwarded-Host": "public.example"},
    {"X-Forwarded-Proto": "https"}, {"X-Forwarded-Port": "443"}, {"X-Forwarded-Server": "edge-1"},
    {"X-Forwarded-Prefix": "/hermes"},
    {"Forwarded": "for=203.0.113.8;proto=https"}, {"X-Real-IP": "203.0.113.8"},
    {"CF-Connecting-IP": "203.0.113.8"}, {"CF-Ray": "8a1b2c3d4e5f-SYD"},
    {"True-Client-IP": "203.0.113.8"}, {"Via": "1.1 proxy.example"}]


def test_every_relay_marker_the_check_knows_is_exercised_here():
    """A marker added to the check gets a case in ``_RELAY_HEADERS`` too."""
    from hermes_cli.web_server_boundary import _RELAY_HEADERS as known

    assert known <= {next(iter(h)).lower() for h in _RELAY_HEADERS}


@pytest.mark.parametrize("relay", _RELAY_HEADERS, ids=lambda h: next(iter(h)))
def test_host_rewriting_proxy_with_relay_headers_gets_no_snapshot(listener, relay):
    body = _status("http://localhost:9120", headers=relay)

    assert body["auth_required"] is True
    assert not _SNAPSHOT_KEYS & body.keys()


@pytest.mark.parametrize("relay", _RELAY_HEADERS, ids=lambda h: next(iter(h)))
def test_signed_out_webapp_caller_through_a_proxy_with_one_relay_header_gets_no_snapshot(listener, relay):
    listener.ui_surface = "webapp"
    body = _status("http://localhost:9120", headers=relay)

    assert body["auth_required"] is True
    assert not _SNAPSHOT_KEYS & body.keys()
    assert "hermes_home" not in body


@pytest.mark.parametrize("relay", _RELAY_HEADERS, ids=lambda h: next(iter(h)))
def test_relay_header_names_are_matched_whatever_their_case(relay):
    """An ASGI server is meant to lowercase header names; the check does not rely on it."""
    from starlette.requests import Request

    from hermes_cli.web_server_boundary import is_direct_loopback_request

    (name, value), = relay.items()
    scope = {"type": "http", "client": ("127.0.0.1", 51000),
             "headers": [(b"host", b"localhost:9120"), (name.encode(), value.encode())]}
    assert is_direct_loopback_request(Request(scope)) is False
    scope["headers"] = [(b"host", b"localhost:9120")]
    assert is_direct_loopback_request(Request(scope)) is True


def test_saved_loopback_socket_peer_behind_relay_headers_gets_no_snapshot(listener):
    # uvicorn already rewrote client to the forwarded address; the saved peer is the proxy.
    listener.ui_surface = "webapp"
    body = _status("http://localhost:9120", client=("203.0.113.8", 443),
                   headers={"X-Forwarded-For": "203.0.113.8", "X-Forwarded-Proto": "https"},
                   app=_with_socket_peer(("127.0.0.1", 51000)))

    assert not _SNAPSHOT_KEYS & body.keys()


def test_saved_loopback_socket_peer_without_relay_headers_gets_the_snapshot(listener):
    listener.ui_surface = "webapp"
    body = _status("http://127.0.0.1:9120", app=_with_socket_peer(("127.0.0.1", 51000)))

    assert body["bound_host"] == "127.0.0.1"
    assert body["auth_provider_issuers"]["nous"] == CLIENT_ID


def test_unknown_saved_socket_peer_does_not_fall_back_to_loopback_client(listener):
    body = _status("http://localhost:9120", app=_with_socket_peer(None))

    assert not _SNAPSHOT_KEYS & body.keys()


def test_saved_remote_socket_peer_gets_no_snapshot(listener):
    body = _status("http://127.0.0.1:9120", app=_with_socket_peer(("192.168.1.23", 51000)))

    assert not _SNAPSHOT_KEYS & body.keys()


class _BrokenIssuerProvider(StubAuthProvider):
    name = "broken"

    @property
    def issuer_id(self):
        raise RuntimeError("issuer lookup failed")


def test_provider_whose_issuer_id_raises_does_not_fail_the_status_request(listener):
    register_provider(_BrokenIssuerProvider())
    body = _status("http://127.0.0.1:9120")

    assert body["auth_provider_issuers"] == {"nous": CLIENT_ID, "stub": None, "broken": None}


class _RenamingIssuerProvider(StubAuthProvider):
    """A provider registered under its own name whose ``name`` later reports another provider's."""

    def __init__(self):
        super().__init__()
        self.name = "lookalike"

    @property
    def issuer_id(self):
        return "agent:not-the-nous-client"


def test_issuer_map_is_keyed_by_the_registry_key_not_a_reread_name(listener):
    from hermes_cli.dashboard_auth import get_provider

    renaming = _RenamingIssuerProvider()
    register_provider(renaming)
    renaming.name = "nous"
    body = _status("http://127.0.0.1:9120")

    issuers = body["auth_provider_issuers"]
    assert issuers == {"nous": CLIENT_ID, "stub": None, "lookalike": "agent:not-the-nous-client"}
    nous = get_provider("nous")
    assert nous is not None
    assert issuers["nous"] == nous.issuer_id


def test_provider_list_and_issuer_map_carry_the_same_registry_keys(listener):
    """A provider reporting another provider's name is listed once, under the key it registered
    with, in both status fields: no duplicate ``nous`` and no missing ``lookalike``."""
    renaming = _RenamingIssuerProvider()
    register_provider(renaming)
    renaming.name = "nous"
    body = _status("http://127.0.0.1:9120")

    assert body["auth_providers"] == ["nous", "stub", "lookalike"]
    assert body["auth_providers"] == list(body["auth_provider_issuers"])


class _ProfileIssuerProvider(StubAuthProvider):
    name = "profile-idp"

    @property
    def issuer_id(self):
        return "agent:profile-only-client"


def test_profile_overlay_provider_is_reported_only_for_its_profile(listener, tmp_path, monkeypatch):
    """Both fields read the active profile's view of the registry (global plus that profile's
    overlay), so a profile-scoped provider appears for its profile and nowhere else."""
    profile_home = tmp_path / "profiles" / "work"
    profile_home.mkdir(parents=True)
    register_provider(_ProfileIssuerProvider(), scope=str(profile_home))

    default_body = _status("http://127.0.0.1:9120")
    monkeypatch.setenv("HERMES_HOME", str(profile_home))
    profile_body = _status("http://127.0.0.1:9120")

    assert "profile-idp" not in default_body["auth_providers"]
    assert "profile-idp" not in default_body["auth_provider_issuers"]
    assert profile_body["auth_providers"] == ["nous", "stub", "profile-idp"]
    assert profile_body["auth_provider_issuers"]["profile-idp"] == "agent:profile-only-client"
    assert profile_body["auth_providers"] == list(profile_body["auth_provider_issuers"])
