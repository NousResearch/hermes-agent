"""Tests for trusted reverse-proxy identity header auth (e.g. Tailscale Serve)."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from starlette.requests import Request

from hermes_cli import web_server
from hermes_cli.dashboard_auth import clear_providers, register_provider
from hermes_cli.dashboard_auth.middleware import peek_session
from hermes_cli.dashboard_auth.proxy_auth import PROXY_AUTH_PROVIDER, proxy_auth_session
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider


def _make_request(
    *,
    peer: str = "127.0.0.1",
    headers: list[tuple[bytes, bytes]] | None = None,
    proxy_cfg: dict | None = None,
    trusted_proxies: list[str] | None = None,
) -> Request:
    class _State:
        pass

    class _App:
        state = _State()

    app = _App()
    app.state.proxy_auth_config = proxy_cfg if proxy_cfg is not None else {}
    app.state.trusted_proxies = trusted_proxies if trusted_proxies is not None else []
    scope = {
        "type": "http",
        "method": "GET",
        "path": "/api/status",
        "query_string": b"",
        "headers": headers or [],
        "client": (peer, 54321),
        "app": app,
    }
    return Request(scope)


def test_proxy_auth_disabled_by_default():
    req = _make_request(
        peer="127.0.0.1",
        headers=[(b"tailscale-user-login", b"alice@example.com")],
        proxy_cfg={"enabled": False, "allowed_users": ["alice@example.com"]},
    )
    assert proxy_auth_session(req) is None


def test_proxy_auth_fails_closed_when_allowed_users_empty():
    req = _make_request(
        peer="127.0.0.1",
        headers=[(b"tailscale-user-login", b"alice@example.com")],
        proxy_cfg={"enabled": True, "allowed_users": []},
    )
    assert proxy_auth_session(req) is None


def test_proxy_auth_rejects_untrusted_peer():
    req = _make_request(
        peer="203.0.113.10",
        headers=[(b"tailscale-user-login", b"alice@example.com")],
        proxy_cfg={"enabled": True, "allowed_users": ["alice@example.com"]},
        trusted_proxies=[],
    )
    assert proxy_auth_session(req) is None


def test_proxy_auth_accepts_loopback_peer_and_case_insensitive_user():
    req = _make_request(
        peer="127.0.0.1",
        headers=[(b"Tailscale-User-Login", b"Alice@Example.com")],
        proxy_cfg={"enabled": True, "allowed_users": ["alice@example.com"]},
    )
    session = proxy_auth_session(req)
    assert session is not None
    assert session.user_id == "alice@example.com"
    assert session.email == "alice@example.com"
    assert session.provider == PROXY_AUTH_PROVIDER
    assert session.issuer == "trusted-proxy"


def test_proxy_auth_accepts_bounded_trusted_proxy_cidr_and_rejects_unbounded():
    cfg = {"enabled": True, "allowed_users": ["alice@example.com"]}
    hdrs = [(b"tailscale-user-login", b"alice@example.com")]

    ok_req = _make_request(peer="10.0.0.5", headers=hdrs, proxy_cfg=cfg, trusted_proxies=["10.0.0.0/24"])
    assert proxy_auth_session(ok_req) is not None

    outside_req = _make_request(peer="10.0.1.5", headers=hdrs, proxy_cfg=cfg, trusted_proxies=["10.0.0.0/24"])
    assert proxy_auth_session(outside_req) is None

    unbounded_req = _make_request(peer="203.0.113.5", headers=hdrs, proxy_cfg=cfg, trusted_proxies=["0.0.0.0/0", "*"])
    assert proxy_auth_session(unbounded_req) is None


def test_proxy_auth_rejects_duplicate_headers_and_malformed_values():
    cfg = {"enabled": True, "allowed_users": ["alice@example.com"]}

    dup = _make_request(
        peer="127.0.0.1",
        headers=[(b"tailscale-user-login", b"alice@example.com"), (b"tailscale-user-login", b"alice@example.com")],
        proxy_cfg=cfg,
    )
    assert proxy_auth_session(dup) is None

    comma = _make_request(
        peer="127.0.0.1",
        headers=[(b"tailscale-user-login", b"alice@example.com,evil@example.com")],
        proxy_cfg=cfg,
    )
    assert proxy_auth_session(comma) is None

    ctrl = _make_request(
        peer="127.0.0.1",
        headers=[(b"tailscale-user-login", b"alice@example.com\r\n")],
        proxy_cfg=cfg,
    )
    assert proxy_auth_session(ctrl) is None


def test_proxy_auth_rejects_non_allowlisted_user_and_supports_custom_header():
    denied = _make_request(
        peer="127.0.0.1",
        headers=[(b"tailscale-user-login", b"bob@example.com")],
        proxy_cfg={"enabled": True, "allowed_users": ["alice@example.com"]},
    )
    assert proxy_auth_session(denied) is None

    custom = _make_request(
        peer="127.0.0.1",
        headers=[(b"remote-user", b"alice")],
        proxy_cfg={"enabled": True, "header": "Remote-User", "allowed_users": ["alice"]},
    )
    session = proxy_auth_session(custom)
    assert session is not None
    assert session.user_id == "alice"
    assert session.email == ""


@pytest.fixture
def gated_proxy_app():
    clear_providers()
    register_provider(StubAuthProvider())
    state = web_server.app.state
    saved = {
        k: getattr(state, k, None)
        for k in ("bound_host", "bound_port", "auth_required", "proxy_auth_config", "trusted_proxies")
    }
    state.bound_host = "hermes.example.ts.net"
    state.bound_port = 443
    state.auth_required = True
    state.proxy_auth_config = {
        "enabled": True,
        "header": "Tailscale-User-Login",
        "allowed_users": ["alice@example.com"],
    }
    state.trusted_proxies = []
    client = TestClient(web_server.app, base_url="https://hermes.example.ts.net", client=("127.0.0.1", 50000))
    yield client
    clear_providers()
    for k, v in saved.items():
        setattr(state, k, v)


def test_gated_middleware_admits_trusted_proxy_and_blocks_cross_site_writes(gated_proxy_app):
    # Without header -> 401 on a gated API endpoint
    assert gated_proxy_app.get("/api/config").status_code == 401

    # With allowlisted Tailscale-User-Login from loopback -> 200
    ok = gated_proxy_app.get("/api/config", headers={"Tailscale-User-Login": "alice@example.com"})
    assert ok.status_code == 200

    # Cross-site POST with proxy header -> 403 (ambient credential CSRF guard)
    csrf = gated_proxy_app.post(
        "/api/config",
        headers={
            "Tailscale-User-Login": "alice@example.com",
            "Sec-Fetch-Site": "cross-site",
            "Origin": "https://evil.example",
        },
    )
    assert csrf.status_code == 403


def test_peek_session_recognizes_proxy_auth():
    req = _make_request(
        peer="127.0.0.1",
        headers=[(b"tailscale-user-login", b"alice@example.com")],
        proxy_cfg={"enabled": True, "allowed_users": ["alice@example.com"]},
    )
    session = peek_session(req)
    assert session is not None
    assert session.provider == PROXY_AUTH_PROVIDER
