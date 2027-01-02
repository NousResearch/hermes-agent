"""Tests for the password (non-redirect) dashboard-auth login flow.

Covers the protocol extension (``supports_password`` +
``complete_password_login``), the ``/auth/password-login`` route end-to-end
through the REAL ``gated_auth_middleware`` (session-cookie mint →
authenticated request → transparent refresh), the login-page credential
form rendering, and the route's rate limiter.

The E2E harness mirrors ``test_dashboard_auth_401_reauth.py``: register a
provider, flip ``app.state.auth_required = True``, drive a ``TestClient``.
"""

from __future__ import annotations

import json
import time
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, cast

import pytest

from fastapi.testclient import TestClient
from uvicorn.middleware.proxy_headers import ProxyHeadersMiddleware

from hermes_cli import web_server
from hermes_cli.dashboard_auth import (
    DashboardAuthProvider,
    InvalidCredentialsError,
    ProviderError,
    Session,
    clear_providers,
    register_provider,
)
from hermes_cli.dashboard_auth import routes as auth_routes
from hermes_cli.dashboard_auth.cookies import SESSION_AT_COOKIE, SESSION_RT_COOKIE
from hermes_cli.dashboard_auth.login_page import render_login_html
from hermes_cli.dashboard_auth.routes import (
    _PW_RATE_MAX_ATTEMPTS,
    _PW_RATE_MAX_BUCKETS,
    _reset_password_rate_limit,
)
from hermes_cli.web_server_lifecycle import _dashboard_forwarded_allow_ips
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider


class _LoginHTMLParser(HTMLParser):
    """Collect rendered element attributes without depending on a DOM library."""

    def __init__(self):
        super().__init__()
        self.elements: list[tuple[str, dict[str, str | None]]] = []

    def handle_starttag(self, tag, attrs):
        self.elements.append((tag, dict(attrs)))


def _parse_login_html(markup: str) -> _LoginHTMLParser:
    parser = _LoginHTMLParser()
    parser.feed(markup)
    return parser


# ---------------------------------------------------------------------------
# Test password provider — minimal, in-memory, signed tokens.
# ---------------------------------------------------------------------------


def _sign(secret: bytes, sub: str, kind: str, ttl: int) -> str:
    import base64
    import hashlib
    import hmac
    import json

    raw = json.dumps(
        {"sub": sub, "kind": kind, "exp": int(time.time()) + ttl},
        separators=(",", ":"),
    ).encode()
    sig = hmac.new(secret, raw, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(raw + sig).decode()


def _unsign(secret: bytes, token: str):
    import base64
    import hashlib
    import hmac
    import json

    try:
        blob = base64.urlsafe_b64decode(token.encode())
        raw, sig = blob[:-32], blob[-32:]
        if not hmac.compare_digest(
            sig, hmac.new(secret, raw, hashlib.sha256).digest()
        ):
            return None
        return json.loads(raw)
    except Exception:
        return None


class PasswordProvider(DashboardAuthProvider):
    """In-test username/password provider (admin / hunter2)."""

    name = "testpw"
    display_name = "Test Password"
    supports_password = True

    def __init__(self, *, ttl: int = 3600, secret: bytes = b"test-secret-1234567890"):
        self._ttl = ttl
        self._secret = secret
        self.unreachable = False  # flip to simulate a ProviderError

    def start_login(self, *, redirect_uri: str):
        raise NotImplementedError

    def complete_login(self, **kwargs):
        raise NotImplementedError

    def complete_password_login(self, *, username: str, password: str) -> Session:
        if self.unreachable:
            raise ProviderError("backing store down")
        if username != "admin" or password != "hunter2":
            raise InvalidCredentialsError("bad creds")
        exp = int(time.time()) + self._ttl
        return Session(
            user_id="admin",
            email="",
            display_name="admin",
            org_id="",
            provider=self.name,
            expires_at=exp,
            access_token=_sign(self._secret, "admin", "access", self._ttl),
            refresh_token=_sign(self._secret, "admin", "refresh", 30 * 86400),
        )

    def verify_session(self, *, access_token: str):
        p = _unsign(self._secret, access_token)
        if not p or p.get("kind") != "access" or p["exp"] <= int(time.time()):
            return None
        return Session(
            user_id=p["sub"], email="", display_name=p["sub"], org_id="",
            provider=self.name, expires_at=p["exp"],
            access_token=access_token, refresh_token="",
        )

    def refresh_session(self, *, refresh_token: str) -> Session:
        from hermes_cli.dashboard_auth import RefreshExpiredError

        p = _unsign(self._secret, refresh_token)
        if not p or p.get("kind") != "refresh" or p["exp"] <= int(time.time()):
            raise RefreshExpiredError("dead rt")
        exp = int(time.time()) + self._ttl
        return Session(
            user_id=p["sub"], email="", display_name=p["sub"], org_id="",
            provider=self.name, expires_at=exp,
            access_token=_sign(self._secret, p["sub"], "access", self._ttl),
            refresh_token=_sign(self._secret, p["sub"], "refresh", 30 * 86400),
        )

    def revoke_session(self, *, refresh_token: str) -> None:
        return None


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def pw_provider():
    return PasswordProvider()


@pytest.fixture
def gated_app(pw_provider):
    clear_providers()
    register_provider(pw_provider)
    _reset_password_rate_limit()
    prev_host = getattr(web_server.app.state, "bound_host", None)
    prev_port = getattr(web_server.app.state, "bound_port", None)
    prev_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.bound_host = "fly-app.fly.dev"
    web_server.app.state.bound_port = 443
    web_server.app.state.auth_required = True
    client = TestClient(web_server.app, base_url="https://fly-app.fly.dev")
    yield client
    clear_providers()
    _reset_password_rate_limit()
    web_server.app.state.bound_host = prev_host
    web_server.app.state.bound_port = prev_port
    web_server.app.state.auth_required = prev_required


# ---------------------------------------------------------------------------
# Protocol extension
# ---------------------------------------------------------------------------


# ---------------------------------------------------------------------------
# /api/auth/providers exposes the supports_password flag
# ---------------------------------------------------------------------------


class TestProviderListFlag:
    def test_providers_endpoint_reports_supports_password(self, gated_app):
        resp = gated_app.get("/api/auth/providers")
        assert resp.status_code == 200
        prov = {p["name"]: p for p in resp.json()["providers"]}
        assert prov["testpw"]["supports_password"] is True

    def test_password_provider_html_redirects_to_login_form(self, gated_app):
        resp = gated_app.get("/", follow_redirects=False)
        assert resp.status_code == 302
        assert resp.headers["location"] == "/login?next=%2F"

        login = gated_app.get(resp.headers["location"])
        assert login.status_code == 200
        assert '<form class="provider-form" data-provider="testpw"' in login.text
        assert "/auth/password-login" in login.text


    def test_oauth_provider_reports_false(self):
        clear_providers()
        register_provider(StubAuthProvider())
        prev = getattr(web_server.app.state, "auth_required", None)
        web_server.app.state.auth_required = True
        try:
            client = TestClient(
                web_server.app, base_url="https://fly-app.fly.dev"
            )
            resp = client.get("/api/auth/providers")
            prov = {p["name"]: p for p in resp.json()["providers"]}
            assert prov["stub"]["supports_password"] is False
        finally:
            clear_providers()
            web_server.app.state.auth_required = prev


# ---------------------------------------------------------------------------
# /auth/password-login — end-to-end through the real middleware
# ---------------------------------------------------------------------------


class TestPasswordLoginRoute:
    @pytest.mark.parametrize("rate_limited", [False, True])
    def test_oversized_provider_rejected_without_audit(
        self: TestPasswordLoginRoute, gated_app: TestClient,
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch, rate_limited: bool,
    ) -> None:
        monkeypatch.setenv("HERMES_HOME", str(tmp_path))
        if rate_limited:
            response = None
            for _ in range(15):
                response = gated_app.post(
                    "/auth/password-login",
                    json={"provider": "testpw", "username": "admin", "password": "WRONG"},
                )
            assert response is not None and response.status_code == 429
        path = tmp_path / "logs" / "dashboard-auth.log"
        before = path.read_text() if path.exists() else ""
        provider = "p" * 129
        response = gated_app.post(
            "/auth/password-login",
            json={"provider": provider, "username": "admin", "password": "WRONG"},
        )
        after = path.read_text() if path.exists() else ""
        assert response.status_code == 422
        assert provider not in after
        assert after == before

    def test_valid_credentials_set_session_cookies_and_return_next(
        self, gated_app
    ):
        resp = gated_app.post(
            "/auth/password-login",
            json={
                "provider": "testpw",
                "username": "admin",
                "password": "hunter2",
                "next": "/sessions",
            },
        )
        assert resp.status_code == 200
        assert resp.json() == {"ok": True, "next": "/sessions"}
        set_cookie = resp.headers.get("set-cookie", "")
        # HTTPS request → __Host- prefixed access-token cookie is set.
        assert SESSION_AT_COOKIE in set_cookie
        assert SESSION_RT_COOKIE in set_cookie

    def test_session_cookie_then_grants_authenticated_access(self, gated_app):
        # Log in, then hit an auth-required endpoint with the cookie jar
        # the TestClient retains — proving the minted session is accepted
        # by the real gated_auth_middleware.
        login = gated_app.post(
            "/auth/password-login",
            json={"provider": "testpw", "username": "admin", "password": "hunter2"},
        )
        assert login.status_code == 200
        me = gated_app.get("/api/auth/me")
        assert me.status_code == 200
        assert me.json()["user_id"] == "admin"
        assert me.json()["provider"] == "testpw"

    def test_wrong_password_returns_generic_401(self, gated_app):
        resp = gated_app.post(
            "/auth/password-login",
            json={"provider": "testpw", "username": "admin", "password": "WRONG"},
        )
        assert resp.status_code == 401
        # Generic detail — no user-vs-password distinction.
        assert resp.json()["detail"] == "Invalid credentials"
        assert "set-cookie" not in {k.lower() for k in resp.headers}

    @pytest.mark.parametrize("username", ["\ud800", "üser", "nobody"])
    def test_any_unknown_username_is_a_401_from_the_bundled_provider(self, gated_app, username):
        """A JSON body can carry a lone surrogate, which has no UTF-8 form."""
        from plugins.dashboard_auth.basic import BasicAuthProvider, hash_password

        clear_providers()
        register_provider(BasicAuthProvider(
            username="admin", password_hash=hash_password("hunter2"), secret=b"x" * 32))
        client = TestClient(web_server.app, base_url="https://fly-app.fly.dev", raise_server_exceptions=False)
        body = json.dumps({"provider": "basic", "username": username, "password": "hunter2"})
        resp = client.post("/auth/password-login", content=body, headers={"Content-Type": "application/json"})
        assert resp.status_code == 401
        good = client.post("/auth/password-login", json={
            "provider": "basic", "username": "admin", "password": "hunter2"})
        assert good.status_code == 200




# ---------------------------------------------------------------------------
# Transparent refresh — expired access token, live refresh token
# ---------------------------------------------------------------------------


class TestPasswordSessionRefresh:
    def test_expired_access_token_refreshes_via_rt_cookie(self):
        # TTL=0 → access token born expired; the RT cookie should drive a
        # transparent refresh on the next request (the same machinery the
        # OAuth provider uses).
        clear_providers()
        provider = PasswordProvider(ttl=0)
        register_provider(provider)
        _reset_password_rate_limit()
        prev = getattr(web_server.app.state, "auth_required", None)
        web_server.app.state.auth_required = True
        try:
            client = TestClient(
                web_server.app, base_url="https://fly-app.fly.dev"
            )
            login = client.post(
                "/auth/password-login",
                json={"provider": "testpw", "username": "admin", "password": "hunter2"},
            )
            assert login.status_code == 200
            # Give the provider a live TTL so the refreshed token verifies.
            provider._ttl = 3600
            me = client.get("/api/auth/me")
            assert me.status_code == 200
            assert me.json()["user_id"] == "admin"
        finally:
            clear_providers()
            _reset_password_rate_limit()
            web_server.app.state.auth_required = prev


# ---------------------------------------------------------------------------
# Rate limiter
# ---------------------------------------------------------------------------


class TestRateLimit:
    def test_repeated_failures_eventually_429(self, gated_app):
        # The limiter caps attempts per IP per window (default 10). After
        # the budget is exhausted, even a VALID credential gets 429.
        last = None
        for _ in range(15):
            last = gated_app.post(
                "/auth/password-login",
                json={"provider": "testpw", "username": "admin", "password": "WRONG"},
            )
        assert last.status_code == 429
        # Even correct creds are throttled once the window is saturated.
        good = gated_app.post(
            "/auth/password-login",
            json={"provider": "testpw", "username": "admin", "password": "hunter2"},
        )
        assert good.status_code == 429

    @pytest.mark.parametrize(
        "peer, forwarded_suffix",
        [("203.0.113.9", ""), ("127.0.0.1", ", 203.0.113.9"),
         ("172.18.0.9", ", 203.0.113.9")],
        ids=["direct", "loopback-proxy", "configured-proxy"],
    )
    def test_spoofed_x_forwarded_for_does_not_reset_rate_limit(
        self: TestRateLimit, gated_app: TestClient, peer: str, forwarded_suffix: str,
    ) -> None:
        # X-Forwarded-For is attacker-controlled unless it came from a trusted
        # reverse proxy. Even behind an appending proxy, the client-supplied
        # first hop must not override Uvicorn's resolved client address.
        trusted = _dashboard_forwarded_allow_ips({"trusted_proxies": ["172.18.0.0/16"]})
        # Uvicorn and Starlette expose incompatible static ASGI type aliases.
        app = cast(Any, ProxyHeadersMiddleware(cast(Any, web_server.app), trusted_hosts=trusted))
        client = TestClient(app, base_url=str(gated_app.base_url), client=(peer, 50000))
        for i in range(_PW_RATE_MAX_ATTEMPTS):
            resp = client.post(
                "/auth/password-login",
                headers={"X-Forwarded-For": f"198.51.100.{i}{forwarded_suffix}"},
                json={"provider": "testpw", "username": "admin", "password": "WRONG"},
            )
            assert resp.status_code == 401

        blocked = client.post(
            "/auth/password-login",
            headers={"X-Forwarded-For": f"198.51.100.250{forwarded_suffix}"},
            json={"provider": "testpw", "username": "admin", "password": "hunter2"},
        )
        assert blocked.status_code == 429

        # Another real client must retain its own budget, including when both
        # clients reach the dashboard through the same trusted proxy.
        other_peer = peer if forwarded_suffix else "203.0.113.10"
        other_client = TestClient(app, base_url=str(gated_app.base_url), client=(other_peer, 50001))
        allowed = other_client.post(
            "/auth/password-login",
            headers={"X-Forwarded-For": "203.0.113.10"},
            json={"provider": "testpw", "username": "admin", "password": "hunter2"},
        )
        assert allowed.status_code == 200

    def test_distinct_ip_buckets_are_capped(self, monkeypatch):
        _reset_password_rate_limit()
        monkeypatch.setattr(auth_routes, "_PW_RATE_MAX_BUCKETS", 3)

        for i in range(5):
            assert auth_routes._password_rate_limited(f"192.0.2.{i}") is False

        assert list(auth_routes._pw_attempts.keys()) == [
            "192.0.2.2",
            "192.0.2.3",
            "192.0.2.4",
        ]

    def test_expired_buckets_pruned_before_evicting_live_bucket(self, monkeypatch):
        _reset_password_rate_limit()
        monkeypatch.setattr(auth_routes, "_PW_RATE_MAX_BUCKETS", 2)
        now = time.monotonic()
        auth_routes._pw_attempts["expired"] = auth_routes.deque([
            now - auth_routes._PW_RATE_WINDOW_SEC - 1,
        ])
        auth_routes._pw_attempts["live"] = auth_routes.deque([now])

        assert auth_routes._password_rate_limited("192.0.2.99") is False

        assert "expired" not in auth_routes._pw_attempts
        assert "live" in auth_routes._pw_attempts
        assert "192.0.2.99" in auth_routes._pw_attempts


@pytest.mark.parametrize("peer", [("203.0.113.7", 12345), None])
def test_client_ip_uses_asgi_peer_not_forwarded_header(peer: tuple[str, int] | None) -> None:
    from fastapi import Request

    from hermes_cli.dashboard_auth.request_utils import client_ip

    # Preserve the ASGI address, including one normalized by trusted upstream
    # middleware; a missing peer must not fall back to an untrusted header.
    request = Request({
        "type": "http", "client": peer,
        "headers": [(b"x-forwarded-for", b"198.51.100.1, 192.0.2.1")],
    })
    assert client_ip(request) == (peer[0] if peer else "")

# ---------------------------------------------------------------------------
# Login page rendering
# ---------------------------------------------------------------------------


class TestLoginPageRender:
    def test_password_form_exposes_stable_autofill_semantics(self):
        clear_providers()
        register_provider(PasswordProvider())
        try:
            parsed = _parse_login_html(render_login_html(next_path="/sessions"))
            forms = [attrs for tag, attrs in parsed.elements if tag == "form"]
            assert len(forms) == 1
            assert forms[0]["id"] == "dashboard-testpw-login"
            assert forms[0]["method"] == "post"
            assert forms[0]["autocomplete"] == "on"

            inputs = {
                attrs.get("name"): attrs
                for tag, attrs in parsed.elements
                if tag == "input"
            }
            assert inputs["username"]["id"] == "dashboard-testpw-username"
            assert inputs["username"]["type"] == "text"
            assert inputs["username"]["autocomplete"] == "username"
            assert inputs["password"]["id"] == "dashboard-testpw-password"
            assert inputs["password"]["type"] == "password"
            assert inputs["password"]["autocomplete"] == "current-password"

            element_ids = [
                attrs["id"]
                for _, attrs in parsed.elements
                if attrs.get("id") is not None
            ]
            assert len(element_ids) == len(set(element_ids))
        finally:
            clear_providers()

    def test_password_form_labels_and_error_are_programmatically_associated(self):
        clear_providers()
        register_provider(PasswordProvider())
        try:
            parsed = _parse_login_html(render_login_html())
            attrs_by_id = {
                attrs["id"]: attrs
                for _, attrs in parsed.elements
                if attrs.get("id") is not None
            }
            form = next(attrs for tag, attrs in parsed.elements if tag == "form")
            assert form["aria-labelledby"] == "dashboard-testpw-title"
            assert "dashboard-testpw-title" in attrs_by_id

            labels = {
                attrs["for"]
                for tag, attrs in parsed.elements
                if tag == "label"
            }
            assert labels == {
                "dashboard-testpw-username",
                "dashboard-testpw-password",
            }

            error_id = "dashboard-testpw-error"
            assert attrs_by_id[error_id]["role"] == "alert"
            assert attrs_by_id["dashboard-testpw-username"]["aria-describedby"] == error_id
            assert attrs_by_id["dashboard-testpw-password"]["aria-describedby"] == error_id
        finally:
            clear_providers()

    def test_multiple_password_forms_keep_all_ids_unique(self):
        class OtherPasswordProvider(PasswordProvider):
            name = "otherpw"
            display_name = "Other Password"

        clear_providers()
        register_provider(PasswordProvider())
        register_provider(OtherPasswordProvider())
        try:
            parsed = _parse_login_html(render_login_html(next_path="/sessions"))
            element_ids = [
                attrs["id"]
                for _, attrs in parsed.elements
                if attrs.get("id") is not None
            ]
            assert len(element_ids) == len(set(element_ids))
            assert "dashboard-testpw-next" in element_ids
            assert "dashboard-otherpw-next" in element_ids
        finally:
            clear_providers()

    def test_oauth_only_page_stays_script_free(self):
        clear_providers()
        register_provider(StubAuthProvider())
        try:
            html = render_login_html()
            assert "provider-btn" in html
            assert "<script>" not in html
            # No password FORM element rendered (the .provider-form CSS
            # rule lives in the template's <style> block unconditionally;
            # what must be absent is an actual rendered form + its script).
            assert '<form class="provider-form"' not in html
            assert "/auth/password-login" not in html
        finally:
            clear_providers()
