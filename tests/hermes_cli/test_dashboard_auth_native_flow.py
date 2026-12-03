"""E2E + unit tests for the RFC 8252 native-app (system-browser + loopback +
PKCE) dashboard-auth flow.

Covers:
  * ``native_flow`` broker unit behaviour — PKCE binding, single-use codes,
    expiry, capacity, replay resistance.
  * The full ``/auth/native/authorize`` → ``/auth/callback`` →
    ``/auth/native/token`` round trip in-process against ``StubAuthProvider``.
  * ``/api/status`` capability advertisement (``auth_flows``).
  * Cookieless bearer authentication of a gated route (the whole point of the
    feature — a desktop authenticates REST with ``Authorization: Bearer`` and
    sets/needs no cookie).
  * ``/auth/native/refresh`` token rotation and terminal-expiry semantics.

Run: pytest tests/hermes_cli/test_dashboard_auth_native_flow.py
"""

from __future__ import annotations

import hashlib
import base64
import html
import json
import re
import time
from urllib.parse import parse_qs, urlparse

import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server
from hermes_cli.dashboard_auth import (
    clear_providers,
    register_provider,
)
from hermes_cli.dashboard_auth import native_flow
from hermes_cli.dashboard_auth.base import ProviderError, Session
from hermes_constants import get_hermes_home
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider


# ---------------------------------------------------------------------------
# PKCE helpers (desktop side)
# ---------------------------------------------------------------------------


def _b64url_no_pad(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode("ascii")


def _make_pkce() -> tuple[str, str]:
    """Return ``(verifier, challenge)`` — the desktop's PKCE pair."""
    verifier = _b64url_no_pad(b"desktop-verifier-secret-material-0123456789abcd")
    challenge = _b64url_no_pad(hashlib.sha256(verifier.encode("ascii")).digest())
    return verifier, challenge


class _PasswordOnlyProvider(StubAuthProvider):
    """Mirrors the bundled ``basic`` provider's flags: a session provider
    (``supports_session`` defaults True) that authenticates by username +
    password and can never be the target of the native OAuth broker flow.
    ``start_login`` raises to prove the route must reject it before ever
    attempting a redirect."""

    name = "pwonly"
    display_name = "Password Only (test)"
    supports_password = True

    def start_login(self, *, redirect_uri):
        raise AssertionError(
            "native authorize must reject a password provider before "
            "calling start_login"
        )


class _SecondStubProvider(StubAuthProvider):
    """A second brokerable OAuth provider, so tests can create an ambiguous
    multi-provider deployment."""

    name = "stub2"
    display_name = "Stub IdP Two (test only)"


# ---------------------------------------------------------------------------
# native_flow broker unit tests
# ---------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def _reset_broker():
    native_flow._reset_for_tests()
    # Snapshot the shared app.state auth fields + provider registry so a test
    # that flips auth_required / registers a stub provider can't leak into a
    # later test file (e.g. the MCP dashboard-oauth suite shares web_server.app).
    prev_required = getattr(web_server.app.state, "auth_required", None)
    prev_host = getattr(web_server.app.state, "bound_host", None)
    prev_port = getattr(web_server.app.state, "bound_port", None)
    yield
    native_flow._reset_for_tests()
    clear_providers()
    web_server.app.state.auth_required = prev_required
    web_server.app.state.bound_host = prev_host
    web_server.app.state.bound_port = prev_port


def _stub_session(exp_offset: int = 3600) -> Session:
    now = int(time.time())
    return Session(
        user_id="u1",
        email="u1@example.test",
        display_name="U One",
        org_id="org1",
        provider="stub",
        expires_at=now + exp_offset,
        access_token="at-opaque",
        refresh_token="rt-opaque",
    )








# ---------------------------------------------------------------------------
# Route-level E2E against StubAuthProvider
# ---------------------------------------------------------------------------


@pytest.fixture
def gated_client():
    clear_providers()
    register_provider(StubAuthProvider())
    prev_host = getattr(web_server.app.state, "bound_host", None)
    prev_port = getattr(web_server.app.state, "bound_port", None)
    prev_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.bound_host = "fly-app.fly.dev"
    web_server.app.state.bound_port = 443
    web_server.app.state.auth_required = True
    # follow_redirects=False so we can inspect each 302 leg of the flow.
    client = TestClient(
        web_server.app, base_url="https://fly-app.fly.dev",
        follow_redirects=False,
    )
    yield client
    clear_providers()
    web_server.app.state.bound_host = prev_host
    web_server.app.state.bound_port = prev_port
    web_server.app.state.auth_required = prev_required


def _walk_native_login(client, *, redirect_uri, challenge, state="cli-state"):
    """Drive authorize → (stub redirects to callback) → loopback code.

    Returns the ``code`` + ``state`` the gateway put on the loopback redirect.
    """
    # 1. Desktop opens the system browser at /auth/native/authorize.
    r = client.get(
        "/auth/native/authorize",
        params={
            "provider": "stub",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "redirect_uri": redirect_uri,
            "state": state,
        },
    )
    assert r.status_code == 302, r.text
    # Stub's start_login redirects straight to /auth/callback?code=stub_code.
    loc = r.headers["location"]
    parsed = urlparse(loc)
    cb_qs = parse_qs(parsed.query)
    # Carry the gateway PKCE cookie forward (holds broker_state + verifier).
    cookies = r.cookies
    # 2. Browser hits the gateway callback.
    r2 = client.get(
        "/auth/callback",
        params={"code": cb_qs["code"][0], "state": cb_qs["state"][0]},
        cookies=cookies,
    )
    assert r2.status_code == 302, r2.text
    # 3. The callback 302s to the desktop's loopback redirect_uri.
    loop = urlparse(r2.headers["location"])
    assert f"{loop.scheme}://{loop.netloc}" == redirect_uri.rsplit("/", 1)[0] or \
        loop.netloc in redirect_uri
    loop_qs = parse_qs(loop.query)
    # No session cookie must be set on the native callback response.
    set_cookie = r2.headers.get("set-cookie", "")
    assert "hermes_session_at" not in set_cookie, (
        f"native callback must NOT set a session cookie; got {set_cookie!r}"
    )
    return loop_qs["code"][0], loop_qs["state"][0]


def test_repeated_native_callback_points_back_to_the_app_without_redeeming_again(gated_client):
    """A second tab opening the same ``/auth/callback`` (Android custom tab, #147738) must not
    re-redeem the provider's single-use code and show its invalid_grant error: it gets a
    "return to the app" page, no second loopback code, and the app's code still redeems. The
    client's cookie jar honours the first response's PKCE-cookie deletion, as a browser does."""
    verifier, challenge = _make_pkce()
    r = gated_client.get("/auth/native/authorize", params={
        "provider": "stub", "code_challenge": challenge, "code_challenge_method": "S256",
        "redirect_uri": "http://127.0.0.1:53999/cb", "state": "app-state"})
    assert r.status_code == 302, r.text
    cb_qs = parse_qs(urlparse(r.headers["location"]).query)
    params = {"code": cb_qs["code"][0], "state": cb_qs["state"][0]}
    first = gated_client.get("/auth/callback", params=params)
    assert first.status_code == 302, first.text

    repeat = gated_client.get("/auth/callback", params=params)
    assert repeat.status_code == 200, repeat.text
    assert "return to the app" in repeat.text.lower() and "signed in" not in repeat.text.lower()
    assert "location" not in repeat.headers and "hermes_session_at" not in repeat.headers.get("set-cookie", "")

    gw_code = parse_qs(urlparse(first.headers["location"]).query)["code"][0]
    tok = gated_client.post("/auth/native/token", json={"code": gw_code, "code_verifier": verifier})
    assert tok.status_code == 200, tok.text




def test_native_authorize_rejects_non_loopback_redirect(gated_client):
    _verifier, challenge = _make_pkce()
    r = gated_client.get(
        "/auth/native/authorize",
        params={
            "provider": "stub",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "redirect_uri": "https://evil.example.com/steal",
            "state": "s",
        },
    )
    assert r.status_code == 400
    assert "loopback" in r.json()["detail"].lower()


# ---------------------------------------------------------------------------
# Empty-provider auto-select (the desktop omits ``provider``; the gateway
# picks when there is exactly one brokerable candidate) — regression #78906
# ---------------------------------------------------------------------------


def _native_authorize_params(challenge, **overrides):
    params = {
        "code_challenge": challenge,
        "code_challenge_method": "S256",
        "redirect_uri": "http://127.0.0.1:53999/cb",
        "state": "s",
    }
    params.update(overrides)
    return params


@pytest.mark.parametrize("forwarded_template", ["198.51.100.{i}", ", 198.51.100.{i}"],
                         ids=["rotated-address", "empty-first-hop"])
def test_native_authorize_spoofed_forwarded_headers_cannot_bypass_pending_cap(
    gated_client: TestClient, forwarded_template: str,
) -> None:
    # The public OAuth entry point must limit one peer before allocating the
    # global pending store, even when XFF rotates or has an empty first hop.
    _verifier, challenge = _make_pkce()
    params = _native_authorize_params(challenge, provider="stub")
    for i in range(native_flow._MAX_PENDING_PER_IP):
        response = gated_client.get(
            "/auth/native/authorize", params=params,
            headers={"X-Forwarded-For": forwarded_template.format(i=i)},
        )
        assert response.status_code == 302

    blocked = gated_client.get(
        "/auth/native/authorize", params=params,
        headers={"X-Forwarded-For": forwarded_template.format(i=native_flow._MAX_PENDING_PER_IP)},
    )
    assert blocked.status_code == 503
    assert "too many pending" in blocked.json()["detail"]

    # Exhausting one peer's allowance must leave room for another real peer.
    other_client = TestClient(
        web_server.app, base_url=str(gated_client.base_url),
        client=("203.0.113.10", 50000), follow_redirects=False,
    )
    assert other_client.get("/auth/native/authorize", params=params).status_code == 302


def test_native_authorize_mixed_providers_offers_both_choices(gated_client):
    """SSO-with-password-fallback (one OAuth + the bundled password provider): the desktop
    sends no ``provider``, so BOTH configured methods must stay reachable. #78906's symptom
    (a misleading ``Unknown provider: ''`` 404) stays fixed; the password option is no longer
    silently dropped by auto-selecting OAuth."""
    register_provider(_PasswordOnlyProvider())
    _verifier, challenge = _make_pkce()
    r = gated_client.get(
        "/auth/native/authorize", params=_native_authorize_params(challenge))
    assert r.status_code == 200, r.text
    hrefs = re.findall(r'<a class="provider-btn" href="([^"]+)"', r.text)
    assert {parse_qs(urlparse(html.unescape(h)).query)["provider"][0] for h in hrefs} == {
        "stub", "pwonly"}
    # Each link carries the desktop's PKCE inputs unchanged, and the chooser itself
    # allocates no broker state / sets no cookie.
    q = parse_qs(urlparse(html.unescape(hrefs[0])).query)
    assert q["code_challenge"] == [challenge] and q["code_challenge_method"] == ["S256"]
    assert "set-cookie" not in r.headers


def test_native_authorize_chooser_link_completes_the_native_flow(gated_client):
    """The chooser is inside the flow, not beside it: following an OAuth link re-enters the
    same validated route and starts the normal broker round trip."""
    register_provider(_PasswordOnlyProvider())
    _verifier, challenge = _make_pkce()
    r = gated_client.get(
        "/auth/native/authorize", params=_native_authorize_params(challenge))
    href = next(html.unescape(h) for h in
                re.findall(r'<a class="provider-btn" href="([^"]+)"', r.text)
                if "provider=stub" in h)
    follow = gated_client.get(href)
    assert follow.status_code == 302, follow.text
    assert "code=stub_code" in follow.headers["location"]


def test_native_authorize_empty_provider_auto_selects_single_oauth(gated_client):
    """The common hosted case: exactly one brokerable provider; an empty
    ``provider`` auto-selects it (302), so the desktop needn't hardcode the
    name."""
    _verifier, challenge = _make_pkce()
    r = gated_client.get(
        "/auth/native/authorize",
        params=_native_authorize_params(challenge),
    )
    assert r.status_code == 302, r.text
    assert "code=stub_code" in r.headers["location"]


def test_native_authorize_empty_provider_multiple_oauth_offers_a_choice(gated_client):
    """Two brokerable providers: the empty-provider convenience cannot pick unambiguously, so
    the user chooses in the browser instead of the desktop eating a 404."""
    register_provider(_SecondStubProvider())
    _verifier, challenge = _make_pkce()
    r = gated_client.get(
        "/auth/native/authorize",
        params=_native_authorize_params(challenge),
    )
    assert r.status_code == 200, r.text
    assert r.text.count('class="provider-btn"') == 2


def test_native_authorize_empty_provider_password_only_brokers_to_login(
    gated_client,
):
    """Password-only deployment: an empty ``provider`` selects the lone
    session provider and — now that native sign-in brokers password
    providers through the system browser — 302s to ``/login`` with the
    broker in the PKCE cookie, rather than the old 400."""
    clear_providers()
    register_provider(_PasswordOnlyProvider())
    _verifier, challenge = _make_pkce()
    r = gated_client.get(
        "/auth/native/authorize",
        params=_native_authorize_params(challenge),
    )
    assert r.status_code == 302, r.text
    assert r.headers["location"].endswith("/login")
    set_cookie = r.headers.get("set-cookie", "")
    # The PKCE cookie value is URL-encoded on the wire; decode through
    # the real reader inverse before asserting the broker handle rides
    # in it.
    from hermes_cli.dashboard_auth.cookies import parse_pkce_payload
    wire_value = set_cookie.split("=", 1)[1].split(";", 1)[0]
    assert "broker" in parse_pkce_payload(wire_value)


# ---------------------------------------------------------------------------
# Cookieless bearer auth of a gated route — the core deliverable
# ---------------------------------------------------------------------------


def test_bearer_authenticates_gated_route_without_cookie(gated_client):
    """A desktop that redeemed tokens can call a gated route with only an
    ``Authorization: Bearer`` header — no cookie in the jar."""
    verifier, challenge = _make_pkce()
    code, _state = _walk_native_login(
        gated_client, redirect_uri="http://127.0.0.1:53999/cb",
        challenge=challenge,
    )
    tokens = gated_client.post(
        "/auth/native/token",
        json={"code": code, "code_verifier": verifier},
    ).json()
    at = tokens["access_token"]

    # /api/auth/me is gated; a cookieless request with the bearer must pass
    # and identify the user.
    r = gated_client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {at}"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["user_id"] == "stub-user-1"


def test_a_native_bearer_reads_the_full_webapp_status(gated_client, monkeypatch):
    """The Webapp trims a signed-out ``/api/status``; a Desktop's redeemed bearer is signed in."""
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
    monkeypatch.setattr(web_server.app.state, "listener_public_url", "", raising=False)
    verifier, challenge = _make_pkce()
    code, _state = _walk_native_login(
        gated_client, redirect_uri="http://127.0.0.1:53999/cb", challenge=challenge)
    at = gated_client.post(
        "/auth/native/token", json={"code": code, "code_verifier": verifier}).json()["access_token"]
    gated_client.cookies.clear()

    assert "install_id" not in gated_client.get("/api/status").json()
    full = gated_client.get("/api/status", headers={"Authorization": f"Bearer {at}"}).json()
    assert full["install_id"] and "profiles" in full




# ---------------------------------------------------------------------------
# Capability advertisement on /api/status
# ---------------------------------------------------------------------------




def test_status_loopback_mode_has_no_auth_flows():
    clear_providers()
    prev_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.auth_required = False
    try:
        client = TestClient(web_server.app, base_url="http://127.0.0.1:8080")
        body = client.get("/api/status").json()
        assert body["auth_required"] is False
        assert body["auth_flows"] == []
    finally:
        web_server.app.state.auth_required = prev_required


# ---------------------------------------------------------------------------
# Native flow for password providers (system-browser autofill path)
# ---------------------------------------------------------------------------
#
# A password provider has no IDP round trip, but the native flow still buys
# the desktop the one thing an embedded webview can never have: the system
# browser's OS-password-manager autofill. /auth/native/authorize lands the
# browser on /login (broker_state in the PKCE cookie) and a successful
# /auth/password-login completes the pending authorization exactly like the
# OAuth callback does.


@pytest.fixture
def pw_gated_client():
    from hermes_cli.dashboard_auth.routes import _reset_password_rate_limit
    from tests.hermes_cli.test_dashboard_auth_password_login import (
        PasswordProvider,
    )

    clear_providers()
    register_provider(PasswordProvider())
    _reset_password_rate_limit()
    prev_host = getattr(web_server.app.state, "bound_host", None)
    prev_port = getattr(web_server.app.state, "bound_port", None)
    prev_required = getattr(web_server.app.state, "auth_required", None)
    web_server.app.state.bound_host = "fly-app.fly.dev"
    web_server.app.state.bound_port = 443
    web_server.app.state.auth_required = True
    client = TestClient(
        web_server.app, base_url="https://fly-app.fly.dev",
        follow_redirects=False,
    )
    yield client
    clear_providers()
    _reset_password_rate_limit()
    web_server.app.state.bound_host = prev_host
    web_server.app.state.bound_port = prev_port
    web_server.app.state.auth_required = prev_required


def test_status_advertises_native_pkce_for_password_only_gateway(
    pw_gated_client,
):
    body = pw_gated_client.get("/api/status").json()
    assert body["auth_required"] is True
    assert "cookie" in body["auth_flows"]
    assert "native_pkce" in body["auth_flows"]


def test_native_authorize_password_provider_redirects_to_login(
    pw_gated_client,
):
    """Empty ``provider`` auto-picks the single password provider and lands
    the system browser on /login with the broker in the PKCE cookie."""
    _verifier, challenge = _make_pkce()
    r = pw_gated_client.get(
        "/auth/native/authorize",
        params={
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "redirect_uri": "http://127.0.0.1:53999/cb",
            "state": "desk-state",
        },
    )
    assert r.status_code == 302, r.text
    assert r.headers["location"].endswith("/login")
    set_cookie = r.headers.get("set-cookie", "")
    assert "pkce" in set_cookie
    # Wire value is URL-encoded; decode through the reader inverse.
    from hermes_cli.dashboard_auth.cookies import parse_pkce_payload
    wire_value = set_cookie.split("=", 1)[1].split(";", 1)[0]
    assert "broker" in parse_pkce_payload(wire_value)


def _start_native_password_login(client, *, challenge, state="desk-state"):
    r = client.get(
        "/auth/native/authorize",
        params={
            "provider": "testpw",
            "code_challenge": challenge,
            "code_challenge_method": "S256",
            "redirect_uri": "http://127.0.0.1:53999/cb",
            "state": state,
        },
    )
    assert r.status_code == 302, r.text
    return r.cookies


def test_native_redirect_uri_boundary_matches_browser_authority(gated_client):
    """Only canonical loopback authorities survive the upstream OAuth callback."""
    verifier, challenge = _make_pkce()
    rejected = (
        "http://attacker.example\\@127.0.0.1/callback",  # browser authority = attacker host
        "http://user@127.0.0.1/callback",
        "http://@127.0.0.1/callback",
        "http://%31%32%37%2e%30%2e%30%2e%31/callback",
        "http://127.0.0.1%2fattacker.example/callback",
        "http://127.1/callback",
        "http://2130706433/callback",
        "http://0x7f000001/callback",
        "http://127.0.0.1/callback#fragment",
        "http://127.0.0.1/callback#",
        "http://127.0.0.1:/callback",
        "http://127.0.0.1:053999/callback",
        "http://127.0.0.1:65536/callback",
        "http://127.0.0.1:not-a-port/callback",
        "http://[0:0:0:0:0:0:0:1]/callback",
        "\thttp://127.0.0.1:53999/callback",
        "http://127.0.0.1:53999/\tcallback",
    )
    for redirect_uri in rejected:
        r = gated_client.get(
            "/auth/native/authorize",
            params={
                "provider": "stub",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "redirect_uri": redirect_uri,
                "state": "desk-state",
            },
        )
        assert r.status_code == 400, (redirect_uri, r.status_code, r.text)
        assert "set-cookie" not in r.headers

    accepted = (
        (
            "HTTP://127.0.0.1:53999/callback/path?existing=one",
            "http://127.0.0.1:53999/callback/path?existing=one",
        ),
        (
            "http://[::1]:54000/callback/path?existing=two",
            "http://[::1]:54000/callback/path?existing=two",
        ),
    )
    for redirect_uri, canonical in accepted:
        started = gated_client.get(
            "/auth/native/authorize",
            params={
                "provider": "stub",
                "code_challenge": challenge,
                "code_challenge_method": "S256",
                "redirect_uri": redirect_uri,
                "state": "desk-state",
            },
        )
        assert started.status_code == 302, (redirect_uri, started.status_code, started.text)
        upstream = urlparse(started.headers["location"])
        upstream_query = parse_qs(upstream.query)
        completed = gated_client.get(
            "/auth/callback",
            params={
                "code": upstream_query["code"][0],
                "state": upstream_query["state"][0],
            },
            cookies=started.cookies,
        )
        assert completed.status_code == 302, completed.text
        target = completed.headers["location"]
        assert target.startswith(f"{canonical}&code="), target
        query = parse_qs(urlparse(target).query)
        expected_query = parse_qs(urlparse(canonical).query)
        assert query["existing"] == expected_query["existing"]
        assert query["state"] == ["desk-state"]
        redeemed = gated_client.post(
            "/auth/native/token",
            json={"code": query["code"][0], "code_verifier": verifier},
        )
        assert redeemed.status_code == 200, redeemed.text


def test_native_password_login_full_roundtrip(pw_gated_client):
    """authorize → /login → password-login → loopback code → bearer tokens."""
    verifier, challenge = _make_pkce()
    cookies = _start_native_password_login(pw_gated_client, challenge=challenge)

    # The browser form POSTs the credentials; the PKCE cookie rides along.
    r = pw_gated_client.post(
        "/auth/password-login",
        json={"provider": "testpw", "username": "admin", "password": "hunter2"},
        cookies=cookies,
    )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["ok"] is True
    # ``next`` is the desktop's loopback redirect carrying code + state —
    # NOT a dashboard path.
    assert body["next"].startswith("http://127.0.0.1:53999/cb?")
    qs = parse_qs(urlparse(body["next"]).query)
    assert qs["state"][0] == "desk-state"
    code = qs["code"][0]
    # No browser session on the native branch; the PKCE cookie is cleared.
    set_cookie = r.headers.get("set-cookie", "")
    assert "hermes_session_at" not in set_cookie, (
        f"native password login must NOT set a session cookie; got {set_cookie!r}"
    )
    assert "pkce" in set_cookie  # the clearing Set-Cookie

    # Desktop redeems the loopback code with its PKCE verifier.
    tokens = pw_gated_client.post(
        "/auth/native/token",
        json={"code": code, "code_verifier": verifier},
    ).json()
    assert tokens["provider"] == "testpw"
    assert tokens["user_id"] == "admin"

    # Cookieless bearer auth of a gated route — the point of the flow.
    r2 = pw_gated_client.get(
        "/api/auth/me",
        headers={"Authorization": f"Bearer {tokens['access_token']}"},
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["user_id"] == "admin"


def test_native_password_login_wrong_password_keeps_pending(pw_gated_client):
    """A failed credential attempt must not consume the pending
    authorization — the user retypes and succeeds on the same broker."""
    _verifier, challenge = _make_pkce()
    cookies = _start_native_password_login(pw_gated_client, challenge=challenge)

    r = pw_gated_client.post(
        "/auth/password-login",
        json={"provider": "testpw", "username": "admin", "password": "wrong"},
        cookies=cookies,
    )
    assert r.status_code == 401

    r2 = pw_gated_client.post(
        "/auth/password-login",
        json={"provider": "testpw", "username": "admin", "password": "hunter2"},
        cookies=cookies,
    )
    assert r2.status_code == 200, r2.text
    assert r2.json()["next"].startswith("http://127.0.0.1:53999/cb?")


def test_native_password_login_expired_broker_returns_400(pw_gated_client):
    """A broker cookie whose pending entry lapsed (TTL) is a clean 400
    telling the user to restart sign-in — never a silent cookie login."""
    _verifier, challenge = _make_pkce()
    cookies = _start_native_password_login(pw_gated_client, challenge=challenge)

    native_flow._reset_for_tests()  # simulate the pending TTL lapsing

    r = pw_gated_client.post(
        "/auth/password-login",
        json={"provider": "testpw", "username": "admin", "password": "hunter2"},
        cookies=cookies,
    )
    assert r.status_code == 400
    assert "restart" in r.json()["detail"].lower()


def test_native_password_login_rejects_cross_provider_completion(
    pw_gated_client,
):
    """A native flow started for provider A must not be completable with
    provider B's credentials: /login renders every provider's form, and the
    pending authorization is bound to the provider recorded in the
    server-set PKCE cookie. The mismatch is rejected BEFORE credential
    verification and preserves the pending entry, so the user can still
    submit the form the flow was started for."""
    from tests.hermes_cli.test_dashboard_auth_password_login import (
        PasswordProvider,
    )

    class SecondPasswordProvider(PasswordProvider):
        name = "testpw2"
        display_name = "Test Password 2"

    register_provider(SecondPasswordProvider())

    verifier, challenge = _make_pkce()
    # Native flow initiated for provider A ("testpw").
    cookies = _start_native_password_login(pw_gated_client, challenge=challenge)

    # Valid credentials for provider B ("testpw2") must NOT complete A's
    # pending authorization.
    r = pw_gated_client.post(
        "/auth/password-login",
        json={
            "provider": "testpw2", "username": "admin", "password": "hunter2",
        },
        cookies=cookies,
    )
    assert r.status_code == 400, r.text
    assert "different provider" in r.json()["detail"]
    set_cookie = r.headers.get("set-cookie", "")
    assert "hermes_session_at" not in set_cookie

    # The pending entry survived — provider A completes normally.
    r2 = pw_gated_client.post(
        "/auth/password-login",
        json={
            "provider": "testpw", "username": "admin", "password": "hunter2",
        },
        cookies=cookies,
    )
    assert r2.status_code == 200, r2.text
    qs = parse_qs(urlparse(r2.json()["next"]).query)
    tokens = pw_gated_client.post(
        "/auth/native/token",
        json={"code": qs["code"][0], "code_verifier": verifier},
    ).json()
    assert tokens["provider"] == "testpw"


def test_password_login_without_broker_still_mints_cookies(pw_gated_client):
    """Guard: an ordinary browser password login (no native broker cookie)
    keeps the existing cookie-minting behaviour."""
    r = pw_gated_client.post(
        "/auth/password-login",
        json={"provider": "testpw", "username": "admin", "password": "hunter2"},
    )
    assert r.status_code == 200, r.text
    assert r.json()["next"] == "/"
    set_cookie = r.headers.get("set-cookie", "")
    assert "hermes_session_at" in set_cookie


# ---------------------------------------------------------------------------
# Native refresh
# ---------------------------------------------------------------------------


def test_native_refresh_dead_token_returns_401(gated_client):
    r = gated_client.post(
        "/auth/native/refresh",
        json={"refresh_token": "garbage-not-a-real-rt", "provider": "stub"},
    )
    assert r.status_code == 401
    assert r.json()["error"] == "session_expired"


class _UnreachableRefreshProvider(StubAuthProvider):
    """An IdP that is down (or rate-limits, 429) whenever a refresh token is rotated."""

    def refresh_session(self, *, refresh_token: str) -> Session:
        raise ProviderError("Portal token endpoint returned 429: slow_down")


def test_native_refresh_idp_outage_reaches_the_audit_log(gated_client):
    """An IdP outage on ``/auth/native/refresh`` answers 503 AND writes one ``refresh_failure``
    audit record per attempt, as the cookie gate's refresh does (#98338); the token never lands
    in the record."""
    clear_providers()
    register_provider(_UnreachableRefreshProvider())
    canary = "canary-native-rt-must-not-be-logged-0123456789"
    for _ in range(2):
        r = gated_client.post("/auth/native/refresh", json={"refresh_token": canary, "provider": "stub"})
        assert r.status_code == 503, r.text

    log_path = get_hermes_home() / "logs" / "dashboard-auth.log"
    raw = log_path.read_text(encoding="utf-8-sig") if log_path.exists() else ""
    assert canary not in raw
    records = [json.loads(line) for line in raw.splitlines()]
    failures = [rec for rec in records
                if rec["event"] == "refresh_failure" and rec.get("reason") == "provider_unreachable"]
    assert [rec.get("provider") for rec in failures] == ["stub", "stub"], records
