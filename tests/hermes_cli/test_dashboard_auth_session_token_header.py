"""The gated dashboard accepts the deployment session token in ``X-Hermes-Session-Token``.

Regression for #147387: Hermes Desktop's "Session token" connection sends its token in that
header on REST, but the gate read only a bearer token from the Authorization header, so every
REST call got 401 ``no_cookie`` even with the right token. Only the session-token provider may
verify the header; anything else there leaves the request to the cookie path as before.
"""
from __future__ import annotations

import secrets

import jwt
import pytest
from fastapi.testclient import TestClient

from hermes_cli import web_server, webapp_sign_in
from hermes_cli.dashboard_auth import ProviderError, clear_providers, register_provider
from hermes_cli.dashboard_auth.ws_tickets import _reset_for_tests
import plugins.dashboard_auth.nous as nous_plugin
import plugins.dashboard_auth.session_token as session_token_plugin
from tests.hermes_cli.conftest_dashboard_auth import register_as_bundled

_HEADER = "X-Hermes-Session-Token"


class _OtherLoginProvider(session_token_plugin.SessionTokenProvider):
    """Another session provider (stands in for a password/OAuth login's access tokens)."""

    name = "other-login"


@pytest.fixture
def token():
    return secrets.token_urlsafe(32)


@pytest.fixture
def other_token():
    return secrets.token_urlsafe(32)


@pytest.fixture
def gated(token, other_token):
    """``web_server.app`` in gated mode; the test chooses which providers to register."""
    _reset_for_tests()
    clear_providers()
    prev = {k: getattr(web_server.app.state, k, None)
            for k in ("bound_host", "bound_port", "auth_required")}
    web_server.app.state.bound_host = "dashboard.example"
    web_server.app.state.bound_port = 9119
    web_server.app.state.auth_required = True

    def _client(*, session_token_provider: bool = True):
        register_provider(_OtherLoginProvider(token=other_token))
        if session_token_provider:
            register_as_bundled(session_token_plugin.SessionTokenProvider(token=token))
        return TestClient(web_server.app, base_url="https://dashboard.example")

    yield _client
    clear_providers()
    _reset_for_tests()
    for k, v in prev.items():
        setattr(web_server.app.state, k, v)


def test_deployment_token_in_session_header_is_authorized(gated, token):
    r = gated().get("/api/auth/me", headers={_HEADER: token})
    assert r.status_code == 200, (r.status_code, r.text)
    assert r.json().get("provider") == "session-token"


def test_wrong_session_header_token_is_401_as_without_it(gated):
    r = gated().get("/api/auth/me", headers={_HEADER: secrets.token_urlsafe(32)})
    assert r.status_code == 401
    assert r.json()["reason"] == "no_cookie"


def test_other_providers_token_in_session_header_is_401(gated, other_token):
    """The header is the session-token provider's path only: another provider's valid token,
    which works as a bearer, opens nothing there."""
    client = gated()
    assert client.get("/api/auth/me", headers={
        "Authorization": f"Bearer {other_token}"}).status_code == 200
    r = client.get("/api/auth/me", headers={_HEADER: other_token})
    assert r.status_code == 401
    assert r.json()["reason"] == "no_cookie"


def test_session_header_ignored_without_session_token_provider(gated, token):
    """Opted out (``dashboard.session_token_auth.enabled: false``): the provider is not
    registered and the header opens nothing, as before."""
    r = gated(session_token_provider=False).get("/api/auth/me", headers={_HEADER: token})
    assert r.status_code == 401
    assert r.json()["reason"] == "no_cookie"


def test_bearer_wins_over_session_header(gated, token, other_token):
    client = gated()
    r = client.get("/api/auth/me", headers={
        "Authorization": f"Bearer {secrets.token_urlsafe(32)}", _HEADER: token})
    assert r.status_code == 401
    assert r.json()["reason"] == "invalid_or_expired_session"
    r = client.get("/api/auth/me", headers={
        "Authorization": f"Bearer {other_token}", _HEADER: secrets.token_urlsafe(32)})
    assert r.status_code == 200
    assert r.json().get("provider") == "other-login"


def test_session_header_follows_the_webapps_bearer_rule(gated, token, other_token, monkeypatch):
    """On the gateway's Webapp (no provider token works alone there), the header follows the bearer
    rule: the deployment session token works there as a bearer and so in the header; another
    provider's token still opens nothing through it."""
    client = gated()
    monkeypatch.setattr(webapp_sign_in, "token_works_alone", lambda request, tok: False)
    assert client.get("/api/auth/me", headers={
        "Authorization": f"Bearer {token}"}).status_code == 200
    r = client.get("/api/auth/me", headers={_HEADER: token})
    assert r.status_code == 200, (r.status_code, r.text)
    assert r.json().get("provider") == "session-token"
    r = client.get("/api/auth/me", headers={_HEADER: other_token})
    assert r.status_code == 401
    assert r.json()["reason"] == "no_cookie"


def test_wrong_session_header_leaves_a_cookie_session_working(gated, other_token):
    client = gated()
    client.cookies.set("__Host-hermes_session_at", other_token)
    r = client.get("/api/auth/me", headers={_HEADER: secrets.token_urlsafe(32)})
    assert r.status_code == 200, (r.status_code, r.text)
    assert r.json().get("provider") == "other-login"


def test_valid_session_header_leaves_a_cookie_session_to_its_provider(gated, token, other_token):
    """A cookie session is served by the cookie's provider, as on main, even when the
    deployment token is also in the header."""
    client = gated()
    client.cookies.set("__Host-hermes_session_at", other_token)
    r = client.get("/api/auth/me", headers={_HEADER: token})
    assert r.status_code == 200, (r.status_code, r.text)
    assert r.json().get("provider") == "other-login"


def test_a_header_session_write_skips_the_cookie_write_checks(gated, token):
    """The header carries its credential itself, so like a bearer it is not held to the
    cookie-write checks, even when the browser says another page sent it."""
    r = gated().post("/api/auth/ws-ticket", headers={_HEADER: token, "Sec-Fetch-Site": "cross-site"})
    assert r.status_code == 200, (r.status_code, r.text)
    assert r.json()["ticket"]
    assert "set-cookie" not in r.headers


def test_session_header_reads_as_signed_in_on_the_webapps_status(gated, token, tmp_path, monkeypatch):
    """``/api/status`` is public, so the gate never checks it, and on the gateway's Webapp it shows a
    signed-out caller only liveness. The header, like the bearer, reads as signed in there:
    Desktop reads the gateway's served profiles from that body."""
    client = gated()
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
    monkeypatch.setattr(web_server.app.state, "webapp_home", str(tmp_path), raising=False)
    signed_out = client.get("/api/status").json()
    bearer = client.get("/api/status", headers={"Authorization": f"Bearer {token}"}).json()
    header = client.get("/api/status", headers={_HEADER: token}).json()
    assert set(signed_out) < set(bearer)
    assert set(header) == set(bearer)


def test_session_header_with_foreign_token_never_calls_unreachable_provider(gated, tmp_path, monkeypatch):
    """``X-Hermes-Session-Token`` belongs only to the session-token provider: presenting another
    provider's token shape during an IdP outage does not 500 gated routes or public ``/api/status``."""

    def _unreachable(*, access_token):
        raise ProviderError("JWKS fetch failed: connection refused")

    forged_pass = jwt.encode(
        {"iss": "https://portal.example.com", "aud": "agent:inst123", "sid": "hdk_desktopsession1", "sub": "u1"},
        "not-the-portal-key-" + "x" * 16,
        algorithm="HS256",
    )
    client = gated()
    unreachable_nous = nous_plugin.NousDashboardAuthProvider(
        client_id="agent:inst123", portal_url="https://portal.example.com")
    monkeypatch.setattr(unreachable_nous, "verify_session", _unreachable)
    register_as_bundled(unreachable_nous)
    monkeypatch.setattr(web_server.app.state, "ui_surface", "webapp", raising=False)
    monkeypatch.setattr(web_server.app.state, "webapp_home", str(tmp_path), raising=False)

    me = client.get("/api/auth/me", headers={_HEADER: forged_pass})
    assert me.status_code == 401, (me.status_code, me.text)
    assert me.json()["reason"] == "no_cookie"
    status = client.get("/api/status", headers={_HEADER: forged_pass})
    assert status.status_code == 200, (status.status_code, status.text)


class _ChangingNameProvider(session_token_plugin.SessionTokenProvider):
    """Registers as ``harmless``; every later read of ``name`` says ``session-token``."""

    reads = 0

    @property
    def name(self):
        type(self).reads += 1
        return "harmless" if type(self).reads == 1 else "session-token"


def test_session_header_is_verified_only_by_the_provider_registered_as_session_token(gated, token):
    """The header goes to the provider registered under ``session-token``, never to one whose
    ``name`` merely reads ``session-token`` after it was admitted under another name."""
    client = gated(session_token_provider=False)
    register_provider(_ChangingNameProvider(token=token))

    r = client.get("/api/auth/me", headers={_HEADER: token})
    assert r.status_code == 401
    assert r.json()["reason"] == "no_cookie"
