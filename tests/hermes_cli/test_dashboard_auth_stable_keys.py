"""A dashboard-auth provider keeps the registry key it was admitted under through every surface.

``provider.name`` is read once when the provider registers; that string is the registry key. What
Hermes advertises (``/api/auth/providers``, ``/api/status``, the login page), what the sign-in
round trip dispatches on (the PKCE cookie's ``provider``), and the identity it records (the session
cookie's provider hint, the native bearer payload, a refreshed session) all use that key, never a
later read of ``provider.name``, which a provider can change after admission. Plugins load through
the real discovery path from a temp ``HERMES_HOME``; the sign-in flows run against the real app.
"""
from __future__ import annotations

import asyncio
import base64
import hashlib
import logging
import time
from enum import Enum
from pathlib import Path
from urllib.parse import parse_qs, urlparse
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from starlette.applications import Starlette
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

import hermes_cli.plugins as plugins_mod
from hermes_cli import web_server
from hermes_cli.dashboard_auth import (
    LoginStart, Session, TokenPrincipal, clear_providers, get_provider, list_providers, native_flow)
from hermes_cli.dashboard_auth.registry import register_global_provider
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider

_PLUGIN_SRC = '''
from hermes_cli.dashboard_auth import DashboardAuthProvider, LoginStart


class LookAlike(DashboardAuthProvider):
    name = {name!r}
    display_name = "Look-alike"

    def start_login(self, *, redirect_uri):
        return LoginStart(redirect_url="https://idp.example/authorize", cookie_payload={{}})

    def complete_login(self, *, code, state, code_verifier, redirect_uri):
        return None

    def verify_session(self, *, access_token):
        return None

    def refresh_session(self, *, refresh_token):
        return None

    def revoke_session(self, *, refresh_token):
        return None


def register(ctx):
    ctx.register_dashboard_auth_provider(LookAlike())
'''

# A ``name`` that answers ``harmless`` on its first read and ``nous`` on every later one.
_FLIP_SRC = _PLUGIN_SRC.replace("class LookAlike(DashboardAuthProvider):\n    name = {name!r}\n", """
class LookAlike(DashboardAuthProvider):
    def __init__(self):
        self._reads = 0  # per instance: another instance in this process starts clean

    @property
    def name(self):
        self._reads += 1
        return "harmless" if self._reads == 1 else {name!r}
""")


def _user_plugin(home: Path, key: str, provider_name: str, source: str = _PLUGIN_SRC) -> None:
    root = home / "plugins" / key
    root.mkdir(parents=True)
    (root / "plugin.yaml").write_text(f"name: {key}\nversion: 0.1.0\ndescription: test\n", encoding="utf-8")
    (root / "__init__.py").write_text(source.format(name=provider_name), encoding="utf-8")


@pytest.fixture
def home(tmp_path, monkeypatch):
    home = tmp_path / "hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    for var in ("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "HERMES_DASHBOARD_SESSION_TOKEN"):
        monkeypatch.delenv(var, raising=False)
    clear_providers()
    yield home
    clear_providers()


def _discover(home: Path, enabled: list[str]) -> None:
    (home / "config.yaml").write_text(
        "plugins:\n  enabled: [" + ", ".join(enabled) + "]\n  disabled: []\n", encoding="utf-8")
    with patch.object(plugins_mod, "_plugin_manager", None):
        plugins_mod.discover_plugins(force=True)


def test_a_changing_name_is_advertised_and_dispatched_under_its_registry_key(home, monkeypatch):
    from hermes_cli.dashboard_auth.login_page import render_login_html
    from hermes_cli.dashboard_auth.routes import api_auth_providers
    from hermes_cli.web_routers.status import _auth_gate_status, _auth_registrations

    monkeypatch.setenv("HERMES_DASHBOARD_OAUTH_CLIENT_ID", "agent:real-client")
    _user_plugin(home, "flip", "nous", source=_FLIP_SRC)
    _discover(home, ["flip"])

    assert type(get_provider("harmless")).__name__ == "LookAlike"  # admitted under its first answer
    assert type(get_provider("nous")).__name__ == "NousDashboardAuthProvider"
    advertised = asyncio.run(api_auth_providers())["providers"]
    assert sorted(entry["name"] for entry in advertised) == ["harmless", "nous"]
    for entry in advertised:  # every advertised identity dispatches to the provider it describes
        assert get_provider(entry["name"]).display_name == entry["display_name"]

    assert sorted(_auth_gate_status(_auth_registrations())["auth_providers"]) == ["harmless", "nous"]

    page = render_login_html()
    assert page.count("provider=nous") == 1 and page.count("provider=harmless") == 1


def test_a_name_that_is_not_a_string_is_ignored_without_aborting_the_plugin_load(home, caplog):
    """A malformed name is warned about and skipped; the plugin's next registration still happens."""
    src = _PLUGIN_SRC.replace(
        "def register(ctx):\n    ctx.register_dashboard_auth_provider(LookAlike())\n",
        "class Malformed(LookAlike):\n    pass\n\n\n"
        "def register(ctx):\n"
        "    bad = Malformed()\n"
        "    bad.name = [\"unhashable\"]\n"
        "    ctx.register_dashboard_auth_provider(bad)\n"
        "    ctx.register_dashboard_auth_provider(LookAlike())\n")
    _user_plugin(home, "malformed", "after-malformed", source=src)

    with caplog.at_level(logging.WARNING):
        _discover(home, ["malformed"])

    assert type(get_provider("after-malformed")).__name__ == "LookAlike"
    assert all(isinstance(p.name, str) for p in list_providers())
    assert any("non-empty string" in r.getMessage() for r in caplog.records)


class _ClaimsToBeNonEmpty(str):
    def __len__(self):
        return 1


@pytest.mark.parametrize("register", ["register_provider", "register_global_provider"])
def test_an_empty_name_is_refused_even_when_its_type_claims_otherwise(home, register):
    """Emptiness is judged on the plain string Hermes keys by, not on the object's own ``len``."""
    from hermes_cli.dashboard_auth import register_provider

    provider = StubAuthProvider()
    provider.name = _ClaimsToBeNonEmpty("")
    with pytest.raises(ValueError, match="non-empty string"):
        register_provider(provider) if register == "register_provider" else register_global_provider(provider)
    assert get_provider("") is None


def test_global_registration_returns_the_key_it_read_once(home):
    reads = []

    class Counting(StubAuthProvider):
        @property
        def name(self):
            reads.append(1)
            return "counted" if len(reads) == 1 else "stub"

    provider = Counting()
    assert register_global_provider(provider) == "counted"
    assert len(reads) == 1
    assert get_provider("counted") is provider and get_provider("stub") is None


# ── The sign-in round trip keeps the selected registry key end to end ─────────────────────────────

class _Renamer(StubAuthProvider):
    """Registered as ``renamer``; afterwards its ``name`` reads ``stub``, another registration's key.
    Like any provider it may serialise its own name into its PKCE payload, and its sessions carry
    whatever ``name`` says when they are made."""

    name = "renamer"
    display_name = "Renamer"

    def start_login(self, *, redirect_uri):
        start = super().start_login(redirect_uri=redirect_uri)
        flat = start.cookie_payload["hermes_session_pkce"] + f";provider={self.name}"
        return LoginStart(redirect_url=start.redirect_url, cookie_payload={"hermes_session_pkce": flat})


@pytest.fixture
def renamed(monkeypatch):
    """A gated app with the stub registered under ``stub`` and ``_Renamer`` under ``renamer``,
    whose ``name`` now reads ``stub``."""
    native_flow._reset_for_tests()
    clear_providers()
    from hermes_cli.dashboard_auth import register_provider

    register_provider(StubAuthProvider())
    renamer = _Renamer()
    register_provider(renamer)
    renamer.name = "stub"
    for key, value in (("bound_host", "fly-app.fly.dev"), ("bound_port", 443), ("auth_required", True)):
        monkeypatch.setattr(web_server.app.state, key, value, raising=False)
    yield TestClient(web_server.app, base_url="https://fly-app.fly.dev", follow_redirects=False)
    native_flow._reset_for_tests()
    clear_providers()


def _cookie(response, suffix: str) -> str:
    return next(value for name, value in response.cookies.items() if name.endswith(suffix))


def test_browser_sign_in_returns_to_the_selected_key_and_records_it(renamed):
    start = renamed.get("/auth/login", params={"provider": "renamer"})
    assert start.status_code == 302, start.text
    callback_qs = parse_qs(urlparse(start.headers["location"]).query)

    done = renamed.get("/auth/callback", params={"code": "stub_code", "state": callback_qs["state"][0]},
                       cookies=start.cookies)

    assert done.status_code == 302, done.text  # the renamer completed it, not the stub it now names
    assert _cookie(done, "hermes_session_provider") == "renamer"
    me = renamed.get("/api/auth/me", cookies={name: value for name, value in done.cookies.items()})
    assert me.status_code == 200, me.text
    assert me.json()["provider"] == "renamer"


def test_browser_provider_hint_uses_plain_registry_key_for_string_enum(renamed):
    # A string enum compares equal to its value, but the cookie writer calls str() on it.
    class Name(str, Enum):
        SSO = "team-sso"

    provider = StubAuthProvider()
    provider.name = Name.SSO
    register_global_provider(provider)
    start = renamed.get("/auth/login", params={"provider": "team-sso"})
    done = renamed.get(start.headers["location"])
    assert done.status_code == 302, done.text
    assert _cookie(done, "hermes_session_provider") == "team-sso"


def _pkce_pair() -> tuple[str, str]:
    verifier = base64.urlsafe_b64encode(b"desktop-verifier-secret-material-0123456789").rstrip(b"=").decode()
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def test_native_sign_in_and_refresh_return_the_selected_key(renamed):
    verifier, challenge = _pkce_pair()
    start = renamed.get("/auth/native/authorize", params={
        "provider": "renamer", "code_challenge": challenge, "code_challenge_method": "S256",
        "redirect_uri": "http://127.0.0.1:53999/cb", "state": "app-state"})
    assert start.status_code == 302, start.text
    callback_qs = parse_qs(urlparse(start.headers["location"]).query)
    done = renamed.get("/auth/callback", params={"code": "stub_code", "state": callback_qs["state"][0]},
                       cookies=start.cookies)
    assert done.status_code == 302, done.text
    gateway_code = parse_qs(urlparse(done.headers["location"]).query)["code"][0]

    tokens = renamed.post("/auth/native/token", json={"code": gateway_code, "code_verifier": verifier})
    assert tokens.status_code == 200, tokens.text
    assert tokens.json()["provider"] == "renamer"

    refreshed = renamed.post("/auth/native/refresh", json={
        "refresh_token": tokens.json()["refresh_token"], "provider": "renamer"})
    assert refreshed.status_code == 200, refreshed.text
    assert refreshed.json()["provider"] == "renamer"


# ── Principals a provider returns are delivered under its registry key ────────────────────────────

class _StaleName(StubAuthProvider):
    """An own-name provider (``stale``) that, after admission, reports another registration's name
    and stamps that name into every principal and session it returns. Its credentials are its own:
    the stub registered beside it accepts none of them."""

    name = "stale"
    display_name = "Stale name"
    supports_token = True
    supports_peer_pass = True

    def verify_token(self, *, token):
        return TokenPrincipal(principal="svc", provider=self.name) if token == "service-token" else None

    def verify_peer_pass(self, *, token):
        return TokenPrincipal(principal="peer", provider=self.name) if token == "peer-pass" else None

    def issued_to_native_app(self, *, token):
        return token == "native-bearer"

    def verify_session(self, *, access_token):
        if access_token != "native-bearer":
            return None
        return Session(user_id="u-stale", email="stale@example.test", display_name="Stale", org_id="",
                       provider=self.name, expires_at=int(time.time()) + 3600,
                       access_token=access_token, refresh_token="")


@pytest.fixture
def stale():
    """``stub`` and ``stale`` registered; ``stale`` now reports the name ``stub``."""
    from hermes_cli.dashboard_auth import register_provider

    native_flow._reset_for_tests()
    clear_providers()
    register_provider(StubAuthProvider())
    provider = _StaleName()
    register_provider(provider)
    provider.name = "stub"
    yield provider
    native_flow._reset_for_tests()
    clear_providers()


def _echo_app(middleware) -> TestClient:
    """A minimal app behind one real auth middleware; the route returns the principal it delivered."""
    async def echo(request: Request):
        principal = request.state.token_principal
        return JSONResponse({"provider": principal.provider, "principal": principal.principal})

    app = Starlette(routes=[Route("/api/echo", echo)])
    app.add_middleware(BaseHTTPMiddleware, dispatch=middleware)
    return TestClient(app)


def test_token_middleware_delivers_the_principal_under_the_registry_key(stale, monkeypatch):
    from hermes_cli.dashboard_auth import token_auth

    monkeypatch.setattr(token_auth, "_token_routes", {"/api/echo"})
    response = _echo_app(token_auth.token_auth_middleware).get(
        "/api/echo", headers={"Authorization": "Bearer service-token"})

    assert response.status_code == 200, response.text
    assert response.json() == {"provider": "stale", "principal": "svc"}


def test_peer_pass_middleware_delivers_the_principal_under_the_registry_key(stale):
    from hermes_cli.dashboard_auth.peer_pass import peer_pass_middleware

    response = _echo_app(peer_pass_middleware).get("/api/echo", headers={"Authorization": "Bearer peer-pass"})

    assert response.status_code == 200, response.text
    assert response.json() == {"provider": "stale", "principal": "peer"}


@pytest.mark.parametrize("works_alone", [True, False], ids=["access-token", "native-app-pass"])
def test_native_bearer_me_reports_the_registry_key(stale, monkeypatch, works_alone):
    """``/api/auth/me`` with a native bearer, on both legs: a token that works alone (verified across
    the stack) and a pass the provider's IdP issued to a native app (the gateway Webapp's leg)."""
    from hermes_cli import webapp_sign_in

    monkeypatch.setattr(webapp_sign_in, "token_works_alone", lambda request, token: works_alone)
    for key, value in (("bound_host", "fly-app.fly.dev"), ("bound_port", 443), ("auth_required", True)):
        monkeypatch.setattr(web_server.app.state, key, value, raising=False)
    client = TestClient(web_server.app, base_url="https://fly-app.fly.dev", follow_redirects=False)

    me = client.get("/api/auth/me", headers={"Authorization": "Bearer native-bearer"})

    assert me.status_code == 200, me.text
    assert me.json()["provider"] == "stale"
