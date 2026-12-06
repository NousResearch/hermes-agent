"""On the gateway's Webapp behind the sign-in gate, a Nous Portal agent token minted for a native app works
on its own.

Hermes Desktop opens a Cloud agent with an agent token the portal mints for it by token exchange
(RFC 8693): the token's ``sid`` is the app's own portal session (``hdk_`` Desktop, ``hmb_`` Mobile).
The portal hands it straight to the app, so no browser login holds one: on the Webapp's listener it
works as a bearer, for socket tickets, as on the standalone dashboard. A browser login's tokens
(``acg_``) and a device-flow login's (``sid_``) keep main's rules, the provider still verifies the
token, and the refresh route takes none of them.
"""
import base64
import hashlib
import hmac
import json
import time

import pytest

from hermes_cli.dashboard_auth.base import DashboardAuthProvider, Session
from tests.hermes_cli import test_webapp_gated_sign_out as webapp_gate
from tests.hermes_cli.test_webapp_gated_sign_out import _bearer, _refused, _renew

gated = webapp_gate.gated  # the Webapp behind the sign-in gate, password and OAuth providers registered

_KEY = b"portal-signing-key-" + b"p" * 16
_AGENT = "agent:cmx0agent0000000000000000"


def _b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


_UNSET = object()


def _portal_token(*, sid: str, scope: str = "agent_dashboard:access", aud: str = _AGENT,
                  key: bytes = _KEY, contract=1) -> str:
    """A JWT shaped like a portal agent token, signed with *key* (the stand-in for the portal's key)."""
    header = _b64(json.dumps({"alg": "HS256", "typ": "JWT"}).encode())
    claims = {"sub": "user-1", "aud": aud, "sid": sid, "scope": scope, "org_id": "org-1",
              "exp": int(time.time()) + 900}
    if contract is not _UNSET:
        claims["oauth_contract_version"] = contract
    payload = _b64(json.dumps(claims).encode())
    signature = _b64(hmac.new(key, f"{header}.{payload}".encode(), hashlib.sha256).digest())
    return f"{header}.{payload}.{signature}"


class _PortalProvider(DashboardAuthProvider):
    """Verifies portal-shaped tokens the way the Nous provider does: signature, audience, scope."""

    name = "portal"
    display_name = "Portal (test only)"

    def start_login(self, *, redirect_uri):
        raise NotImplementedError

    def complete_login(self, *, code, state, code_verifier, redirect_uri):
        raise NotImplementedError

    def refresh_session(self, *, refresh_token):
        raise NotImplementedError

    def revoke_session(self, *, refresh_token):
        return None

    def verify_session(self, *, access_token):
        parts = access_token.split(".")
        if len(parts) != 3:
            return None
        expected = _b64(hmac.new(_KEY, f"{parts[0]}.{parts[1]}".encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(expected, parts[2]):
            return None
        claims = json.loads(base64.urlsafe_b64decode(parts[1] + "=" * (-len(parts[1]) % 4)))
        if claims["aud"] != _AGENT or "agent_dashboard:access" not in claims["scope"].split():
            return None
        return Session(user_id=claims["sub"], email="", display_name="", org_id=claims["org_id"],
                       provider=self.name, expires_at=claims["exp"], access_token=access_token,
                       refresh_token="")


@pytest.fixture
def portal(gated):
    from hermes_cli.dashboard_auth import register_provider

    register_provider(_PortalProvider())
    return gated


@pytest.mark.parametrize("sid", ["hdk_desktop-session", "hmb_mobile-session"])
def test_a_native_apps_agent_token_works_on_its_own(portal, sid):
    token = _portal_token(sid=sid)
    client = portal.browser()
    me = client.get("/api/auth/me", headers=_bearer(token))
    assert me.status_code == 200, me.text
    assert me.json()["provider"] == "portal"
    assert client.post("/api/auth/ws-ticket", headers=_bearer(token)).status_code == 200


@pytest.mark.parametrize("sid", ["acg_browser-login", "sid_device-flow"])
def test_other_portal_tokens_keep_mains_rules(portal, sid):
    """A browser login's agent token and a device-flow login's are refused alone, though the
    provider would verify them."""
    _refused(portal.browser().get("/api/auth/me", headers=_bearer(_portal_token(sid=sid))))


def test_the_provider_still_verifies_the_token(portal):
    forged = _portal_token(sid="hdk_desktop-session", key=b"not-the-portal-key-" + b"x" * 16)
    _refused(portal.browser().get("/api/auth/me", headers=_bearer(forged)))


def test_a_token_without_the_dashboard_scope_is_refused(portal):
    token = _portal_token(sid="hdk_desktop-session", scope="agents:read")
    _refused(portal.browser().get("/api/auth/me", headers=_bearer(token)))


@pytest.mark.parametrize("contract", [2, _UNSET], ids=["another-version", "missing"])
def test_only_the_contract_version_that_pins_the_sid_naming_works_alone(portal, contract):
    """The ``hdk_``/``hmb_`` naming is part of the portal's agent OAuth contract version 1: a token on
    another version, or without the claim, keeps main's rule."""
    token = _portal_token(sid="hdk_desktop-session", contract=contract)
    _refused(portal.browser().get("/api/auth/me", headers=_bearer(token)))


def test_the_refresh_route_takes_none(portal):
    _refused(_renew(portal, _portal_token(sid="hdk_desktop-session")))
