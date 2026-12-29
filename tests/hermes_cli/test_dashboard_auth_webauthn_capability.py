"""The second-factor seam of the dashboard-auth protocol (``supports_webauthn``,
``requires_second_factor``, ``complete_second_factor``).

A ``supports_webauthn`` provider is the passkey check behind a password provider: it is never a
sign-in of its own, so the login page, ``/api/auth/providers`` and native sign-in never offer it.
Every hook raises by default so a mis-flagged provider fails loudly, and the flags default off so
existing providers keep their behaviour. No ``fido2`` needed: in-test providers carry the flags.
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from hermes_cli.dashboard_auth import DashboardAuthProvider, clear_providers, register_provider
from hermes_cli.dashboard_auth.base import assert_protocol_compliance
from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider


class _BareProvider(DashboardAuthProvider):
    name, display_name = "bare", "Bare (test)"

    def start_login(self, *, redirect_uri): ...
    def complete_login(self, **kwargs): ...
    def verify_session(self, *, access_token): ...
    def refresh_session(self, *, refresh_token): ...
    def revoke_session(self, *, refresh_token): ...


class PasskeyCheck(_BareProvider):
    """Shaped like the bundled passkey provider: the ceremony, no sessions."""

    name, display_name = "stubpasskey", "Stub passkey"
    supports_webauthn = True
    supports_session = False


def test_the_second_factor_flags_default_off():
    assert DashboardAuthProvider.supports_webauthn is False
    assert DashboardAuthProvider.requires_second_factor is False
    assert StubAuthProvider.supports_webauthn is False


def test_the_second_factor_hooks_raise_by_default():
    provider = _BareProvider()
    with pytest.raises(NotImplementedError, match="does not support webauthn"):
        provider.webauthn_offered_for_request(None)
    with pytest.raises(NotImplementedError, match="does not support webauthn"):
        provider.webauthn_login_options(client_ip="203.0.113.9")
    with pytest.raises(NotImplementedError, match="does not support webauthn"):
        provider.verify_webauthn_assertion(handle="h", credential={})
    with pytest.raises(NotImplementedError, match="does not support webauthn"):
        provider.webauthn_register_options(client_ip="203.0.113.9")
    with pytest.raises(NotImplementedError, match="does not support webauthn"):
        provider.complete_webauthn_registration(handle="h", credential={}, label="k")
    with pytest.raises(NotImplementedError, match="second-factor sessions"):
        provider.complete_second_factor(user_id="owner", factor="webauthn")


def test_assert_protocol_compliance_accepts_a_passkey_check():
    assert_protocol_compliance(PasskeyCheck)


@pytest.fixture()
def passkey_beside_oauth():
    clear_providers()
    register_provider(StubAuthProvider())
    register_provider(PasskeyCheck())
    yield
    clear_providers()


def test_the_passkey_check_is_never_offered_as_a_sign_in(passkey_beside_oauth):
    from hermes_cli import web_server

    app = web_server.app
    app.state.auth_required = True
    client = TestClient(app)
    providers = client.get("/api/auth/providers").json()["providers"]
    assert [p["name"] for p in providers] == ["stub"]
    assert "stubpasskey" not in client.get("/login").text
    started = client.get("/auth/login?provider=stubpasskey", follow_redirects=False)
    assert started.status_code in (400, 404)
