"""On the gateway's Webapp behind the sign-in gate, a Nous Portal machine pass works on its own.

Hermes Desktop and the Hermes mobile apps get their pass for a Hermes Cloud machine from the Portal's
token exchange (RFC 8693), never from a browser login on the machine's listener: its ``sid`` names a
Desktop (``hdk_``) or mobile (``hmb_``) session, or, derived from a Hermes install's login, it carries
the ``act`` claim. Such a pass works as a bearer and as a socket's ``?token=``, while a browser login's
own access token (``acg_``, the auth-code grant) stays refused there, whatever other claim it carries,
keeping the sign-out binding.
"""
import logging


import pytest

import plugins.dashboard_auth.nous as nous_plugin
from tests.hermes_cli import test_webapp_gated_sign_out as webapp_gate
from tests.hermes_cli.test_webapp_gated_sign_out import _bearer, _gateway_socket_with, _refused
from tests.plugins.dashboard_auth.test_nous_provider import _mint_token, _patched_jwks
from tests.plugins.dashboard_auth.test_nous_provider import rsa_keypair as rsa_keypair  # noqa: PLC0414 -- the self-alias
from tests.hermes_cli.conftest_dashboard_auth import register_as_bundled
# is load-bearing: it suppresses F811 for the pytest fixture parameter shadowing this import

gated = webapp_gate.gated  # the Webapp behind the sign-in gate

PASSES = {
    "desktop": {"sid": "hdk_desktopsession1"},
    "mobile": {"sid": "hmb_mobilesession1"},
    "hermes-cli": {"sid": "devicesession1", "act": {"client_id": "hermes-cli"}},
}


@pytest.fixture
def portal(gated, rsa_keypair):
    from hermes_cli.dashboard_auth import register_provider

    provider = nous_plugin.NousDashboardAuthProvider(client_id="agent:inst123", portal_url="https://portal.example.com")
    _patched_jwks(provider, rsa_keypair)
    register_as_bundled(provider)
    return provider


@pytest.mark.parametrize("source", sorted(PASSES))
def test_a_machine_pass_works_on_its_own_and_a_browser_logins_token_does_not(gated, portal, rsa_keypair, source):
    machine_pass = _mint_token(rsa_keypair, extra_claims=PASSES[source])
    me = gated.browser().get("/api/auth/me", headers=_bearer(machine_pass))
    assert me.status_code == 200, me.text
    assert me.json()["provider"] == "nous"
    assert gated.browser().post("/api/auth/ws-ticket", headers=_bearer(machine_pass)).status_code == 200

    # A browser login's token is refused for being a login's, not for being invalid, and an ``act``
    # claim does not turn it into a pass.
    for login_claims in ({"sid": "acg_browserlogin1"}, {"sid": "acg_browserlogin1", "act": {"client_id": "hermes-cli"}}):
        browser_login = _mint_token(rsa_keypair, extra_claims=login_claims)
        assert portal.verify_session(access_token=browser_login) is not None
        _refused(gated.browser().get("/api/auth/me", headers=_bearer(browser_login)))
        _refused(gated.browser().post("/api/auth/ws-ticket", headers=_bearer(browser_login)))

    # Admission is this provider's own answer: a look-alike from another issuer or for another
    # machine is not its pass, whatever another stacked provider would make of it.
    for foreign in ({"iss": "https://other-idp.example"}, {"aud": "agent:other"}):
        look_alike = _mint_token(rsa_keypair, extra_claims={**PASSES[source], **foreign})
        assert not portal.issued_to_native_app(token=look_alike)

    # Admitted is not trusted: a native-marked pass that fails verification is still refused.
    for broken in ({"ttl_seconds": -60}, {"scope": "inference:invoke"}):
        _refused(gated.browser().get("/api/auth/me", headers=_bearer(_mint_token(rsa_keypair, extra_claims=PASSES[source], **broken))))


def test_a_machine_pass_opens_the_gateway_socket_and_a_browser_logins_token_does_not(gated, portal, rsa_keypair):
    assert _gateway_socket_with(gated, _mint_token(rsa_keypair, extra_claims=PASSES["desktop"])) is None
    assert _gateway_socket_with(gated, _mint_token(rsa_keypair, extra_claims={"sid": "acg_browserlogin1"})) == 4401
    acg_with_act = {"sid": "acg_browserlogin1", "act": {"client_id": "hermes-cli"}}
    assert _gateway_socket_with(gated, _mint_token(rsa_keypair, extra_claims=acg_with_act)) == 4401


def test_a_native_app_answer_counts_only_from_the_provider_that_verifies_the_token(gated, portal, rsa_keypair):
    from hermes_cli.dashboard_auth import register_provider

    class Vouches(nous_plugin.NousDashboardAuthProvider):
        """Says yes to every token but verifies none: it may not vouch for the Nous provider's tokens."""
        name = "vouches"

        def issued_to_native_app(self, *, token):
            return True

        def verify_session(self, *, access_token):
            return None

    class Breaks(Vouches):
        name = "breaks"

        def issued_to_native_app(self, *, token):
            raise ValueError("buggy plugin")

    register_provider(Vouches(client_id="agent:inst123", portal_url="https://portal.example.com"))
    register_provider(Breaks(client_id="agent:inst123", portal_url="https://portal.example.com"))
    browser_login = _mint_token(rsa_keypair, extra_claims={"sid": "acg_browserlogin1"})
    _refused(gated.browser().get("/api/auth/me", headers=_bearer(browser_login)))  # a 401, not a 500
    assert _gateway_socket_with(gated, browser_login) == 4401
    machine_pass = _mint_token(rsa_keypair, extra_claims=PASSES["desktop"])
    assert gated.browser().get("/api/auth/me", headers=_bearer(machine_pass)).status_code == 200


def test_an_unreachable_provider_hides_no_later_provider_and_names_only_itself(gated, rsa_keypair):
    """An IdP outage at one stacked provider is that provider's: a later provider that verifies the
    pass still admits it, and when none does the 503 names the provider, never the error's text."""
    from hermes_cli.dashboard_auth import ProviderError, register_provider

    class Unreachable(nous_plugin.NousDashboardAuthProvider):
        name = "unreachable-idp"

        def issued_to_native_app(self, *, token):
            return True

        def verify_session(self, *, access_token):
            raise ProviderError("JWKS fetch failed for https://internal-idp.example/jwks: refused")

    register_provider(Unreachable(client_id="agent:inst123", portal_url="https://portal.example.com"))
    machine_pass = _mint_token(rsa_keypair, extra_claims=PASSES["desktop"])
    outage = gated.browser().get("/api/auth/me", headers=_bearer(machine_pass))
    assert outage.status_code == 503, outage.text
    assert outage.json() == {"detail": "Auth provider 'unreachable-idp' unreachable"}

    healthy = nous_plugin.NousDashboardAuthProvider(client_id="agent:inst123", portal_url="https://portal.example.com")
    _patched_jwks(healthy, rsa_keypair)
    register_as_bundled(healthy)
    recovered = gated.browser().get("/api/auth/me", headers=_bearer(machine_pass))
    assert recovered.status_code == 200, recovered.text
    assert recovered.json()["provider"] == "nous"
    assert _gateway_socket_with(gated, machine_pass) is None


def test_a_provider_hook_that_raises_an_outage_answers_no(gated, portal, rsa_keypair):
    """The admission hook is a question, not a verify: one that raises ``ProviderError`` answers no
    for its provider (a 401 for a non-pass), never a 503."""
    from hermes_cli.dashboard_auth import ProviderError, register_provider

    class HookOutage(nous_plugin.NousDashboardAuthProvider):
        name = "hook-outage"

        def issued_to_native_app(self, *, token):
            raise ProviderError("hook-outage")

    register_provider(HookOutage(client_id="agent:inst123", portal_url="https://portal.example.com"))
    _refused(gated.browser().get("/api/auth/me", headers=_bearer(_mint_token(rsa_keypair, extra_claims={"sid": "acg_x"}))))
    machine_pass = _mint_token(rsa_keypair, extra_claims=PASSES["desktop"])
    assert gated.browser().get("/api/auth/me", headers=_bearer(machine_pass)).status_code == 200


def test_a_machine_pass_is_verified_once_per_request(gated, portal, rsa_keypair, monkeypatch):
    calls = []
    verify = portal.verify_session
    monkeypatch.setattr(portal, "verify_session", lambda *, access_token: calls.append(1) or verify(access_token=access_token))
    machine_pass = _mint_token(rsa_keypair, extra_claims=PASSES["desktop"])

    assert gated.browser().get("/api/auth/me", headers=_bearer(machine_pass)).status_code == 200
    assert len(calls) == 1
    assert _gateway_socket_with(gated, machine_pass) is None
    assert len(calls) == 2


def test_a_pass_for_another_portal_or_machine_says_so_in_the_log(portal, rsa_keypair, caplog):
    """A mis-set ``client_id`` or portal URL refuses every pass before ``verify_jwt`` can log why, so
    the refusal says so itself: once, and without the token."""
    caplog.set_level(logging.WARNING, logger=nous_plugin.__name__)
    for foreign in ({"aud": "agent:other"}, {"iss": "https://other-idp.example"}):
        look_alike = _mint_token(rsa_keypair, extra_claims={**PASSES["desktop"], **foreign})
        assert not portal.issued_to_native_app(token=look_alike)
    warnings = [r for r in caplog.records if r.name == nous_plugin.__name__ and r.levelno == logging.WARNING]
    assert len(warnings) == 1, [r.getMessage() for r in warnings]
    assert "agent:inst123" in warnings[0].getMessage() and look_alike not in warnings[0].getMessage()
