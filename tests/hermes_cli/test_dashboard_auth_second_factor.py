"""Webapp password sign-in with the passkey second factor (``dashboard.basic_auth.second_factor``).

Behaviour contracts through the real gate on the gateway's Webapp, where every sign-in cookie carries
the gateway suffix: the password alone never signs in, a passkey alone never signs in, a failed
passkey needs the password again, a session minted on the password alone is refused, sign-in fails
closed without the passkey provider and on an origin the passkeys are not bound to, native apps
(Hermes Desktop, the mobile app) get their one-time code only after the passkey, clients are told the
sign-in is not password-only, and a login's age is capped however often it is renewed.
"""

import base64
import hashlib
from types import SimpleNamespace
from urllib.parse import parse_qs, urlsplit

import pytest
from starlette.requests import Request
from starlette.testclient import TestClient

pytest.importorskip("fido2", reason="the passkey second factor needs the fido2 extra")

from fido2.utils import websafe_decode

from tests.hermes_cli.test_webapp_socket_tickets import serve_webapp
from tests.hermes_cli.webauthn_helpers import StubWebAuthnAuthenticator

ORIGIN = "https://hermes.example"
RP_ID = "hermes.example"
USER, PASSWORD = "owner", "throwaway-test-password"
LOOPBACK = "http://127.0.0.1:53999/cb"


def _reset_sign_in_state():
    from hermes_cli import webapp_sign_in
    from hermes_cli.dashboard_auth import native_flow, second_factor, webauthn_state
    from hermes_cli.dashboard_auth.routes import _reset_password_rate_limit

    webapp_sign_in._reset_for_tests()
    _reset_password_rate_limit()
    webauthn_state._reset_for_tests()
    second_factor._reset_for_tests()
    native_flow._reset_for_tests()


def _challenge(options: dict) -> bytes:
    return websafe_decode(options["publicKey"]["challenge"])


def _enrol(passkeys, key) -> None:
    options, handle = passkeys.webauthn_register_options(client_ip="test")
    passkeys.complete_webauthn_registration(
        handle=handle, credential=key.credential_json(key.register(_challenge(options))), label="primary")


@pytest.fixture
def signin(tmp_path, monkeypatch):
    """The Webapp behind the gate at an https origin: a password that requires the passkey, and one
    enrolled key."""
    from hermes_cli.dashboard_auth import clear_providers, register_provider
    from plugins.dashboard_auth.basic import BasicAuthProvider, hash_password
    from plugins.dashboard_auth.webauthn import WebauthnDashboardAuthProvider

    webapp = serve_webapp(tmp_path, monkeypatch)
    state = webapp.server.app.state
    monkeypatch.setattr(state, "bound_host", "hermes.example")
    monkeypatch.setattr(state, "auth_required", True)
    monkeypatch.setattr(state, "webapp_home", tmp_path / ".hermes", raising=False)
    _reset_sign_in_state()
    clear_providers()
    basic = BasicAuthProvider(username=USER, password_hash=hash_password(PASSWORD), secret=b"k" * 32,
                              second_factor="webauthn")
    passkeys = WebauthnDashboardAuthProvider(
        rp_id=RP_ID, rp_name="Hermes", origins=(ORIGIN,), credential_store=tmp_path / "passkeys.json")
    register_provider(basic)
    register_provider(passkeys)
    key = StubWebAuthnAuthenticator(ORIGIN, RP_ID)
    _enrol(passkeys, key)
    try:
        yield SimpleNamespace(
            basic=basic, passkeys=passkeys, key=key,
            browser=lambda base_url=ORIGIN: TestClient(webapp.server.app, base_url=base_url,
                                                       follow_redirects=False))
    finally:
        clear_providers()
        _reset_sign_in_state()


def _password(client, password=PASSWORD):
    return client.post("/auth/password-login", json={"provider": "basic", "username": USER, "password": password})


def _passkey(client, key, options, **assertion):
    return client.post("/auth/webauthn/verify", json={
        "credential": key.credential_json(key.assert_login(_challenge(options), **assertion))})


def _signed_in(client, **headers) -> bool:
    return client.get("/api/auth/me", headers=headers).status_code == 200


def test_the_password_alone_never_signs_in(signin):
    browser = signin.browser()
    first = _password(browser)
    assert first.status_code == 200, first.text
    assert first.json()["second_factor"] == "webauthn" and "next" not in first.json()
    assert not _signed_in(browser)


def test_the_password_and_then_the_passkey_sign_in(signin):
    browser = signin.browser()
    done = _passkey(browser, signin.key, _password(browser).json()["options"])
    assert done.status_code == 200, done.text
    assert done.json()["next"] == "/"
    assert _signed_in(browser)


def test_a_passkey_alone_never_signs_in(signin):
    _password(legit := signin.browser())
    cookie = next(c.name for c in legit.cookies.jar if "hermes_webauthn_ch" in c.name)
    options, handle = signin.passkeys.webauthn_login_options(client_ip="attacker")
    browser = signin.browser()
    browser.cookies.set(cookie, handle, domain="hermes.example")
    refused = _passkey(browser, signin.key, options)
    assert refused.status_code == 401
    assert not _signed_in(browser)
    assert browser.get("/auth/webauthn/options").status_code in (404, 405)


def test_a_failed_passkey_needs_the_password_again(signin):
    browser = signin.browser()
    options = _password(browser).json()["options"]
    assert _passkey(browser, signin.key, options, wrong_key=True).status_code == 401
    assert _passkey(browser, signin.key, options).status_code == 401
    assert not _signed_in(browser)


def test_a_wrong_password_never_reaches_the_passkey(signin):
    refused = _password(signin.browser(), password="not-the-password")
    assert refused.status_code == 401
    assert "options" not in refused.text


def test_a_session_minted_on_the_password_alone_is_refused(signin):
    from hermes_cli.dashboard_auth import RefreshExpiredError

    stale = signin.basic.complete_password_login(username=USER, password=PASSWORD)
    assert signin.basic.verify_session(access_token=stale.access_token) is None
    with pytest.raises(RefreshExpiredError):
        signin.basic.refresh_session(refresh_token=stale.refresh_token)


def test_no_session_leaves_without_the_second_factor(signin):
    from fastapi import HTTPException

    from hermes_cli.dashboard_auth.routes import _complete_login

    stale = signin.basic.complete_password_login(username=USER, password=PASSWORD)
    request = Request({"type": "http", "method": "POST", "path": "/", "headers": [], "query_string": b"",
                       "client": ("203.0.113.5", 1), "app": signin.browser().app})
    with pytest.raises(HTTPException) as refused:
        _complete_login(request, "basic", stale, broker_state="", next_raw="/")
    assert refused.value.status_code == 403


def test_sign_in_fails_closed_without_the_passkey_provider(signin):
    from hermes_cli.dashboard_auth import clear_providers, register_provider

    clear_providers()
    register_provider(signin.basic)
    browser = signin.browser()
    assert _password(browser).status_code == 503
    assert not _signed_in(browser)


def test_sign_in_is_refused_on_an_origin_the_passkeys_are_not_bound_to(signin):
    browser = signin.browser(base_url="http://hermes.example")
    refused = _password(browser)
    assert refused.status_code == 403, refused.text
    assert not _signed_in(browser)


def test_clients_are_told_the_sign_in_is_not_password_only(signin):
    providers = signin.browser().get("/api/auth/providers").json()["providers"]
    assert providers == [{"name": "basic", "display_name": signin.basic.display_name,
                          "supports_password": False, "second_factor": "webauthn"}]


def _pkce() -> tuple[str, str]:
    verifier = base64.urlsafe_b64encode(b"native-app-verifier-material-0123456789abcd").rstrip(b"=").decode()
    challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).rstrip(b"=").decode()
    return verifier, challenge


def test_a_native_app_gets_its_code_only_after_the_passkey(signin):
    verifier, challenge = _pkce()
    browser = signin.browser()
    started = browser.get("/auth/native/authorize", params={
        "code_challenge": challenge, "code_challenge_method": "S256", "redirect_uri": LOOPBACK, "state": "app"})
    assert started.status_code == 302 and started.headers["location"].endswith("/login")
    first = _password(browser)
    assert "next" not in first.json()
    done = _passkey(browser, signin.key, first.json()["options"])
    assert done.status_code == 200, done.text
    target = urlsplit(done.json()["next"])
    assert f"{target.scheme}://{target.netloc}{target.path}" == LOOPBACK
    query = parse_qs(target.query)
    assert query["state"] == ["app"]
    tokens = browser.post("/auth/native/token", json={"code": query["code"][0], "code_verifier": verifier})
    assert tokens.status_code == 200, tokens.text
    assert _signed_in(signin.browser(), Authorization=f"Bearer {tokens.json()['access_token']}")


def test_a_login_ends_at_its_age_cap_however_often_it_is_renewed(monkeypatch):
    from hermes_cli.dashboard_auth import RefreshExpiredError
    from plugins.dashboard_auth import basic as basic_mod

    clock = {"now": 1_800_000_000}
    monkeypatch.setattr(basic_mod, "time", SimpleNamespace(time=lambda: clock["now"]))
    day = 24 * 60 * 60
    provider = basic_mod.BasicAuthProvider(
        username=USER, password_hash=basic_mod.hash_password(PASSWORD), secret=b"k" * 32,
        second_factor="webauthn", max_session_age_seconds=30 * day)
    session = provider.complete_second_factor(user_id=USER, factor="webauthn")
    for _ in range(4):
        clock["now"] += 7 * day
        session = provider.refresh_session(refresh_token=session.refresh_token)
    assert provider.verify_session(access_token=session.access_token) is not None
    clock["now"] += 3 * day
    assert provider.verify_session(access_token=session.access_token) is None
    with pytest.raises(RefreshExpiredError):
        provider.refresh_session(refresh_token=session.refresh_token)
