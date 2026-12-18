"""A signed-in device's grant across its life: signing out ends it, a login made before grants were
kept is enrolled at its next refresh, and only sign-in methods a device uses report whether one
device can be revoked alone.
"""
import time
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from tests.hermes_cli import test_viewer_grants as viewer_fixtures
from tests.hermes_cli import test_webapp_gated_sign_out as sign_out_fixtures
from tests.hermes_cli.test_viewer_grants import _sign_in_as, bearer
from tests.hermes_cli.test_webapp_sign_out_sockets import _close_code
from tests.hermes_cli.test_webapp_gated_sign_out import (
    WEBAPP, _restart, _sign_in_with_oauth, _sign_in_with_password, _tokens,
)


gated = viewer_fixtures.gated
grants = viewer_fixtures.grants
sign_out = sign_out_fixtures.sign_out


def _rows(grants, app):
    return {r["device"]: r for r in grants.inventory(app)}


def test_signing_out_ends_that_browsers_grant_and_leaves_the_others(gated, grants, monkeypatch):
    """On a listener where a login's cookies outlive their sign-out (the dashboard's: no Webapp
    sign-in binding, a stateless IdP), logging out lists the device as signed out and its copied
    tokens open nothing; the other browser stays signed in."""
    import tests.hermes_cli.conftest_dashboard_auth as stub_idp

    monkeypatch.setattr(gated.server.app.state, "ui_surface", "dashboard")
    app = gated.server.app
    kiosk, desk = gated.browser(), gated.browser()
    real = time.time
    for client, device, offset in ((kiosk, "Kiosk", 0), (desk, "Desk", 9)):
        # The stub IdP's tokens are a function of its clock: keep each login's distinct, as a real IdP's are.
        monkeypatch.setattr(stub_idp, "time", SimpleNamespace(time=lambda o=offset: real() + o))
        client.headers["X-Hermes-Device-Name"] = device
        _sign_in_with_oauth(client)
    kiosk_at, _kiosk_rt = _tokens(kiosk)
    assert {d: r["revoked"] for d, r in _rows(grants, app).items()} == {"Kiosk": False, "Desk": False}

    out = kiosk.post("/auth/logout", headers={"Origin": WEBAPP}, follow_redirects=False)
    assert out.status_code == 302
    assert {d: r["revoked"] for d, r in _rows(grants, app).items()} == {"Kiosk": True, "Desk": False}
    assert gated.browser().get("/api/auth/me", headers=bearer(kiosk_at)).status_code == 401
    assert desk.get("/api/auth/me").status_code == 200


def test_revoked_cookie_gets_only_signed_out_status_after_restart(gated, grants):
    app = gated.server.app
    browser = gated.browser()
    _sign_in_with_oauth(browser)
    assert "install_id" in browser.get("/api/status").json()
    row, = grants.inventory(app)
    grants.revoke(app, row["id"])
    grants._reset_for_tests()
    public = browser.get("/api/status").json()
    assert browser.get("/api/auth/me").status_code == 401
    assert "profiles" not in public and "install_id" not in public


def test_corrupt_grant_clears_logout_cookies_without_overwriting_the_store(gated, grants, monkeypatch):
    import json

    app = gated.server.app
    monkeypatch.setattr(app.state, "ui_surface", "dashboard")
    browser = gated.browser()
    _sign_in_with_oauth(browser)
    tokens = _tokens(browser)
    path = grants._home_of(app) / grants.STORE_PATH
    original = path.read_bytes()
    data = json.loads(original)
    data["grants"][0]["revoked_at"] = "invalid"
    damaged = json.dumps(data).encode()
    path.write_bytes(damaged)
    grants._reset_for_tests()
    response = browser.post("/auth/logout", headers={"Origin": WEBAPP}, follow_redirects=False)
    assert response.status_code == 503
    assert not set(tokens).intersection(browser.cookies.values())
    assert path.read_bytes() == damaged
    path.write_bytes(original)
    row, = grants.inventory(app)
    assert not row["revoked"]


def test_failed_logout_clears_cookies_without_claiming_a_durable_revocation(gated, grants, monkeypatch):
    monkeypatch.setattr(gated.server.app.state, "ui_surface", "dashboard")
    browser = gated.browser()
    _sign_in_with_oauth(browser)
    tokens = _tokens(browser)

    def unavailable(*args, **kwargs):
        raise OSError("device list unavailable")

    with monkeypatch.context() as patch:
        patch.setattr("utils.atomic_json_write", unavailable)
        response = browser.post("/auth/logout", headers={"Origin": WEBAPP}, follow_redirects=False)
    assert response.status_code == 503
    assert not set(tokens).intersection(browser.cookies.values())
    row, = grants.inventory(gated.server.app)
    assert not row["revoked"] and row["revoked_at"] is None
    assert grants.refused(gated.server.app, tokens[0])


@pytest.mark.parametrize("names_logins", [True, False], ids=["provider-names-login", "provider-names-none"])
def test_a_login_from_before_grants_is_enrolled_at_its_refresh_and_can_then_be_revoked(
        gated, grants, monkeypatch, names_logins):
    """A native app signed in before this listener kept grants holds tokens no grant knows: they
    keep working, and its next refresh enrolls the device, so it is listed and revoking it refuses
    the new tokens and the old refresh token. Its access token and the socket it opened from before
    that refresh join the grant only where the provider names the login (``session_key``): then the
    revoke refuses that token and closes that socket; a provider naming none leaves them unlinked.
    Another device signed in today, and its socket, are untouched either way."""
    import tests.hermes_cli.conftest_dashboard_auth as stub_idp
    from hermes_cli.dashboard_auth import registry

    stub = registry._providers["stub"]
    monkeypatch.setattr(getattr(stub, "provider", stub), "names_logins", names_logins)
    app, url = gated.server.app, "ws://hermes.lan:9120/api/ws?token="
    old_at, old_rt = _sign_in_as(gated, monkeypatch, "Old phone", 0)
    (app.state.webapp_home / grants.STORE_PATH).unlink()  # as the build before grants left it
    grants._reset_for_tests()
    laptop_at, _ = _sign_in_as(gated, monkeypatch, "New laptop", 7)
    assert set(_rows(grants, app)) == {"New laptop"}
    assert gated.browser().get("/api/auth/me", headers=bearer(old_at)).status_code == 200

    if names_logins:
        ticket = gated.browser().post("/api/auth/ws-ticket", headers=bearer(old_at))
        assert ticket.status_code == 200

    with gated.browser().websocket_connect(url + quote(old_at)) as old_socket, \
            gated.browser().websocket_connect(url + quote(laptop_at)) as laptop_socket:
        real = time.time
        monkeypatch.setattr(stub_idp, "time", SimpleNamespace(time=lambda: real() + 20))
        phone = gated.browser()
        phone.headers["X-Hermes-Device-Name"] = "Old phone"
        renewed = phone.post("/auth/native/refresh", json={"refresh_token": old_rt})
        assert renewed.status_code == 200
        rows = _rows(grants, app)
        assert set(rows) == {"Old phone", "New laptop"}
        assert rows["Old phone"]["kind"] == "native-app" and rows["Old phone"]["revoked"] is False

        grants.revoke(app, rows["Old phone"]["id"])
        assert _close_code(old_socket, 2.0 if names_logins else 0.5) == (4401 if names_logins else None)
        assert _close_code(laptop_socket, 0.5) is None
    if names_logins:
        viewer_fixtures._assert_ticket_revoked(gated, ticket)
    new_at = renewed.json()["access_token"]
    assert gated.browser().get("/api/auth/me", headers=bearer(new_at)).status_code == 401
    assert gated.browser().post("/auth/native/refresh", json={"refresh_token": old_rt}).status_code == 401
    old_status = gated.browser().get("/api/auth/me", headers=bearer(old_at)).status_code
    assert old_status == (401 if names_logins else 200)
    assert gated.browser().get("/api/auth/me", headers=bearer(laptop_at)).status_code == 200
    assert _rows(grants, app)["New laptop"]["revoked"] is False


def _browsers_and_native_app(gated, monkeypatch):
    """A Webapp browser login behind the gate, a standalone-dashboard browser login and a native
    app's own sign-in, all kept in the one home's device list."""
    webapp = gated.browser()
    webapp.headers["X-Hermes-Device-Name"] = "Webapp tab"
    _sign_in_with_password(webapp)
    with monkeypatch.context() as patch:  # the standalone dashboard beside the gateway, same home
        patch.setattr(gated.server.app.state, "ui_surface", "dashboard")
        dashboard = gated.browser()
        dashboard.headers["X-Hermes-Device-Name"] = "Dashboard tab"
        _sign_in_with_oauth(dashboard)
    _sign_in_as(gated, monkeypatch, "Desktop app", 11)
    return webapp


def _signed_out_rows(grants, app):
    return {d: r["revoked"] for d, r in _rows(grants, app).items()}


def test_signing_every_browser_out_lists_them_signed_out_across_a_restart_and_re_login(
        gated, grants, sign_out, monkeypatch):
    """hermes webapp --sign-out on a serving gateway lists every Webapp browser login signed out,
    not only refused; the standalone dashboard's login and the native app stay signed in. A restart
    keeps that, and signing in again lists the browser as signed in once more."""
    app = gated.server.app
    webapp = _browsers_and_native_app(gated, monkeypatch)
    expected = {"Webapp tab": False, "Dashboard tab": False, "Desktop app": False}
    assert _signed_out_rows(grants, app) == expected

    sign_out()
    expected["Webapp tab"] = True
    assert _signed_out_rows(grants, app) == expected
    grants._reset_for_tests()
    _restart(gated, monkeypatch)
    assert _signed_out_rows(grants, app) == expected

    _sign_in_with_password(webapp)
    assert webapp.get("/api/auth/me").status_code == 200
    rows = grants.inventory(app)
    assert sorted((r["device"], r["revoked"]) for r in rows) == [
        ("Dashboard tab", False), ("Desktop app", False), ("Webapp tab", False), ("Webapp tab", True)]


def test_a_credential_replaced_while_the_gateway_was_down_lists_its_browsers_signed_out(
        gated, grants, monkeypatch, tmp_path):
    """The CLI replacing the stored credential with no gateway running lists the Webapp's browser
    logins signed out, and so does the next gateway start when the list was left behind (a
    replacement by hand or by an older Hermes). The dashboard's login and the native app stay."""
    from gateway.webapp_listener import TOKEN_PATH, browser_session_token
    from tests.hermes_cli.test_webapp_socket_tickets import _TOKEN

    home, app = tmp_path / ".hermes", gated.server.app
    (home / TOKEN_PATH).parent.mkdir(parents=True, exist_ok=True)
    (home / TOKEN_PATH).write_text(_TOKEN + "\n", encoding="utf-8")  # the credential the running gateway serves
    (home / TOKEN_PATH).chmod(0o600)
    _browsers_and_native_app(gated, monkeypatch)
    snapshot = (home / grants.STORE_PATH).read_bytes()
    expected = {"Webapp tab": True, "Dashboard tab": False, "Desktop app": False}

    grants._reset_for_tests()  # the gateway stopped; hermes webapp --sign-out runs in a new process
    new = browser_session_token(home, rotate=True)
    grants._reset_for_tests()
    _restart(gated, monkeypatch, token=new)
    assert _signed_out_rows(grants, app) == expected

    (home / grants.STORE_PATH).write_bytes(snapshot)  # the list as a replacement left it untouched
    grants._reset_for_tests()
    assert browser_session_token(home) == new  # the next gateway start reads the stored credential
    assert _signed_out_rows(grants, app) == expected


def test_only_sign_in_methods_report_revocation_and_shared_is_told_from_per_device(
        gated, grants, monkeypatch):
    """The deployment session token is a shared credential (no device alone); a machine credential
    that signs no device in (drain) is not listed at all rather than being shown as shared."""
    from hermes_cli.dashboard_auth import registry

    def provider(name, supports_session):
        return SimpleNamespace(name=name, display_name=name, supports_session=supports_session,
                               start_login=None, complete_login=None, verify_session=None,
                               refresh_session=None, revoke_session=None)
    monkeypatch.setitem(registry._providers, "session-token", provider("session-token", True))
    monkeypatch.setitem(registry._providers, "drain", provider("drain", False))
    caps = {c["provider"]: c for c in grants.provider_capabilities()}
    assert "drain" not in caps
    assert (caps["stub"]["credential"], caps["stub"]["individual_revocation"]) == ("device", True)
    shared = caps["session-token"]
    assert (shared["credential"], shared["individual_revocation"]) == ("shared", False)
    assert "same deployment session token" in shared["reason"]
