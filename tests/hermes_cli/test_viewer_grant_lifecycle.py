"""A signed-in device's grant across its life: signing out ends it, a login made before grants were
kept is enrolled at its next refresh, and only sign-in methods a device uses report whether one
device can be revoked alone.
"""
import time
from types import SimpleNamespace

from tests.hermes_cli import test_viewer_grants as viewer_fixtures
from tests.hermes_cli.test_viewer_grants import _sign_in_as, bearer
from tests.hermes_cli.test_webapp_gated_sign_out import WEBAPP, _sign_in_with_oauth, _tokens


gated = viewer_fixtures.gated
grants = viewer_fixtures.grants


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


def test_a_login_from_before_grants_is_enrolled_at_its_refresh_and_can_then_be_revoked(
        gated, grants, monkeypatch):
    """A native app signed in before this listener kept grants holds tokens no grant knows: they
    keep working, and its next refresh enrolls the device, so it is listed and revoking it refuses
    the old and the new tokens alike. Another device signed in today is untouched."""
    import tests.hermes_cli.conftest_dashboard_auth as stub_idp

    app = gated.server.app
    old_at, old_rt = _sign_in_as(gated, monkeypatch, "Old phone", 0)
    (app.state.webapp_home / grants.STORE_PATH).unlink()  # as the build before grants left it
    grants._reset_for_tests()
    _sign_in_as(gated, monkeypatch, "New laptop", 7)
    assert set(_rows(grants, app)) == {"New laptop"}
    assert gated.browser().get("/api/auth/me", headers=bearer(old_at)).status_code == 200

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
    new_at = renewed.json()["access_token"]
    assert gated.browser().get("/api/auth/me", headers=bearer(new_at)).status_code == 401
    assert gated.browser().post("/auth/native/refresh", json={"refresh_token": old_rt}).status_code == 401
    assert _rows(grants, app)["New laptop"]["revoked"] is False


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
