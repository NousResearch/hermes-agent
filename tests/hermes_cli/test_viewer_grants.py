"""Two devices signed in to one gated Webapp listener; revoking one leaves the other watching.

A phone and a laptop each complete their own native sign-in and open ``/api/ws`` on the real app.
Revoking the phone's grant closes only the phone's socket (4401) and refuses its tokens everywhere
(bearer, ``?token=``, ``/auth/native/refresh``); the laptop's socket stays open and its tokens keep
working. The owner-only route refuses a remote viewer, and the shared deployment token is reported as
not individually revocable.
"""
import time
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from tests.hermes_cli.test_webapp_gated_sign_out import (
    _native_app_sign_in, _socket_close_code, gated)
from tests.hermes_cli.test_webapp_sign_out_sockets import _close_code


@pytest.fixture
def grants():
    from hermes_cli.dashboard_auth import viewer_grants
    viewer_grants._reset_for_tests()
    yield viewer_grants
    viewer_grants._reset_for_tests()


def _sign_in_as(gated, monkeypatch, device, offset):
    """A native sign-in labelled *device*; *offset* seconds keep the stub IdP's tokens distinct, as a
    real IdP's are."""
    import tests.hermes_cli.conftest_dashboard_auth as stub_idp
    real = time.time
    monkeypatch.setattr(stub_idp, "time", SimpleNamespace(time=lambda: real() + offset))
    browser = gated.browser
    gated.browser = lambda: (c := browser(), c.headers.update({"X-Hermes-Device-Name": device}))[0]
    try:
        return _native_app_sign_in(gated)
    finally:
        gated.browser = browser


def bearer(token):
    return {"Authorization": f"Bearer {token}"}


def test_revoking_the_phone_closes_only_its_socket_and_tokens(gated, grants, monkeypatch):
    phone_at, phone_rt = _sign_in_as(gated, monkeypatch, "Pixel phone", 0)
    laptop_at, laptop_rt = _sign_in_as(gated, monkeypatch, "Work laptop", 7)
    rows = {r["device"]: r for r in grants.inventory()}
    assert set(rows) == {"Pixel phone", "Work laptop"}
    assert rows["Pixel phone"]["provider"] == "stub" and rows["Pixel phone"]["kind"] == "native-app"
    assert rows["Pixel phone"]["last_contact"] >= rows["Pixel phone"]["created_at"] > 0
    assert "token" not in str(rows).lower().replace("open_sockets", "")

    laptop_client, phone_client = gated.browser(), gated.browser()
    with laptop_client.websocket_connect(f"ws://hermes.lan:9120/api/ws?token={quote(laptop_at)}") as laptop, \
            phone_client.websocket_connect(f"ws://hermes.lan:9120/api/ws?token={quote(phone_at)}") as phone:
        assert _close_code(phone, 0.2) is None and _close_code(laptop, 0.2) is None
        assert {r["device"]: r["open_sockets"] for r in grants.inventory()} == {
            "Pixel phone": 1, "Work laptop": 1}

        result = grants.revoke(rows["Pixel phone"]["id"])
        assert result["closed_sockets"] == 1
        assert _close_code(phone, 2.0) == 4401
        assert _close_code(laptop, 0.5) is None  # the laptop keeps watching

    assert gated.browser().get("/api/auth/me", headers=bearer(phone_at)).status_code == 401
    assert _socket_close_code(gated.browser(), "/api/ws", quote(phone_at)) == 4401
    assert gated.browser().post("/auth/native/refresh", json={"refresh_token": phone_rt}).status_code == 401

    assert gated.browser().get("/api/auth/me", headers=bearer(laptop_at)).status_code == 200
    assert _socket_close_code(gated.browser(), "/api/ws", quote(laptop_at)) is None
    renewed = gated.browser().post("/auth/native/refresh", json={"refresh_token": laptop_rt})
    assert renewed.status_code == 200
    state = {r["device"]: r["revoked"] for r in grants.inventory()}
    assert state == {"Pixel phone": True, "Work laptop": False}


def test_a_ticket_the_phone_minted_opens_nothing_after_revoke(gated, grants, monkeypatch):
    phone_at, _ = _sign_in_as(gated, monkeypatch, "Pixel phone", 0)
    minted = gated.browser().post("/api/auth/ws-ticket", headers={"Authorization": f"Bearer {phone_at}"})
    assert minted.status_code == 200
    grants.revoke(grants.inventory()[0]["id"])
    url = f"ws://hermes.lan:9120/api/ws?ticket={quote(minted.json()['ticket'])}"
    from starlette.websockets import WebSocketDisconnect
    try:
        with gated.browser().websocket_connect(url) as ws:
            code = _close_code(ws, 0.5)
    except WebSocketDisconnect as closed:
        code = closed.code
    assert code == 4401


def test_inventory_routes_are_owner_only_and_name_shared_credentials(gated, grants, monkeypatch):
    phone_at, _ = _sign_in_as(gated, monkeypatch, "Pixel phone", 0)
    remote = gated.browser()
    headers = {"Authorization": f"Bearer {phone_at}"}
    assert remote.get("/api/webapp-access/viewers", headers=headers).status_code == 403
    gid = grants.inventory()[0]["id"]
    assert remote.post(f"/api/webapp-access/viewers/{gid}/revoke", headers=headers).status_code == 403
    assert grants.inventory()[0]["revoked"] is False

    shared = SimpleNamespace(name="session-token", display_name="Session token", supports_session=True,
                             start_login=None, complete_login=None, verify_session=None,
                             refresh_session=None, revoke_session=None)
    from hermes_cli.dashboard_auth import registry
    monkeypatch.setitem(registry._providers, "session-token", shared)
    caps = {c["provider"]: c for c in grants.provider_capabilities()}
    assert caps["stub"]["individual_revocation"] is True
    assert caps["session-token"]["individual_revocation"] is False
    assert "same deployment session token" in caps["session-token"]["reason"]
