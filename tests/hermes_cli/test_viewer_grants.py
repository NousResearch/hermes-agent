"""Two devices signed in to one gated Webapp listener; revoking one leaves the other watching.

A phone and a laptop each complete their own native sign-in and open ``/api/ws`` on the real app.
Revoking the phone's grant closes only the phone's socket (4401) and refuses its tokens everywhere
(bearer, ``?token=``, ``/auth/native/refresh``); the laptop's socket stays open and its tokens keep
working. The owner-only route refuses a remote viewer, and the shared deployment token is reported as
not individually revocable.
"""
import contextlib
import time
from types import SimpleNamespace
from urllib.parse import quote

import pytest

from tests.hermes_cli.test_webapp_gated_sign_out import (
    _native_app_sign_in, _sign_in_with_password, _socket_close_code, _tokens, gated as gated_app)
from tests.hermes_cli.test_webapp_sign_out_sockets import _close_code
from tests.hermes_cli import test_webapp_relay_proxy as _relay_proxy


gated = gated_app
live_other = _relay_proxy.live_other  # the fixture, over the gated webapp below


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
    rows = {r["device"]: r for r in grants.inventory(gated.server.app)}
    assert set(rows) == {"Pixel phone", "Work laptop"}
    assert rows["Pixel phone"]["provider"] == "stub" and rows["Pixel phone"]["kind"] == "native-app"
    assert rows["Pixel phone"]["last_contact"] >= rows["Pixel phone"]["created_at"] > 0
    assert "token" not in str(rows).lower().replace("open_sockets", "")

    laptop_client, phone_client = gated.browser(), gated.browser()
    with laptop_client.websocket_connect(f"ws://hermes.lan:9120/api/ws?token={quote(laptop_at)}") as laptop, \
            phone_client.websocket_connect(f"ws://hermes.lan:9120/api/ws?token={quote(phone_at)}") as phone:
        assert _close_code(phone, 0.2) is None and _close_code(laptop, 0.2) is None
        assert {r["device"]: r["open_sockets"] for r in grants.inventory(gated.server.app)} == {
            "Pixel phone": 1, "Work laptop": 1}

        result = grants.revoke(gated.server.app, rows["Pixel phone"]["id"])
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
    state = {r["device"]: r["revoked"] for r in grants.inventory(gated.server.app)}
    assert state == {"Pixel phone": True, "Work laptop": False}


def test_a_ticket_the_phone_minted_opens_nothing_after_revoke(gated, grants, monkeypatch):
    phone_at, _ = _sign_in_as(gated, monkeypatch, "Pixel phone", 0)
    minted = gated.browser().post("/api/auth/ws-ticket", headers={"Authorization": f"Bearer {phone_at}"})
    assert minted.status_code == 200
    grants.revoke(gated.server.app, grants.inventory(gated.server.app)[0]["id"])
    _assert_ticket_revoked(gated, minted)


def _assert_ticket_revoked(gated, minted):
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
    gid = grants.inventory(gated.server.app)[0]["id"]
    assert remote.post(f"/api/webapp-access/viewers/{gid}/revoke", headers=headers).status_code == 403
    assert grants.inventory(gated.server.app)[0]["revoked"] is False

    shared = SimpleNamespace(name="session-token", display_name="Session token", supports_session=True,
                             start_login=None, complete_login=None, verify_session=None,
                             refresh_session=None, revoke_session=None)
    from hermes_cli.dashboard_auth import registry
    monkeypatch.setitem(registry._providers, "session-token", shared)
    caps = {c["provider"]: c for c in grants.provider_capabilities()}
    assert caps["stub"]["individual_revocation"] is True
    assert caps["session-token"]["individual_revocation"] is False
    assert "same deployment session token" in caps["session-token"]["reason"]


def _restart(gated):
    """What a new process keeps: only the files in the home."""
    from hermes_cli import webapp_sign_in
    from hermes_cli.dashboard_auth import viewer_grants
    viewer_grants._reset_for_tests()
    webapp_sign_in._reset_for_tests()


def test_a_revoked_phone_stays_out_after_a_restart_and_the_laptop_stays_in(gated, grants, monkeypatch):
    import os
    app = gated.server.app
    phone_at, phone_rt = _sign_in_as(gated, monkeypatch, "Pixel phone", 0)
    laptop_at, laptop_rt = _sign_in_as(gated, monkeypatch, "Work laptop", 7)
    phone = next(r["id"] for r in grants.inventory(app) if r["device"] == "Pixel phone")
    grants.revoke(app, phone)

    store = app.state.webapp_home / grants.STORE_PATH
    assert os.stat(store).st_mode & 0o777 == 0o600
    on_disk = store.read_text(encoding="utf-8")
    assert not any(t in on_disk for t in (phone_at, phone_rt, laptop_at, laptop_rt))

    _restart(gated)
    state = {r["device"]: r["revoked"] for r in grants.inventory(app)}
    assert state == {"Pixel phone": True, "Work laptop": False}
    assert gated.browser().get("/api/auth/me", headers=bearer(phone_at)).status_code == 401
    assert _socket_close_code(gated.browser(), "/api/ws", quote(phone_at)) == 4401
    assert gated.browser().post("/auth/native/refresh", json={"refresh_token": phone_rt}).status_code == 401

    assert gated.browser().get("/api/auth/me", headers=bearer(laptop_at)).status_code == 200
    assert _socket_close_code(gated.browser(), "/api/ws", quote(laptop_at)) is None
    renewed = gated.browser().post("/auth/native/refresh", json={"refresh_token": laptop_rt})
    assert renewed.status_code == 200
    # The laptop's rotated tokens stay its grant after the restart, so revoking it now still bites.
    _restart(gated)
    laptop = next(r["id"] for r in grants.inventory(app) if r["device"] == "Work laptop")
    grants.revoke(app, laptop)
    _restart(gated)
    new_at = renewed.json()["access_token"]
    assert gated.browser().get("/api/auth/me", headers=bearer(new_at)).status_code == 401


def test_a_password_login_revoked_after_a_restart_stays_out_respelled(gated, grants, monkeypatch):
    """Revoked after a restart, the password provider was never told (the refresh token lived in
    the old process only), yet a re-encoded copy of its cookie opens nothing: the grant names the
    provider's login, not just the token's spelling. Another browser's login keeps working."""
    app = gated.server.app
    revoked_browser, other_browser = gated.browser(), gated.browser()
    for client, device in ((revoked_browser, "Kiosk"), (other_browser, "Desk")):
        client.headers["X-Hermes-Device-Name"] = device
        _sign_in_with_password(client)
    assert revoked_browser.get("/api/auth/me").status_code == 200
    _restart(gated)
    grants.revoke(app, next(r["id"] for r in grants.inventory(app) if r["device"] == "Kiosk"))
    _restart(gated)

    access, refresh = _tokens(revoked_browser)
    # The provider's lenient decode reads a stray "." away: the same login, a different spelling.
    respelled = {"hermes_session_at": access[:8] + "." + access[8:],
                 "hermes_session_rt": refresh[:8] + "." + refresh[8:]}
    for name in list(revoked_browser.cookies.keys()):
        for bare, value in respelled.items():
            if name.startswith(bare):
                revoked_browser.cookies.set(name, value, domain="hermes.lan")
    assert revoked_browser.get("/api/auth/me").status_code == 401
    assert other_browser.get("/api/auth/me").status_code == 200

def test_revoking_a_browser_closes_every_socket_its_tickets_opened(gated, grants):
    """A browser login dials the host terminal, ``/api/ws`` and the audio streams with tickets from
    ``/api/webapp/socket-ticket``: revoking that browser closes those sockets and refuses a ticket it
    minted before the revoke, while another browser's terminal and gateway socket stay open."""
    from starlette.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from tests.hermes_cli.test_web_host_terminal_persistence import metadata
    from tests.hermes_cli.test_webapp_gated_sign_out import WEBAPP, _sign_in_with_password

    app, url = gated.server.app, "ws://hermes.lan:9120"
    kiosk, desk = gated.browser(), gated.browser()
    for client, device in ((kiosk, "Kiosk"), (desk, "Desk")):
        client.headers["X-Hermes-Device-Name"] = device
        _sign_in_with_password(client)
    tickets = {(name, socket): client.post(f"/api/webapp/socket-ticket?socket={socket}").json()["ticket"]
               for name, client in (("kiosk", kiosk), ("desk", desk))
               for socket in ("host-terminal", "gateway", "speak-stream")}
    with TestClient(gated.host, base_url=WEBAPP) as shells, \
            shells.websocket_connect(f"{url}/api/host-terminal?ticket={tickets['kiosk', 'host-terminal']}") as k_shell, \
            shells.websocket_connect(f"{url}/api/host-terminal?ticket={tickets['desk', 'host-terminal']}") as d_shell, \
            kiosk.websocket_connect(f"{url}/api/ws?ticket={tickets['kiosk', 'gateway']}") as k_ws, \
            desk.websocket_connect(f"{url}/api/ws?ticket={tickets['desk', 'gateway']}") as d_ws:
        metadata(k_shell)
        metadata(d_shell)
        kiosk_id = next(r["id"] for r in grants.inventory(app) if r["device"] == "Kiosk")
        assert grants.revoke(app, kiosk_id)["closed_sockets"] == 2
        assert (_close_code(k_shell, 2.0), _close_code(k_ws, 2.0)) == (4401, 4401)
        assert (_close_code(d_shell, 0.5), _close_code(d_ws, 0.5)) == (None, None)

    def dial(ticket):
        try:
            with gated.browser().websocket_connect(f"{url}/api/audio/speak-stream?ticket={ticket}") as ws:
                return _close_code(ws, 0.5)
        except WebSocketDisconnect as closed:
            return closed.code
    assert dial(tickets["kiosk", "speak-stream"]) == 4401
    assert dial(tickets["desk", "speak-stream"]) is None


def test_a_refresh_in_flight_when_its_device_is_revoked_hands_out_nothing(gated, grants, monkeypatch):
    """The revoke lands while the provider is rotating the phone's tokens: the refresh answers 401 and
    the pair it produced is refused, so the phone cannot outlive its revoke; the laptop renews."""
    from hermes_cli.dashboard_auth import registry

    app = gated.server.app
    phone_at, phone_rt = _sign_in_as(gated, monkeypatch, "Pixel phone", 0)
    _laptop_at, laptop_rt = _sign_in_as(gated, monkeypatch, "Work laptop", 7)
    phone = next(r["id"] for r in grants.inventory(app) if r["device"] == "Pixel phone")
    stub = registry._providers["stub"]
    stub = getattr(stub, "provider", stub)
    issued = []
    real_refresh = stub.refresh_session

    def refresh_then_revoke(**kwargs):
        session = real_refresh(**kwargs)
        if kwargs.get("refresh_token") == phone_rt:
            issued.append(session)
            grants.revoke(app, phone)  # the owner clicks Revoke while the IdP answers
        return session
    monkeypatch.setattr(stub, "refresh_session", refresh_then_revoke)
    import tests.hermes_cli.conftest_dashboard_auth as stub_idp
    real = time.time
    # The stub IdP's tokens are a function of its clock: keep the phone's new pair distinct, as a real one is.
    monkeypatch.setattr(stub_idp, "time", SimpleNamespace(time=lambda: real() + 20))

    assert gated.browser().post("/auth/native/refresh", json={"refresh_token": phone_rt}).status_code == 401
    assert issued and issued[0].access_token != phone_at
    assert gated.browser().get("/api/auth/me", headers=bearer(issued[0].access_token)).status_code == 401
    assert _socket_close_code(gated.browser(), "/api/ws", quote(issued[0].access_token)) == 4401
    assert gated.browser().post("/auth/native/refresh", json={"refresh_token": laptop_rt}).status_code == 200


def _kiosk_and_desk(gated):
    from tests.hermes_cli.test_webapp_gated_sign_out import _sign_in_with_password

    kiosk, desk = gated.browser(), gated.browser()
    for client, device in ((kiosk, "Kiosk"), (desk, "Desk")):
        client.headers["X-Hermes-Device-Name"] = device
        _sign_in_with_password(client)
    return kiosk, desk


def _dial_code(client, url, **kwargs):
    """The code *url* closed with on dialing, or None while it stays open."""
    from starlette.websockets import WebSocketDisconnect

    try:
        with client.websocket_connect(url, **kwargs) as ws:
            return _close_code(ws, 0.5)
    except WebSocketDisconnect as closed:
        return closed.code


def test_revoking_a_browser_closes_its_plugin_socket_and_refuses_its_plugin_ticket(
        gated, grants, monkeypatch, tmp_path):
    """A browser's plugin socket (``PluginApiWebSocketGate``, a ``hermes-plugin-ticket.`` ticket)
    closes with 4401 when that browser is revoked, and a plugin ticket it minted before the revoke
    is refused before the plugin's own code runs; another browser's plugin socket and tickets keep
    working."""
    import sys

    from hermes_cli import plugins as plugins_mod
    from hermes_cli import web_server
    from tests.hermes_cli.conftest_plugin_ws_tickets import _plugin_protocols, _write_probe_plugin
    from tests.hermes_cli.test_webapp_gated_sign_out import WEBAPP

    bundled = tmp_path / "bundled"
    bundled.mkdir()
    entered = _write_probe_plugin(bundled, "probe")
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: bundled)
    monkeypatch.setattr(web_server, "_dashboard_plugins_cache", None)
    routes = list(web_server.app.router.routes)
    app, url, origin = gated.server.app, "ws://hermes.lan:9120/api/plugins/probe/events", {"Origin": WEBAPP}
    try:
        kiosk, desk = _kiosk_and_desk(gated)
        assert kiosk.get("/api/plugins/probe/ping").status_code == 200

        def mint(client):
            minted = client.post("/api/webapp/socket-ticket", params={"socket": "plugin", "plugin": "probe"})
            assert minted.status_code == 200, minted.text
            return minted.json()["ticket"]
        k_live, k_unused, d_live = mint(kiosk), mint(kiosk), mint(desk)
        with kiosk.websocket_connect(url, headers=dict(origin), subprotocols=_plugin_protocols(k_live)) as k_ws, \
                desk.websocket_connect(url, headers=dict(origin), subprotocols=_plugin_protocols(d_live)) as d_ws:
            k_ws.receive_json()
            d_ws.receive_json()
            kiosk_id = next(r["id"] for r in grants.inventory(app) if r["device"] == "Kiosk")
            assert grants.revoke(app, kiosk_id)["closed_sockets"] == 1
            assert _close_code(k_ws, 2.0) == 4401
            d_ws.send_text("still here")
            assert d_ws.receive_json() == {"echo": "still here"}
        runs = entered.read_text(encoding="utf-8")
        assert _dial_code(gated.browser(), url, headers=dict(origin),
                          subprotocols=_plugin_protocols(k_unused)) == 4401
        assert entered.read_text(encoding="utf-8") == runs  # refused at the gate: the plugin never saw it
        assert _dial_code(desk, url, headers=dict(origin), subprotocols=_plugin_protocols(mint(desk))) is None
    finally:
        web_server.app.router.routes[:] = routes
        sys.modules.pop("hermes_dashboard_plugin_probe", None)


@pytest.fixture
def webapp(gated):
    """``live_other`` relays from the gated Webapp: browsers there sign in, one device at a time."""
    return gated


def test_revoking_a_browser_closes_its_relayed_socket_and_refuses_its_relay_ticket(live_other, grants):
    """A browser's socket through ``/api/relay/<connection>/`` to a saved gateway (a real one on a
    loopback port) closes with 4401 when that browser is revoked, and a relay ticket it minted before
    the revoke is refused without dialing the saved gateway; another browser's relayed socket keeps
    carrying frames."""
    import json

    from tests.hermes_cli.test_webapp_gated_sign_out import WEBAPP

    gated, connection_id, seen, _stop = live_other
    app = gated.server.app
    kiosk, desk = _kiosk_and_desk(gated)

    def url(client):
        minted = client.post("/api/webapp/socket-ticket?socket=relay")
        assert minted.status_code == 200, minted.text
        return (f"ws://hermes.lan:9120/api/relay/{connection_id}/api/audio/speak-stream"
                f"?relay_ticket={minted.json()['ticket']}")
    k_live, k_unused, d_live = url(kiosk), url(kiosk), url(desk)
    with kiosk.websocket_connect(k_live, headers={"Origin": WEBAPP}) as k_ws, \
            desk.websocket_connect(d_live, headers={"Origin": WEBAPP}) as d_ws:
        for ws in (k_ws, d_ws):
            ws.send_text(json.dumps({"hello": 1}))
            assert json.loads(ws.receive_text()) == {"echo": {"hello": 1}}
        kiosk_id = next(r["id"] for r in grants.inventory(app) if r["device"] == "Kiosk")
        assert grants.revoke(app, kiosk_id)["closed_sockets"] == 1
        assert _close_code(k_ws, 2.0) == 4401
        assert _close_code(d_ws, 0.5) is None
    # Dialed on a real listener: the in-process client stops the handler at its refusal, a server
    # does not, so only a real one shows whether the revoked ticket went on to dial the saved gateway.
    with _listening(app) as port:
        dials = len(seen["dials"])
        assert _real_dial(port, k_unused) == 403
        with _real_dial(port, url(desk)) as d_ws:
            d_ws.send(json.dumps({"hello": 2}))
            assert json.loads(d_ws.recv(timeout=5)) == {"echo": {"hello": 2}}
    # The desk's dial is the only one since: the revoked ticket never reached the saved gateway.
    assert len(seen["dials"]) == dials + 1


@contextlib.contextmanager
def _listening(app):
    """*app* on a real loopback port for the duration."""
    import threading

    import uvicorn

    from tests.loopback_ports import listen_port
    from tests.waiting import wait_until

    port = listen_port()
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, lifespan="off",
                                           log_level="warning", ws="websockets"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    wait_until(lambda: server.started or not thread.is_alive(), timeout=15, what="the Webapp listening")
    try:
        yield port
    finally:
        server.should_exit = True
        thread.join(10)


def _real_dial(port, url):
    """Dial *url* (named on the Webapp's own host) over the loopback *port*: the open connection, or
    the HTTP status a refused handshake answered."""
    import socket

    from websockets.exceptions import InvalidStatus
    from websockets.sync.client import connect
    from websockets.typing import Origin

    from tests.hermes_cli.test_webapp_gated_sign_out import WEBAPP

    try:
        return connect(url, sock=socket.create_connection(("127.0.0.1", port)), origin=Origin(WEBAPP),
                       open_timeout=10)
    except InvalidStatus as refused:
        return refused.response.status_code


_REVOKE_ELSEWHERE = """
import sys
from types import SimpleNamespace
from pathlib import Path
from hermes_cli.dashboard_auth import viewer_grants
app = SimpleNamespace(state=SimpleNamespace(webapp_home=Path(sys.argv[1])))
gid = next(r["id"] for r in viewer_grants.inventory(app) if r["device"] == sys.argv[2])
print(viewer_grants.revoke(app, gid))
"""


def _revoke_in_another_process(home, device):
    """Revoke *device* the way a dashboard beside the gateway does: its own process, same home."""
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, "-c", _REVOKE_ELSEWHERE, str(home), device], cwd=root,
                          capture_output=True, text=True, encoding="utf-8", timeout=60,
                          stdin=subprocess.DEVNULL, check=False)
    assert done.returncode == 0, done.stderr
    assert "'closed_sockets': 0" in done.stdout  # that process held none of these sockets


def _wait_for(predicate, seconds=5.0):
    deadline = time.monotonic() + seconds
    while not predicate():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def test_a_revoke_written_by_another_process_closes_this_ones_socket_with_no_request(
        gated, grants, monkeypatch):
    monkeypatch.setattr(grants, "_REVOKE_POLL_INTERVAL", 0.2, raising=False)
    phone_at, _ = _sign_in_as(gated, monkeypatch, "Pixel phone", 0)
    laptop_at, _ = _sign_in_as(gated, monkeypatch, "Work laptop", 7)
    with gated.browser().websocket_connect(f"ws://hermes.lan:9120/api/ws?token={quote(laptop_at)}") as laptop, \
            gated.browser().websocket_connect(f"ws://hermes.lan:9120/api/ws?token={quote(phone_at)}") as phone:
        assert _close_code(phone, 0.2) is None
        _revoke_in_another_process(gated.server.app.state.webapp_home, "Pixel phone")
        # No request reaches this process: the poller alone sees the file change.
        assert _close_code(phone, 5.0) == 4401
        assert _close_code(laptop, 0.5) is None
        assert grants._poller is not None and grants._poller.is_alive()  # the laptop is still watched
    # Every socket ended: the poller exits and holds no socket or event loop.
    assert _wait_for(lambda: grants._poller is None)
    with grants._lock:
        held = [s for st in grants._stores.values() for g in st.grants.values() for s in g.sockets.values()]
    assert held == []


def test_the_poller_drops_sockets_whose_loop_closed_and_exits(grants, tmp_path, monkeypatch):
    import asyncio
    import threading
    from types import SimpleNamespace as NS
    monkeypatch.setattr(grants, "_REVOKE_POLL_INTERVAL", 0.2)
    app = NS(state=NS(webapp_home=tmp_path))
    session = NS(provider="stub", access_token="at-1", refresh_token="rt-1", email="a@b", display_name="",
                 user_id="u")
    gid = grants.issue(NS(scope={"app": app}, headers={}, client=None), session, kind="browser")
    from hermes_cli.web_session_sockets import _TrackedPluginSocket
    ws = _TrackedPluginSocket(send=None, scope={"app": app})  # a plugin socket's tracked handle
    loop = asyncio.new_event_loop()
    try:
        async def opened():
            grants.track_socket(ws, gid)
        loop.run_until_complete(opened())
        poller = grants._poller
        assert poller is not None and poller.is_alive()
    finally:
        loop.close()  # the server's loop went away with the socket still referenced
    assert _wait_for(lambda: grants._poller is None)
    poller.join(timeout=2.0)
    assert not poller.is_alive()
    assert grants._stores[tmp_path].grants[gid].sockets == {}
    assert not [t for t in threading.enumerate() if t.name == "viewer-grants-revocations"]
