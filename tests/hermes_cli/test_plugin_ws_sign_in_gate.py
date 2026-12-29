"""Plugin WebSockets need the listener's credential, behind the sign-in gate and without it.

The auth middlewares are HTTP middleware, so they never see an upgrade: an
``/api/plugins/<name>/`` socket must still be refused without a credential before the plugin's
route runs, the same answer its HTTP routes give, whichever surface serves it.
"""
from __future__ import annotations

import sys

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

_API = (
    "from fastapi import APIRouter, WebSocket, WebSocketDisconnect\n"
    "from hermes_cli.web_server_chat import _ws_auth_ok\n"
    "router = APIRouter()\n"
    "@router.websocket('/open')\n"
    "async def open_socket(ws: WebSocket):\n"
    "    await ws.accept()\n"
    "    await ws.send_text('reached')\n"
    "    await ws.close()\n"
    "@router.websocket('/checked')\n"
    "async def checked_socket(ws: WebSocket):\n"
    "    if not _ws_auth_ok(ws):\n"
    "        await ws.close(code=1008)\n"
    "        return\n"
    "    await ws.accept()\n"
    "    await ws.send_text('reached')\n"
    "    await ws.close()\n"
    "@router.websocket('/held')\n"
    "async def held_socket(ws: WebSocket):\n"
    "    if not _ws_auth_ok(ws):\n"
    "        await ws.close(code=1008)\n"
    "        return\n"
    "    await ws.accept()\n"
    "    await ws.send_text('reached')\n"
    "    try:\n"
    "        await ws.receive_text()\n"
    "    except WebSocketDisconnect:\n"
    "        pass\n"
)
_HEADERS = {"Host": "dash.example:9119"}
_LOOPBACK = {"Host": "127.0.0.1:9119"}


def _client(surface, tmp_path, monkeypatch, *, bound_host: str, auth_required: bool):
    import hermes_cli.web_server as ws
    import hermes_cli.web_server_dashboard as dashboard

    api_dir = tmp_path / "signinprobe" / "dashboard"
    api_dir.mkdir(parents=True)
    (api_dir / "api.py").write_text(_API)
    fresh = FastAPI()
    fresh.add_middleware(dashboard.PluginApiWebSocketGate)
    fresh.state.bound_host, fresh.state.bound_port = bound_host, 9119
    fresh.state.auth_required = auth_required
    fresh.state.ui_surface = surface
    monkeypatch.setattr(ws, "app", fresh)
    monkeypatch.setattr(ws, "_dashboard_plugins_cache", [{
        "name": "signinprobe", "source": "bundled", "_dir": str(api_dir), "_api_file": "api.py"}])
    monkeypatch.delitem(sys.modules, "hermes_dashboard_plugin_signinprobe", raising=False)
    dashboard._mount_plugin_api_routes()
    return TestClient(fresh)


@pytest.fixture(params=[None, "webapp"], ids=["dashboard", "webapp"])
def gated(request, tmp_path, monkeypatch):
    from hermes_cli.dashboard_auth import ws_tickets

    client = _client(request.param, tmp_path, monkeypatch, bound_host="0.0.0.0", auth_required=True)
    ws_tickets._reset_for_tests()
    yield client
    ws_tickets._reset_for_tests()


@pytest.fixture(params=[None, "webapp"], ids=["dashboard", "webapp"])
def loopback(request, tmp_path, monkeypatch):
    """A loopback listener without the sign-in gate: the session token is the credential."""
    from hermes_cli.dashboard_auth import ws_tickets

    client = _client(request.param, tmp_path, monkeypatch, bound_host="127.0.0.1", auth_required=False)
    ws_tickets._reset_for_tests()
    yield client
    ws_tickets._reset_for_tests()


@pytest.mark.parametrize("path", ["open", "checked"])
def test_signed_out_plugin_socket_is_refused_before_the_route_runs(gated, path):
    """Without a credential no plugin socket opens, even one whose route checks nothing."""
    with pytest.raises(WebSocketDisconnect) as exc:
        with gated.websocket_connect(f"/api/plugins/signinprobe/{path}", headers=_HEADERS) as sock:
            sock.receive_text()
    assert exc.value.code == 4401


@pytest.mark.parametrize("path", ["open", "checked"])
def test_signed_in_plugin_socket_opens_once_per_ticket(gated, path):
    """A login's one-use ticket opens the socket, including a route that runs the core credential
    check again itself (the bundled kanban plugin does); the ticket opens nothing a second time."""
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket

    ticket = mint_ticket(user_id="u-TEST", provider="password")
    url = f"/api/plugins/signinprobe/{path}?ticket={ticket}"
    with gated.websocket_connect(url, headers=_HEADERS) as sock:
        assert sock.receive_text() == "reached"
    with pytest.raises(WebSocketDisconnect) as exc:
        with gated.websocket_connect(url, headers=_HEADERS) as sock:
            sock.receive_text()
    assert exc.value.code == 4401


@pytest.mark.parametrize("path", ["open", "checked"])
@pytest.mark.parametrize("query", ["", "?token=tok-TEST-wrong"], ids=["no-credential", "wrong-token"])
def test_loopback_plugin_socket_is_refused_before_the_route_runs(loopback, path, query):
    """On loopback too: a plugin's HTTP routes answer 401 without the session token, and its
    sockets are refused the same way, even one whose route checks nothing."""
    with pytest.raises(WebSocketDisconnect) as exc:
        with loopback.websocket_connect(f"/api/plugins/signinprobe/{path}{query}", headers=_LOOPBACK) as sock:
            sock.receive_text()
    assert exc.value.code == 4401


@pytest.mark.parametrize("path", ["open", "checked"])
def test_loopback_plugin_socket_opens_with_the_session_token(loopback, path):
    """The session token opens it, again and again, including a route that runs the core
    credential check itself (the bundled kanban plugin does)."""
    import hermes_cli.web_server as ws

    url = f"/api/plugins/signinprobe/{path}?token={ws._SESSION_TOKEN}"
    for _ in range(2):
        with loopback.websocket_connect(url, headers=_LOOPBACK) as sock:
            assert sock.receive_text() == "reached"


def test_loopback_plugin_socket_still_closes_at_sign_out(loopback):
    """A socket the session token opened is closed when the browser signs out, as it was while
    the route's own check admitted it."""
    import hermes_cli.web_server as ws
    from hermes_cli import web_session_sockets

    url = f"/api/plugins/signinprobe/held?token={ws._SESSION_TOKEN}"
    with loopback.websocket_connect(url, headers=_LOOPBACK) as sock:
        assert sock.receive_text() == "reached"
        assert web_session_sockets.close_all() == 1
        with pytest.raises(WebSocketDisconnect) as exc:
            sock.receive_text()
    assert exc.value.code == web_session_sockets.SIGNED_OUT_CODE


def test_loopback_webapp_ticket_is_redeemed_once_for_a_route_that_checks_again(tmp_path, monkeypatch):
    """On a loopback Webapp a one-use ticket is a credential too. The gate redeems it, the route's
    own check reads the gate's stamp instead of spending it again, and a replay never reaches the
    route."""
    from hermes_cli.dashboard_auth import ws_tickets

    client = _client("webapp", tmp_path, monkeypatch, bound_host="127.0.0.1", auth_required=False)
    ws_tickets._reset_for_tests()
    url = f"/api/plugins/signinprobe/checked?ticket={ws_tickets.mint_ticket(user_id='u-TEST', provider='password')}"
    with client.websocket_connect(url, headers=_LOOPBACK) as sock:
        assert sock.receive_text() == "reached"
    with pytest.raises(WebSocketDisconnect) as exc:
        with client.websocket_connect(url, headers=_LOOPBACK) as sock:
            sock.receive_text()
    ws_tickets._reset_for_tests()
    assert exc.value.code == 4401
