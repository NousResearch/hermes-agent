"""Plugin WebSockets behind the dashboard sign-in gate.

The sign-in gate is HTTP middleware, so it never sees an upgrade: behind it, an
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
    "from fastapi import APIRouter, WebSocket\n"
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
)
_HEADERS = {"Host": "dash.example:9119"}


@pytest.fixture(params=[None, "webapp"], ids=["dashboard", "webapp"])
def gated(request, tmp_path, monkeypatch):
    import hermes_cli.web_server as ws
    import hermes_cli.web_server_dashboard as dashboard
    from hermes_cli.dashboard_auth import ws_tickets

    api_dir = tmp_path / "signinprobe" / "dashboard"
    api_dir.mkdir(parents=True)
    (api_dir / "api.py").write_text(_API)
    fresh = FastAPI()
    fresh.add_middleware(dashboard.PluginApiWebSocketGate)
    fresh.state.bound_host, fresh.state.bound_port = "0.0.0.0", 9119
    fresh.state.auth_required = True
    fresh.state.ui_surface = request.param
    monkeypatch.setattr(ws, "app", fresh)
    monkeypatch.setattr(ws, "_dashboard_plugins_cache", [{
        "name": "signinprobe", "source": "bundled", "_dir": str(api_dir), "_api_file": "api.py"}])
    monkeypatch.delitem(sys.modules, "hermes_dashboard_plugin_signinprobe", raising=False)
    dashboard._mount_plugin_api_routes()
    ws_tickets._reset_for_tests()
    yield TestClient(fresh)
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
