"""Shared fixtures and helpers for browser plugin WebSocket ticket tests (HADESK-149)."""
from __future__ import annotations

import json
import socket
import sys
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import pytest
from starlette.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from tests.hermes_cli.test_webapp_socket_tickets import _SESSION, serve_webapp

_PLUGIN_PROTO = "hermes-plugin-v1"
_PLUGIN_TICKET_PREFIX = "hermes-plugin-ticket."

_PROBE_API = '''
from pathlib import Path

from fastapi import APIRouter, WebSocket

router = APIRouter()


@router.get("/ping")
async def ping():
    return {"pong": True}


@router.websocket("/events")
async def events(ws: WebSocket):
    with Path(__file__).with_name("ENTERED").open("a") as entered:
        entered.write("x")
    from hermes_cli.web_server_chat import _ws_auth_ok
    if not _ws_auth_ok(ws):
        await ws.close(code=1008)
        return
    await ws.accept()
    from agent.secret_scope import get_secret
    from hermes_constants import get_hermes_home
    await ws.send_json({
        "home": str(get_hermes_home()),
        "secret": get_secret("PLG_TICKET_SENTINEL"),
        "seen_protocols": ws.headers.get("sec-websocket-protocol", ""),
        "scope_subprotocols": list(ws.scope.get("subprotocols") or []),
    })
    try:
        while True:
            msg = await ws.receive_text()
            if msg == "bye":
                break
            await ws.send_json({"echo": msg})
    except Exception:
        pass
    try:
        await ws.close()
    except Exception:
        pass
'''


def _origin() -> dict[str, str]:
    """Fresh Origin header dict per call (Starlette TestClient mutates ``headers`` in place)."""
    return {"Origin": "http://localhost"}


def _plugin_protocols(ticket: str) -> list[str]:
    return [_PLUGIN_PROTO, f"{_PLUGIN_TICKET_PREFIX}{ticket}"]


def _mint_plugin(client: TestClient, plugin: str = "probe", *, profile: str | None = None,
                 headers: dict[str, str] | None = None) -> str:
    params = {"socket": "plugin", "plugin": plugin}
    if profile is not None:
        params["profile"] = profile
    response = client.post("/api/webapp/socket-ticket", params=params, headers=_SESSION if headers is None else headers)
    assert response.status_code == 200, response.text
    assert response.headers["cache-control"] == "no-store"
    body = response.json()
    assert set(body) == {"ticket", "ttl_seconds", "plugin"} and body["plugin"] == plugin and 0 < body["ttl_seconds"] <= 60
    return body["ticket"]


def _expect_refused(client: TestClient, url: str, *, codes: tuple[int, ...] = (4401,), **kwargs) -> int:
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(url, **kwargs) as ws:
            ws.receive_text()
    assert closed.value.code in codes, (closed.value.code, closed.value.reason)
    return closed.value.code


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _write_probe_plugin(bundled_root: Path, name: str) -> Path:
    dashboard = bundled_root / name / "dashboard"
    dashboard.mkdir(parents=True)
    (dashboard / "manifest.json").write_text(json.dumps({"name": name, "api": "plugin_api.py"}))
    (dashboard / "plugin_api.py").write_text(_PROBE_API)
    (dashboard / "index.js").write_text("export {}\n")
    return dashboard / "ENTERED"


@contextmanager
def plugin_webapp_context(tmp_path, monkeypatch):
    """Loopback Webapp with two bundled probe plugins (``probe`` and ``other``) and two profiles
    (launch ``default`` and secondary ``beta``), mounted via the real ``_mount_plugin_api_routes``."""
    from hermes_cli import plugins as plugins_mod
    from hermes_cli import web_server
    from hermes_cli.dashboard_auth.ws_tickets import _reset_for_tests

    _reset_for_tests()
    served = serve_webapp(tmp_path, monkeypatch)
    launch = tmp_path / ".hermes"
    beta = launch / "profiles" / "beta"
    beta.mkdir(parents=True)
    (launch / ".env").write_text("PLG_TICKET_SENTINEL=launch-secret\n", encoding="utf-8")
    (beta / ".env").write_text("PLG_TICKET_SENTINEL=beta-secret\n", encoding="utf-8")
    (beta / "config.yaml").write_text("{}", encoding="utf-8")

    bundled = tmp_path / "bundled"
    bundled.mkdir()
    probe_entered = _write_probe_plugin(bundled, "probe")
    other_entered = _write_probe_plugin(bundled, "other")
    monkeypatch.setattr(plugins_mod, "get_bundled_plugins_dir", lambda: bundled)

    routes_before = list(web_server.app.router.routes)
    cache_before = web_server._dashboard_plugins_cache
    web_server._dashboard_plugins_cache = None
    assert served.client.get("/api/plugins/probe/ping", headers=_SESSION).status_code == 200
    assert served.client.get("/api/plugins/other/ping", headers=_SESSION).status_code == 200
    try:
        yield SimpleNamespace(
            server=web_server,
            client=served.client,
            host=served.host,
            launch=launch,
            beta=beta,
            probe_entered=probe_entered,
            other_entered=other_entered,
        )
    finally:
        web_server.app.router.routes[:] = routes_before
        web_server._dashboard_plugins_cache = cache_before
        for mod_name in ("hermes_dashboard_plugin_probe", "hermes_dashboard_plugin_other"):
            sys.modules.pop(mod_name, None)
        _reset_for_tests()
