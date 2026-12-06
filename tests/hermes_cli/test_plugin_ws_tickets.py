"""Ticket-authenticated browser plugin WebSockets (HADESK-149).

In the browser Webapp, plugin WebSockets (such as Kanban's ``/api/plugins/kanban/events``)
authenticate with a single-use, short-lived ticket minted from
``POST /api/webapp/socket-ticket?socket=plugin&plugin=<id>[&profile=<name>]`` and carried in
``Sec-WebSocket-Protocol: hermes-plugin-v1, hermes-plugin-ticket.<ticket>`` — never in a URL
query parameter. ``PluginApiWebSocketGate`` validates Origin, redeems the ticket once, enforces
plugin + profile scope, binds the profile scope before consent checks or plugin code run, strips
the secret subprotocol before plugin code sees it, tracks the socket for Webapp sign-out, and
negotiates ``hermes-plugin-v1`` on ``websocket.accept`` even when a plugin calls bare
``await ws.accept()``.
"""
from __future__ import annotations

import asyncio
import json
import socket
import threading
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.testclient import TestClient
from starlette.websockets import WebSocket, WebSocketDisconnect

from tests.hermes_cli.test_webapp_socket_tickets import _SESSION, _TOKEN, serve_webapp
from tests.waiting import wait_until

def _origin() -> dict[str, str]:
    """Fresh Origin header dict per call (Starlette TestClient mutates ``headers`` in place)."""
    return {"Origin": "http://localhost"}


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


def _write_probe_plugin(bundled_root: Path, name: str) -> Path:
    dashboard = bundled_root / name / "dashboard"
    dashboard.mkdir(parents=True)
    (dashboard / "manifest.json").write_text(json.dumps({"name": name, "api": "plugin_api.py"}))
    (dashboard / "plugin_api.py").write_text(_PROBE_API)
    (dashboard / "index.js").write_text("export {}\n")
    return dashboard / "ENTERED"


@pytest.fixture
def plugin_webapp(tmp_path, monkeypatch):
    """Loopback Webapp with two bundled probe plugins (``probe`` and ``other``) and two profiles
    (launch ``default`` and secondary ``beta``), mounted via the real ``_mount_plugin_api_routes``."""
    from hermes_cli import plugins as plugins_mod
    from hermes_cli import web_server, web_server_dashboard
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
            import sys
            sys.modules.pop(mod_name, None)
        _reset_for_tests()


def test_single_use_plugin_ticket_connects_via_subprotocol_and_strips_secret(plugin_webapp):
    client = plugin_webapp.client
    assert client.post("/api/webapp/socket-ticket", params={"socket": "plugin", "plugin": "probe"}).status_code == 401

    ticket = _mint_plugin(client, "probe")
    with client.websocket_connect(
        "ws://localhost/api/plugins/probe/events",
        headers=_origin(),
        subprotocols=_plugin_protocols(ticket),
    ) as ws:
        assert ws.accepted_subprotocol == _PLUGIN_PROTO
        info = ws.receive_json()
        assert Path(info["home"]).resolve() == plugin_webapp.launch.resolve()
        assert info["secret"] == "launch-secret"
        assert ticket not in info["seen_protocols"]
        assert all(ticket not in proto for proto in info["scope_subprotocols"])
        ws.send_text("ping")
        assert ws.receive_json() == {"echo": "ping"}
        ws.send_text("bye")

    # Replay must be rejected.
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events",
        headers=_origin(),
        subprotocols=_plugin_protocols(ticket),
    )


def test_expired_plugin_ticket_is_rejected(plugin_webapp, monkeypatch):
    from hermes_cli.dashboard_auth import ws_tickets

    now = [1_700_000_000.0]
    monkeypatch.setattr(ws_tickets.time, "time", lambda: now[0])
    ticket = _mint_plugin(plugin_webapp.client, "probe")
    now[0] += ws_tickets.TTL_SECONDS + 1

    _expect_refused(
        plugin_webapp.client,
        "ws://localhost/api/plugins/probe/events",
        headers=_origin(),
        subprotocols=_plugin_protocols(ticket),
    )


def test_url_token_and_query_ticket_are_rejected_on_webapp_plugin_ws(plugin_webapp):
    client = plugin_webapp.client
    ticket = _mint_plugin(client, "probe")

    # Browser-origin URL session token must be refused on the Webapp surface.
    _expect_refused(client, f"ws://localhost/api/plugins/probe/events?token={_TOKEN}", headers=_origin())

    # A plugin ticket carried in ?ticket= (query string) instead of subprotocol must be refused,
    # with or without a browser Origin.
    _expect_refused(client, f"ws://localhost/api/plugins/probe/events?ticket={ticket}", headers=_origin())
    _expect_refused(client, f"ws://localhost/api/plugins/probe/events?ticket={ticket}")

    # A gateway subprotocol ticket must be refused even without a browser Origin.
    gw = client.post("/api/webapp/socket-ticket", params={"socket": "gateway"}, headers=_SESSION).json()["ticket"]
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events",
        subprotocols=["hermes-gateway-v1", f"hermes-gateway-ticket.{gw}"],
    )

    # Smuggling ?token=, ?ticket=, or ?relay_ticket= alongside a valid subprotocol ticket must also be refused.
    fresh = _mint_plugin(client, "probe")
    _expect_refused(
        client,
        f"ws://localhost/api/plugins/probe/events?token={_TOKEN}",
        headers=_origin(),
        subprotocols=_plugin_protocols(fresh),
    )
    fresh2 = _mint_plugin(client, "probe")
    _expect_refused(
        client,
        f"ws://localhost/api/plugins/probe/events?ticket={fresh2}",
        headers=_origin(),
        subprotocols=_plugin_protocols(fresh2),
    )
    fresh3 = _mint_plugin(client, "probe")
    _expect_refused(
        client,
        f"ws://localhost/api/plugins/probe/events?relay_ticket={fresh3}",
        headers=_origin(),
        subprotocols=_plugin_protocols(fresh3),
    )


def test_electron_token_mode_plugin_ws_still_opens_on_webapp(plugin_webapp, monkeypatch):
    """Non-browser token-mode clients (packaged Electron with ``Origin: file://`` or absent Origin)
    dialing a Webapp gateway with ``?token=`` keep live plugin streams in both loopback and gated
    modes, while browser-origin ``?token=`` and browser-login tokens remain rejected."""
    import time
    from hermes_cli.dashboard_auth import clear_providers, register_provider
    from hermes_cli.dashboard_auth.ws_tickets import _reset_for_tests
    from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider, _sign
    from tests.hermes_cli.test_dashboard_auth_ws_auth import _logged_in

    client = plugin_webapp.client
    # Loopback Webapp: packaged Electron (file://) and non-Origin token-mode clients still open.
    for hdrs in ({"Origin": "file://"}, {}):
        with client.websocket_connect(f"ws://localhost/api/plugins/probe/events?token={_TOKEN}", headers=hdrs) as ws:
            info = ws.receive_json()
            assert info["secret"] == "launch-secret"
            ws.send_text("bye")

    # Gated Webapp: real deployment session token works from packaged Electron (file://) and
    # non-Origin clients; browser-origin ?token= and browser-login tokens remain refused.
    deployment_token = _sign({
        "sub": "deploy-1", "email": "deploy@example.test", "name": "Deploy", "org_id": "org-1",
        "exp": int(time.time()) + 3600,
    })

    class _DeploymentTokenProvider(StubAuthProvider):
        name = "session-token"

        def matches_token(self, token: str) -> bool:
            return token == deployment_token

    server = plugin_webapp.server
    _reset_for_tests()
    clear_providers()
    register_provider(StubAuthProvider())
    register_provider(_DeploymentTokenProvider())
    monkeypatch.setattr(server.app.state, "bound_host", "fly-app.fly.dev")
    monkeypatch.setattr(server.app.state, "bound_port", 443, raising=False)
    monkeypatch.setattr(server.app.state, "auth_required", True)
    try:
        gated = TestClient(server.app, base_url="https://fly-app.fly.dev")
        # Deployment token succeeds from packaged Electron (file://) and non-Origin clients.
        for hdrs in ({"Origin": "file://"}, {}):
            with gated.websocket_connect(
                f"wss://fly-app.fly.dev/api/plugins/probe/events?token={deployment_token}",
                headers=hdrs,
            ) as ws:
                info = ws.receive_json()
                assert info["secret"] == "launch-secret"
                ws.send_text("bye")

        # Browser-origin ?token= is still rejected at PluginApiWebSocketGate on Webapp.
        _expect_refused(
            gated,
            f"wss://fly-app.fly.dev/api/plugins/probe/events?token={deployment_token}",
            headers={"Origin": "https://fly-app.fly.dev"},
        )

        # A browser-login access token (not given to a native app) is rejected even with Origin: file://.
        browser_client = TestClient(server.app, base_url="https://fly-app.fly.dev")
        _logged_in(browser_client)
        browser_at = next(
            v for k, v in browser_client.cookies.items() if "hermes_session_at" in k
        )
        _expect_refused(
            gated,
            f"wss://fly-app.fly.dev/api/plugins/probe/events?token={browser_at}",
            codes=(1008, 4401),
            headers={"Origin": "file://"},
        )
    finally:
        clear_providers()
        _reset_for_tests()


def test_missing_or_foreign_origin_and_bad_subprotocol_are_rejected(plugin_webapp):
    client = plugin_webapp.client
    ticket = _mint_plugin(client, "probe")

    # Missing Origin header must be rejected on browser plugin tickets.
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events",
        codes=(4403,),
        subprotocols=_plugin_protocols(ticket),
    )

    # Foreign Origin must be rejected.
    t2 = _mint_plugin(client, "probe")
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events",
        codes=(4403,),
        headers={"Origin": "http://evil.example"},
        subprotocols=_plugin_protocols(t2),
    )

    # Another local port must be rejected.
    t3 = _mint_plugin(client, "probe")
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events",
        codes=(4403,),
        headers={"Origin": "http://localhost:3999"},
        subprotocols=_plugin_protocols(t3),
    )

    # Malformed subprotocols (missing base protocol, empty ticket, duplicate ticket) must be rejected.
    t4 = _mint_plugin(client, "probe")
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events",
        headers=_origin(),
        subprotocols=[f"{_PLUGIN_TICKET_PREFIX}{t4}"],
    )
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events",
        headers=_origin(),
        subprotocols=[_PLUGIN_PROTO, _PLUGIN_TICKET_PREFIX],
    )
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events",
        headers=_origin(),
        subprotocols=[_PLUGIN_PROTO, f"{_PLUGIN_TICKET_PREFIX}{t4}", f"{_PLUGIN_TICKET_PREFIX}{t4}"],
    )


def test_cross_endpoint_and_cross_plugin_scope_isolation(plugin_webapp):
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket

    client, host = plugin_webapp.client, plugin_webapp.host

    # 1. A plugin ticket for 'probe' cannot open 'other'.
    probe_ticket = _mint_plugin(client, "probe")
    _expect_refused(
        client,
        "ws://localhost/api/plugins/other/events",
        headers=_origin(),
        subprotocols=_plugin_protocols(probe_ticket),
    )

    # 2. A plugin ticket cannot open /api/ws, /api/host-terminal, voice streams, or /api/events.
    for path, subprotocols in (
        ("/api/ws?native_dial=browser", ["hermes-gateway-v1", f"hermes-gateway-ticket.{_mint_plugin(client, 'probe')}"]),
        ("/api/ws?native_dial=browser", _plugin_protocols(_mint_plugin(client, "probe"))),
        (f"/api/ws?ticket={_mint_plugin(client, 'probe')}", None),
        (f"/api/audio/speak-stream?ticket={_mint_plugin(client, 'probe')}", None),
        (f"/api/audio/transcribe-stream?ticket={_mint_plugin(client, 'probe')}", None),
        (f"/api/events?channel=c1&ticket={_mint_plugin(client, 'probe')}", None),
    ):
        if subprotocols is None:
            _expect_refused(client, f"ws://localhost{path}", headers=_origin())
        else:
            _expect_refused(client, f"ws://localhost{path}", headers=_origin(), subprotocols=subprotocols)

    with TestClient(host) as shells:
        _expect_refused(shells, f"ws://localhost/api/host-terminal?ticket={_mint_plugin(client, 'probe')}", headers=_origin())
        _expect_refused(
            shells,
            "ws://localhost/api/host-terminal",
            headers=_origin(),
            subprotocols=_plugin_protocols(_mint_plugin(client, "probe")),
        )

    # 3. Other sockets' tickets (gateway, host-terminal, speak-stream, relay, unnamed, display) cannot open a plugin WS.
    for other_socket in ("gateway", "host-terminal", "speak-stream", "transcribe-stream", "relay"):
        other_ticket = client.post(
            "/api/webapp/socket-ticket", params={"socket": other_socket}, headers=_SESSION
        ).json()["ticket"]
        _expect_refused(
            client,
            "ws://localhost/api/plugins/probe/events",
            headers=_origin(),
            subprotocols=_plugin_protocols(other_ticket),
        )
    # Gateway subprotocol on plugin WS must be refused.
    gw_ticket = client.post("/api/webapp/socket-ticket", params={"socket": "gateway"}, headers=_SESSION).json()["ticket"]
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events",
        headers=_origin(),
        subprotocols=["hermes-gateway-v1", f"hermes-gateway-ticket.{gw_ticket}"],
    )
    # Unnamed ticket and bot-desktop display ticket must be refused.
    unnamed = mint_ticket(user_id="native", provider="stub")
    display = mint_ticket(user_id="bot", provider="bot-desktop", extra={"hermes_home": str(plugin_webapp.launch)})
    for bad in (unnamed, display):
        _expect_refused(
            client,
            "ws://localhost/api/plugins/probe/events",
            headers=_origin(),
            subprotocols=_plugin_protocols(bad),
        )


def test_invalid_plugin_id_and_other_surfaces_refuse_mint(plugin_webapp, monkeypatch):
    client, server = plugin_webapp.client, plugin_webapp.server
    for bad_params in (
        {"socket": "plugin"},
        {"socket": "plugin", "plugin": ""},
        {"socket": "plugin", "plugin": "../ws"},
        {"socket": "plugin", "plugin": "a/b"},
        {"socket": "plugin", "plugin": ".."},
        {"socket": "gateway", "plugin": "probe"},
        {"socket": "relay", "connection_id": "remote-1"},
    ):
        assert client.post("/api/webapp/socket-ticket", params=bad_params, headers=_SESSION).status_code == 400, bad_params

    assert client.post(
        "/api/webapp/socket-ticket",
        params={"socket": "plugin", "plugin": "probe", "profile": "missing"},
        headers=_SESSION,
    ).status_code == 404

    for surface in ("dashboard", "serve"):
        monkeypatch.setattr(server.app.state, "ui_surface", surface)
        assert client.post(
            "/api/webapp/socket-ticket",
            params={"socket": "plugin", "plugin": "probe"},
            headers=_SESSION,
        ).status_code == 404


def test_profile_scope_and_consent_are_bound_to_the_plugin_ticket(plugin_webapp):
    client = plugin_webapp.client

    # Ticket minted for beta binds beta's home and secrets even if ?profile= is omitted or passed as beta.
    beta_ticket = _mint_plugin(client, "probe", profile="beta")
    with client.websocket_connect(
        "ws://localhost/api/plugins/probe/events?profile=beta",
        headers=_origin(),
        subprotocols=_plugin_protocols(beta_ticket),
    ) as ws:
        info = ws.receive_json()
        assert Path(info["home"]).resolve() == plugin_webapp.beta.resolve()
        assert info["secret"] == "beta-secret"
        ws.send_text("bye")

    # Cross-profile mismatch: ticket for beta presented with ?profile=default or ?profile= (launch alias)
    # is refused; ticket for launch presented with ?profile=beta is refused.
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events?profile=default",
        headers=_origin(),
        subprotocols=_plugin_protocols(_mint_plugin(client, "probe", profile="beta")),
    )
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events?profile=",
        headers=_origin(),
        subprotocols=_plugin_protocols(_mint_plugin(client, "probe", profile="beta")),
    )
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events?profile=beta",
        headers=_origin(),
        subprotocols=_plugin_protocols(_mint_plugin(client, "probe")),
    )

    # Disabling the plugin in beta blocks beta's ticket before plugin code runs, while launch still opens.
    (plugin_webapp.beta / "config.yaml").write_text(json.dumps({"plugins": {"disabled": ["probe"]}}), encoding="utf-8")
    plugin_webapp.probe_entered.unlink(missing_ok=True)
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events?profile=beta",
        codes=(1008,),
        headers=_origin(),
        subprotocols=_plugin_protocols(_mint_plugin(client, "probe", profile="beta")),
    )
    assert not plugin_webapp.probe_entered.exists()


def test_gated_webapp_plugin_ticket_auth(plugin_webapp, monkeypatch):
    from hermes_cli.dashboard_auth import clear_providers, register_provider
    from hermes_cli.dashboard_auth.ws_tickets import _reset_for_tests
    from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider
    from tests.hermes_cli.test_dashboard_auth_ws_auth import _logged_in

    server = plugin_webapp.server
    _reset_for_tests()
    clear_providers()
    register_provider(StubAuthProvider())
    monkeypatch.setattr(server.app.state, "bound_host", "fly-app.fly.dev")
    monkeypatch.setattr(server.app.state, "bound_port", 443, raising=False)
    monkeypatch.setattr(server.app.state, "auth_required", True)
    try:
        anonymous = TestClient(server.app, base_url="https://fly-app.fly.dev")
        assert anonymous.post(
            "/api/webapp/socket-ticket",
            params={"socket": "plugin", "plugin": "probe"},
            headers=_SESSION,
            follow_redirects=False,
        ).status_code in (302, 401)

        gated = TestClient(server.app, base_url="https://fly-app.fly.dev")
        _logged_in(gated)
        ticket = _mint_plugin(gated, "probe", headers={})
        with gated.websocket_connect(
            "wss://fly-app.fly.dev/api/plugins/probe/events",
            headers={"Origin": "https://fly-app.fly.dev"},
            subprotocols=_plugin_protocols(ticket),
        ) as ws:
            assert ws.accepted_subprotocol == _PLUGIN_PROTO
            info = ws.receive_json()
            assert info["secret"] == "launch-secret"
            ws.send_text("bye")

        # Generic /api/auth/ws-ticket ticket cannot open a plugin socket via subprotocol or query on Webapp.
        generic = gated.post("/api/auth/ws-ticket").json()["ticket"]
        _expect_refused(
            gated,
            "wss://fly-app.fly.dev/api/plugins/probe/events",
            headers={"Origin": "https://fly-app.fly.dev"},
            subprotocols=_plugin_protocols(generic),
        )
        _expect_refused(
            gated,
            f"wss://fly-app.fly.dev/api/plugins/probe/events?ticket={generic}",
            headers={"Origin": "https://fly-app.fly.dev"},
        )
    finally:
        clear_providers()
        _reset_for_tests()


def test_sign_out_closes_live_plugin_ws_and_invalidates_unused_tickets(plugin_webapp, monkeypatch):
    from hermes_cli import browser_credential, web_session_sockets
    from tests.hermes_cli.test_webapp_sign_out_sockets import _close_code

    client, server = plugin_webapp.client, plugin_webapp.server
    live_ticket = _mint_plugin(client, "probe")
    unused_ticket = _mint_plugin(client, "probe")

    with client.websocket_connect(
        "ws://localhost/api/plugins/probe/events",
        headers=_origin(),
        subprotocols=_plugin_protocols(live_ticket),
    ) as ws:
        ws.receive_json()
        prev_token = server._SESSION_TOKEN
        try:
            browser_credential.rotate("b" * 43)
            assert _close_code(ws) == web_session_sockets.SIGNED_OUT_CODE
        finally:
            monkeypatch.setattr(server, "_SESSION_TOKEN", prev_token)

    monkeypatch.setattr(server, "_SESSION_TOKEN", "b" * 43)
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events",
        headers=_origin(),
        subprotocols=_plugin_protocols(unused_ticket),
    )


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_relayed_plugin_ws_enforces_scope_and_forwards_frames(plugin_webapp, monkeypatch):
    from hermes_cli import gateway_connections
    from hermes_cli.web_routers import webapp_relay_proxy

    remote_token = "r" * 43
    seen: dict[str, list] = {"dials": [], "subprotocols": [], "mints": []}

    async def mint_remote_plugin_ticket(request: Request):
        seen["mints"].append(dict(request.query_params))
        if request.headers.get("x-hermes-session-token") != remote_token:
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        if request.query_params.get("socket") == "plugin" and request.query_params.get("plugin") == "kanban":
            return JSONResponse({"ticket": "remote-plugin-ticket", "ttl_seconds": 30})
        return JSONResponse({"detail": "Unknown socket"}, status_code=400)

    async def remote_kanban_events(ws: WebSocket):
        seen["dials"].append(dict(ws.query_params))
        raw_proto = ws.headers.get("sec-websocket-protocol", "")
        seen["subprotocols"].append(raw_proto)
        protocols = [p.strip() for p in raw_proto.split(",") if p.strip()]
        if _PLUGIN_PROTO not in protocols or f"{_PLUGIN_TICKET_PREFIX}remote-plugin-ticket" not in protocols:
            await ws.close(code=4401)
            return
        await ws.accept(subprotocol=_PLUGIN_PROTO)
        await ws.send_json({"events": [{"kind": "task_updated"}], "cursor": 9})
        msg = await ws.receive_text()
        await ws.send_json({"echo": msg})
        await ws.close()

    remote_app = Starlette(routes=[
        Route("/api/webapp/socket-ticket", mint_remote_plugin_ticket, methods=["POST"]),
        WebSocketRoute("/api/plugins/kanban/events", remote_kanban_events),
    ])
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(remote_app, host="127.0.0.1", port=port, lifespan="off",
                                        log_level="warning", ws="websockets-sansio"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    wait_until(lambda: srv.started or not thread.is_alive(), timeout=15, what="remote gateway starting")

    saved, _ = gateway_connections.save_connection({
        "kind": "remote", "label": "Remote", "url": f"http://127.0.0.1:{port}",
        "authMode": "token", "token": remote_token,
    })
    saved_other, _ = gateway_connections.save_connection({
        "kind": "remote", "label": "OtherRemote", "url": f"http://127.0.0.1:{_free_port()}",
        "authMode": "token", "token": remote_token,
    })
    cid = saved["id"]
    cid_other = saved_other["id"]
    client = plugin_webapp.client
    try:
        # Mint a plugin-scoped relay ticket bound to cid.
        minted = client.post(
            "/api/webapp/socket-ticket",
            params={"socket": "relay", "plugin": "kanban", "connection_id": cid},
            headers=_SESSION,
        )
        assert minted.status_code == 200, minted.text
        minted_body = minted.json()
        assert minted_body["plugin"] == "kanban"
        assert minted_body["connection_id"] == cid
        relay_ticket = minted_body["ticket"]

        with client.websocket_connect(
            f"ws://localhost/api/relay/{cid}/api/plugins/kanban/events?board=main",
            headers=_origin(),
            subprotocols=_plugin_protocols(relay_ticket),
        ) as ws:
            assert ws.accepted_subprotocol == _PLUGIN_PROTO
            assert ws.receive_json() == {"events": [{"kind": "task_updated"}], "cursor": 9}
            ws.send_text("hello")
            assert ws.receive_json() == {"echo": "hello"}

        # Gateway A's relay ticket must never reach Gateway B; Gateway B received its own plugin ticket via subprotocol.
        assert seen["dials"] == [{"board": "main"}]
        assert len(seen["subprotocols"]) == 1
        assert relay_ticket not in seen["subprotocols"][0]
        assert f"{_PLUGIN_TICKET_PREFIX}remote-plugin-ticket" in seen["subprotocols"][0]

        # Cross-connection relay misuse: ticket minted for cid cannot open cid_other even for same plugin/profile.
        t_wrong_conn = client.post(
            "/api/webapp/socket-ticket",
            params={"socket": "relay", "plugin": "kanban", "connection_id": cid},
            headers=_SESSION,
        ).json()["ticket"]
        _expect_refused(
            client,
            f"ws://localhost/api/relay/{cid_other}/api/plugins/kanban/events",
            headers=_origin(),
            subprotocols=_plugin_protocols(t_wrong_conn),
        )

        # Missing/local/invalid connection_id on plugin relay mint, or connection_id on non-relay ticket -> 400.
        for bad_params in (
            {"socket": "relay", "plugin": "kanban"},
            {"socket": "relay", "plugin": "kanban", "connection_id": "local"},
            {"socket": "relay", "plugin": "kanban", "connection_id": "../bad"},
            {"socket": "plugin", "plugin": "kanban", "connection_id": cid},
        ):
            assert client.post("/api/webapp/socket-ticket", params=bad_params, headers=_SESSION).status_code == 400

        # Smuggling a URL credential alongside a relayed plugin subprotocol ticket is refused.
        t_smug = client.post(
            "/api/webapp/socket-ticket",
            params={"socket": "relay", "plugin": "kanban", "connection_id": cid},
            headers=_SESSION,
        ).json()["ticket"]
        _expect_refused(
            client,
            f"ws://localhost/api/relay/{cid}/api/plugins/kanban/events?token={_TOKEN}",
            headers=_origin(),
            subprotocols=_plugin_protocols(t_smug),
        )

        # Cross-plugin relay misuse: ticket for 'kanban' cannot open 'other'.
        t_other = client.post(
            "/api/webapp/socket-ticket",
            params={"socket": "relay", "plugin": "kanban", "connection_id": cid},
            headers=_SESSION,
        ).json()["ticket"]
        _expect_refused(
            client,
            f"ws://localhost/api/relay/{cid}/api/plugins/other/events",
            headers=_origin(),
            subprotocols=_plugin_protocols(t_other),
        )

        # Plugin-scoped relay ticket cannot open relayed /api/ws.
        t_ws = client.post(
            "/api/webapp/socket-ticket",
            params={"socket": "relay", "plugin": "kanban", "connection_id": cid},
            headers=_SESSION,
        ).json()["ticket"]
        _expect_refused(
            client,
            f"ws://localhost/api/relay/{cid}/api/ws?relay_ticket={t_ws}",
            headers=_origin(),
        )

        # Unscoped relay ticket via ?relay_ticket= cannot open relayed plugin WS.
        plain_relay = client.post(
            "/api/webapp/socket-ticket", params={"socket": "relay"}, headers=_SESSION
        ).json()["ticket"]
        _expect_refused(
            client,
            f"ws://localhost/api/relay/{cid}/api/plugins/kanban/events?relay_ticket={plain_relay}",
            headers=_origin(),
        )

        # Direct plugin ticket cannot open relayed plugin WS.
        direct_plugin = _mint_plugin(client, "kanban")
        _expect_refused(
            client,
            f"ws://localhost/api/relay/{cid}/api/plugins/kanban/events",
            headers=_origin(),
            subprotocols=_plugin_protocols(direct_plugin),
        )

        # Encoded dot-segment traversal cannot escape the plugin namespace via a plugin relay ticket.
        t_trav = client.post(
            "/api/webapp/socket-ticket",
            params={"socket": "relay", "plugin": "kanban", "connection_id": cid},
            headers=_SESSION,
        ).json()["ticket"]
        _expect_refused(
            client,
            f"ws://localhost/api/relay/{cid}/api/plugins/kanban/%2e%2e/%2e%2e/api/ws",
            headers=_origin(),
            subprotocols=_plugin_protocols(t_trav),
        )

        # Remote profile binding on plugin relay tickets: minting with a remote profile that does
        # NOT exist on the hub succeeds (not locally resolved), opens only that profile, and
        # rejects conflicting/missing upgrade ?profile= selectors.
        prof_minted = client.post(
            "/api/webapp/socket-ticket",
            params={"socket": "relay", "plugin": "kanban", "connection_id": cid, "profile": "remote-ops"},
            headers=_SESSION,
        )
        assert prof_minted.status_code == 200, prof_minted.text
        prof_ticket = prof_minted.json()["ticket"]
        with client.websocket_connect(
            f"ws://localhost/api/relay/{cid}/api/plugins/kanban/events?profile=remote-ops",
            headers=_origin(),
            subprotocols=_plugin_protocols(prof_ticket),
        ) as ws:
            assert ws.accepted_subprotocol == _PLUGIN_PROTO
            assert ws.receive_json()["cursor"] == 9
            ws.send_text("ok")
            assert ws.receive_json() == {"echo": "ok"}
        assert seen["mints"][-1]["profile"] == "remote-ops"

        # A ticket minted for remote-ops cannot open another remote profile or omit ?profile=.
        for bad_url in (
            f"ws://localhost/api/relay/{cid}/api/plugins/kanban/events?profile=other-prof",
            f"ws://localhost/api/relay/{cid}/api/plugins/kanban/events?profile=default",
            f"ws://localhost/api/relay/{cid}/api/plugins/kanban/events",
        ):
            t_bad = client.post(
                "/api/webapp/socket-ticket",
                params={"socket": "relay", "plugin": "kanban", "connection_id": cid, "profile": "remote-ops"},
                headers=_SESSION,
            ).json()["ticket"]
            _expect_refused(client, bad_url, headers=_origin(), subprotocols=_plugin_protocols(t_bad))

        # A ticket minted with no remote profile cannot add ?profile= on upgrade.
        t_unscoped = client.post(
            "/api/webapp/socket-ticket",
            params={"socket": "relay", "plugin": "kanban", "connection_id": cid},
            headers=_SESSION,
        ).json()["ticket"]
        _expect_refused(
            client,
            f"ws://localhost/api/relay/{cid}/api/plugins/kanban/events?profile=remote-ops",
            headers=_origin(),
            subprotocols=_plugin_protocols(t_unscoped),
        )

        # Invalid remote profile name on relay ticket mint is refused (400).
        assert client.post(
            "/api/webapp/socket-ticket",
            params={"socket": "relay", "plugin": "kanban", "connection_id": cid, "profile": "../escape"},
            headers=_SESSION,
        ).status_code == 400
    finally:
        webapp_relay_proxy.close_gateway_sockets(cid)
        srv.should_exit = True
        thread.join(10)


def test_relayed_plugin_ws_falls_back_to_legacy_remote_token_auth(plugin_webapp):
    """When a saved remote gateway predates ``socket=plugin`` (404), the relay still requires a
    plugin-scoped subprotocol ticket from the browser, falls back server-to-server to the saved
    token without forwarding ``hermes-plugin-v1``, and negotiates ``hermes-plugin-v1`` with the
    browser."""
    from hermes_cli import gateway_connections
    from hermes_cli.web_routers import webapp_relay_proxy

    remote_token = "t" * 43
    seen: dict[str, list] = {"dials": [], "subprotocols": []}

    async def legacy_events(ws: WebSocket):
        seen["dials"].append(dict(ws.query_params))
        seen["subprotocols"].append(ws.headers.get("sec-websocket-protocol", ""))
        if ws.query_params.get("token") != remote_token:
            await ws.close(code=4401)
            return
        await ws.accept()
        await ws.send_json({"legacy": True})
        await ws.close()

    async def legacy_not_found(_request):
        # Non-dict JSON body on 404 (e.g., proxy returning a JSON string) must still fall back cleanly.
        return JSONResponse("not found", status_code=404)

    remote_app = Starlette(routes=[
        Route("/api/webapp/socket-ticket", legacy_not_found, methods=["POST"]),
        WebSocketRoute("/api/plugins/kanban/events", legacy_events),
    ])
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(remote_app, host="127.0.0.1", port=port, lifespan="off",
                                        log_level="warning", ws="websockets-sansio"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    wait_until(lambda: srv.started or not thread.is_alive(), timeout=15, what="legacy remote starting")

    saved, _ = gateway_connections.save_connection({
        "kind": "remote", "label": "Legacy", "url": f"http://127.0.0.1:{port}",
        "authMode": "token", "token": remote_token,
    })
    cid = saved["id"]
    client = plugin_webapp.client
    try:
        relay_ticket = client.post(
            "/api/webapp/socket-ticket",
            params={"socket": "relay", "plugin": "kanban", "connection_id": cid},
            headers=_SESSION,
        ).json()["ticket"]
        with client.websocket_connect(
            f"ws://localhost/api/relay/{cid}/api/plugins/kanban/events?board=main",
            headers=_origin(),
            subprotocols=_plugin_protocols(relay_ticket),
        ) as ws:
            assert ws.accepted_subprotocol == _PLUGIN_PROTO
            assert ws.receive_json() == {"legacy": True}
        assert seen["dials"] == [{"board": "main", "token": remote_token}]
        assert seen["subprotocols"] == [""]
    finally:
        webapp_relay_proxy.close_gateway_sockets(cid)
        srv.should_exit = True
        thread.join(10)


def test_relayed_oauth_plugin_ws_refreshes_rejected_token_and_checks_address(plugin_webapp, monkeypatch):
    """On a 401 from ``/api/webapp/socket-ticket?socket=plugin``, OAuth remotes force one token
    refresh and retry; if the saved connection's address changed concurrently, minting fails
    closed instead of handing one host's ticket to another."""
    from types import SimpleNamespace
    from starlette.responses import JSONResponse
    from starlette.routing import Route
    from hermes_cli import gateway_connections, gateway_connections_oauth as oauth, webapp_relay_target as reach

    seen_auth: list[str] = []
    seen_params: list[dict[str, str]] = []
    refreshes: list[str] = []

    async def socket_ticket(request):
        seen_auth.append(request.headers.get("authorization", ""))
        seen_params.append(dict(request.query_params))
        if request.headers.get("authorization") != "Bearer fresh-oauth-token":
            return JSONResponse({"detail": "expired"}, status_code=401)
        if request.query_params.get("profile") == "missing-profile":
            return JSONResponse({"detail": "Profile 'missing-profile' not found"}, status_code=404)
        return JSONResponse({"ticket": "refreshed-plugin-ticket", "ttl_seconds": 30})

    legacy_mints: list[str] = []

    async def legacy_ws_ticket(request):
        legacy_mints.append(request.headers.get("authorization", ""))
        return JSONResponse({"ticket": "legacy-ws-ticket"})

    remote_app = Starlette(routes=[
        Route("/api/webapp/socket-ticket", socket_ticket, methods=["POST"]),
        Route("/api/auth/ws-ticket", legacy_ws_ticket, methods=["POST"]),
    ])
    port = _free_port()
    srv = uvicorn.Server(uvicorn.Config(remote_app, host="127.0.0.1", port=port, lifespan="off",
                                        log_level="warning", ws="websockets-sansio"))
    thread = threading.Thread(target=srv.run, daemon=True)
    thread.start()
    wait_until(lambda: srv.started or not thread.is_alive(), timeout=15, what="oauth remote starting")

    base_url = f"http://127.0.0.1:{port}"
    saved, _ = gateway_connections.save_connection({
        "kind": "remote", "label": "OAuthRemote", "url": base_url, "authMode": "oauth",
    })
    cid = saved["id"]
    current_url = [base_url]

    def fake_ensure_access_token(connection_id: str, *, rejected_token: str = ""):
        assert connection_id == cid
        if rejected_token:
            refreshes.append(rejected_token)
            return SimpleNamespace(base_url=current_url[0], access_token="fresh-oauth-token", headers={})
        return SimpleNamespace(base_url=current_url[0], access_token="stale-oauth-token", headers={})

    monkeypatch.setattr(oauth, "ensure_access_token", fake_ensure_access_token)
    try:
        target = asyncio.run(reach.resolve_target(cid))
        assert target is not None and target.bearer == "stale-oauth-token"
        cred = asyncio.run(reach.plugin_socket_credential(target, "kanban", profile="ops"))
        assert cred == ("subprotocol", "refreshed-plugin-ticket")
        assert refreshes == ["stale-oauth-token"]
        assert seen_auth == ["Bearer stale-oauth-token", "Bearer fresh-oauth-token"]
        assert seen_params == [{"socket": "plugin", "plugin": "kanban", "profile": "ops"}] * 2

        # Address changed concurrently: for_base_url check refuses rather than minting against a new host.
        current_url[0] = "http://127.0.0.1:9"
        with pytest.raises(reach.Unreachable, match="changed address"):
            asyncio.run(reach.plugin_socket_credential(target, "kanban"))

        # A modern remote reporting 404 "Profile '...' not found" fails closed (never falls back to legacy token/ticket).
        current_url[0] = base_url
        with pytest.raises(reach.Unreachable, match="404"):
            asyncio.run(reach.plugin_socket_credential(target, "kanban", profile="missing-profile"))
        assert legacy_mints == []
    finally:
        srv.should_exit = True
        thread.join(10)


def test_real_kanban_plugin_events_ws_opens_with_plugin_ticket_on_webapp(tmp_path, monkeypatch):
    """End-to-end check against the real bundled Kanban plugin router (unmodified): its
    ``/api/plugins/kanban/events`` socket opens with a browser plugin ticket and rejects ``?token=``
    on the Webapp surface."""
    from hermes_cli import web_server
    from hermes_cli.dashboard_auth.ws_tickets import _reset_for_tests

    _reset_for_tests()
    served = serve_webapp(tmp_path, monkeypatch)
    client = served.client
    try:
        assert client.get("/api/plugins/kanban/boards", headers=_SESSION).status_code == 200
        # URL token is rejected on the Webapp surface.
        _expect_refused(client, f"ws://localhost/api/plugins/kanban/events?token={_TOKEN}", headers=_origin())

        ticket = _mint_plugin(client, "kanban")
        with client.websocket_connect(
            "ws://localhost/api/plugins/kanban/events?since=0",
            headers=_origin(),
            subprotocols=_plugin_protocols(ticket),
        ) as ws:
            assert ws.accepted_subprotocol == _PLUGIN_PROTO
            created = client.post(
                "/api/plugins/kanban/tasks",
                headers=_SESSION,
                json={"title": "Ticketed WS live event"},
            )
            assert created.status_code in (200, 201), created.text
            frame = ws.receive_json()
            assert frame["cursor"] >= 1
            assert any(e.get("task_id") == created.json()["task"]["id"] for e in frame["events"])
    finally:
        _reset_for_tests()


def test_prefixed_root_path_plugin_ws_ticket_opens(plugin_webapp):
    """Under a non-empty ASGI ``root_path`` (e.g. ``/hermes`` behind a reverse proxy), both
    ``PluginApiWebSocketGate`` and ``authenticate_plugin_ws`` must match the stripped route path
    so ``_ws_auth_ok`` accepts the redeemed ticket principal instead of closing the socket."""
    from hermes_cli import web_server

    prefixed = TestClient(web_server.app, base_url="http://localhost", root_path="/hermes")
    ticket = _mint_plugin(plugin_webapp.client, "probe")
    with prefixed.websocket_connect(
        "ws://localhost/hermes/api/plugins/probe/events",
        headers=_origin(),
        subprotocols=_plugin_protocols(ticket),
    ) as ws:
        assert ws.accepted_subprotocol == _PLUGIN_PROTO
        info = ws.receive_json()
        assert info["home"] == str(plugin_webapp.launch)
        assert info["secret"] == "launch-secret"
        assert ticket not in info["seen_protocols"]
        ws.send_text("bye")

    # Spent ticket and URL token remain refused on the prefixed route.
    _expect_refused(
        prefixed,
        "ws://localhost/hermes/api/plugins/probe/events",
        headers=_origin(),
        subprotocols=_plugin_protocols(ticket),
    )
    _expect_refused(
        prefixed,
        f"ws://localhost/hermes/api/plugins/probe/events?token={_TOKEN}",
        headers=_origin(),
    )


def test_mixed_case_profile_selector_works_for_mint_redemption_and_routing(plugin_webapp):
    """Minting with a mixed-case profile selector (e.g. ``profile=Beta`` for ``beta``) and
    dialing with that same selector must resolve consistently across mint, redemption, and
    plugin route scoping while still rejecting mismatched profiles."""
    client = plugin_webapp.client
    ticket = _mint_plugin(client, "probe", profile="Beta")
    with client.websocket_connect(
        "ws://localhost/api/plugins/probe/events?profile=Beta",
        headers=_origin(),
        subprotocols=_plugin_protocols(ticket),
    ) as ws:
        assert ws.accepted_subprotocol == _PLUGIN_PROTO
        info = ws.receive_json()
        assert info["home"] == str(plugin_webapp.beta)
        assert info["secret"] == "beta-secret"
        ws.send_text("bye")

    # Mismatched profile selector still refused.
    ticket2 = _mint_plugin(client, "probe", profile="Beta")
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events?profile=default",
        headers=_origin(),
        subprotocols=_plugin_protocols(ticket2),
    )
