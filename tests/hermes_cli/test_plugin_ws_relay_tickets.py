"""Saved-gateway relay and OAuth plugin WebSocket ticket tests (HADESK-149)."""
from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route, WebSocketRoute
from starlette.websockets import WebSocket

from tests.hermes_cli.conftest_plugin_ws_tickets import (
    _PLUGIN_PROTO,
    _PLUGIN_TICKET_PREFIX,
    _expect_refused,
    _free_port,
    _mint_plugin,
    _origin,
    _plugin_protocols,
    plugin_webapp_context,
)
from tests.hermes_cli.test_webapp_socket_tickets import _SESSION, _TOKEN
from tests.waiting import wait_until


@pytest.fixture
def plugin_webapp(tmp_path, monkeypatch):
    with plugin_webapp_context(tmp_path, monkeypatch) as env:
        yield env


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


@pytest.mark.parametrize("legacy_mode", ["not_found_404", "catch_all_405"])
def test_relayed_plugin_ws_falls_back_to_legacy_remote_token_auth(plugin_webapp, legacy_mode):
    """When a saved remote gateway predates ``socket=plugin`` (404, or 405 from a GET-only SPA
    catch-all), the relay still requires a plugin-scoped subprotocol ticket from the browser, falls
    back server-to-server to the saved token without forwarding ``hermes-plugin-v1``, and negotiates
    ``hermes-plugin-v1`` with the browser."""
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

    async def spa_catch_all(_request):
        return JSONResponse({"ok": True})

    if legacy_mode == "catch_all_405":
        http_route = Route("/{full_path:path}", spa_catch_all, methods=["GET"])
    else:
        http_route = Route("/api/webapp/socket-ticket", legacy_not_found, methods=["POST"])

    remote_app = Starlette(routes=[
        http_route,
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
