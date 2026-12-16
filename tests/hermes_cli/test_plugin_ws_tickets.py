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

import json
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from tests.hermes_cli.conftest_plugin_ws_tickets import (
    _PLUGIN_PROTO,
    _PLUGIN_TICKET_PREFIX,
    _expect_refused,
    _mint_plugin,
    _origin,
    _plugin_protocols,
    plugin_webapp_context,
)
from tests.hermes_cli.test_webapp_socket_tickets import _SESSION, _TOKEN, serve_webapp


@pytest.fixture
def plugin_webapp(tmp_path, monkeypatch):
    with plugin_webapp_context(tmp_path, monkeypatch) as env:
        yield env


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
    now[0] += 31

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
    # with or without a browser Origin (absent-Origin dials fall through to _ws_auth_ok where
    # ticket_refusal rejects scoped tickets).
    _expect_refused(client, f"ws://localhost/api/plugins/probe/events?ticket={ticket}", headers=_origin())
    _expect_refused(client, f"ws://localhost/api/plugins/probe/events?ticket={ticket}", codes=(1008, 4401))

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
    from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider, _sign, register_as_bundled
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
    register_as_bundled(_DeploymentTokenProvider())  # stands in for the bundled session-token provider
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
    from starlette.websockets import WebSocketDisconnect

    client = plugin_webapp.client

    # Absent Origin with a browser Fetch Metadata site (or an empty Origin header) must be
    # rejected on plugin tickets with 4403 origin_missing.
    for bad_headers in (
        {"Sec-Fetch-Site": "cross-site"},
        {"Sec-Fetch-Site": "same-site"},
        {"Sec-Fetch-Site": "same-origin"},
        {"Origin": ""},
    ):
        ticket = _mint_plugin(client, "probe")
        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect(
                "ws://localhost/api/plugins/probe/events",
                headers=dict(bad_headers),
                subprotocols=_plugin_protocols(ticket),
            ) as ws:
                ws.receive_text()
        assert (closed.value.code, closed.value.reason) == (4403, "origin_missing"), bad_headers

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


def test_native_absent_origin_plugin_ws_subprotocol_ticket_admitted(plugin_webapp):
    """Native clients (iOS/Android/Electron) omitting Origin with absent or ``none``
    ``Sec-Fetch-Site`` may redeem a scoped ``hermes-plugin-ticket.`` subprotocol while keeping
    single-use consumption, plugin/profile scope, and URL-credential refusal."""
    client = plugin_webapp.client

    for native_headers in ({}, {"Sec-Fetch-Site": "none"}):
        ticket = _mint_plugin(client, "probe")
        with client.websocket_connect(
            "ws://localhost/api/plugins/probe/events",
            headers=dict(native_headers),
            subprotocols=_plugin_protocols(ticket),
        ) as ws:
            assert ws.accepted_subprotocol == _PLUGIN_PROTO
            info = ws.receive_json()
            assert info["secret"] == "launch-secret"
            assert ticket not in info["seen_protocols"]
            ws.send_text("bye")

        # Single-use replay remains rejected.
        _expect_refused(
            client,
            "ws://localhost/api/plugins/probe/events",
            headers=dict(native_headers),
            subprotocols=_plugin_protocols(ticket),
        )

    # Plugin scope, profile scope, and forbidden URL credentials still apply without Origin.
    _expect_refused(
        client,
        "ws://localhost/api/plugins/other/events",
        subprotocols=_plugin_protocols(_mint_plugin(client, "probe")),
    )
    _expect_refused(
        client,
        "ws://localhost/api/plugins/probe/events?profile=default",
        subprotocols=_plugin_protocols(_mint_plugin(client, "probe", profile="beta")),
    )
    for param in ("token", "ticket", "relay_ticket"):
        fresh = _mint_plugin(client, "probe")
        _expect_refused(
            client,
            f"ws://localhost/api/plugins/probe/events?{param}={fresh}",
            subprotocols=_plugin_protocols(fresh),
        )


def test_native_absent_origin_unnamed_query_ticket_on_gated_webapp_and_sign_out(plugin_webapp, monkeypatch):
    """Shipped native Mobile clients dialing ``/api/plugins/<id>/...`` with an unnamed
    ``/api/auth/ws-ticket`` in ``?ticket=`` and absent Origin succeed on gated Webapp for both
    Portal/bearer and cookie sessions; cookie-minted sockets still close on ``hermes webapp
    --sign-out`` while bearer/Portal sockets stay open."""
    import time
    from hermes_cli import browser_credential, web_session_sockets, webapp_sign_in
    from hermes_cli.dashboard_auth import clear_providers, register_provider
    from hermes_cli.dashboard_auth.ws_tickets import _reset_for_tests
    from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider, _sign
    from tests.hermes_cli.test_dashboard_auth_ws_auth import _logged_in
    from tests.hermes_cli.test_webapp_sign_out_sockets import _close_code

    portal_pass = _sign({
        "sub": "mobile-1", "email": "mobile@example.test", "name": "Mobile", "org_id": "org-1",
        "sid": "hmb_mobilesession1", "exp": int(time.time()) + 3600,
    })

    class _PortalMobileProvider(StubAuthProvider):
        name = "portal-mobile"

        def issued_to_native_app(self, *, token: str) -> bool:
            return token == portal_pass

    server = plugin_webapp.server
    _reset_for_tests()
    webapp_sign_in._reset_for_tests()
    clear_providers()
    register_provider(StubAuthProvider())
    register_provider(_PortalMobileProvider())
    monkeypatch.setattr(server.app.state, "bound_host", "fly-app.fly.dev")
    monkeypatch.setattr(server.app.state, "bound_port", 443, raising=False)
    monkeypatch.setattr(server.app.state, "auth_required", True)
    monkeypatch.setattr(server.app.state, "webapp_home", plugin_webapp.launch, raising=False)
    try:
        bearer_headers = {"Authorization": f"Bearer {portal_pass}"}
        portal_client = TestClient(server.app, base_url="https://fly-app.fly.dev")
        cookie_client = TestClient(server.app, base_url="https://fly-app.fly.dev")
        _logged_in(cookie_client)

        # Unnamed /api/auth/ws-ticket in ?ticket= succeeds with absent Origin (and Sec-Fetch-Site: none)
        # for both Portal bearer and cookie sessions.
        for dial_headers in ({}, {"Sec-Fetch-Site": "none"}):
            for caller, mint_headers in ((portal_client, bearer_headers), (cookie_client, {})):
                resp = caller.post("/api/auth/ws-ticket", headers=mint_headers)
                assert resp.status_code == 200, resp.text
                with caller.websocket_connect(
                    f"wss://fly-app.fly.dev/api/plugins/probe/events?ticket={resp.json()['ticket']}",
                    headers=dict(dial_headers),
                ) as ws:
                    assert ws.receive_json()["secret"] == "launch-secret"
                    ws.send_text("bye")

        # Scoped plugin subprotocol ticket also works without Origin for Portal bearer sessions.
        portal_scoped = _mint_plugin(portal_client, "probe", headers=bearer_headers)
        with portal_client.websocket_connect(
            "wss://fly-app.fly.dev/api/plugins/probe/events",
            subprotocols=_plugin_protocols(portal_scoped),
        ) as ws:
            assert ws.accepted_subprotocol == _PLUGIN_PROTO
            assert ws.receive_json()["secret"] == "launch-secret"
            ws.send_text("bye")

        # Sign-out closes cookie-minted sockets (both unnamed ?ticket= and plugin subprotocol)
        # and invalidates unused cookie tickets, while keeping Portal bearer sockets open.
        cookie_live_query = cookie_client.post("/api/auth/ws-ticket").json()["ticket"]
        cookie_unused_query = cookie_client.post("/api/auth/ws-ticket").json()["ticket"]
        cookie_live_subproto = _mint_plugin(cookie_client, "probe", headers={})
        portal_live_query = portal_client.post("/api/auth/ws-ticket", headers=bearer_headers).json()["ticket"]

        with (
            cookie_client.websocket_connect(
                f"wss://fly-app.fly.dev/api/plugins/probe/events?ticket={cookie_live_query}",
            ) as cookie_q_ws,
            cookie_client.websocket_connect(
                "wss://fly-app.fly.dev/api/plugins/probe/events",
                subprotocols=_plugin_protocols(cookie_live_subproto),
            ) as cookie_p_ws,
            portal_client.websocket_connect(
                f"wss://fly-app.fly.dev/api/plugins/probe/events?ticket={portal_live_query}",
            ) as portal_ws,
        ):
            cookie_q_ws.receive_json()
            cookie_p_ws.receive_json()
            portal_ws.receive_json()
            prev_token = server._SESSION_TOKEN
            try:
                browser_credential.rotate("b" * 43)
                assert _close_code(cookie_q_ws) == web_session_sockets.SIGNED_OUT_CODE
                assert _close_code(cookie_p_ws) == web_session_sockets.SIGNED_OUT_CODE
                assert _close_code(portal_ws, 0.2) is None
                portal_ws.send_text("ping")
                assert portal_ws.receive_json() == {"echo": "ping"}
                portal_ws.send_text("bye")
            finally:
                monkeypatch.setattr(server, "_SESSION_TOKEN", prev_token)

        monkeypatch.setattr(server, "_SESSION_TOKEN", "b" * 43)
        _expect_refused(
            cookie_client,
            f"wss://fly-app.fly.dev/api/plugins/probe/events?ticket={cookie_unused_query}",
            codes=(1008, 4401),
        )
    finally:
        clear_providers()
        webapp_sign_in._reset_for_tests()
        _reset_for_tests()


def test_native_absent_origin_refuses_scoped_query_tickets_and_browser_fetch_sites(plugin_webapp, monkeypatch):
    """Even with absent Origin, scoped tickets in ``?ticket=`` remain refused via
    ``ticket_refusal``, browser ``Origin: https://...`` + ``?ticket=`` fails with
    ``4401 auth: plugin_ticket_required``, and absent Origin + browser ``Sec-Fetch-Site`` values
    fail on both query tickets and plugin subprotocol tickets."""
    from starlette.websockets import WebSocketDisconnect
    from hermes_cli import webapp_sign_in
    from hermes_cli.dashboard_auth import clear_providers, register_provider
    from hermes_cli.dashboard_auth.ws_tickets import _reset_for_tests
    from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider
    from tests.hermes_cli.test_dashboard_auth_ws_auth import _logged_in

    server = plugin_webapp.server
    _reset_for_tests()
    webapp_sign_in._reset_for_tests()
    clear_providers()
    register_provider(StubAuthProvider())
    monkeypatch.setattr(server.app.state, "bound_host", "fly-app.fly.dev")
    monkeypatch.setattr(server.app.state, "bound_port", 443, raising=False)
    monkeypatch.setattr(server.app.state, "auth_required", True)
    monkeypatch.setattr(server.app.state, "webapp_home", plugin_webapp.launch, raising=False)
    try:
        gated = TestClient(server.app, base_url="https://fly-app.fly.dev")
        _logged_in(gated)

        # Every scoped socket ticket presented in ?ticket= fails even with absent Origin.
        scoped_specs = (
            {"socket": "plugin", "plugin": "probe"},
            {"socket": "gateway"},
            {"socket": "host-terminal"},
            {"socket": "relay"},
            {"socket": "speak-stream"},
            {"socket": "transcribe-stream"},
        )
        for params in scoped_specs:
            scoped = gated.post("/api/webapp/socket-ticket", params=params).json()["ticket"]
            _expect_refused(
                gated,
                f"wss://fly-app.fly.dev/api/plugins/probe/events?ticket={scoped}",
                codes=(1008, 4401),
            )

        # Browser Origin: https://... + ?ticket=<unnamed> still fails with 4401 plugin_ticket_required.
        unnamed = gated.post("/api/auth/ws-ticket").json()["ticket"]
        with pytest.raises(WebSocketDisconnect) as closed:
            with gated.websocket_connect(
                f"wss://fly-app.fly.dev/api/plugins/probe/events?ticket={unnamed}",
                headers={"Origin": "https://fly-app.fly.dev"},
            ) as ws:
                ws.receive_text()
        assert (closed.value.code, closed.value.reason) == (4401, "auth: plugin_ticket_required")

        # Absent Origin + Sec-Fetch-Site: cross-site / same-site / same-origin + ?ticket= still fails
        # with 4401 auth: plugin_ticket_required, and fails plugin subprotocol with 4403 origin_missing.
        for fetch_site in ("cross-site", "same-site", "same-origin"):
            with pytest.raises(WebSocketDisconnect) as closed:
                with gated.websocket_connect(
                    f"wss://fly-app.fly.dev/api/plugins/probe/events?ticket={unnamed}",
                    headers={"Sec-Fetch-Site": fetch_site},
                ) as ws:
                    ws.receive_text()
            assert (closed.value.code, closed.value.reason) == (4401, "auth: plugin_ticket_required"), fetch_site

            pt = _mint_plugin(gated, "probe", headers={})
            with pytest.raises(WebSocketDisconnect) as closed:
                with gated.websocket_connect(
                    "wss://fly-app.fly.dev/api/plugins/probe/events",
                    headers={"Sec-Fetch-Site": fetch_site},
                    subprotocols=_plugin_protocols(pt),
                ) as ws:
                    ws.receive_text()
            assert (closed.value.code, closed.value.reason) == (4403, "origin_missing"), fetch_site
    finally:
        clear_providers()
        webapp_sign_in._reset_for_tests()
        _reset_for_tests()
