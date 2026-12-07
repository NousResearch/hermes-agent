"""Nous Portal (Hermes Cloud) host-terminal enforcement across surface policy, sockets, and bootstrap."""
from __future__ import annotations

import base64
import hashlib
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from tests.hermes_cli.test_spa_document_policy import HTML
from tests.hermes_cli.test_web_host_terminal_persistence import metadata
from tests.hermes_cli.test_webapp_page_csp import Scripts
from tests.hermes_cli.test_webapp_socket_tickets import _SESSION, serve_webapp


def test_policy_disables_host_terminal_only_on_nous_cloud(monkeypatch):
    from hermes_cli.web_server_surface import policy

    state = SimpleNamespace(ui_surface="webapp")
    monkeypatch.delenv("HERMES_HOSTING", raising=False)
    self_hosted = policy(state)
    assert self_hosted.host_terminal is True

    monkeypatch.setenv("HERMES_HOSTING", "  NOUS_CLOUD  ")
    cloud = policy(state)
    assert cloud.host_terminal is False
    assert cloud.serves_spa is True
    assert cloud.gateway_ticket is True
    assert cloud.gateway_connections is True
    assert cloud.browser_files is True
    assert cloud.ui_preferences is True


def test_nous_cloud_blocks_host_terminal_ticket_and_websocket_while_allowing_other_sockets(
    tmp_path, monkeypatch
):
    from hermes_cli import web_host_terminal
    from hermes_cli.web_routers.webapp import SESSION_TOKEN_OWNER, mint_socket_ticket
    from hermes_cli.web_session_sockets import HOST_TERMINAL_SOCKET

    webapp = serve_webapp(tmp_path, monkeypatch)
    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")

    assert web_host_terminal.request_allowed() is False
    assert webapp.client.post(
        "/api/webapp/socket-ticket", params={"socket": "host-terminal"}, headers=_SESSION
    ).status_code == 404
    assert webapp.client.post(
        "/api/webapp/socket-ticket", params={"socket": "gateway"}, headers=_SESSION
    ).status_code == 200
    assert webapp.client.post(
        "/api/webapp/socket-ticket", params={"socket": "speak-stream"}, headers=_SESSION
    ).status_code == 200

    pre_minted = mint_socket_ticket(
        SESSION_TOKEN_OWNER, HOST_TERMINAL_SOCKET, session_token=webapp.server._SESSION_TOKEN
    )
    with TestClient(webapp.host, base_url="http://localhost") as shells:
        with pytest.raises(WebSocketDisconnect) as closed:
            with shells.websocket_connect(f"ws://localhost/api/host-terminal?ticket={pre_minted}") as ws:
                ws.receive_text()
        assert closed.value.code == 4403
    assert webapp.shells == []


def test_nous_cloud_blocks_authenticated_wildcard_host_terminal(tmp_path, monkeypatch):
    from hermes_cli import web_host_terminal
    from hermes_cli.dashboard_auth import clear_providers, register_provider
    from hermes_cli.dashboard_auth.ws_tickets import _reset_for_tests
    from hermes_cli.web_routers.webapp import mint_socket_ticket
    from hermes_cli.web_session_sockets import HOST_TERMINAL_SOCKET
    from tests.hermes_cli.conftest_dashboard_auth import StubAuthProvider
    from tests.hermes_cli.test_dashboard_auth_ws_auth import _logged_in

    webapp = serve_webapp(tmp_path, monkeypatch)
    _reset_for_tests()
    clear_providers()
    register_provider(StubAuthProvider())
    monkeypatch.setattr(webapp.server.app.state, "bound_host", "agent.agents.nousresearch.com")
    monkeypatch.setattr(webapp.server.app.state, "bound_port", 443, raising=False)
    monkeypatch.setattr(webapp.server.app.state, "auth_required", True)
    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")
    try:
        assert web_host_terminal.request_allowed() is False
        gated = TestClient(webapp.server.app, base_url="https://agent.agents.nousresearch.com")
        _logged_in(gated)
        assert gated.post("/api/webapp/socket-ticket", params={"socket": "host-terminal"}).status_code == 404
        assert gated.post("/api/webapp/socket-ticket", params={"socket": "gateway"}).status_code == 200

        pre_minted = mint_socket_ticket(
            {"user_id": "stub-user", "provider": "stub"}, HOST_TERMINAL_SOCKET
        )
        with TestClient(webapp.host, base_url="https://agent.agents.nousresearch.com") as shells:
            with pytest.raises(WebSocketDisconnect) as closed:
                with shells.websocket_connect(
                    f"wss://agent.agents.nousresearch.com/api/host-terminal?ticket={pre_minted}"
                ) as ws:
                    ws.receive_text()
            assert closed.value.code == 4403
        assert webapp.shells == []
    finally:
        clear_providers()
        _reset_for_tests()


def test_self_hosted_webapp_keeps_host_terminal_working(tmp_path, monkeypatch):
    from hermes_cli import web_host_terminal

    webapp = serve_webapp(tmp_path, monkeypatch)
    monkeypatch.delenv("HERMES_HOSTING", raising=False)

    assert web_host_terminal.request_allowed() is True
    minted = webapp.client.post(
        "/api/webapp/socket-ticket", params={"socket": "host-terminal"}, headers=_SESSION
    )
    assert minted.status_code == 200
    ticket = minted.json()["ticket"]
    with TestClient(webapp.host, base_url="http://localhost") as shells:
        with shells.websocket_connect(f"ws://localhost/api/host-terminal?ticket={ticket}") as ws:
            assert metadata(ws)["terminalId"]
    assert len(webapp.shells) == 1


def test_nous_cloud_blocks_ssh_host_terminal_relay(tmp_path, monkeypatch):
    from urllib.parse import urlencode

    from hermes_cli import gateway_connections as store
    from hermes_cli import gateway_connections_ssh as ssh
    from hermes_cli.gateway_connections_ssh_transport import SshEndpoint
    from hermes_cli.web_routers import webapp_relay_proxy as relay

    served = serve_webapp(tmp_path, monkeypatch)
    served.host.include_router(relay.router)
    served.host.state.ui_surface = "webapp"
    served.host.state.bound_host = "localhost"
    served.host.state.auth_required = False
    entry, _ = store.save_connection({
        "id": "remote-shell", "kind": "ssh", "label": "Remote shell",
        "host": "remote.example", "user": "operator",
    })
    endpoint = SshEndpoint(host=entry["host"], user=entry["user"], control_path=str(tmp_path / "control"))
    tunnel = SimpleNamespace(
        ssh=SimpleNamespace(endpoint=endpoint, ssh_binary="/usr/bin/ssh"),
        fingerprint=ssh._fingerprint(entry),
    )
    monkeypatch.setattr(ssh, "_tunnels", {entry["id"]: tunnel})
    monkeypatch.setattr(ssh, "ensure_tunnel", lambda *_a, **_k: SimpleNamespace(
        base_url="http://remote.example:8000", token="owned-serve-token",
    ))
    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")

    ticket = served.client.post("/api/webapp/socket-ticket?socket=relay", headers=_SESSION)
    assert ticket.status_code == 200
    query = urlencode({"relay_ticket": ticket.json()["ticket"], "profile": "remote-profile"})
    with TestClient(served.host, base_url="http://localhost") as client:
        with pytest.raises(WebSocketDisconnect) as closed:
            with client.websocket_connect(
                f"ws://localhost/api/relay/remote-shell/api/host-terminal?{query}",
                headers={"Origin": "http://localhost"},
            ) as ws:
                ws.receive_text()
        assert closed.value.code == 4403
    assert served.shells == []


def test_nous_cloud_blocks_open_profile_terminal(tmp_path, monkeypatch):
    import subprocess

    webapp = serve_webapp(tmp_path, monkeypatch)
    spawned = []
    monkeypatch.setattr(subprocess, "Popen", lambda *a, **k: spawned.append((a, k)))
    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")

    response = webapp.client.post("/api/profiles/default/open-terminal", headers=_SESSION)
    assert response.status_code == 403
    assert spawned == []


def test_nous_cloud_blocks_webapp_pty_but_preserves_legacy_dashboard_pty(tmp_path, monkeypatch):
    from hermes_cli.dashboard_auth.ws_tickets import mint_ticket

    webapp = serve_webapp(tmp_path, monkeypatch)
    monkeypatch.setattr(webapp.server.app.state, "auth_required", True, raising=False)
    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")

    ticket = mint_ticket(user_id="cloud-user", provider="stub")
    with pytest.raises(WebSocketDisconnect) as closed:
        with webapp.client.websocket_connect(f"ws://localhost/api/pty?ticket={ticket}") as ws:
            ws.receive_text()
    assert closed.value.code == 4403
    assert webapp.shells == []

    monkeypatch.setattr(webapp.server.app.state, "ui_surface", "dashboard", raising=False)
    monkeypatch.setattr(webapp.server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr("hermes_cli.web_server_chat._PTY_BRIDGE_AVAILABLE", False)
    with webapp.client.websocket_connect(f"ws://localhost/api/pty?token={webapp.server._SESSION_TOKEN}") as ws:
        msg = ws.receive_text()
        assert "POSIX PTY" in msg


def test_webapp_bootstrap_injects_host_terminal_false_only_on_nous_cloud(tmp_path, monkeypatch):
    from hermes_cli import web_server as server
    from hermes_cli.web_server_dashboard import mount_spa

    (tmp_path / "index.html").write_text(HTML, encoding="utf-8")
    app = FastAPI()
    app.state.ui_surface = "webapp"
    app.state.auth_required = False
    app.state.web_dist = tmp_path
    monkeypatch.setattr(server, "app", app)
    monkeypatch.delenv("HERMES_SERVE_HEADLESS", raising=False)
    mount_spa(app)
    client = TestClient(app)

    monkeypatch.delenv("HERMES_HOSTING", raising=False)
    for path in ("/", "/index.html"):
        self_hosted = client.get(path)
        assert self_hosted.status_code == 200
        assert "__HERMES_HOST_TERMINAL__" not in self_hosted.text

    monkeypatch.setenv("HERMES_HOSTING", "nous_cloud")
    for path in ("/", "/index.html"):
        cloud = client.get(path)
        assert cloud.status_code == 200
        assert "window.__HERMES_HOST_TERMINAL__=false;" in cloud.text
        csp = dict(part.strip().split(" ", 1) for part in cloud.headers["content-security-policy"].split(";"))
        script_src = csp["script-src"].split()
        for script in Scripts(cloud.text).inline:
            digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
            assert f"'sha256-{digest}'" in script_src

    app.state.ui_surface = "dashboard"
    dashboard = client.get("/")
    assert dashboard.status_code == 200
    assert "__HERMES_HOST_TERMINAL__" not in dashboard.text
