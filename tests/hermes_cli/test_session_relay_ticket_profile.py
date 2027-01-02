"""Profile-scoped Webapp gateway tickets relayed through ``SessionRelay`` on standalone ``hermes serve``.

``POST /api/webapp/socket-ticket?socket=gateway&profile=<name>`` stamps ``profile_home`` onto the
ticket on standalone ``hermes serve`` as well as on a composed gateway. On ``/api/ws``, ``chat_ws``
must hand that socket to ``SessionRelay`` so it dials the ticket's profile home (and refuses a
conflicting ``?profile=`` query param with 4403), rather than closing unconditionally with 1013.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.sync.server import serve

from hermes_cli import web_server_session_relay as relay_mod

_TOKEN = "c" * 43
_HEADERS = {"X-Hermes-Session-Token": _TOKEN}


def _ws_headers() -> dict[str, str]:
    return {"host": "127.0.0.1"}


class _EchoGateway:
    """Minimal WebSocket server standing in for a profile gateway's ``/api/ws``."""

    def __init__(self) -> None:
        self.received: list[object] = []
        self._server = serve(self._handler, "127.0.0.1", 0)
        self.port = self._server.socket.getsockname()[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def _handler(self, conn) -> None:
        conn.send(json.dumps({
            "jsonrpc": "2.0",
            "method": "event",
            "params": {"type": "gateway.ready", "payload": {"session_authority": True}},
        }))
        for frame in conn:
            self.received.append(frame)
            conn.send(frame)

    def stop(self) -> None:
        self._server.shutdown()


@pytest.fixture
def relayed_webapp(monkeypatch, tmp_path):
    from hermes_cli import mcp_startup
    from hermes_cli import web_server as server
    from websockets.asyncio.client import connect

    launch = tmp_path / ".hermes"
    beta = launch / "profiles" / "beta"
    beta.mkdir(parents=True)
    for home in (launch, beta):
        (home / "config.yaml").write_text("{}", encoding="utf-8")

    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.setattr(server.app.state, "session_authority", None, raising=False)
    monkeypatch.setattr(server.app.state, "ui_surface", "webapp", raising=False)
    monkeypatch.setattr(server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(server.app.state, "bound_host", "127.0.0.1", raising=False)
    monkeypatch.setattr(server, "_SESSION_TOKEN", _TOKEN)
    monkeypatch.setattr(server, "_DASHBOARD_EMBEDDED_CHAT_ENABLED", True)
    monkeypatch.setattr(mcp_startup, "start_deferred_mcp_discovery_now", lambda: None)
    monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: None)

    fake = _EchoGateway()
    dials: list[tuple[Path, str | None]] = []
    fail_dial: list[Exception] = []

    async def dial(home, subject, *, credential=None):
        dials.append((Path(home), subject))
        if fail_dial:
            raise fail_dial[0]
        return await connect(f"ws://127.0.0.1:{fake.port}", max_size=None)

    monkeypatch.setattr(relay_mod, "dial_gateway", dial)
    relay = relay_mod.SessionRelay(launch)
    monkeypatch.setattr(server.app.state, "session_relay", relay, raising=False)

    try:
        yield SimpleNamespace(
            client=TestClient(server.app, base_url="http://127.0.0.1"),
            relay=relay,
            homes={"default": launch, "beta": beta},
            dials=dials,
            fail_dial=fail_dial,
            gateway=fake,
        )
    finally:
        fake.stop()


def _mint_gateway_ticket(client: TestClient, profile: str) -> str:
    resp = client.post(
        "/api/webapp/socket-ticket",
        params={"socket": "gateway", "profile": profile},
        headers=_HEADERS,
    )
    assert resp.status_code == 200, resp.text
    return resp.json()["ticket"]


@pytest.mark.parametrize("ws_query", ["?profile=beta", ""])
def test_beta_profile_ticket_connects_through_relay_and_dials_beta_home(relayed_webapp, ws_query):
    ticket = _mint_gateway_ticket(relayed_webapp.client, "beta")
    sep = "&" if ws_query else "?"
    url = f"/api/ws{ws_query}{sep}ticket={ticket}"

    with relayed_webapp.client.websocket_connect(url, headers=_ws_headers()) as ws:
        ready = ws.receive_json()
        assert ready["params"]["type"] == "gateway.ready"
        ws.send_text('{"jsonrpc":"2.0","id":1,"method":"ping"}')
        assert ws.receive_text() == '{"jsonrpc":"2.0","id":1,"method":"ping"}'

    assert [home.resolve() for home, _ in relayed_webapp.dials] == [relayed_webapp.homes["beta"].resolve()]
    # Dialing a sibling profile must not overwrite launch-home status.
    assert relayed_webapp.relay.snapshot()["state"] == "starting"


def test_beta_profile_subprotocol_ticket_dials_beta_home(relayed_webapp):
    ticket = _mint_gateway_ticket(relayed_webapp.client, "beta")
    subprotocols = ["hermes-gateway-v1", f"hermes-gateway-ticket.{ticket}"]

    with relayed_webapp.client.websocket_connect(
        "/api/ws?native_dial=browser",
        headers=_ws_headers(),
        subprotocols=subprotocols,
    ) as ws:
        assert ws.accepted_subprotocol == "hermes-gateway-v1"
        ready = ws.receive_json()
        assert ready["params"]["type"] == "gateway.ready"

    assert [home.resolve() for home, _ in relayed_webapp.dials] == [relayed_webapp.homes["beta"].resolve()]
    assert relayed_webapp.relay.snapshot()["state"] == "starting"


def test_beta_profile_ticket_dial_failure_leaves_launch_home_status_alone(relayed_webapp):
    relayed_webapp.relay._note(None)
    assert relayed_webapp.relay.snapshot()["state"] == "ready"
    relayed_webapp.fail_dial.append(relay_mod.GatewayUnavailable("gateway_inaccessible:service_masked", "beta down"))
    ticket = _mint_gateway_ticket(relayed_webapp.client, "beta")

    with relayed_webapp.client.websocket_connect(f"/api/ws?ticket={ticket}", headers=_ws_headers()) as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()

    assert closed.value.code == relay_mod.CLOSE_GATEWAY_UNAVAILABLE
    assert [home.resolve() for home, _ in relayed_webapp.dials] == [relayed_webapp.homes["beta"].resolve()]
    assert relayed_webapp.relay.snapshot()["state"] == "ready"


@pytest.mark.parametrize("ws_query", ["?profile=default", ""])
def test_default_profile_ticket_connects_through_relay_and_dials_default_home(relayed_webapp, ws_query):
    ticket = _mint_gateway_ticket(relayed_webapp.client, "default")
    sep = "&" if ws_query else "?"
    url = f"/api/ws{ws_query}{sep}ticket={ticket}"

    with relayed_webapp.client.websocket_connect(url, headers=_ws_headers()) as ws:
        ready = ws.receive_json()
        assert ready["params"]["type"] == "gateway.ready"

    assert [home.resolve() for home, _ in relayed_webapp.dials] == [relayed_webapp.homes["default"].resolve()]
    assert relayed_webapp.relay.snapshot()["state"] == "ready"


@pytest.mark.parametrize("ticket_profile, query_profile", [
    ("beta", "default"),
    ("beta", "current"),
    ("default", "beta"),
])
def test_cross_profile_ticket_mismatch_refuses_with_4403_without_dialing(relayed_webapp, ticket_profile, query_profile):
    ticket = _mint_gateway_ticket(relayed_webapp.client, ticket_profile)
    url = f"/api/ws?profile={query_profile}&ticket={ticket}"

    with pytest.raises(WebSocketDisconnect) as closed:
        with relayed_webapp.client.websocket_connect(url, headers=_ws_headers()) as ws:
            ws.receive_text()

    assert closed.value.code == 4403
    assert relayed_webapp.dials == []


class TestAttachOnlyTicketFallback:
    """Attach-only host with no running gateway: launch-profile ticket runs in-process; sibling closes 1013."""

    @pytest.fixture
    def attach_only(self, relayed_webapp, monkeypatch):
        from hermes_cli import gateway_runtime
        from hermes_cli.gateway_runtime import GatewayDiscovery

        monkeypatch.setattr(relay_mod, "_SETTLE_S", 0.0)
        monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: "windows_service_session")
        monkeypatch.setattr(gateway_runtime, "run_elsewhere_verdict", lambda home: None)
        monkeypatch.setattr(
            gateway_runtime,
            "ensure_gateway_runtime",
            lambda *a, **k: pytest.fail("attach-only host must not start a gateway"),
        )
        monkeypatch.setattr(
            gateway_runtime,
            "discover_gateway_endpoint",
            lambda home, timeout: GatewayDiscovery("absent"),
        )
        return relayed_webapp

    def test_launch_profile_ticket_succeeds_locally_on_attach_only_host(self, attach_only):
        ticket = _mint_gateway_ticket(attach_only.client, "default")

        with attach_only.client.websocket_connect(f"/api/ws?profile=default&ticket={ticket}", headers=_ws_headers()) as ws:
            ready = ws.receive_json()
            assert ready["params"]["type"] == "gateway.ready"
            assert "session_authority" not in ready["params"]["payload"]

        assert attach_only.dials == []
        snap = attach_only.relay.snapshot()
        assert snap["state"] == "local"
        assert snap["local_sockets"] == 0

    def test_sibling_profile_ticket_closes_1013_on_attach_only_host(self, attach_only):
        attach_only.relay._note(None)
        ticket = _mint_gateway_ticket(attach_only.client, "beta")

        with pytest.raises(WebSocketDisconnect) as closed:
            with attach_only.client.websocket_connect(f"/api/ws?profile=beta&ticket={ticket}", headers=_ws_headers()) as ws:
                ws.receive_text()

        assert closed.value.code == 1013
        assert attach_only.dials == []
        snap = attach_only.relay.snapshot()
        assert snap["state"] == "ready"
        assert snap["local_sockets"] == 0

    def test_cross_profile_mismatch_still_refuses_4403_on_attach_only_host(self, attach_only):
        ticket = _mint_gateway_ticket(attach_only.client, "beta")

        with pytest.raises(WebSocketDisconnect) as closed:
            with attach_only.client.websocket_connect(
                f"/api/ws?profile=default&ticket={ticket}", headers=_ws_headers()
            ) as ws:
                ws.receive_text()

        assert closed.value.code == 4403
        assert attach_only.dials == []


@pytest.fixture
def symlinked_beta(relayed_webapp, tmp_path):
    """``profiles/beta`` is a symlink to a directory outside the Hermes root."""
    import shutil

    beta = relayed_webapp.homes["beta"]
    external = tmp_path / "external-beta"
    external.mkdir()
    (external / "config.yaml").write_text("{}", encoding="utf-8")
    shutil.rmtree(beta)
    beta.symlink_to(external, target_is_directory=True)
    relayed_webapp.external_beta = external
    return relayed_webapp


@pytest.mark.require_symlinks
@pytest.mark.parametrize("ws_query", ["?profile=beta", ""])
def test_symlinked_profile_ticket_dials_original_profile_path_not_link_target(symlinked_beta, ws_query):
    """The gateway is dialed with the ticket's own path so run-elsewhere markers are checked
    against the Hermes root it lives under; ``.resolve()`` is for comparisons only."""
    ticket = _mint_gateway_ticket(symlinked_beta.client, "beta")
    sep = "&" if ws_query else "?"

    with symlinked_beta.client.websocket_connect(f"/api/ws{ws_query}{sep}ticket={ticket}", headers=_ws_headers()) as ws:
        assert ws.receive_json()["params"]["type"] == "gateway.ready"

    assert [home for home, _ in symlinked_beta.dials] == [symlinked_beta.homes["beta"]]
    assert symlinked_beta.dials[0][0] != symlinked_beta.external_beta
    # A sibling profile, even through a symlink, is not the launch home.
    assert symlinked_beta.relay.snapshot()["state"] == "starting"


@pytest.mark.require_symlinks
def test_symlinked_profile_ticket_still_refuses_cross_profile_query(symlinked_beta):
    ticket = _mint_gateway_ticket(symlinked_beta.client, "beta")

    with pytest.raises(WebSocketDisconnect) as closed:
        with symlinked_beta.client.websocket_connect(
            f"/api/ws?profile=default&ticket={ticket}", headers=_ws_headers()
        ) as ws:
            ws.receive_text()

    assert closed.value.code == 4403
    assert symlinked_beta.dials == []
