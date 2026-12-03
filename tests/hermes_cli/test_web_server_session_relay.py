"""Standalone serve/dashboard ``/api/ws`` relayed to the gateway (``hermes_cli.web_server_session_relay``).

The pipe runs against a real WebSocket server standing in for the gateway's ticketed ``/api/ws``:
frames both ways, close codes in both directions, and the named refusal when no gateway answers.
"""

from __future__ import annotations

import json
import socket
import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.sync.server import serve

from hermes_cli import web_server_session_relay as relay_mod


class _FakeGateway:
    """A ticketed-socket stand-in: sends a ready frame, then echoes; ``close:<code>`` closes with that
    code, ``drop`` aborts the TCP stream (no close frame). Records frames and the client's close code."""

    def __init__(self) -> None:
        self.received: list[object] = []
        self.client_close: list[int | None] = []
        self.done = threading.Event()
        self._server = serve(self._handler, "127.0.0.1", 0)
        self.port = self._server.socket.getsockname()[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def _handler(self, conn) -> None:
        conn.send(json.dumps({"jsonrpc": "2.0", "method": "event",
                              "params": {"type": "gateway.ready", "payload": {"session_authority": True}}}))
        try:
            for frame in conn:
                self.received.append(frame)
                if frame == "drop":
                    conn.socket.shutdown(socket.SHUT_RDWR)
                    conn.socket.close()
                    return
                if isinstance(frame, str) and frame.startswith("close:"):
                    conn.close(code=int(frame.split(":", 1)[1]), reason="bye")
                    return
                conn.send(frame)
        finally:
            self.client_close.append(conn.close_code)
            self.done.set()

    def stop(self) -> None:
        self._server.shutdown()


@pytest.fixture
def gateway():
    fake = _FakeGateway()
    yield fake
    fake.stop()


def _app(relay: relay_mod.SessionRelay) -> FastAPI:
    app = FastAPI()

    @app.websocket("/api/ws")
    async def ws_route(ws: WebSocket) -> None:
        await relay.relay(ws, None, None)

    return app


@pytest.fixture
def piped(monkeypatch, gateway, tmp_path):
    """A relay whose dial reaches the fake gateway; records each dial's (home, subject)."""
    from websockets.asyncio.client import connect
    dials: list[tuple] = []

    async def dial(home, subject):
        dials.append((home, subject))
        return await connect(f"ws://127.0.0.1:{gateway.port}", max_size=None)

    monkeypatch.setattr(relay_mod, "dial_gateway", dial)
    relay = relay_mod.SessionRelay(tmp_path)
    return TestClient(_app(relay)), dials


def test_frames_pass_both_ways_and_the_client_close_reaches_the_gateway(piped, gateway):
    client, dials = piped
    with client.websocket_connect("/api/ws") as ws:
        assert json.loads(ws.receive_text())["params"]["payload"]["session_authority"] is True
        ws.send_text('{"jsonrpc":"2.0","id":1,"method":"ping"}')
        assert ws.receive_text() == '{"jsonrpc":"2.0","id":1,"method":"ping"}'
        ws.send_bytes(b"\x00binary")
        assert ws.receive_bytes() == b"\x00binary"
        ws.close(code=4100)
        # Inside the block: leaving it tears down the test client's event loop under the relay.
        assert gateway.done.wait(10)
    assert gateway.received == ['{"jsonrpc":"2.0","id":1,"method":"ping"}', b"\x00binary"]
    assert gateway.client_close == [4100]
    assert dials == [(dials[0][0], None)]


@pytest.mark.parametrize("code", [1012, 4001, 1000])
def test_the_gateways_close_code_reaches_the_client(piped, code):
    client, _ = piped
    with client.websocket_connect("/api/ws") as ws:
        ws.receive_text()
        ws.send_text(f"close:{code}")
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert closed.value.code == code


def test_a_gateway_that_drops_without_a_close_frame_closes_the_client_with_gateway_lost(piped):
    client, _ = piped
    with client.websocket_connect("/api/ws") as ws:
        ws.receive_text()
        ws.send_text("drop")
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert closed.value.code == relay_mod.CLOSE_GATEWAY_LOST


def test_no_gateway_refuses_the_socket_with_a_named_reason_and_runs_nothing(monkeypatch, tmp_path):
    async def dial(home, subject):
        raise relay_mod.GatewayUnavailable("gateway_inaccessible:service_masked", "unit masked")

    monkeypatch.setattr(relay_mod, "dial_gateway", dial)
    client = TestClient(_app(relay_mod.SessionRelay(tmp_path)))
    with client.websocket_connect("/api/ws") as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert closed.value.code == relay_mod.CLOSE_GATEWAY_UNAVAILABLE
    assert closed.value.reason == "gateway_unavailable: gateway_inaccessible:service_masked"


def test_profile_query_selects_that_profiles_home_and_an_unknown_one_is_refused(piped, monkeypatch, tmp_path):
    from fastapi import HTTPException

    from hermes_cli import web_server_profiles
    other = tmp_path / "profiles" / "work"

    def resolve(name):
        if name == "work":
            return other
        raise HTTPException(status_code=404, detail=f"Profile '{name}' does not exist.")

    monkeypatch.setattr(web_server_profiles, "_resolve_profile_dir", resolve)
    client, dials = piped
    for query in ("?profile=work", "?profile=current"):
        with client.websocket_connect("/api/ws" + query) as ws:
            ws.receive_text()
            ws.close()
    assert [home for home, _ in dials] == [other, tmp_path]
    with client.websocket_connect("/api/ws?profile=nosuch") as ws:
        with pytest.raises(WebSocketDisconnect) as closed:
            ws.receive_text()
    assert closed.value.code == relay_mod.CLOSE_GATEWAY_UNAVAILABLE
    assert "profile_unknown" in closed.value.reason


def test_ticket_subject_follows_the_session_mutation_forward_rule(monkeypatch):
    from gateway import owner_identity
    monkeypatch.setattr(owner_identity, "host_owner_subject", lambda: "uid:1000")
    assert relay_mod.ticket_subject(None) is None
    assert relay_mod.ticket_subject({"user_id": None, "provider": "basic"}) is None
    # Every bundled sign-in acts as the machine owner: the same-user socket mints natively.
    assert relay_mod.ticket_subject({"user_id": "alice", "provider": "basic"}) is None
    assert relay_mod.ticket_subject({"user_id": "uid:1000", "provider": "local"}) is None
    # A native grant for someone else keeps its own subject.
    assert relay_mod.ticket_subject({"user_id": "uid:2000", "provider": "local"}) == "uid:2000"


class TestSwitch:
    def test_env_wins_then_config_then_legacy(self, monkeypatch):
        from hermes_cli import config
        monkeypatch.setattr(config, "load_config", lambda: {"dashboard": {"sessions": "gateway"}})
        monkeypatch.delenv(relay_mod.SWITCH_ENV, raising=False)
        assert relay_mod.sessions_mode() == "gateway"
        monkeypatch.setenv(relay_mod.SWITCH_ENV, "legacy")
        assert relay_mod.sessions_mode() == "legacy"
        monkeypatch.setenv(relay_mod.SWITCH_ENV, " GATEWAY ")
        assert relay_mod.sessions_mode() == "gateway"
        monkeypatch.setenv(relay_mod.SWITCH_ENV, "sideways")
        assert relay_mod.sessions_mode() == "legacy"
        monkeypatch.delenv(relay_mod.SWITCH_ENV)
        monkeypatch.setattr(config, "load_config", lambda: {"dashboard": {}})
        assert relay_mod.sessions_mode() == "legacy"

    def test_an_unreadable_config_is_legacy(self, monkeypatch):
        from hermes_cli import config

        def broken():
            raise ValueError("bad yaml")

        monkeypatch.setattr(config, "load_config", broken)
        monkeypatch.delenv(relay_mod.SWITCH_ENV, raising=False)
        assert relay_mod.sessions_mode() == "legacy"

    @pytest.mark.parametrize("state, env, argv, mode, built", [
        ({}, {}, [], "gateway", True),
        ({}, {}, [], "legacy", False),
        # An old Desktop shell's own pool backend keeps today's path.
        ({}, {"HERMES_DESKTOP": "1", "HERMES_DASHBOARD_SESSION_TOKEN": "t"}, [], "gateway", False),
        # Desktop SSH mode's backend is the case the relay exists for.
        ({}, {"HERMES_DESKTOP": "1"}, ["serve", "--isolated", "--ssh-session-token-file", "/x"], "gateway", True),
        # A plain serve with a provisioned token (nix, scripts) is relayed too.
        ({}, {"HERMES_DASHBOARD_SESSION_TOKEN": "t"}, [], "gateway", True),
        ({"session_authority": object()}, {}, [], "gateway", False),
        ({"gateway_runner": object()}, {}, [], "gateway", False),
    ])
    def test_only_a_standalone_non_pool_process_with_the_switch_on_relays(self, monkeypatch, state, env, argv,
                                                                          mode, built):
        for key in ("HERMES_DESKTOP", "HERMES_DASHBOARD_SESSION_TOKEN"):
            monkeypatch.delenv(key, raising=False)
        for key, value in env.items():
            monkeypatch.setenv(key, value)
        monkeypatch.setattr("sys.argv", ["hermes", *argv])
        monkeypatch.setattr(relay_mod, "sessions_mode", lambda: mode)
        monkeypatch.setattr(relay_mod.SessionRelay, "start", lambda self: None, raising=False)
        app = SimpleNamespace(state=SimpleNamespace(**state))
        relay = relay_mod.start_session_relay(app)
        assert (relay is not None) is built
        assert (getattr(app.state, "session_relay", None) is relay) if built else not hasattr(app.state, "session_relay")


class TestRouteHook:
    """``/api/ws`` on the real dashboard app hands the gated socket to the relay, or keeps main's path."""

    @pytest.fixture
    def app(self, monkeypatch):
        from hermes_cli import web_server as server
        monkeypatch.setattr(server, "_SESSION_TOKEN", "t" * 43)
        monkeypatch.setattr(server, "_DASHBOARD_EMBEDDED_CHAT_ENABLED", True)
        monkeypatch.setattr(server.app.state, "auth_required", False, raising=False)
        monkeypatch.setattr(server.app.state, "bound_host", "127.0.0.1", raising=False)
        monkeypatch.setattr(server.app.state, "session_authority", None, raising=False)
        return server.app

    def test_with_a_relay_the_socket_goes_to_it_with_the_gate_identity(self, app, monkeypatch):
        calls = []

        class Relay:
            async def relay(self, ws, identity, subprotocol):
                calls.append((identity, subprotocol))
                await ws.accept()
                await ws.close(code=4999)

        monkeypatch.setattr(app.state, "session_relay", Relay(), raising=False)
        client = TestClient(app, base_url="http://127.0.0.1")
        with client.websocket_connect(f"/api/ws?token={'t' * 43}", headers={"host": "127.0.0.1"}) as ws:
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_text()
        assert closed.value.code == 4999
        assert calls == [(None, None)]

    def test_without_a_relay_main_dispatcher_answers(self, app, monkeypatch):
        monkeypatch.setattr(app.state, "session_relay", None, raising=False)
        client = TestClient(app, base_url="http://127.0.0.1")
        with client.websocket_connect(f"/api/ws?token={'t' * 43}", headers={"host": "127.0.0.1"}) as ws:
            ready = ws.receive_json()
        assert ready["params"]["type"] == "gateway.ready"
        assert "session_authority" not in ready["params"]["payload"]


def test_dashboard_sessions_is_a_known_config_key():
    from hermes_cli.config import _validate_config_key
    assert _validate_config_key("dashboard.sessions") == (True, None)
