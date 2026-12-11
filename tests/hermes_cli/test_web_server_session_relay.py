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
        self.conns: list = []
        self._server = serve(self._handler, "127.0.0.1", 0)
        self.port = self._server.socket.getsockname()[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def kick(self, code: int = 1012) -> None:
        for conn in list(self.conns):
            conn.close(code=code)

    def _handler(self, conn) -> None:
        self.conns.append(conn)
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


class TestGatewayLifecycle:
    def test_keeper_holds_one_socket_and_redials_after_the_gateway_closes_it(self, monkeypatch, gateway, tmp_path):
        import asyncio

        from websockets.asyncio.client import connect
        dials = []

        async def dial(home, subject, *, start=True):
            dials.append((subject, start))
            return await connect(f"ws://127.0.0.1:{gateway.port}", max_size=None)

        monkeypatch.setattr(relay_mod, "dial_gateway", dial)

        async def scenario():
            relay = relay_mod.SessionRelay(tmp_path)
            relay.start()
            for _ in range(100):
                if relay.snapshot()["state"] == "ready":
                    break
                await asyncio.sleep(0.05)
            assert relay.snapshot()["state"] == "ready" and dials == [(None, True)]
            await asyncio.to_thread(gateway.kick, 1012)  # a gateway restart: the keeper redials
            for _ in range(100):
                if len(dials) >= 2:
                    break
                await asyncio.sleep(0.05)
            await relay.stop()
            return relay

        relay = asyncio.run(scenario())
        # Ensured once at startup; the redial only attaches (a gateway the user stopped stays stopped).
        assert dials == [(None, True), (None, False)]
        assert relay._keeper.done()

    def test_keeper_never_restarts_a_gateway_the_user_stopped(self, monkeypatch, tmp_path):
        """Review finding: with no client connected, a stopped gateway is not started again by the
        keeper; a client's own socket still ensures one (``relay`` dials with the default start)."""
        import asyncio

        from hermes_cli.gateway_runtime import GatewayDiscovery
        starts = []

        def resolve(home, settle_s=None, *, start=True):
            starts.append(start)
            return GatewayDiscovery("absent", reason_code="not_running")

        monkeypatch.setattr(relay_mod, "_resolve_gateway", resolve)

        async def scenario():
            relay = relay_mod.SessionRelay(tmp_path)
            relay.start()
            for _ in range(100):  # the keeper retries after 1 s
                if len(starts) >= 2:
                    break
                await asyncio.sleep(0.05)
            await relay.stop()

        asyncio.run(scenario())
        assert starts[:2] == [True, False]

    def test_a_discovery_only_resolve_never_ensures(self, monkeypatch, tmp_path):
        from hermes_cli import gateway_runtime
        from hermes_cli.gateway_runtime import GatewayDiscovery
        monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: None)
        monkeypatch.setattr(gateway_runtime, "run_elsewhere_verdict", lambda home: None)
        monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime",
                            lambda *a, **k: pytest.fail("the keeper's redial started a gateway"))
        monkeypatch.setattr(gateway_runtime, "discover_gateway_endpoint",
                            lambda home, timeout: GatewayDiscovery("absent", reason_code="not_running"))
        found = relay_mod._resolve_gateway(tmp_path, settle_s=0, start=False)
        assert found.state == "absent" and found.reason_code == "not_running"

    def test_an_unreachable_gateway_is_named_on_status_and_recovers(self, monkeypatch, tmp_path):
        import asyncio
        outcomes = [relay_mod.GatewayUnavailable("gateway_inaccessible:service_masked", "/path/hint")]

        async def dial(home, subject, *, start=True):
            if outcomes:
                raise outcomes.pop()
            raise asyncio.CancelledError

        monkeypatch.setattr(relay_mod, "dial_gateway", dial)
        relay = relay_mod.SessionRelay(tmp_path)

        async def first_attempt():
            relay.start()
            for _ in range(200):  # bounded poll: the keeper's first dial fails at once
                if relay.snapshot()["state"] == "unavailable":
                    break
                await asyncio.sleep(0)
            snap = relay.snapshot()
            await relay.stop()
            return snap

        snap = asyncio.run(first_attempt())
        assert snap["state"] == "unavailable" and snap["reason"] == "gateway_inaccessible:service_masked"
        assert "detail" not in snap  # paths and remedies stay in the log
        relay._note(None)
        assert relay.snapshot()["state"] == "ready" and relay.snapshot()["reason"] is None

    @pytest.mark.parametrize("why", ["windows_service_session", "managed_install"])
    def test_attach_only_hosts_never_start_a_gateway(self, monkeypatch, tmp_path, why):
        from hermes_cli import gateway_runtime
        from hermes_cli.gateway_runtime import GatewayDiscovery
        monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: why)
        monkeypatch.setattr(gateway_runtime, "run_elsewhere_verdict", lambda home: None)
        monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime",
                            lambda *a, **k: pytest.fail("an attach-only host started a gateway"))
        monkeypatch.setattr(gateway_runtime, "discover_gateway_endpoint", lambda home, timeout: GatewayDiscovery("absent"))
        found = relay_mod._resolve_gateway(tmp_path, settle_s=0)
        assert found.state == "absent" and found.reason_code == f"attach_only_{why}"

    def test_a_gateway_restarting_under_a_client_is_waited_out(self, monkeypatch, tmp_path):
        from hermes_cli import gateway_runtime
        from hermes_cli.gateway_runtime import GatewayDiscovery, GatewayEndpoint
        endpoint = GatewayEndpoint("p", "i", 1, 1, "http://127.0.0.1:1", "none", frozenset())
        verdicts = [GatewayDiscovery("draining", reason_code="shutdown"), GatewayDiscovery("starting"),
                    GatewayDiscovery("ready", endpoint)]
        monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: None)
        monkeypatch.setattr(relay_mod.time, "sleep", lambda s: None)
        monkeypatch.setattr(gateway_runtime, "run_elsewhere_verdict", lambda home: None)
        monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime", lambda home, **k: verdicts.pop(0))
        assert relay_mod._resolve_gateway(tmp_path).state == "ready" and not verdicts
        # A refusal that is not transient answers at once.
        monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime",
                            lambda home, **k: GatewayDiscovery("inaccessible", reason_code="service_masked"))
        assert relay_mod._resolve_gateway(tmp_path).reason_code == "service_masked"

    def test_other_hosts_ensure_with_idle_exit(self, monkeypatch, tmp_path):
        from hermes_cli import gateway_runtime
        from hermes_cli.gateway_runtime import GatewayDiscovery
        calls = []
        monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: None)
        monkeypatch.setattr(gateway_runtime, "run_elsewhere_verdict", lambda home: None)
        monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime",
                            lambda home, **k: calls.append(k) or GatewayDiscovery("ready"))
        assert relay_mod._resolve_gateway(tmp_path).state == "ready"
        assert [k["idle_exit"] for k in calls] == [True] and 0 < calls[0]["timeout"] <= relay_mod._SETTLE_S

    def test_a_profile_run_elsewhere_is_refused_before_any_start(self, monkeypatch, tmp_path):
        from hermes_cli import gateway_runtime
        from hermes_cli.gateway_runtime import GatewayDiscovery
        elsewhere = GatewayDiscovery("inaccessible", reason_code="profile_runs_elsewhere")
        monkeypatch.setattr(gateway_runtime, "run_elsewhere_verdict", lambda home: elsewhere)
        monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime",
                            lambda *a, **k: pytest.fail("started a profile that runs elsewhere"))
        assert relay_mod._resolve_gateway(tmp_path) is elsewhere

    def test_managed_install_is_read_from_the_dialed_home_and_its_root(self, monkeypatch, tmp_path):
        """Review finding: a profile-launched serve dialing a NixOS-managed root must only attach."""
        from hermes_cli import gateway_runtime, gateway_runtime_attach
        from hermes_cli.gateway_runtime import GatewayDiscovery
        root = tmp_path / "root"
        work = root / "profiles" / "work"
        work.mkdir(parents=True)
        monkeypatch.setenv("HERMES_HOME", str(work))  # the launch home is not managed
        monkeypatch.delenv("HERMES_MANAGED", raising=False)
        monkeypatch.setattr(gateway_runtime_attach, "windows_service_session", lambda: False)
        (root / ".managed").write_text("nixos")
        assert relay_mod.attach_only_reason(root) == "managed_install"
        assert relay_mod.attach_only_reason(work) == "managed_install"  # a profile of a managed root
        calls = []
        monkeypatch.setattr(gateway_runtime, "run_elsewhere_verdict", lambda home: None)
        monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime",
                            lambda *a, **k: calls.append("ensure") or GatewayDiscovery("absent"))
        monkeypatch.setattr(gateway_runtime, "discover_gateway_endpoint",
                            lambda *a, **k: calls.append("discover") or GatewayDiscovery("absent"))
        assert relay_mod._resolve_gateway(root).reason_code == "attach_only_managed_install"
        assert calls == ["discover"]
        (root / ".managed").unlink()
        (work / ".managed").write_text("nixos")  # only the launch home is managed: the root is not
        assert relay_mod.attach_only_reason(root) is None

    def test_the_whole_wait_is_bounded_by_one_deadline(self, monkeypatch, tmp_path):
        """Review finding: each ensure gets the time left, so a gateway that stays starting is answered
        within ``_SETTLE_S`` in total, not that plus ensure's own timeout."""
        from hermes_cli import gateway_runtime
        from hermes_cli.gateway_runtime import GatewayDiscovery
        clock = [0.0]
        timeouts = []

        def ensure(home, *, timeout=None, idle_exit=False, sessions_only=False):
            timeouts.append(timeout)
            clock[0] += timeout if timeout is not None else 60.0
            return GatewayDiscovery("starting")

        monkeypatch.setattr(relay_mod.time, "monotonic", lambda: clock[0])
        monkeypatch.setattr(relay_mod.time, "sleep", lambda s: clock.__setitem__(0, clock[0] + s))
        monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: None)
        monkeypatch.setattr(gateway_runtime, "run_elsewhere_verdict", lambda home: None)
        monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime", ensure)
        assert relay_mod._resolve_gateway(tmp_path).state == "starting"
        assert clock[0] <= relay_mod._SETTLE_S + 0.5 and all(t is not None for t in timeouts)

    def test_attach_only_reason_reads_the_host(self, monkeypatch):
        import hermes_constants
        from hermes_cli import gateway_runtime_attach
        monkeypatch.setattr(gateway_runtime_attach, "windows_service_session", lambda: False)
        monkeypatch.setattr(hermes_constants, "get_managed_system", lambda home=None: None)
        assert relay_mod.attach_only_reason() is None
        monkeypatch.setattr(hermes_constants, "get_managed_system", lambda home=None: "nixos")
        assert relay_mod.attach_only_reason() == "managed_install"
        monkeypatch.setattr(hermes_constants, "get_managed_system", lambda home=None: "docker")
        assert relay_mod.attach_only_reason() is None
        monkeypatch.setattr(gateway_runtime_attach, "windows_service_session", lambda: True)
        assert relay_mod.attach_only_reason() == "windows_service_session"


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
    @pytest.mark.real_sessions_mode
    def test_config_then_legacy(self, monkeypatch):
        from hermes_cli import config
        monkeypatch.setattr(config, "load_config", lambda: {"dashboard": {"sessions": " GATEWAY "}})
        assert relay_mod.sessions_mode() == "gateway"
        monkeypatch.setattr(config, "load_config", lambda: {"dashboard": {"sessions": "sideways"}})
        assert relay_mod.sessions_mode() == "legacy"
        monkeypatch.setattr(config, "load_config", lambda: {"dashboard": {}})
        assert relay_mod.sessions_mode() == "gateway"

    @pytest.mark.real_sessions_mode
    def test_the_switch_is_config_only(self, monkeypatch):
        """A non-secret behaviour setting lives in config.yaml alone: no env var overrides it."""
        from hermes_cli import config
        monkeypatch.setattr(config, "load_config", lambda: {"dashboard": {"sessions": "legacy"}})
        monkeypatch.setenv("HERMES_SERVE_SESSIONS", "gateway")
        assert relay_mod.sessions_mode() == "legacy"

    @pytest.mark.real_sessions_mode
    @pytest.mark.parametrize("text, mode", [
        ("", "gateway"), ("dashboard: {}\n", "gateway"), ("dashboard:\n  sessions:\n", "gateway"),
        ("dashboard:\n  sessions: gateway\n", "gateway"), ("dashboard:\n  sessions: legacy\n", "legacy"),
        # The way a person turns it off: YAML reads off/no as false.
        ("dashboard:\n  sessions: false\n", "legacy"), ("dashboard:\n  sessions: off\n", "legacy"),
        ("dashboard:\n  sessions: no\n", "legacy"), ("dashboard:\n  sessions: 0\n", "legacy"),
        ("dashboard:\n  sessions: sideways\n", "legacy"), ("dashboard:\n  sessions: ''\n", "legacy"),
    ])
    def test_the_real_config_loader(self, text, mode):
        from hermes_constants import get_hermes_home
        (get_hermes_home() / "config.yaml").write_text(text, encoding="utf-8")
        assert relay_mod.sessions_mode() == mode

    @pytest.mark.real_sessions_mode
    @pytest.mark.parametrize("stamp, text, mode", [
        # An agent Hermes Cloud runs: its Portal talks to the dashboard, so the DEFAULT stays what it was.
        ("nous_cloud", "", "legacy"), (" NOUS_CLOUD ", "dashboard: {}\n", "legacy"),
        ("nous_cloud", "dashboard:\n  sessions:\n", "legacy"),
        # An explicit setting in the agent's own config still wins, both ways.
        ("nous_cloud", "dashboard:\n  sessions: gateway\n", "gateway"),
        ("nous_cloud", "dashboard:\n  sessions: legacy\n", "legacy"),
        # Any other install keeps the new default.
        ("self_hosted", "", "gateway"), ("", "", "gateway"), (None, "", "gateway"), ("nous_cloud_staging", "", "gateway"),
    ])
    def test_a_hermes_cloud_agent_keeps_its_own_sessions_by_default(self, monkeypatch, stamp, text, mode):
        from hermes_constants import get_hermes_home
        if stamp is None:
            monkeypatch.delenv("HERMES_HOSTING", raising=False)
        else:
            monkeypatch.setenv("HERMES_HOSTING", stamp)
        (get_hermes_home() / "config.yaml").write_text(text, encoding="utf-8")
        assert relay_mod.sessions_mode() == mode
        monkeypatch.setattr(relay_mod.SessionRelay, "start", lambda self: None, raising=False)
        monkeypatch.setattr(relay_mod, "attach_only_reason", lambda: None)
        app = SimpleNamespace(state=SimpleNamespace())
        relays = mode == "gateway"
        assert relay_mod._relay_wanted(app) is relays and relay_mod.hosted_rooms_on_gateway(app) is relays
        assert (relay_mod.start_session_relay(app) is not None) is relays

    @pytest.mark.real_sessions_mode
    @pytest.mark.parametrize("error", [ValueError("bad yaml"), "backend"])
    def test_an_unreadable_config_is_legacy(self, monkeypatch, error):
        from hermes_cli import config
        from hermes_cli.config_backend import ConfigBackendUnavailable

        def broken():
            raise ConfigBackendUnavailable("plane unreachable") if error == "backend" else error

        monkeypatch.setattr(config, "load_config", broken)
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
            async def relay(self, ws, identity, subprotocol, local=None):
                calls.append((identity, subprotocol, local is not None))
                await ws.accept()
                await ws.close(code=4999)

        monkeypatch.setattr(app.state, "session_relay", Relay(), raising=False)
        client = TestClient(app, base_url="http://127.0.0.1")
        with client.websocket_connect(f"/api/ws?token={'t' * 43}", headers={"host": "127.0.0.1"}) as ws:
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_text()
        assert closed.value.code == 4999
        assert calls == [(None, None, True)]

    def test_without_a_relay_main_dispatcher_answers(self, app, monkeypatch):
        monkeypatch.setattr(app.state, "session_relay", None, raising=False)
        client = TestClient(app, base_url="http://127.0.0.1")
        with client.websocket_connect(f"/api/ws?token={'t' * 43}", headers={"host": "127.0.0.1"}) as ws:
            ready = ws.receive_json()
        assert ready["params"]["type"] == "gateway.ready"
        assert "session_authority" not in ready["params"]["payload"]


class TestOldShapes:
    """Requests the in-process dispatcher accepted and the gateway refuses, rewritten in the relay only."""

    @staticmethod
    def _fix(method, params):
        return json.loads(relay_mod.fix_up_old_shape(json.dumps({"jsonrpc": "2.0", "id": 7, "method": method,
                                                                  "params": params})))

    def test_a_prompt_without_an_id_gets_one_and_one_with_an_id_is_untouched(self):
        fixed = self._fix("prompt.submit", {"session_id": "s", "text": "hi"})
        assert fixed["id"] == 7 and fixed["params"]["submission_id"].startswith("relay-")
        assert fixed["params"]["text"] == "hi"
        for key in ("submission_id", "input_id"):
            frame = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "prompt.submit",
                                "params": {"session_id": "s", "text": "x", key: "mine"}})
            assert relay_mod.fix_up_old_shape(frame) == frame

    def test_the_web_sidebar_create_drops_close_on_disconnect(self):
        assert self._fix("session.create", {"close_on_disconnect": True, "source": "tool"})["params"] == {
            "source": "tool"}

    def test_an_old_desktop_create_maps_like_the_desktop_canonical_adapter(self):
        params = {"cols": 96, "source": "desktop", "cwd": "/w", "cwd_explicit": True, "profile": "default",
                  "model": "m", "provider": "p", "reasoning_effort": "high", "fast": True}
        assert self._fix("session.create", params)["params"] == {
            "source": "gui", "cwd": "/w", "cwd_explicit": True, "profile": "default", "model": "m",
            "provider": "p", "reasoning": "high", "service_tier": "priority"}
        assert self._fix("session.create", {"fast": False, "service_tier": "ultrafast"})["params"] == {
            "service_tier": "ultrafast"}
        assert self._fix("session.create", {"room_plumbing": True, "idempotency_key": "k"})["params"] == {
            "follow_profile_config": True, "request_id": "k"}

    def test_a_legacy_activate_is_a_resume(self):
        fixed = self._fix("session.activate", {"session_id": "s", "profile": "default", "cols": 96})
        assert fixed["method"] == "session.resume" and fixed["params"] == {"session_id": "s", "profile": "default"}

    def test_a_lazy_resume_returns_the_transcript(self):
        assert self._fix("session.resume", {"session_id": "s", "lazy": True})["params"] == {
            "session_id": "s", "omit_messages": False}

    @pytest.mark.parametrize("frame", [
        '{"jsonrpc":"2.0","id":1,"method":"session.create","params":{"source":"gui","request_id":"r"}}'
        .replace('"source":"gui","request_id":"r"', '"request_id":"r","source":"gui"'),
        '{"jsonrpc":"2.0","id":1,"method":"ping"}',
        'not json but names "prompt.submit"',
        '{"jsonrpc":"2.0","id":1,"method":"prompt.submit","params":["positional"]}',
    ])
    def test_everything_else_passes_byte_for_byte(self, frame):
        assert relay_mod.fix_up_old_shape(frame) is frame

    def test_the_pipe_applies_them(self, piped, gateway):
        client, _ = piped
        with client.websocket_connect("/api/ws") as ws:
            ws.receive_text()
            ws.send_text(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "session.create",
                                     "params": {"close_on_disconnect": True}}))
            assert json.loads(ws.receive_text())["params"] == {}
            ws.close()
            assert gateway.done.wait(10)


def test_dashboard_sessions_is_a_known_config_key():
    from hermes_cli.config import _validate_config_key
    assert _validate_config_key("dashboard.sessions") == (True, None)


class TestAttachOnlyHostsKeepChatting:
    """An attach-only host (Windows service session, managed install) with no gateway running: the old
    process is the only session owner, so the socket keeps main's in-process path. Anything else refuses."""

    @staticmethod
    def _client(relay, calls):
        app = FastAPI()

        @app.websocket("/api/ws")
        async def ws_route(ws: WebSocket) -> None:
            async def local():
                calls.append("local")
                calls.append(relay.snapshot()["local_sockets"])
                await ws.accept()
                await ws.send_text("in-process")
                await ws.close(code=1000)

            await relay.relay(ws, None, None, local=local)

        return TestClient(app)

    @pytest.fixture
    def host(self, monkeypatch):
        from hermes_cli import gateway_runtime
        verdict = {}
        monkeypatch.setattr(relay_mod, "_SETTLE_S", 0.0)
        monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: "windows_service_session")
        monkeypatch.setattr(gateway_runtime, "run_elsewhere_verdict", lambda home: None)
        monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime",
                            lambda *a, **k: pytest.fail("an attach-only host started a gateway"))
        monkeypatch.setattr(gateway_runtime, "discover_gateway_endpoint", lambda home, timeout: verdict["found"])
        return verdict

    def test_no_gateway_running_takes_the_in_process_path_and_says_so(self, host, tmp_path):
        from hermes_cli.gateway_runtime import GatewayDiscovery
        host["found"] = GatewayDiscovery("absent")
        relay, calls = relay_mod.SessionRelay(tmp_path), []
        with self._client(relay, calls).websocket_connect("/api/ws") as ws:
            assert ws.receive_text() == "in-process"
        assert calls == ["local", 1]  # counted while it runs
        snap = relay.snapshot()
        assert snap["state"] == "local" and snap["reason"] == "gateway_absent:attach_only_windows_service_session"
        assert snap["local_sockets"] == 0  # and released once it closed

    def test_a_named_profiles_fallback_leaves_the_launch_homes_status_alone(self, host, tmp_path, monkeypatch):
        from hermes_cli import web_server_profiles
        from hermes_cli.gateway_runtime import GatewayDiscovery
        host["found"] = GatewayDiscovery("absent")
        monkeypatch.setattr(web_server_profiles, "_resolve_profile_dir", lambda name: tmp_path / "profiles" / name)
        relay, calls = relay_mod.SessionRelay(tmp_path), []
        relay._note(None)  # the launch home's gateway is connected
        with self._client(relay, calls).websocket_connect("/api/ws?profile=sibling") as ws:
            assert ws.receive_text() == "in-process"
        assert calls == ["local", 1]
        snap = relay.snapshot()
        assert (snap["state"], snap["reason"], snap["local_sockets"]) == ("ready", None, 0)

    @pytest.mark.parametrize("found", [
        dict(state="inaccessible", reason_code="gateway_other_session"),  # a gateway runs but refuses this session
        dict(state="starting"),
    ])
    def test_a_gateway_present_but_unusable_is_refused(self, host, tmp_path, found):
        from hermes_cli.gateway_runtime import GatewayDiscovery
        host["found"] = GatewayDiscovery(**found)
        relay, calls = relay_mod.SessionRelay(tmp_path), []
        with self._client(relay, calls).websocket_connect("/api/ws") as ws:
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_text()
        assert calls == [] and closed.value.code == relay_mod.CLOSE_GATEWAY_UNAVAILABLE

    def test_an_unknown_profile_is_still_refused(self, host, tmp_path, monkeypatch):
        from fastapi import HTTPException

        from hermes_cli import web_server_profiles
        from hermes_cli.gateway_runtime import GatewayDiscovery
        host["found"] = GatewayDiscovery("absent")

        def resolve(name):
            raise HTTPException(status_code=404, detail="nope")

        monkeypatch.setattr(web_server_profiles, "_resolve_profile_dir", resolve)
        calls = []
        relay = relay_mod.SessionRelay(tmp_path)
        with self._client(relay, calls).websocket_connect("/api/ws?profile=x") as ws:
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_text()
        assert calls == [] and "profile_unknown" in closed.value.reason

    def test_a_normal_host_never_takes_the_local_path(self, monkeypatch, tmp_path):
        monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: None)

        async def dial(home, subject):
            raise relay_mod.GatewayUnavailable("gateway_inaccessible:runtime_start_failed")

        monkeypatch.setattr(relay_mod, "dial_gateway", dial)
        calls, relay = [], relay_mod.SessionRelay(tmp_path)
        with self._client(relay, calls).websocket_connect("/api/ws") as ws:
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_text()
        assert calls == [] and closed.value.code == relay_mod.CLOSE_GATEWAY_UNAVAILABLE

    def test_local_owner_is_only_absent_plus_an_attach_only_rule(self):
        from hermes_cli.gateway_runtime import GatewayDiscovery
        assert relay_mod._local_owner(GatewayDiscovery("absent", reason_code="attach_only_managed_install"))
        assert not relay_mod._local_owner(GatewayDiscovery("absent"))
        assert not relay_mod._local_owner(GatewayDiscovery("inaccessible", reason_code="attach_only_managed_install"))
        assert not relay_mod._local_owner(GatewayDiscovery("absent", reason_code="profile_runs_elsewhere"))


class TestHostedRoomsStayWithTheGateway:
    """With the relay on, hosted Bot rooms over ``/api/ws`` reach the gateway, which runs its own
    ``HostedRoomService``: serve must not start a second one beside it. An attach-only host keeps it,
    since there serve may be the only owner while no gateway runs."""

    @staticmethod
    def _boot(monkeypatch, *, mode: str, attach_only: str | None) -> list[str]:
        import hermes_cli.web_server as web_server_mod
        from tui_gateway import methods_groups
        started: list[str] = []
        monkeypatch.setattr(web_server_mod, "_warm_gateway_module", lambda: None)
        monkeypatch.setattr(web_server_mod, "_eager_reconcile_own_session_db", lambda: None)
        monkeypatch.setattr(methods_groups, "start_hosted_room_service", lambda *a, **k: started.append("rooms"))
        monkeypatch.setattr(methods_groups, "stop_hosted_room_service", lambda **_kwargs: True)
        monkeypatch.setattr(relay_mod, "sessions_mode", lambda: mode)
        monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: attach_only)
        monkeypatch.setattr(relay_mod.SessionRelay, "start", lambda self: None)
        for key in ("HERMES_DESKTOP", "HERMES_DASHBOARD_SESSION_TOKEN"):
            monkeypatch.delenv(key, raising=False)
        with TestClient(web_server_mod.app, raise_server_exceptions=False):
            pass
        return started

    def test_the_relay_leaves_hosted_rooms_to_the_gateway(self, monkeypatch):
        assert self._boot(monkeypatch, mode="gateway", attach_only=None) == []

    @pytest.mark.parametrize("mode, attach_only", [("legacy", None), ("gateway", "managed_install")])
    def test_without_the_relay_or_on_an_attach_only_host_serve_runs_them(self, monkeypatch, mode, attach_only):
        assert self._boot(monkeypatch, mode=mode, attach_only=attach_only) == ["rooms"]


class TestOlderClientsPrompts:
    """An older client answers only server-to-client ``approval`` / ``clarify`` requests (or sends
    ``approval.respond`` with just ``request_id``); the gateway opens prompts as events and takes
    answers with ``prompt_id`` + ``execution_generation``. The relay translates for that client."""

    SID = "s1"

    @classmethod
    def _event(cls, kind: str, payload: dict) -> str:
        return json.dumps({"jsonrpc": "2.0", "method": "event", "params": {
            "type": kind, "session_id": cls.SID, "execution_generation": 7, "payload": payload}})

    @classmethod
    def _approval(cls, prompt_id: str = "p1") -> str:
        return cls._event("approval.request", {"kind": "approval", "prompt_id": prompt_id, "execution_generation": 7,
                                                "command": "rm -rf x", "description": "delete", "choices": ["once", "deny"]})

    @classmethod
    def _clarify(cls, prompt_id: str = "c1") -> str:
        return cls._event("clarify.request", {"kind": "clarify", "prompt_id": prompt_id, "execution_generation": 7,
                                               "question": "colour?", "choices": ["red", "blue"], "multi_select": False})

    @staticmethod
    def _old_wire():
        from hermes_cli.web_server_session_relay_prompts import OldPromptWire
        wire = OldPromptWire()
        wire.mark_old()
        return wire

    def test_an_old_client_gets_an_approval_request_and_its_answer_reaches_the_gateway(self):
        wire = self._old_wire()
        request = json.loads(wire.to_client(self._approval()))
        assert request == {"jsonrpc": "2.0", "id": "relay-prompt-p1", "method": "approval", "params": {
            "session_id": self.SID, "request_id": "p1", "command": "rm -rf x", "description": "delete",
            "choices": ["once", "deny"]}}
        sent, reply = wire.to_gateway(json.dumps({"jsonrpc": "2.0", "id": "relay-prompt-p1",
                                                  "result": {"choice": "once", "all": False}}))
        assert reply is None
        call = json.loads(sent)
        assert call["method"] == "approval.respond" and call["id"].startswith("relay-answer-")
        assert call["params"] == {"session_id": self.SID, "execution_generation": 7, "prompt_id": "p1", "choice": "once"}
        # The gateway's reply to the relay's own call never reaches the client; the settle is quiet.
        assert wire.to_client(json.dumps({"jsonrpc": "2.0", "id": call["id"], "result": {"status": "resolved"}})) is None
        assert wire.to_client(self._event("approval.settled", {"prompt_id": "p1"})) is None

    def test_an_old_clients_clarify_lock_answers_once(self):
        wire = self._old_wire()
        request = json.loads(wire.to_client(self._clarify()))
        assert request["method"] == "clarify" and request["params"] == {"session_id": self.SID, "questions": [
            {"qid": "c1", "question": "colour?", "choices": ["red", "blue"], "multi_select": False}]}
        sent, reply = wire.to_gateway(json.dumps({"jsonrpc": "2.0", "id": 9, "method": "clarify.lock", "params": {
            "request_id": "relay-prompt-c1", "question_id": "c1", "answer": "blue"}}))
        assert json.loads(reply) == {"jsonrpc": "2.0", "id": 9, "result": {"status": "ok", "remaining": []}}
        assert json.loads(sent)["params"] == {"session_id": self.SID, "execution_generation": 7, "prompt_id": "c1",
                                              "answer": "blue"}
        # The panel's closing response repeats the locked answer: nothing more goes to the gateway.
        assert wire.to_gateway(json.dumps({"jsonrpc": "2.0", "id": "relay-prompt-c1",
                                           "result": {"answers": {"c1": "blue"}}})) == (None, None)

    def test_a_prompt_settled_elsewhere_is_withdrawn_from_the_old_client(self):
        wire = self._old_wire()
        wire.to_client(self._clarify())
        cancel = json.loads(wire.to_client(self._event("clarify.settled", {"prompt_id": "c1"})))
        assert cancel["params"]["type"] == "request.cancel"
        assert cancel["params"]["payload"] == {"id": "relay-prompt-c1", "method": "clarify", "reason": "resolved"}
        # A late answer to the withdrawn request is dropped.
        assert wire.to_gateway(json.dumps({"jsonrpc": "2.0", "id": "relay-prompt-c1",
                                           "result": {"answers": {"c1": "red"}}})) == (None, None)

    def test_an_answer_naming_only_request_id_gets_the_canonical_fields(self):
        from hermes_cli.web_server_session_relay_prompts import OldPromptWire
        wire = OldPromptWire()  # any socket: the fields come from the prompt event it saw
        assert wire.to_client(self._approval()) == self._approval()
        sent, _ = wire.to_gateway(json.dumps({"jsonrpc": "2.0", "id": 4, "method": "approval.respond", "params": {
            "session_id": self.SID, "request_id": "p1", "choice": "session", "all": True}}))
        assert json.loads(sent) == {"jsonrpc": "2.0", "id": 4, "method": "approval.respond", "params": {
            "session_id": self.SID, "execution_generation": 7, "prompt_id": "p1", "choice": "session"}}

    def test_old_wire_answer_preserves_session_profile(self):
        from hermes_cli.web_server_session_relay_prompts import OldPromptWire
        wire = OldPromptWire()
        wire.mark_old()
        # Production receipts carry the authority's filesystem home path in ref.profile_id
        receipt = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {
            "admission_id": "adm-work-1",
            "ref": {"profile_id": "/var/lib/hermes/profiles/work", "session_id": self.SID},
            "status": "queued", "generation": 7}})
        assert wire.to_client(receipt) == receipt
        clarify = json.dumps({"jsonrpc": "2.0", "method": "event", "params": {
            "type": "clarify.request", "session_id": self.SID, "execution_generation": 7,
            "admission_id": "adm-work-1",
            "payload": {"kind": "clarify", "prompt_id": "c1", "execution_generation": 7,
                        "question": "colour?", "choices": ["red", "blue"], "multi_select": False}}})
        assert wire.to_client(clarify) is not None
        sent, _ = wire.to_gateway(json.dumps({"jsonrpc": "2.0", "id": "relay-prompt-c1",
                                              "result": {"answers": {"c1": "blue"}}}))
        answered = json.loads(sent)
        assert answered["method"] == "clarify.respond"
        assert answered["params"]["profile"] == "work"
        assert answered["params"]["answer"] == "blue"

    def test_old_wire_answer_keeps_authoritative_profile_when_same_session_id_interleaves_across_profiles(self):
        from hermes_cli.web_server_session_relay_prompts import OldPromptWire
        wire = OldPromptWire()
        wire.mark_old()
        # Same imported session_id touched first in "work", then in "personal" before the work prompt arrives,
        # using production-shaped absolute home paths in ref.profile_id.
        work_submit = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "prompt.submit",
                                  "params": {"session_id": self.SID, "profile": "work", "text": "from work"}})
        assert wire.to_gateway(work_submit) == (work_submit, None)
        work_receipt = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {
            "admission_id": "adm-work",
            "ref": {"profile_id": "/var/lib/hermes/profiles/work", "session_id": self.SID},
            "status": "started", "generation": 7}})
        assert wire.to_client(work_receipt) == work_receipt

        personal_submit = json.dumps({"jsonrpc": "2.0", "id": 2, "method": "prompt.submit",
                                      "params": {"session_id": self.SID, "profile": "personal", "text": "from personal"}})
        assert wire.to_gateway(personal_submit) == (personal_submit, None)
        personal_receipt = json.dumps({"jsonrpc": "2.0", "id": 2, "result": {
            "admission_id": "adm-personal",
            "ref": {"profile_id": "/var/lib/hermes/profiles/personal", "session_id": self.SID},
            "status": "started", "generation": 3}})
        assert wire.to_client(personal_receipt) == personal_receipt

        # The prompt event belongs to the work admission, not the most recently touched profile
        work_prompt = json.dumps({"jsonrpc": "2.0", "method": "event", "params": {
            "type": "approval.request", "session_id": self.SID, "execution_generation": 7,
            "admission_id": "adm-work",
            "payload": {"kind": "approval", "prompt_id": "p-work", "execution_generation": 7,
                        "command": "rm -rf x", "description": "delete", "choices": ["once", "deny"]}}})
        assert wire.to_client(work_prompt) is not None
        sent, _ = wire.to_gateway(json.dumps({"jsonrpc": "2.0", "id": "relay-prompt-p-work",
                                              "result": {"choice": "once"}}))
        answered = json.loads(sent)
        assert answered["method"] == "approval.respond"
        assert answered["params"]["profile"] == "work"
        assert answered["params"]["prompt_id"] == "p-work"

    def test_old_wire_answer_resolves_profile_from_session_info_pending_snapshot(self):
        from hermes_cli.web_server_session_relay_prompts import OldPromptWire
        wire = OldPromptWire()
        wire.mark_old()
        # Viewer attaches to an already-running turn in a sibling profile via session.info pending list
        info = json.dumps({"jsonrpc": "2.0", "method": "event", "params": {
            "type": "session.info", "session_id": self.SID,
            "payload": {"pending": [{"admission_id": "adm-ops",
                                     "ref": {"profile_id": "/var/lib/hermes/profiles/ops", "session_id": self.SID},
                                     "status": "started", "generation": 4}]}}})
        assert wire.to_client(info) == info
        prompt = json.dumps({"jsonrpc": "2.0", "method": "event", "params": {
            "type": "clarify.request", "session_id": self.SID, "execution_generation": 4,
            "admission_id": "adm-ops",
            "payload": {"kind": "clarify", "prompt_id": "c-ops", "execution_generation": 4,
                        "question": "env?", "choices": ["staging", "prod"], "multi_select": False}}})
        assert wire.to_client(prompt) is not None
        sent, _ = wire.to_gateway(json.dumps({"jsonrpc": "2.0", "id": "relay-prompt-c-ops",
                                              "result": {"answers": {"c-ops": "staging"}}}))
        answered = json.loads(sent)
        assert answered["method"] == "clarify.respond"
        assert answered["params"]["profile"] == "ops"
        assert answered["params"]["answer"] == "staging"

    def test_old_wire_answer_omits_profile_for_unrecognized_home_path(self):
        from hermes_cli.web_server_session_relay_prompts import OldPromptWire
        wire = OldPromptWire()
        wire.mark_old()
        receipt = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {
            "admission_id": "adm-unknown",
            "ref": {"profile_id": "/tmp/not-a-hermes-profile-home", "session_id": self.SID},
            "status": "started", "generation": 7}})
        assert wire.to_client(receipt) == receipt
        prompt = json.dumps({"jsonrpc": "2.0", "method": "event", "params": {
            "type": "approval.request", "session_id": self.SID, "execution_generation": 7,
            "admission_id": "adm-unknown",
            "payload": {"kind": "approval", "prompt_id": "p-unk", "execution_generation": 7,
                        "command": "rm -rf x", "description": "delete", "choices": ["once", "deny"]}}})
        assert wire.to_client(prompt) is not None
        sent, _ = wire.to_gateway(json.dumps({"jsonrpc": "2.0", "id": "relay-prompt-p-unk",
                                              "result": {"choice": "once"}}))
        answered = json.loads(sent)
        assert answered["method"] == "approval.respond"
        assert "profile" not in answered["params"]

    def test_old_wire_answer_routes_through_host_scoped_dispatcher_for_sibling_and_default_homes(
        self, tmp_path, monkeypatch
    ):
        """End-to-end routability: production receipts with absolute home paths translate to
        canonical profile selectors that a real host-scoped AuthorityConnection routes cleanly."""
        import asyncio
        from pathlib import Path
        from gateway.config import Platform
        from gateway.run_runtime import initialize_gateway_runtime
        from gateway.runtime_ownership import process_ownership
        from gateway.session import SessionSource
        from gateway.session_authorities import authority_for_profile_id, owner_scope
        from gateway.session_authority import LiveSession
        from gateway.session_controls import AuthorityConnection
        from hermes_cli.web_server_session_relay_prompts import OldPromptWire
        from persistence_assembly import close_stores_under
        from tests.fixtures.storage_seed import seed_session
        from tests.gateway.test_session_authorities_multiplex import _reserve_homes, _runner

        class _Transport:
            def write(self, frame):
                return True

            def close(self):
                pass

        async def exercise():
            root, homes = _reserve_homes(tmp_path, monkeypatch)
            process_ownership.reserve([home for _, home in homes])
            connection, runner = None, None
            try:
                runner = _runner(root, homes)
                await initialize_gateway_runtime(runner)
                root_id = str(root.resolve())
                beta_id = str(next(home for name, home in homes if name == "beta").resolve())
                root_auth = authority_for_profile_id(runner, root_id)
                beta_auth = authority_for_profile_id(runner, beta_id)

                # Same session_id in both authorities to also exercise cross-profile disambiguation.
                for auth in (root_auth, beta_auth):
                    seed_session(auth.persistence, self.SID, "telegram")
                    auth.sessions[self.SID] = LiveSession(
                        SessionSource(platform=Platform.TELEGRAM, chat_id=f"chat-{auth.profile_id}",
                                      user_id="uid:operator"),
                        "route",
                    )

                store = runner.session_ticket_store
                ticket = store.mint(profile_id=root_id, subject="uid:operator",
                                    purpose="interactive", scope="host")
                grant = store.redeem(ticket, profile_id=None, purpose="interactive")
                identity = {"user_id": grant["subject"], "provider": "local",
                            "profile_id": grant["profile_id"], "instance_id": grant["instance_id"],
                            "capabilities": grant["capabilities"], "native_bootstrap": True,
                            "profile_scope": grant.get("scope", "profile")}
                with owner_scope(root_auth):
                    connection = AuthorityConnection(root_auth, _Transport(), identity, operator=True)
                    # Subscribe the host-scoped connection to the same session_id on both profiles.
                    for sel in ("beta", "default"):
                        resumed = await connection.dispatch({
                            "jsonrpc": "2.0", "id": f"resume-{sel}", "method": "session.resume",
                            "params": {"session_id": self.SID, "profile": sel}})
                        assert "error" not in resumed, resumed

                wire = OldPromptWire()
                wire.mark_old()

                # 1. Sibling profile receipt carrying production-shaped absolute home path
                beta_resolved = []
                beta_live = beta_auth.sessions[self.SID]
                beta_live.controls.pending["p-beta"] = (
                    "route", {"kind": "approval", "prompt_id": "p-beta",
                              "execution_generation": 7, "choices": ["once", "deny"]})
                beta_live.controls.remote_responders["p-beta"] = (
                    lambda kind, pid, val: beta_resolved.append((kind, pid, val)))
                beta_auth.executing[self.SID] = 7

                beta_receipt = json.dumps({"jsonrpc": "2.0", "id": 1, "result": {
                    "admission_id": "adm-beta",
                    "ref": {"profile_id": beta_id, "session_id": self.SID},
                    "status": "started", "generation": 7}})
                assert wire.to_client(beta_receipt) == beta_receipt

                # Interleave a default-profile receipt for the same session_id before beta's prompt opens
                root_resolved = []
                root_live = root_auth.sessions[self.SID]
                root_live.controls.pending["c-root"] = (
                    "route", {"kind": "clarify", "prompt_id": "c-root",
                              "execution_generation": 3, "question": "q?", "choices": ["yes"]})
                root_live.controls.remote_responders["c-root"] = (
                    lambda kind, pid, val: root_resolved.append((kind, pid, val)))
                root_auth.executing[self.SID] = 3

                root_receipt = json.dumps({"jsonrpc": "2.0", "id": 2, "result": {
                    "admission_id": "adm-root",
                    "ref": {"profile_id": root_id, "session_id": self.SID},
                    "status": "started", "generation": 3}})
                assert wire.to_client(root_receipt) == root_receipt

                # Emit old-wire answer for beta's approval and dispatch through real host-scoped connection
                beta_event = json.dumps({"jsonrpc": "2.0", "method": "event", "params": {
                    "type": "approval.request", "session_id": self.SID, "execution_generation": 7,
                    "admission_id": "adm-beta",
                    "payload": {"kind": "approval", "prompt_id": "p-beta", "execution_generation": 7,
                                "command": "ls", "description": "list", "choices": ["once", "deny"]}}})
                assert wire.to_client(beta_event) is not None
                beta_sent, _ = wire.to_gateway(json.dumps({"jsonrpc": "2.0", "id": "relay-prompt-p-beta",
                                                           "result": {"choice": "once"}}))
                beta_call = json.loads(beta_sent)
                assert beta_call["params"]["profile"] == "beta"
                with owner_scope(root_auth):
                    beta_reply = await connection.dispatch(beta_call)
                assert "error" not in beta_reply, beta_reply
                assert beta_reply["result"] == {"status": "resolved", "prompt_id": "p-beta"}
                assert beta_resolved == [("approval", "p-beta", "once")]

                # 2. Same-profile (default home) receipt also translates to routable "default" selector
                root_event = json.dumps({"jsonrpc": "2.0", "method": "event", "params": {
                    "type": "clarify.request", "session_id": self.SID, "execution_generation": 3,
                    "admission_id": "adm-root",
                    "payload": {"kind": "clarify", "prompt_id": "c-root", "execution_generation": 3,
                                "question": "q?", "choices": ["yes"], "multi_select": False}}})
                assert wire.to_client(root_event) is not None
                root_sent, _ = wire.to_gateway(json.dumps({"jsonrpc": "2.0", "id": "relay-prompt-c-root",
                                                           "result": {"answers": {"c-root": "yes"}}}))
                root_call = json.loads(root_sent)
                assert root_call["params"]["profile"] == "default"
                with owner_scope(root_auth):
                    root_reply = await connection.dispatch(root_call)
                assert "error" not in root_reply, root_reply
                assert root_reply["result"] == {"status": "resolved", "prompt_id": "c-root"}
                assert root_resolved == [("clarify", "c-root", "yes")]
            finally:
                if connection is not None:
                    with owner_scope(connection.authority):
                        await connection.close()
                for auth in list(getattr(runner, "session_authorities", []) or []):
                    close_stores_under(auth.persistence.scope.profile_dir)
                for _, home in homes:
                    process_ownership.release(Path(home))

        asyncio.run(exercise())

    def test_a_current_client_gets_every_frame_unchanged(self):
        from hermes_cli.web_server_session_relay_prompts import OldPromptWire
        wire = OldPromptWire()
        for frame in (self._approval(), self._clarify(), self._event("clarify.settled", {"prompt_id": "c1"})):
            assert wire.to_client(frame) == frame
        canonical = json.dumps({"jsonrpc": "2.0", "id": 5, "method": "approval.respond", "params": {
            "session_id": self.SID, "execution_generation": 7, "prompt_id": "p1", "choice": "once"}})
        assert wire.to_gateway(canonical) == (canonical, None)

    def test_the_pipe_translates_for_a_client_that_sent_an_old_shape(self, piped, gateway):
        client, _ = piped
        with client.websocket_connect("/api/ws") as ws:
            ws.receive_text()  # ready
            ws.send_text(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "prompt.submit",
                                     "params": {"session_id": self.SID, "text": "hi"}}))
            ws.receive_text()  # the echo
            ws.send_text(self._approval())  # the echo gateway sends it back: a prompt opening
            request = json.loads(ws.receive_text())
            assert (request["method"], request["id"]) == ("approval", "relay-prompt-p1")
            ws.send_text(json.dumps({"jsonrpc": "2.0", "id": "relay-prompt-p1", "result": {"choice": "deny"}}))
            answered = json.loads(ws.receive_text())  # echoed back: the call the gateway received
            assert answered["method"] == "approval.respond"
            assert answered["params"] == {"session_id": self.SID, "execution_generation": 7, "prompt_id": "p1",
                                          "choice": "deny"}
            ws.close()
            assert gateway.done.wait(10)

    def test_the_pipe_leaves_a_current_client_alone(self, piped, gateway):
        client, _ = piped
        with client.websocket_connect("/api/ws") as ws:
            ws.receive_text()
            ws.send_text(self._approval())
            assert ws.receive_text() == self._approval()
            ws.close()
            assert gateway.done.wait(10)

    # Compact, as a browser's JSON.stringify sends it.
    CANONICAL_CREATE = ('{"jsonrpc":"2.0","id":1,"method":"session.create","params":{"source":"gui","cwd":"/w",'
                        '"profile":"default","reasoning":"high","request_id":"r"}}')

    def test_a_canonical_create_passes_byte_for_byte_and_is_the_same_frame(self):
        """Review finding: a current client's create was re-serialized, which read as an old shape."""
        assert relay_mod.fix_up_old_shape(self.CANONICAL_CREATE) is self.CANONICAL_CREATE

    def test_the_pipe_forwards_a_canonical_create_unchanged(self, piped, gateway):
        client, _ = piped
        with client.websocket_connect("/api/ws") as ws:
            ws.receive_text()
            ws.send_text(self.CANONICAL_CREATE)
            assert ws.receive_text() == self.CANONICAL_CREATE
            ws.close()
            assert gateway.done.wait(10)
        assert gateway.received == [self.CANONICAL_CREATE]

    def test_a_current_client_that_creates_a_session_still_gets_its_prompts_unchanged(self, piped, gateway):
        """Review finding: Desktop, the Webapp and the mobile apps all send a canonical create; their
        socket must stay unmarked, so approval and clarify events reach them as events."""
        client, _ = piped
        with client.websocket_connect("/api/ws") as ws:
            ws.receive_text()
            ws.send_text(self.CANONICAL_CREATE)
            ws.receive_text()  # the echo
            for event in (self._approval(), self._clarify()):
                ws.send_text(event)  # echoed back: a prompt opening
                assert ws.receive_text() == event
            ws.close()
            assert gateway.done.wait(10)

    def test_a_legacy_create_still_marks_the_socket_old(self, piped, gateway):
        client, _ = piped
        with client.websocket_connect("/api/ws") as ws:
            ws.receive_text()
            ws.send_text(json.dumps({"jsonrpc": "2.0", "id": 1, "method": "session.create",
                                     "params": {"source": "desktop", "cols": 96}}))
            assert json.loads(ws.receive_text())["params"] == {"source": "gui"}
            ws.send_text(self._approval())
            assert json.loads(ws.receive_text())["method"] == "approval"
            ws.send_text(self._clarify())
            assert json.loads(ws.receive_text())["method"] == "clarify"
            ws.close()
            assert gateway.done.wait(10)


class _SilentClient:
    """An accepted client socket that sends nothing and stays connected: it waits for the relay's verdict."""

    query_params: dict = {}

    def __init__(self) -> None:
        self.closed: list[tuple[int, str]] = []

    async def accept(self, subprotocol=None) -> None:
        pass

    async def receive(self) -> dict:
        import asyncio
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed.append((code, reason))


class TestClientDialAnswersBeforeTheClientGivesUp:
    """Desktop and the shared client stop waiting 15 s after dialing when no ``gateway.ready`` came. A
    client's own dial must end in a named 4513 before then, or the client shows a bare readiness timeout
    and never learns the gateway's state. ``raising=False``: the budget names are new to this fix."""

    def test_a_gateway_stuck_starting_is_refused_with_its_state_inside_the_budget(self, monkeypatch, tmp_path):
        import asyncio

        from hermes_cli import gateway_runtime
        from hermes_cli.gateway_runtime import GatewayDiscovery
        released = threading.Event()
        timeouts: list[float | None] = []

        def ensure(home, *, timeout=None, idle_exit=False, sessions_only=False):
            timeouts.append(timeout)
            return GatewayDiscovery("inaccessible", reason_code="test_over") if released.is_set() \
                else GatewayDiscovery("starting")

        monkeypatch.setattr(relay_mod, "_CLIENT_DIAL_S", 0.5, raising=False)
        monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: None)
        monkeypatch.setattr(gateway_runtime, "run_elsewhere_verdict", lambda home: None)
        monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime", ensure)

        async def scenario():
            ws = _SilentClient()
            try:
                await asyncio.wait_for(relay_mod.SessionRelay(tmp_path).relay(ws, None, None), 5.0)
            finally:
                released.set()  # lets a resolve still looping in its thread end
            return ws

        ws = asyncio.run(scenario())
        assert ws.closed == [(relay_mod.CLOSE_GATEWAY_UNAVAILABLE, "gateway_unavailable: gateway_starting:not_ready")]
        assert timeouts and all(t is not None and t <= 0.5 for t in timeouts)

    def test_a_dial_that_never_answers_is_cut_off_and_a_late_socket_is_closed(self, monkeypatch, tmp_path):
        import asyncio
        late_closes: list[int] = []

        class _LateGateway:
            async def close(self, code: int = 1000, reason: str = "") -> None:
                late_closes.append(code)

        async def stalled(home, subject):
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                return _LateGateway()  # the connect finished just as the dial was cut off
            raise AssertionError("unreachable")

        monkeypatch.setattr(relay_mod, "dial_gateway", stalled)
        monkeypatch.setattr(relay_mod, "_CLIENT_DIAL_S", 0.2, raising=False)
        monkeypatch.setattr(relay_mod, "_CLIENT_DIAL_GRACE_S", 0.1, raising=False)

        async def scenario():
            ws = _SilentClient()
            await asyncio.wait_for(relay_mod.SessionRelay(tmp_path).relay(ws, None, None), 5.0)
            return ws

        ws = asyncio.run(scenario())
        assert ws.closed == [(relay_mod.CLOSE_GATEWAY_UNAVAILABLE, "gateway_unavailable: dial_timeout")]
        assert late_closes == [1000]

    def test_the_keeper_keeps_the_whole_settle_wait(self, monkeypatch, tmp_path):
        import asyncio

        from hermes_cli.gateway_runtime import GatewayDiscovery
        settles: list[float | None] = []

        def resolve(home, settle_s=None, *, start=True):
            settles.append(settle_s)
            return GatewayDiscovery("absent", reason_code="not_running")

        monkeypatch.setattr(relay_mod, "_resolve_gateway", resolve)
        with pytest.raises(relay_mod.GatewayUnavailable):
            asyncio.run(relay_mod.dial_gateway(tmp_path, None, start=False))
        assert len(settles) == 1
        assert settles[0] is None or settles[0] == relay_mod._SETTLE_S


class TestDialDisconnectAndPipeLocking:
    """Concurrent client disconnect / early-frame buffering during dial, and _pipe send locking & drop handling."""

    def test_client_disconnect_while_dial_pending_cancels_dial_without_leaking_socket(self, monkeypatch, tmp_path):
        import asyncio

        dial_started = asyncio.Event()
        client_disconnect = asyncio.Event()
        dial_cancelled = False
        leaked_sockets: list[object] = []

        async def slow_dial(home, subject):
            nonlocal dial_cancelled
            dial_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                dial_cancelled = True
                raise
            sock = object()
            leaked_sockets.append(sock)
            return sock

        class _Ws:
            query_params: dict = {}

            def __init__(self) -> None:
                self.accepted = False
                self.closed: list[tuple[int, str]] = []

            async def accept(self, subprotocol=None) -> None:
                self.accepted = True

            async def receive(self) -> dict:
                await client_disconnect.wait()
                return {"type": "websocket.disconnect", "code": 1001, "reason": "tab closed"}

            async def close(self, code: int = 1000, reason: str = "") -> None:
                self.closed.append((code, reason))

        monkeypatch.setattr(relay_mod, "dial_gateway", slow_dial)

        async def scenario():
            relay = relay_mod.SessionRelay(tmp_path)
            ws = _Ws()
            task = asyncio.create_task(relay.relay(ws, None, None))
            await asyncio.wait_for(dial_started.wait(), 2.0)
            client_disconnect.set()
            await asyncio.wait_for(task, 2.0)
            return ws

        ws = asyncio.run(scenario())
        assert ws.accepted is True
        assert dial_cancelled is True
        assert leaked_sockets == []
        assert ws.closed == []

    def test_client_disconnect_racing_dial_completion_closes_gateway_socket(self, monkeypatch, tmp_path):
        import asyncio

        dial_started = asyncio.Event()
        release_dial = asyncio.Event()
        client_disconnect = asyncio.Event()
        events: list[str] = []

        class _FakeGw:
            hermes_api_origin = None
            close_code = None
            close_reason = None

            async def close(self, code: int = 1000, reason: str = "") -> None:
                events.append(f"gw_closed:{code}")

            def __aiter__(self):
                events.append("piped")
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        async def racing_dial(home, subject):
            dial_started.set()
            await release_dial.wait()
            return _FakeGw()

        class _Ws:
            query_params: dict = {}

            async def accept(self, subprotocol=None) -> None:
                pass

            async def receive(self) -> dict:
                await client_disconnect.wait()
                return {"type": "websocket.disconnect", "code": 1001, "reason": ""}

            async def close(self, code: int = 1000, reason: str = "") -> None:
                events.append(f"ws_closed:{code}")

        monkeypatch.setattr(relay_mod, "dial_gateway", racing_dial)

        async def scenario():
            relay = relay_mod.SessionRelay(tmp_path)
            task = asyncio.create_task(relay.relay(_Ws(), None, None))
            await asyncio.wait_for(dial_started.wait(), 2.0)
            # Both complete on the same turn: disconnect wins and closes the gateway socket.
            release_dial.set()
            client_disconnect.set()
            await asyncio.wait_for(task, 2.0)

        asyncio.run(scenario())
        assert "gw_closed:1000" in events
        assert "piped" not in events

    def test_early_client_frames_during_dial_are_buffered_and_forwarded_in_order(self, monkeypatch, tmp_path):
        import asyncio

        allow_dial = asyncio.Event()
        all_early_read = asyncio.Event()
        got_all_frames = asyncio.Event()
        early_frames = [
            json.dumps({"jsonrpc": "2.0", "id": 1, "method": "client.hello", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 2, "method": "gateway.ping", "params": {}}),
            json.dumps({"jsonrpc": "2.0", "id": 3, "method": "session.create",
                        "params": {"close_on_disconnect": True, "source": "tool"}}),
        ]

        class _FakeGw:
            hermes_api_origin = None
            close_code = None
            close_reason = None

            def __init__(self) -> None:
                self.sent: list[object] = []
                self.closed_event = asyncio.Event()

            async def send(self, data) -> None:
                self.sent.append(data)
                if len(self.sent) >= len(early_frames):
                    got_all_frames.set()

            async def close(self, code: int = 1000, reason: str = "") -> None:
                self.closed_event.set()

            def __aiter__(self):
                return self

            async def __anext__(self):
                await self.closed_event.wait()
                raise StopAsyncIteration

        gw = _FakeGw()

        async def delayed_dial(home, subject):
            await allow_dial.wait()
            return gw

        class _Ws:
            query_params: dict = {}

            def __init__(self) -> None:
                self.inbox: asyncio.Queue[dict] = asyncio.Queue()
                self.reads = 0

            async def accept(self, subprotocol=None) -> None:
                pass

            async def receive(self) -> dict:
                if self.reads == len(early_frames):
                    all_early_read.set()
                msg = await self.inbox.get()
                self.reads += 1
                return msg

            async def send_text(self, data: str) -> None:
                pass

            async def close(self, code: int = 1000, reason: str = "") -> None:
                pass

        monkeypatch.setattr(relay_mod, "dial_gateway", delayed_dial)

        async def scenario():
            relay = relay_mod.SessionRelay(tmp_path)
            ws = _Ws()
            for frame in early_frames:
                ws.inbox.put_nowait({"type": "websocket.receive", "text": frame})
            task = asyncio.create_task(relay.relay(ws, None, None))
            # Frames must be read and buffered BEFORE dial_gateway completes.
            await asyncio.wait_for(all_early_read.wait(), 2.0)
            allow_dial.set()
            await asyncio.wait_for(got_all_frames.wait(), 2.0)
            ws.inbox.put_nowait({"type": "websocket.disconnect", "code": 1000, "reason": ""})
            await asyncio.wait_for(task, 2.0)

        asyncio.run(scenario())
        assert len(gw.sent) == 3
        assert gw.sent[0] == early_frames[0]
        assert gw.sent[1] == early_frames[1]
        # Frame 3 went through fix_up_old_shape (close_on_disconnect dropped).
        assert json.loads(gw.sent[2])["params"] == {"source": "tool"}

    def test_early_frames_past_buffer_limit_pause_reading_and_deliver_all_in_order(self, monkeypatch, tmp_path):
        import asyncio

        dial_started = asyncio.Event()
        release_dial = asyncio.Event()
        received_by_gateway: list[str] = []
        total_frames = relay_mod._MAX_EARLY_FRAMES + 5

        class _FakeGateway:
            async def send(self, data):
                received_by_gateway.append(data)

            async def close(self, code=1000, reason=""):
                pass

            def __aiter__(self):
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        async def slow_dial(home, subject):
            dial_started.set()
            await release_dial.wait()
            return _FakeGateway()

        class _Ws:
            query_params: dict = {}

            def __init__(self) -> None:
                self.closed: list[tuple[int, str]] = []
                self.delivered = 0

            async def accept(self, subprotocol=None) -> None:
                pass

            async def receive(self) -> dict:
                await dial_started.wait()
                if self.delivered < total_frames:
                    self.delivered += 1
                    idx = self.delivered
                    if idx == relay_mod._MAX_EARLY_FRAMES:
                        release_dial.set()
                    return {"type": "websocket.receive", "text": f'{{"jsonrpc":"2.0","id":{idx},"method":"ping"}}'}
                return {"type": "websocket.disconnect", "code": 1000}

            async def close(self, code: int = 1000, reason: str = "") -> None:
                self.closed.append((code, reason))

        monkeypatch.setattr(relay_mod, "dial_gateway", slow_dial)

        async def scenario():
            relay = relay_mod.SessionRelay(tmp_path)
            ws = _Ws()
            await asyncio.wait_for(relay.relay(ws, None, None), 2.0)
            return ws

        ws = asyncio.run(scenario())
        assert [json.loads(f)["id"] for f in received_by_gateway] == list(range(1, total_frames + 1))
        assert not any(code == 1008 for code, _ in ws.closed), ws.closed

    def test_pipe_serializes_clarify_lock_reply_and_gateway_send_text(self, tmp_path):
        import asyncio

        first_send_entered = asyncio.Event()
        release_first_send = asyncio.Event()
        clarify_read = asyncio.Event()
        both_sent = asyncio.Event()
        sent_to_client: list[str] = []
        active_sends = 0
        max_concurrent_sends = 0

        clarify_event = json.dumps({
            "jsonrpc": "2.0", "method": "event",
            "params": {
                "type": "clarify.request", "session_id": "s1", "execution_generation": 1,
                "payload": {"kind": "clarify", "prompt_id": "c1", "execution_generation": 1,
                            "question": "pick?", "choices": ["a", "b"], "multi_select": False},
            },
        })
        old_create = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "session.create", "params": {"cols": 80}})
        clarify_lock = json.dumps({
            "jsonrpc": "2.0", "id": 9, "method": "clarify.lock",
            "params": {"request_id": "relay-prompt-c1", "question_id": "c1", "answer": "a"},
        })
        gw_frame = json.dumps({"jsonrpc": "2.0", "method": "event", "params": {"type": "message.delta", "payload": {}}})

        class _FakeGw:
            close_code = None
            close_reason = None

            def __init__(self) -> None:
                self.inbox: asyncio.Queue[str | None] = asyncio.Queue()
                self.sent: list[object] = []
                self.got_old_create = asyncio.Event()

            async def send(self, data) -> None:
                self.sent.append(data)
                if len(self.sent) == 1:
                    self.got_old_create.set()

            async def close(self, code: int = 1000, reason: str = "") -> None:
                self.inbox.put_nowait(None)

            def __aiter__(self):
                return self

            async def __anext__(self):
                item = await self.inbox.get()
                if item is None:
                    raise StopAsyncIteration
                return item

        class _Ws:
            query_params: dict = {}

            def __init__(self) -> None:
                self.inbox: asyncio.Queue[dict] = asyncio.Queue()
                self.got_clarify_prompt = asyncio.Event()

            async def receive(self) -> dict:
                msg = await self.inbox.get()
                if isinstance(msg.get("text"), str) and '"clarify.lock"' in msg["text"]:
                    clarify_read.set()
                return msg

            async def send_text(self, data: str) -> None:
                nonlocal active_sends, max_concurrent_sends
                active_sends += 1
                max_concurrent_sends = max(max_concurrent_sends, active_sends)
                try:
                    if data == gw_frame:
                        first_send_entered.set()
                        await release_first_send.wait()
                    sent_to_client.append(data)
                    if '"relay-prompt-c1"' in data:
                        self.got_clarify_prompt.set()
                    if gw_frame in sent_to_client and any('"remaining"' in s for s in sent_to_client):
                        both_sent.set()
                finally:
                    active_sends -= 1

            async def send_bytes(self, data: bytes) -> None:
                pass

            async def close(self, code: int = 1000, reason: str = "") -> None:
                pass

        async def scenario():
            relay = relay_mod.SessionRelay(tmp_path)
            ws, gw = _Ws(), _FakeGw()
            pipe = asyncio.create_task(relay._pipe(ws, gw))
            # 1. Mark client old and open a clarify prompt.
            ws.inbox.put_nowait({"type": "websocket.receive", "text": old_create})
            await asyncio.wait_for(gw.got_old_create.wait(), 2.0)
            gw.inbox.put_nowait(clarify_event)
            await asyncio.wait_for(ws.got_clarify_prompt.wait(), 2.0)
            # 2. Pause gateway_to_client inside ws.send_text, then fire clarify.lock.
            gw.inbox.put_nowait(gw_frame)
            await asyncio.wait_for(first_send_entered.wait(), 2.0)
            ws.inbox.put_nowait({"type": "websocket.receive", "text": clarify_lock})
            await asyncio.wait_for(clarify_read.wait(), 2.0)
            await asyncio.sleep(0)
            await asyncio.sleep(0)
            release_first_send.set()
            await asyncio.wait_for(both_sent.wait(), 2.0)
            ws.inbox.put_nowait({"type": "websocket.disconnect", "code": 1000, "reason": ""})
            await asyncio.wait_for(pipe, 2.0)

        asyncio.run(scenario())
        assert max_concurrent_sends == 1, f"concurrent ws.send_text detected: {max_concurrent_sends}"

    def test_client_drop_during_gateway_send_reports_client_close_not_relay_1011(self, tmp_path, caplog):
        import asyncio
        import logging

        send_failed = asyncio.Event()

        class _FakeGw:
            close_code = None
            close_reason = None

            def __init__(self) -> None:
                self.closed: list[tuple[int, str]] = []
                self._yielded = False

            async def send(self, data) -> None:
                pass

            async def close(self, code: int = 1000, reason: str = "") -> None:
                self.closed.append((code, reason))

            def __aiter__(self):
                return self

            async def __anext__(self):
                if not self._yielded:
                    self._yielded = True
                    return '{"jsonrpc":"2.0","method":"event","params":{"type":"tick","payload":{}}}'
                await asyncio.Event().wait()

        class _Ws:
            query_params: dict = {}

            def __init__(self) -> None:
                self.closed: list[tuple[int, str]] = []

            async def receive(self) -> dict:
                await send_failed.wait()
                return {"type": "websocket.disconnect", "code": 1001, "reason": "client gone"}

            async def send_text(self, data: str) -> None:
                send_failed.set()
                raise RuntimeError('Cannot call "send" once a close message has been sent.')

            async def send_bytes(self, data: bytes) -> None:
                pass

            async def close(self, code: int = 1000, reason: str = "") -> None:
                self.closed.append((code, reason))

        async def scenario():
            relay = relay_mod.SessionRelay(tmp_path)
            ws, gw = _Ws(), _FakeGw()
            await asyncio.wait_for(relay._pipe(ws, gw), 2.0)
            return ws, gw

        with caplog.at_level(logging.DEBUG, logger="hermes_cli.web_server"):
            ws, gw = asyncio.run(scenario())

        assert ws.closed == []
        assert gw.closed == [(1001, "client gone")]
        assert not any("relay closed code=1011" in rec.getMessage() for rec in caplog.records)
        assert any("client closed code=1001" in rec.getMessage() for rec in caplog.records)

    def test_forwarded_early_and_pending_frames_are_released_while_the_pipe_stays_open(self, monkeypatch, tmp_path):
        """An upload sent during a slow dial is not kept alive by the relay after it was forwarded."""
        import asyncio
        import gc
        import weakref

        class _Msg(dict):
            pass

        class _Blob:  # stands in for an attachment-sized payload
            pass

        refs: list[weakref.ref] = []
        dial_started = asyncio.Event()
        release_dial = asyncio.Event()
        reader_waiting = asyncio.Event()
        all_forwarded = asyncio.Event()

        def frame() -> _Msg:
            blob = _Blob()
            msg = _Msg(type="websocket.receive", bytes=blob)
            refs.extend((weakref.ref(msg), weakref.ref(blob)))
            return msg

        class _FakeGw:
            hermes_api_origin = None
            close_code = None
            close_reason = None

            def __init__(self) -> None:
                self.sent = 0
                self.closed = asyncio.Event()

            async def send(self, data) -> None:
                self.sent += 1

            async def close(self, code: int = 1000, reason: str = "") -> None:
                self.closed.set()

            def __aiter__(self):
                return self

            async def __anext__(self):
                await self.closed.wait()
                raise StopAsyncIteration

        gw = _FakeGw()

        async def slow_dial(home, subject):
            dial_started.set()
            await release_dial.wait()
            return gw

        class _Ws:
            query_params: dict = {}

            def __init__(self) -> None:
                self.inbox: asyncio.Queue = asyncio.Queue()
                self.reads = 0

            async def accept(self, subprotocol=None) -> None:
                pass

            async def receive(self) -> dict:
                if self.reads in (2, 3):
                    reader_waiting.set()
                if self.reads == 3 and gw.sent == 3:
                    all_forwarded.set()
                msg = await self.inbox.get()
                self.reads += 1
                return msg

            async def close(self, code: int = 1000, reason: str = "") -> None:
                pass

        monkeypatch.setattr(relay_mod, "dial_gateway", slow_dial)

        async def scenario():
            relay = relay_mod.SessionRelay(tmp_path)
            ws = _Ws()
            task = asyncio.create_task(relay.relay(ws, None, None))
            await asyncio.wait_for(dial_started.wait(), 2.0)
            ws.inbox.put_nowait(frame())
            ws.inbox.put_nowait(frame())
            await asyncio.wait_for(reader_waiting.wait(), 2.0)  # both buffered, the next read pending
            release_dial.set()
            ws.inbox.put_nowait(frame())  # taken by the read handed to the pipe
            await asyncio.wait_for(all_forwarded.wait(), 2.0)
            gc.collect()
            alive = [ref() is not None for ref in refs]
            ws.inbox.put_nowait({"type": "websocket.disconnect", "code": 1000, "reason": ""})
            await asyncio.wait_for(task, 2.0)
            return alive

        alive = asyncio.run(scenario())
        assert gw.sent == 3
        assert alive == [False] * 6, alive

    def test_client_drop_during_clarify_reply_reports_client_close_not_relay_1011(self, tmp_path, caplog):
        import asyncio
        import logging

        reply_failed = asyncio.Event()
        old_create = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "session.create", "params": {"cols": 80}})
        clarify_event = json.dumps({
            "jsonrpc": "2.0", "method": "event",
            "params": {
                "type": "clarify.request", "session_id": "s1", "execution_generation": 1,
                "payload": {"kind": "clarify", "prompt_id": "c1", "execution_generation": 1,
                            "question": "pick?", "choices": ["a", "b"], "multi_select": False},
            },
        })
        clarify_lock = json.dumps({
            "jsonrpc": "2.0", "id": 9, "method": "clarify.lock",
            "params": {"request_id": "relay-prompt-c1", "question_id": "c1", "answer": "a"},
        })

        class _FakeGw:
            close_code = None
            close_reason = None

            def __init__(self) -> None:
                self.inbox: asyncio.Queue = asyncio.Queue()
                self.closed: list[tuple[int, str]] = []
                self.got_old_create = asyncio.Event()

            async def send(self, data) -> None:
                self.got_old_create.set()

            async def close(self, code: int = 1000, reason: str = "") -> None:
                self.closed.append((code, reason))

            def __aiter__(self):
                return self

            async def __anext__(self):
                return await self.inbox.get()

        class _Ws:
            query_params: dict = {}

            def __init__(self) -> None:
                self.inbox: asyncio.Queue = asyncio.Queue()
                self.closed: list[tuple[int, str]] = []
                self.got_clarify_prompt = asyncio.Event()

            async def receive(self) -> dict:
                return await self.inbox.get()

            async def send_text(self, data: str) -> None:
                if '"remaining"' in data:  # the relay's own clarify.lock reply
                    reply_failed.set()
                    self.inbox.put_nowait({"type": "websocket.disconnect", "code": 1001, "reason": "client gone"})
                    raise RuntimeError('Cannot call "send" once a close message has been sent.')
                if '"relay-prompt-c1"' in data:
                    self.got_clarify_prompt.set()

            async def send_bytes(self, data: bytes) -> None:
                pass

            async def close(self, code: int = 1000, reason: str = "") -> None:
                self.closed.append((code, reason))

        async def scenario():
            relay = relay_mod.SessionRelay(tmp_path)
            ws, gw = _Ws(), _FakeGw()
            pipe = asyncio.create_task(relay._pipe(ws, gw))
            ws.inbox.put_nowait({"type": "websocket.receive", "text": old_create})
            await asyncio.wait_for(gw.got_old_create.wait(), 2.0)
            gw.inbox.put_nowait(clarify_event)
            await asyncio.wait_for(ws.got_clarify_prompt.wait(), 2.0)
            ws.inbox.put_nowait({"type": "websocket.receive", "text": clarify_lock})
            await asyncio.wait_for(pipe, 2.0)
            return ws, gw

        with caplog.at_level(logging.DEBUG, logger="hermes_cli.web_server"):
            ws, gw = asyncio.run(scenario())

        assert reply_failed.is_set()
        assert ws.closed == []
        assert gw.closed == [(1001, "client gone")]
        assert any("client closed code=1001" in rec.getMessage() for rec in caplog.records)
