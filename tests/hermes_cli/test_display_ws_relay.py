"""``/api/display/ws`` on a standalone serve that relays ``/api/ws`` (``hermes_cli.web_server_display_relay``).

``display.observe`` runs on the gateway there, so the gateway holds the viewer's ticket. The viewer
socket is piped to the gateway's own ``/api/display/ws``, here a real WebSocket server: RFB frames
both ways unchanged, close codes both ways, the gateway only discovered (never started), the
attach-only local ticket still served in-process, and browser sign-out closing a relayed viewer.
"""

from __future__ import annotations

import json
import os
import threading
import urllib.parse
from types import SimpleNamespace

import pytest
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.sync.server import serve

from hermes_cli import web_server_session_relay as relay_mod
from hermes_cli.dashboard_auth import ws_tickets
from hermes_cli.gateway_runtime import GatewayDiscovery
from hermes_cli.web_routers import display
from tests.hermes_cli.test_webapp_sign_out_sockets import _close_code

#: Bigger than one ``websockets`` default frame limit (1 MiB): a full-screen framebuffer update.
_FRAME = os.urandom(3 * 1024 * 1024 + 7)


class _FakeGatewayDisplay:
    """The gateway's listener: ``/api/display/ws`` sends one large binary frame, echoes binary frames,
    and closes with ``<code>`` on a ``close:<code>`` text frame; ``/api/ws`` echoes. Records each
    request's path/query and the close code it saw from the relay."""

    def __init__(self) -> None:
        self.requests: list[str] = []
        self.received: list[object] = []
        self.peer_close: list[int | None] = []
        self.done = threading.Event()
        self._server = serve(self._handler, "127.0.0.1", 0, max_size=None, compression=None)
        self.port = self._server.socket.getsockname()[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def _handler(self, conn) -> None:
        self.requests.append(conn.request.path)
        try:
            if conn.request.path.startswith("/api/display/ws"):
                conn.send(_FRAME)
            for frame in conn:
                self.received.append(frame)
                if isinstance(frame, str) and frame.startswith("close:"):
                    conn.close(code=int(frame.split(":", 1)[1]), reason="gateway says")
                    return
                conn.send(frame)
        finally:
            self.peer_close.append(conn.close_code)
            self.done.set()

    def stop(self) -> None:
        self._server.shutdown()


@pytest.fixture
def gateway():
    fake = _FakeGatewayDisplay()
    yield fake
    fake.stop()


@pytest.fixture
def boundary(monkeypatch):
    """The dashboard's Host/Origin policy reads ``web_server.app.state``: an open loopback listener."""
    from hermes_cli import web_server
    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", None, raising=False)
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "a" * 43)
    ws_tickets._reset_for_tests()
    yield web_server
    ws_tickets._reset_for_tests()


@pytest.fixture
def resolves(monkeypatch, gateway):
    """``_resolve_gateway`` answering with the fake gateway; records each call's ``start``."""
    calls: list[dict] = []
    state = {"found": GatewayDiscovery("ready", endpoint=SimpleNamespace(api_origin=f"http://127.0.0.1:{gateway.port}"))}

    def resolve(home, settle_s=None, *, start=True):
        calls.append({"home": home, "start": start})
        return state["found"]

    monkeypatch.setattr(relay_mod, "_resolve_gateway", resolve)
    return SimpleNamespace(calls=calls, state=state)


def _serve_app(tmp_path, *, relayed: bool = True) -> tuple[FastAPI, relay_mod.SessionRelay | None]:
    app = FastAPI()
    app.include_router(display.router)
    relay = relay_mod.SessionRelay(tmp_path) if relayed else None
    if relay is not None:
        app.state.session_relay = relay

        @app.websocket("/api/ws")
        async def ws_route(ws: WebSocket) -> None:
            await relay.relay(ws, None, None)
    return app, relay


def _viewer_url(ticket: str, **extra: str) -> str:
    return "/api/display/ws?" + urllib.parse.urlencode({"display_ticket": ticket, **extra})


def _query(path: str) -> dict:
    return urllib.parse.parse_qs(urllib.parse.urlsplit(path).query, keep_blank_values=True)


def _wait(event: threading.Event) -> None:
    assert event.wait(5.0), "the gateway leg never ended"


class TestRelayedViewer:
    def test_binary_frames_pass_both_ways_unchanged_and_a_clean_close_reaches_the_gateway(
            self, boundary, gateway, resolves, tmp_path):
        app, _ = _serve_app(tmp_path)
        with TestClient(app).websocket_connect(_viewer_url("gw-ticket")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            upload = os.urandom(2 * 1024 * 1024)
            viewer.send_bytes(upload)
            assert viewer.receive_bytes() == upload
            viewer.close(code=1000)
        _wait(gateway.done)
        assert gateway.received == [upload]
        assert gateway.peer_close == [1000]  # the gateway's bridge hands control back on a clean close
        assert _query(gateway.requests[0]) == {"display_ticket": ["gw-ticket"]}
        assert gateway.requests[0].startswith("/api/display/ws?")
        assert [call["start"] for call in resolves.calls] == [False]  # discovered, never ensured

    @pytest.mark.parametrize("code", [4000, 4001, 4401, 1000])
    def test_the_gateways_close_code_reaches_the_viewer(self, boundary, gateway, resolves, tmp_path, code):
        app, _ = _serve_app(tmp_path)
        with TestClient(app).websocket_connect(_viewer_url("gw-ticket")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            viewer.send_text(f"close:{code}")
            with pytest.raises(WebSocketDisconnect) as exc:
                viewer.receive_bytes()
        assert exc.value.code == code

    def test_a_viewer_close_code_reaches_the_gateway(self, boundary, gateway, resolves, tmp_path):
        app, _ = _serve_app(tmp_path)
        with TestClient(app).websocket_connect(_viewer_url("gw-ticket")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            viewer.close(code=4001)
        _wait(gateway.done)
        assert gateway.peer_close == [4001]

    def test_the_ticket_cannot_add_query_parameters_or_a_path(self, boundary, gateway, resolves, tmp_path):
        app, _ = _serve_app(tmp_path)
        nasty = "t&profile=other&display_ticket=x#frag/../../api/ws?a=b"
        with TestClient(app).websocket_connect(_viewer_url(nasty, profile="")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            viewer.close(code=1000)
        _wait(gateway.done)
        path = gateway.requests[0]
        assert urllib.parse.urlsplit(path).path == "/api/display/ws"
        assert _query(path) == {"display_ticket": [nasty]}

    def test_display_ws_url_encodes_the_ticket(self):
        from hermes_cli.web_server_display_relay import display_ws_url
        url = display_ws_url("https://gw.example:9119", "a b&c=d")
        assert url == "wss://gw.example:9119/api/display/ws?display_ticket=a+b%26c%3Dd"


class TestRefusals:
    def test_a_missing_ticket_is_4401_without_dialing(self, boundary, gateway, resolves, tmp_path):
        app, _ = _serve_app(tmp_path)
        with TestClient(app).websocket_connect("/api/display/ws") as viewer:
            assert _close_code(viewer) == 4401
        assert resolves.calls == [] and gateway.requests == []

    def test_no_running_gateway_is_4401_and_never_starts_one(self, monkeypatch, boundary, gateway, tmp_path):
        """Through the real ``_resolve_gateway``: only discovery runs for a viewer socket."""
        from hermes_cli import gateway_runtime
        monkeypatch.setattr(relay_mod, "attach_only_reason", lambda home=None: None)
        monkeypatch.setattr(gateway_runtime, "run_elsewhere_verdict", lambda home: None)
        monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime",
                            lambda *a, **k: pytest.fail("a viewer socket started a gateway"))
        discovered = []
        monkeypatch.setattr(gateway_runtime, "discover_gateway_endpoint",
                            lambda home, timeout: discovered.append(home) or GatewayDiscovery("absent", reason_code="not_running"))
        app, _ = _serve_app(tmp_path)
        with TestClient(app).websocket_connect(_viewer_url("garbage")) as viewer:
            assert _close_code(viewer) == 4401
        assert discovered and gateway.requests == []

    def test_a_gateway_that_refuses_the_dial_is_4401(self, boundary, resolves, tmp_path):
        import socket
        with socket.socket() as sock:  # a port nothing listens on
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        resolves.state["found"] = GatewayDiscovery("ready", endpoint=SimpleNamespace(api_origin=f"http://127.0.0.1:{port}"))
        app, _ = _serve_app(tmp_path)
        with TestClient(app).websocket_connect(_viewer_url("gw-ticket")) as viewer:
            assert _close_code(viewer) == 4401

    def test_a_disallowed_host_is_refused_before_accept(self, monkeypatch, boundary, gateway, resolves, tmp_path):
        monkeypatch.setattr(boundary.app.state, "bound_host", "127.0.0.1", raising=False)
        app, _ = _serve_app(tmp_path)
        client = TestClient(app, base_url="http://evil.example")
        with pytest.raises(WebSocketDisconnect) as exc:
            with client.websocket_connect(_viewer_url("gw-ticket"), headers={"host": "evil.example"}):
                pass
        assert exc.value.code == 4403
        assert resolves.calls == [] and gateway.requests == []

    def test_without_the_session_relay_nothing_is_dialed(self, boundary, gateway, resolves, tmp_path):
        """``dashboard.sessions: legacy`` (and the gateway itself): no ``session_relay`` on the app."""
        app, _ = _serve_app(tmp_path, relayed=False)
        with TestClient(app).websocket_connect(_viewer_url("gw-ticket")) as viewer:
            assert _close_code(viewer) == 4401
        assert resolves.calls == [] and gateway.requests == []


def test_a_ticket_this_process_minted_is_served_locally(monkeypatch, boundary, gateway, resolves, tmp_path):
    """Attach-only host, no gateway: ``display.observe`` ran in this process and its ticket opens the
    local bridge, never the relay."""
    bridged = []

    async def bridge(ws, info):
        bridged.append(info["hermes_home"])
        await ws.send_bytes(b"local-rfb")
        await ws.close(code=1000)

    monkeypatch.setattr(display, "_bridge", bridge)
    local = ws_tickets.mint_ticket(user_id="display:v", provider="bot-desktop",
                                   extra={"hermes_home": str(tmp_path), "viewer_id": "v"})
    app, _ = _serve_app(tmp_path)
    with TestClient(app).websocket_connect(_viewer_url(local)) as viewer:
        assert viewer.receive_bytes() == b"local-rfb"
    assert bridged == [str(tmp_path)]
    assert resolves.calls == [] and gateway.requests == []


class TestSignOut:
    @pytest.fixture
    def observed(self, monkeypatch, boundary, gateway, tmp_path):
        """A browser tab's relayed ``/api/ws`` received the gateway's ``display.observe`` answer."""
        from websockets.asyncio.client import connect

        from hermes_cli import browser_credential, web_session_sockets

        async def dial(home, subject, *, start=True):
            return await connect(f"ws://127.0.0.1:{gateway.port}/api/ws", max_size=None)

        monkeypatch.setattr(relay_mod, "dial_gateway", dial)
        monkeypatch.setattr(web_session_sockets, "admission_of",
                            lambda ws: browser_credential.generation_of("a" * 43))
        app, relay = _serve_app(tmp_path)
        client = TestClient(app)
        answer = json.dumps({"jsonrpc": "2.0", "id": 7, "result": {"ticket": "tab-ticket", "path": "/api/display/ws",
                                                                   "viewer_id": "v"}})
        with client.websocket_connect("/api/ws") as tab:
            tab.send_text(answer)  # the fake gateway echoes it: the relay sees the answer go to the tab
            assert tab.receive_text() == answer
        assert relay is not None and relay.display_admissions._by_ticket
        return client

    def test_signing_out_closes_a_relayed_viewer_the_tab_opened(self, monkeypatch, observed, boundary, gateway,
                                                                  resolves):
        from hermes_cli import web_session_sockets
        with observed.websocket_connect(_viewer_url("tab-ticket")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            monkeypatch.setattr(boundary, "_SESSION_TOKEN", "b" * 43)
            web_session_sockets.close_all()
            assert _close_code(viewer) == 4401

    def test_a_tab_that_signed_out_opens_no_relayed_viewer_on_any_retry(self, monkeypatch, observed, boundary,
                                                                          gateway, resolves):
        monkeypatch.setattr(boundary, "_SESSION_TOKEN", "b" * 43)
        for _attempt in range(2):  # the gateway's ticket is still unspent after the first refusal
            with observed.websocket_connect(_viewer_url("tab-ticket")) as viewer:
                assert _close_code(viewer) == 4401
        assert resolves.calls == []
        assert not any(path.startswith("/api/display/ws") for path in gateway.requests)

    def test_a_retry_after_a_gateway_miss_is_still_tracked(self, monkeypatch, observed, boundary, resolves):
        from hermes_cli import web_session_sockets
        ready = resolves.state["found"]
        resolves.state["found"] = GatewayDiscovery("absent", reason_code="not_running")
        with observed.websocket_connect(_viewer_url("tab-ticket")) as viewer:
            assert _close_code(viewer) == 4401
        resolves.state["found"] = ready
        with observed.websocket_connect(_viewer_url("tab-ticket")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            monkeypatch.setattr(boundary, "_SESSION_TOKEN", "b" * 43)
            assert web_session_sockets.close_all() >= 1
            assert _close_code(viewer) == 4401


def test_a_cancelled_relay_drops_the_gateway_leg_instead_of_closing_it_cleanly(boundary, gateway, resolves,
                                                                                tmp_path):
    """``serve`` shutting down mid-pipe is not the viewer closing the window: the gateway must not
    see a clean 1000, which would hand the human's screen back to the agent."""
    import asyncio

    from hermes_cli.web_server_display_relay import relay_display

    piping = asyncio.Event()

    class _Viewer:
        query_params: dict = {}

        async def receive(self):
            piping.set()  # the pipe is reading the viewer: the gateway leg is open
            await asyncio.Event().wait()

        async def send_bytes(self, data):
            pass

        async def close(self, code=1000, reason=""):
            pass

    async def scenario():
        task = asyncio.create_task(relay_display(relay_mod.SessionRelay(tmp_path), _Viewer(), "gw-ticket"))
        await asyncio.wait_for(piping.wait(), 5.0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())
    _wait(gateway.done)
    assert gateway.peer_close == [1006]


class TestLeaseOverRealSockets:
    """Real uvicorn listeners for serve and the gateway, the gateway running the real RFB bridge over a
    fake Xvnc and the real lease: only a viewer's clean close hands the screen back. uvicorn reports a
    viewer's TCP drop as 1005, never 1006."""

    @staticmethod
    def _run(monkeypatch, action, *, streaming: bool) -> tuple[list, str]:
        import asyncio
        import contextlib
        import socket
        import tempfile
        from pathlib import Path

        import uvicorn
        from websockets.asyncio.client import connect

        from bots.desktop import lease
        from tests.bot_desktop_lease import reset_lease

        def free_port() -> int:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                return sock.getsockname()[1]

        async def start(app: FastAPI, port: int):
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error",
                                                   lifespan="off"))
            task = asyncio.create_task(server.serve())
            for _ in range(250):
                if server.started:
                    break
                await asyncio.sleep(0.02)
            assert server.started
            return server, task

        async def scenario(home: str):
            async def xvnc(reader, writer):
                with contextlib.suppress(OSError, asyncio.CancelledError):
                    writer.write(b"RFB 003.008\n")
                    await writer.drain()
                    if streaming:
                        for _ in range(500):
                            writer.write(b"\xab" * 65536)
                            await writer.drain()  # the bridge's backpressure paces the stream
                    await reader.read()  # until the bridge hangs up
                with contextlib.suppress(Exception):
                    writer.close()

            (Path(home) / "bot-desktop").mkdir()
            xvnc_server = await asyncio.start_unix_server(xvnc, path=str(Path(home) / "bot-desktop" / "rfb.sock"))
            seen: list = []
            bridged = asyncio.Event()
            gw_app = FastAPI()

            @gw_app.websocket("/api/display/ws")
            async def gw_display(ws: WebSocket) -> None:
                await ws.accept()
                receive = ws.receive

                async def spy():
                    message = await receive()
                    if message.get("type") == "websocket.disconnect":
                        seen.append(message.get("code"))
                    return message

                ws.receive = spy  # type: ignore[method-assign]
                try:
                    await display._bridge(ws, {"hermes_home": home, "viewer_id": "desk-1"})
                finally:
                    bridged.set()

            gw_port, serve_port = free_port(), free_port()
            monkeypatch.setattr(relay_mod, "_resolve_gateway", lambda h, settle_s=None, *, start=True: GatewayDiscovery(
                "ready", endpoint=SimpleNamespace(api_origin=f"http://127.0.0.1:{gw_port}")))
            serve_app, _ = _serve_app(Path(home))
            gw = await start(gw_app, gw_port)
            srv = await start(serve_app, serve_port)
            try:
                lease.acquire("desk-1", profile_key=home)
                viewer = await connect(f"ws://127.0.0.1:{serve_port}/api/display/ws?display_ticket=gw-t",
                                       open_timeout=5, proxy=None, max_size=None, compression=None)
                assert (await viewer.recv()).startswith(b"RFB")
                await action(viewer)
                await asyncio.wait_for(bridged.wait(), 10.0)
                return seen, lease.get(profile_key=home).holder
            finally:
                for server, task in (srv, gw):
                    server.should_exit = True
                    await asyncio.gather(task, return_exceptions=True)
                xvnc_server.close()

        reset_lease()
        try:
            with tempfile.TemporaryDirectory() as home:
                return asyncio.run(scenario(home))
        finally:
            reset_lease()

    def test_a_dropped_idle_viewer_keeps_the_humans_lease(self, monkeypatch, boundary):
        async def drop(viewer):
            viewer.transport.abort()

        seen, holder = self._run(monkeypatch, drop, streaming=False)
        assert 1000 not in seen and holder == "human", (seen, holder)

    def test_a_viewer_dropped_mid_stream_keeps_the_humans_lease(self, monkeypatch, boundary):
        async def drop(viewer):
            await viewer.recv()
            viewer.transport.abort()

        seen, holder = self._run(monkeypatch, drop, streaming=True)
        assert 1000 not in seen and holder == "human", (seen, holder)

    def test_a_code_less_close_keeps_the_humans_lease(self, monkeypatch, boundary):
        async def codeless(viewer):
            await viewer.close(code=None)

        seen, holder = self._run(monkeypatch, codeless, streaming=False)
        assert 1000 not in seen and holder == "human", (seen, holder)

    def test_a_clean_close_hands_the_screen_back(self, monkeypatch, boundary):
        async def clean(viewer):
            await viewer.close(code=1000)

        seen, holder = self._run(monkeypatch, clean, streaming=False)
        assert seen == [1000] and holder == "agent", (seen, holder)
