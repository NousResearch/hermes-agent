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
        self.minted: set[str] | None = None  # when set, ``/api/display/ws`` opens only on these tickets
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
                ticket = _query(conn.request.path).get("display_ticket", [""])[0]
                if self.minted is not None and ticket not in self.minted:
                    conn.close(code=4401, reason="display ticket missing, expired or used")
                    return
                conn.send(_FRAME)
            for frame in conn:
                if isinstance(frame, str) and '"display.observe"' in frame:
                    request = json.loads(frame)  # answered as the gateway does: a ticket for the viewer
                    ticket = request["params"]["ticket"]
                    if self.minted is not None:
                        self.minted.add(ticket)
                    conn.send(json.dumps({"jsonrpc": "2.0", "id": request["id"],
                                          "result": {"ticket": ticket, "path": "/api/display/ws", "viewer_id": "v"}}))
                    continue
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


def _admit(relay, gateway_or_port, *tickets: str, admitted: str | None = None) -> None:
    """As a relayed ``/api/ws`` receiving the gateway's ``display.observe`` answer would."""
    port = getattr(gateway_or_port, "port", gateway_or_port)
    for ticket in tickets:
        relay.display_admissions.add(ticket, f"http://127.0.0.1:{port}", admitted)


def _viewer_url(ticket: str, **extra: str) -> str:
    return "/api/display/ws?" + urllib.parse.urlencode({"display_ticket": ticket, **extra})


def _query(path: str) -> dict:
    return urllib.parse.parse_qs(urllib.parse.urlsplit(path).query, keep_blank_values=True)


def _wait(event: threading.Event) -> None:
    assert event.wait(5.0), "the gateway leg never ended"


class TestRelayedViewer:
    def test_binary_frames_pass_both_ways_unchanged_and_a_clean_close_reaches_the_gateway(
            self, boundary, gateway, resolves, tmp_path):
        app, relay = _serve_app(tmp_path)
        _admit(relay, gateway, "gw-ticket")
        with TestClient(app).websocket_connect(_viewer_url("gw-ticket")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            upload = os.urandom(2 * 1024 * 1024)
            viewer.send_bytes(upload)
            assert viewer.receive_bytes() == upload
            viewer.close(code=1000)
            _wait(gateway.done)  # before the client's exit cancels the relay mid-close
        assert gateway.received == [upload]
        assert gateway.peer_close == [1000]  # the gateway's bridge hands control back on a clean close
        assert _query(gateway.requests[0]) == {"display_ticket": ["gw-ticket"]}
        assert gateway.requests[0].startswith("/api/display/ws?")
        assert resolves.calls == []  # the admission names the gateway: nothing discovered, nothing started

    @pytest.mark.parametrize("code", [4000, 4001, 4401, 1000])
    def test_the_gateways_close_code_reaches_the_viewer(self, boundary, gateway, resolves, tmp_path, code):
        app, relay = _serve_app(tmp_path)
        _admit(relay, gateway, "gw-ticket")
        with TestClient(app).websocket_connect(_viewer_url("gw-ticket")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            viewer.send_text(f"close:{code}")
            with pytest.raises(WebSocketDisconnect) as exc:
                viewer.receive_bytes()
        assert exc.value.code == code

    def test_a_viewer_close_code_reaches_the_gateway(self, boundary, gateway, resolves, tmp_path):
        app, relay = _serve_app(tmp_path)
        _admit(relay, gateway, "gw-ticket")
        with TestClient(app).websocket_connect(_viewer_url("gw-ticket")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            viewer.close(code=4001)
            _wait(gateway.done)  # before the client's exit cancels the relay mid-close
        assert gateway.peer_close == [4001]

    def test_the_ticket_cannot_add_query_parameters_or_a_path(self, boundary, gateway, resolves, tmp_path):
        app, relay = _serve_app(tmp_path)
        nasty = "t&profile=other&display_ticket=x#frag/../../api/ws?a=b"
        _admit(relay, gateway, nasty)
        with TestClient(app).websocket_connect(_viewer_url(nasty, profile="")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            viewer.close(code=1000)
            _wait(gateway.done)  # before the client's exit cancels the relay mid-close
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

    @pytest.mark.parametrize("ticket", ["garbage", "x" * 64])
    def test_an_unknown_ticket_is_4401_before_any_discovery_or_dial(self, monkeypatch, boundary, gateway, tmp_path,
                                                                      ticket):
        """A ticket no relayed ``/api/ws`` received from ``display.observe`` dials nothing, starts nothing
        and discovers nothing: an anonymous caller cannot make serve reach for a gateway."""
        from hermes_cli import gateway_runtime, web_server_display_relay
        monkeypatch.setattr(gateway_runtime, "ensure_gateway_runtime",
                            lambda *a, **k: pytest.fail("a viewer socket started a gateway"))
        monkeypatch.setattr(gateway_runtime, "discover_gateway_endpoint",
                            lambda *a, **k: pytest.fail("a viewer socket ran discovery"))
        monkeypatch.setattr(relay_mod, "_resolve_gateway", lambda *a, **k: pytest.fail("a viewer socket resolved"))

        async def no_dial(*_a, **_k):
            pytest.fail("a viewer socket dialed")

        monkeypatch.setattr(web_server_display_relay, "dial_display", no_dial)
        app, relay = _serve_app(tmp_path)
        _admit(relay, gateway, "another-ticket")
        with TestClient(app).websocket_connect(_viewer_url(ticket)) as viewer:
            assert _close_code(viewer) == 4401
        assert gateway.requests == []

    def test_an_expired_admission_is_4401_without_dialing(self, monkeypatch, boundary, gateway, tmp_path):
        from hermes_cli import web_server_display_relay as display_relay
        clock = [1000.0]
        monkeypatch.setattr(display_relay.time, "monotonic", lambda: clock[0])
        app, relay = _serve_app(tmp_path)
        _admit(relay, gateway, "gw-ticket")
        clock[0] += display_relay._ADMISSION_TTL_S
        with TestClient(app).websocket_connect(_viewer_url("gw-ticket")) as viewer:
            assert _close_code(viewer) == 4401
        assert gateway.requests == []

    def test_a_gateway_that_refuses_the_dial_is_4401(self, boundary, resolves, tmp_path):
        import socket
        with socket.socket() as sock:  # a port nothing listens on
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]
        app, relay = _serve_app(tmp_path)
        _admit(relay, port, "gw-ticket")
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
        app, _ = _serve_app(tmp_path, relayed=False)  # nothing could be admitted here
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


def _tab_app(monkeypatch, tmp_path, gateways: dict, *, browser: bool = True):
    """Serve whose ``/api/ws`` is a browser tab tracked under the REAL browser credential (as the
    dashboard's auth does), relayed to the fake gateway for its profile. ``gateways``: home -> gateway."""
    from websockets.asyncio.client import connect

    from hermes_cli import browser_credential, web_server_profiles, web_session_sockets

    async def dial(home, subject, *, start=True):
        port = gateways[home].port
        conn = await connect(f"ws://127.0.0.1:{port}/api/ws", max_size=None)
        conn.hermes_api_origin = f"http://127.0.0.1:{port}"
        return conn

    monkeypatch.setattr(relay_mod, "dial_gateway", dial)
    monkeypatch.setattr(web_server_profiles, "_resolve_profile_dir", lambda name: str(tmp_path / name))
    app = FastAPI()
    app.include_router(display.router)
    relay = relay_mod.SessionRelay(tmp_path)
    app.state.session_relay = relay

    @app.websocket("/api/ws")
    async def ws_route(ws: WebSocket) -> None:
        if browser:
            web_session_sockets.track(ws, browser_credential.generation())
        await relay.relay(ws, None, None)
    return app, relay


def _observe(tab, rpc_id, ticket: str) -> dict:
    tab.send_text(json.dumps({"jsonrpc": "2.0", "id": rpc_id, "method": "display.observe",
                              "params": {"ticket": ticket}}))
    return json.loads(tab.receive_text())


class TestSignOut:
    @pytest.fixture
    def observed(self, monkeypatch, boundary, gateway, tmp_path):
        """A browser tab's relayed ``/api/ws`` asked ``display.observe`` and received the gateway's answer."""
        app, relay = _tab_app(monkeypatch, tmp_path, {tmp_path: gateway})
        client = TestClient(app)
        with client.websocket_connect("/api/ws") as tab:
            assert _observe(tab, 7, "tab-ticket")["result"]["ticket"] == "tab-ticket"
        assert relay.display_admissions.get("tab-ticket").admitted is not None
        return client

    def test_signing_out_closes_a_relayed_viewer_the_tab_opened(self, observed, boundary, gateway, resolves):
        from hermes_cli import browser_credential
        with observed.websocket_connect(_viewer_url("tab-ticket")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            assert browser_credential.rotate("b" * 43)["sockets"] >= 1
            assert _close_code(viewer) == 4401

    def test_a_tab_that_signed_out_opens_no_relayed_viewer_on_any_retry(self, observed, boundary, gateway,
                                                                          resolves):
        from hermes_cli import browser_credential
        browser_credential.rotate("b" * 43)
        for _attempt in range(2):  # the gateway's ticket is still unspent after the first refusal
            with observed.websocket_connect(_viewer_url("tab-ticket")) as viewer:
                assert _close_code(viewer) == 4401
        assert not any(path.startswith("/api/display/ws") for path in gateway.requests)

    def test_a_retry_after_a_refused_dial_is_still_tracked(self, monkeypatch, observed, boundary, gateway):
        from hermes_cli import browser_credential
        from hermes_cli import web_server_display_relay as display_relay
        real = display_relay.dial_display
        misses = []

        async def miss_once(api_origin, ticket):
            if not misses:
                misses.append(api_origin)
                raise relay_mod.GatewayUnavailable("dial_failed", "OSError")
            return await real(api_origin, ticket)

        monkeypatch.setattr(display_relay, "dial_display", miss_once)
        with observed.websocket_connect(_viewer_url("tab-ticket")) as viewer:
            assert _close_code(viewer) == 4401
        with observed.websocket_connect(_viewer_url("tab-ticket")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            assert browser_credential.rotate("b" * 43)["sockets"] >= 1
            assert _close_code(viewer) == 4401

    def test_only_an_answer_to_the_sockets_own_observe_request_admits_a_ticket(self, monkeypatch, boundary,
                                                                                 gateway, tmp_path):
        """A frame that merely looks like a display answer (an echo, another id, an error) admits nothing."""
        app, relay = _tab_app(monkeypatch, tmp_path, {tmp_path: gateway})
        forged = json.dumps({"jsonrpc": "2.0", "id": 9, "result": {"ticket": "forged", "path": "/api/display/ws"}})
        with TestClient(app).websocket_connect("/api/ws") as tab:
            tab.send_text(forged)  # the fake gateway echoes it back: an answer to no request
            assert tab.receive_text() == forged
            assert _observe(tab, "a", "real")["id"] == "a"
        assert relay.display_admissions.get("forged") is None
        assert relay.display_admissions.get("real") is not None


def test_a_pending_observe_answer_after_sign_out_stays_bound_to_the_tab(monkeypatch, boundary, tmp_path):
    """The real rotation: ``close_all`` clears the live record before the tab's socket closes, and the
    gateway's ``display.observe`` answer lands in between. The ticket stays bound to the signed-out tab."""
    import asyncio

    from hermes_cli import browser_credential, web_session_sockets
    from hermes_cli.web_server_display_relay import relay_display

    dialed: list = []

    class _Gateway:
        hermes_api_origin = "http://127.0.0.1:9"
        close_code, close_reason, transport = None, None, None

        def __init__(self):
            self.inbox: asyncio.Queue = asyncio.Queue()
            self.sent: list = []

        async def send(self, data):
            self.sent.append(data)

        def __aiter__(self):
            return self

        async def __anext__(self):
            item = await self.inbox.get()
            if item is None:
                raise StopAsyncIteration
            return item

        async def close(self, code=1000, reason=""):
            self.inbox.put_nowait(None)

    class _Socket:
        query_params: dict = {}

        def __init__(self):
            self.inbox: asyncio.Queue = asyncio.Queue()
            self.out: asyncio.Queue = asyncio.Queue()
            self.closed: list = []

        async def accept(self, subprotocol=None):
            pass

        async def receive(self):
            return await self.inbox.get()

        async def send_text(self, data):
            self.out.put_nowait(data)

        async def send_bytes(self, data):
            self.out.put_nowait(data)

        async def close(self, code=1000, reason=""):
            self.closed.append((code, reason))

    async def scenario():
        gw = _Gateway()

        async def dial(home, subject, *, start=True):
            return gw

        async def no_dial(*a, **k):
            dialed.append(a)
            raise relay_mod.GatewayUnavailable("dial_failed")

        monkeypatch.setattr(relay_mod, "dial_gateway", dial)
        monkeypatch.setattr(relay_mod, "_resolve_gateway", lambda *a, **k: dialed.append(a) or GatewayDiscovery(
            "ready", endpoint=SimpleNamespace(api_origin="http://127.0.0.1:9")))
        from hermes_cli import web_server_display_relay as display_relay
        monkeypatch.setattr(display_relay, "dial_display", no_dial)
        relay = relay_mod.SessionRelay(tmp_path)
        tab = _Socket()
        web_session_sockets.track(tab, browser_credential.generation())
        task = asyncio.create_task(relay.relay(tab, None, None))
        tab.inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(
            {"jsonrpc": "2.0", "id": 3, "method": "display.observe", "params": {}})})
        for _ in range(200):
            if gw.sent:
                break
            await asyncio.sleep(0.005)
        assert gw.sent, "the observe request never reached the gateway"
        browser_credential.rotate("b" * 43)  # clears the live record now; the tab's close is only scheduled
        assert web_session_sockets.admission_of(tab) is None
        gw.inbox.put_nowait(json.dumps({"jsonrpc": "2.0", "id": 3,
                                        "result": {"ticket": "late", "path": "/api/display/ws"}}))
        assert "late" in await asyncio.wait_for(tab.out.get(), 5.0)
        viewer = _Socket()
        await relay_display(relay, viewer, "late")
        tab.inbox.put_nowait({"type": "websocket.disconnect", "code": 1000})
        await asyncio.wait_for(task, 5.0)
        return viewer.closed

    assert asyncio.run(scenario()) == [(4401, "Signed out")]
    assert dialed == []


def test_an_admission_outlives_the_gateways_whole_second_ticket(monkeypatch):
    """``ws_tickets`` counts whole seconds and accepts a ticket through its expiry second: up to
    ``TTL_SECONDS + 1`` after minting. The admission must still be there for the last accepted use."""
    from hermes_cli import web_server_display_relay as display_relay
    from hermes_cli.web_server_display_relay import DisplayAdmissions

    wall, mono = [5000.0], [100.0]
    monkeypatch.setattr(ws_tickets.time, "time", lambda: wall[0])
    monkeypatch.setattr(display_relay.time, "monotonic", lambda: mono[0])
    ws_tickets._reset_for_tests()
    try:
        ticket = ws_tickets.mint_ticket(user_id="display:v", provider="bot-desktop")
        admissions = DisplayAdmissions()
        admissions.add(ticket, "http://127.0.0.1:9", "gen")
        last = ws_tickets.TTL_SECONDS + 0.999  # still accepted: int(now) equals the expiry second
        wall[0] += last
        mono[0] += last
        assert admissions.get(ticket) is not None
        assert ws_tickets.consume_ticket(ticket)["provider"] == "bot-desktop"  # the gateway still opens it
        mono[0] += display_relay._ADMISSION_TTL_S - last
        assert admissions.get(ticket) is None
    finally:
        ws_tickets._reset_for_tests()


def test_admissions_and_pending_requests_are_bounded():
    from hermes_cli import web_server_display_relay as display_relay
    admissions = display_relay.DisplayAdmissions()
    for n in range(display_relay._MAX_ADMISSIONS + 10):
        admissions.add(f"t{n}", "http://127.0.0.1:9", None)
    assert len(admissions._by_ticket) == display_relay._MAX_ADMISSIONS
    assert admissions.get("t0") is None and admissions.get(f"t{display_relay._MAX_ADMISSIONS + 9}") is not None
    watch = admissions.watch("http://127.0.0.1:9", None)
    for n in range(display_relay._MAX_PENDING + 10):
        watch.request(json.dumps({"id": n, "method": "display.observe"}))
    assert len(watch._pending) == display_relay._MAX_PENDING


def test_a_sibling_profiles_ticket_dials_the_gateway_that_minted_it(monkeypatch, boundary, tmp_path):
    """Two gateway owners: ``display.observe`` ran on the sibling profile's gateway, and the viewer's URL
    names no profile (the unscoped native fallback). The viewer still reaches the gateway that minted it."""
    default, sibling = _FakeGatewayDisplay(), _FakeGatewayDisplay()
    default.minted, sibling.minted = set(), set()
    try:
        gateways = {tmp_path: default, tmp_path / "sib": sibling}
        monkeypatch.setattr(relay_mod, "_resolve_gateway", lambda home, settle_s=None, *, start=True: GatewayDiscovery(
            "ready", endpoint=SimpleNamespace(api_origin=f"http://127.0.0.1:{gateways[home].port}")))
        app, relay = _tab_app(monkeypatch, tmp_path, gateways, browser=False)
        client = TestClient(app)
        with client.websocket_connect("/api/ws?profile=sib") as tab:
            assert _observe(tab, 1, "sib-ticket")["result"]["ticket"] == "sib-ticket"
        assert relay.display_admissions.get("sib-ticket").admitted is None  # a native client
        with client.websocket_connect(_viewer_url("sib-ticket")) as viewer:
            assert viewer.receive_bytes() == _FRAME
            viewer.close(code=1000)
        assert _query(next(p for p in sibling.requests if p.startswith("/api/display/ws"))) == {
            "display_ticket": ["sib-ticket"]}
        assert not any(path.startswith("/api/display/ws") for path in default.requests)
    finally:
        default.stop()
        sibling.stop()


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
            await asyncio.Event().wait()

        async def send_bytes(self, data):
            piping.set()  # the gateway's first frame reached the viewer: the gateway leg is open

        async def close(self, code=1000, reason=""):
            pass

    async def scenario():
        relay = relay_mod.SessionRelay(tmp_path)
        _admit(relay, gateway, "gw-ticket")
        task = asyncio.create_task(relay_display(relay, _Viewer(), "gw-ticket"))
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
            serve_app, serve_relay = _serve_app(Path(home))
            _admit(serve_relay, gw_port, "gw-t")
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

    def test_a_clean_close_mid_stream_hands_the_screen_back(self, monkeypatch, boundary):
        async def clean(viewer):
            await viewer.recv()
            await viewer.close(code=1000)

        seen, holder = self._run(monkeypatch, clean, streaming=True)
        assert seen == [1000] and holder == "agent", (seen, holder)


class _PipeViewer:
    """A viewer socket for ``_pipe``: ``send_*`` fails once ``broken`` is set; ``receive`` returns
    ``disconnect`` once ``leave`` is set. Counts concurrent ``receive`` callers."""

    def __init__(self, disconnect: dict | None):
        import asyncio
        self.broken = asyncio.Event()
        self.failed = asyncio.Event()
        self.leave = asyncio.Event()
        self.disconnect = disconnect
        self.readers = 0
        self.max_readers = 0
        self.got = 0
        self.query_params: dict = {}

    async def receive(self):
        import asyncio
        self.readers += 1
        self.max_readers = max(self.max_readers, self.readers)
        try:
            await self.leave.wait()
            if self.disconnect is None:
                await asyncio.Event().wait()
            return self.disconnect
        finally:
            self.readers -= 1

    async def send_bytes(self, data):
        if self.broken.is_set():
            self.failed.set()
            raise RuntimeError('Cannot call "send" once a close message has been sent.')
        self.got += 1

    send_text = send_bytes

    async def close(self, code=1000, reason=""):
        pass


class TestCloseWhileStreaming:
    """A viewer's close during a screen update, in both completion orders."""

    @staticmethod
    def _run(gateway, *, order: str, disconnect: dict | None) -> list:
        import asyncio
        import contextlib

        from websockets.asyncio.client import connect
        from websockets.exceptions import ConnectionClosed

        from hermes_cli.web_server_display_relay import _pipe

        async def scenario():
            upstream = await connect(f"ws://127.0.0.1:{gateway.port}/api/display/ws?display_ticket=t",
                                     max_size=None, compression=None)
            viewer = _PipeViewer(disconnect)
            pipe = asyncio.create_task(_pipe(viewer, upstream))
            await upstream.send(b"more")  # echoed back: a frame on its way to the viewer
            for _ in range(200):
                if viewer.got:
                    break
                await asyncio.sleep(0.005)
            if order == "close-first":
                viewer.leave.set()
                await asyncio.sleep(0)
                viewer.broken.set()
            else:  # the send to the closing viewer fails before its close is read
                viewer.broken.set()
                with contextlib.suppress(ConnectionClosed):
                    await upstream.send(b"update")  # the next screen update hits the closing viewer
                await asyncio.wait_for(viewer.failed.wait(), 5.0)  # the write failed first; the close follows
                viewer.leave.set()
            with contextlib.suppress(ConnectionClosed):
                await upstream.send(b"update")
            await asyncio.wait_for(pipe, 5.0)
            assert viewer.max_readers == 1
            await asyncio.sleep(0)

        asyncio.run(scenario())
        _wait(gateway.done)
        return gateway.peer_close

    @pytest.mark.parametrize("order", ["close-first", "write-failure-first"])
    def test_a_clean_close_during_a_screen_update_reaches_the_gateway(self, gateway, order):
        assert self._run(gateway, order=order, disconnect={"type": "websocket.disconnect", "code": 1000}) == [1000]

    @pytest.mark.parametrize("code", [1005, 1006])
    def test_a_drop_during_a_screen_update_drops_the_gateway_leg(self, gateway, code):
        disconnect = {"type": "websocket.disconnect", "code": code}
        assert self._run(gateway, order="write-failure-first", disconnect=disconnect) == [1006]

    def test_a_write_failure_with_no_close_from_the_viewer_drops_the_gateway_leg(self, gateway):
        assert self._run(gateway, order="write-failure-first", disconnect=None) == [1006]


class TestViewerLeavesDuringSetup:
    @staticmethod
    def _run(monkeypatch, tmp_path, *, race: bool):
        import asyncio

        from hermes_cli import web_server_display_relay as display_relay

        events: list = []

        class _Upstream:
            transport = SimpleNamespace(abort=lambda: events.append("aborted"))

            async def close(self, code=1000, reason=""):
                events.append(("closed", code))

            def __aiter__(self):
                events.append("piped")
                return self

            async def __anext__(self):
                raise StopAsyncIteration

        async def scenario():
            gate = asyncio.Event()

            async def dial(api_origin, ticket):
                events.append("dialing")
                try:
                    await gate.wait()
                except asyncio.CancelledError:
                    events.append("dial cancelled")
                    raise
                return _Upstream()

            monkeypatch.setattr(display_relay, "dial_display", dial)
            relay = relay_mod.SessionRelay(tmp_path)
            _admit(relay, 9, "gw-ticket")
            viewer = _PipeViewer({"type": "websocket.disconnect", "code": 1001})
            task = asyncio.create_task(display_relay.relay_display(relay, viewer, "gw-ticket"))
            for _ in range(200):
                if "dialing" in events:
                    break
                await asyncio.sleep(0.005)
            if race:
                gate.set()  # the dial completes in the same turn the viewer leaves
            viewer.leave.set()
            await asyncio.wait_for(task, 5.0)
            return viewer, relay

        viewer, relay = asyncio.run(scenario())
        return events, viewer, relay

    def test_a_viewer_that_leaves_while_dialing_cancels_the_dial(self, monkeypatch, tmp_path):
        events, viewer, relay = self._run(monkeypatch, tmp_path, race=False)
        assert "dial cancelled" in events and "piped" not in events, events
        assert viewer.max_readers == 1
        assert relay.display_admissions.dialing == 0

    def test_a_gateway_socket_won_in_the_race_is_dropped_not_bridged(self, monkeypatch, tmp_path):
        events, viewer, relay = self._run(monkeypatch, tmp_path, race=True)
        assert "aborted" in events and "piped" not in events, events
        assert viewer.max_readers == 1
        assert relay.display_admissions.dialing == 0
