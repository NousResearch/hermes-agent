"""Tests for ``/api/browser/ws`` streaming, holder privacy, tab-close, and standalone relay."""

from __future__ import annotations

import base64
import json
import struct
import threading
import urllib.parse
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from websockets.sync.server import serve

from browser.screen import lease as screen_lease
from hermes_cli import web_server_session_relay as relay_mod
from hermes_cli.dashboard_auth import ws_tickets
from hermes_cli.gateway_runtime import GatewayDiscovery
from hermes_cli.web_routers import browser_screen as browser_ws_router

_TINY_JPEG = b"\xff\xd8\xff\xe0\x00\x10JFIF\x00\x01\x01\x00\x00\x01\x00\x01\x00\x00\xff\xd9"


class _FakeScreencastCDP:
    def __init__(self) -> None:
        self.acked = threading.Event()
        self.captures = 0
        self.background_refresh = threading.Event()
        self.close_trigger = threading.Event()
        self._conn = None
        self._server = serve(self._handle, "127.0.0.1", 0)
        self.port = self._server.socket.getsockname()[1]
        self.url = f"ws://127.0.0.1:{self.port}/devtools/browser/stream"
        threading.Thread(target=self._server.serve_forever, daemon=True).start()

    def trigger_tab_close(self) -> None:
        if self._conn is not None:
            self._conn.send(json.dumps({"method": "Target.targetDestroyed", "params": {"targetId": "T1"}}))

    def _handle(self, conn) -> None:
        self._conn = conn
        sid = "sid-T1"

        def _attach(mid):
            conn.send(json.dumps({"id": mid, "result": {"sessionId": sid}}))

        def _target_info(mid):
            conn.send(json.dumps({
                "id": mid,
                "result": {"targetInfo": {"targetId": "T1", "url": "https://example.com/", "title": "Example"}},
            }))

        def _layout(mid):
            conn.send(json.dumps({
                "id": mid,
                "result": {"cssVisualViewport": {"clientWidth": 1024, "clientHeight": 768, "pageX": 0, "pageY": 0}},
            }))

        def _screenshot(mid):
            self.captures += 1
            if self.captures > 1:
                self.background_refresh.set()
            conn.send(json.dumps({
                "id": mid,
                "result": {"data": base64.b64encode(_TINY_JPEG).decode("ascii")},
            }))

        def _start(mid):
            conn.send(json.dumps({"id": mid, "result": {}}))
            conn.send(json.dumps({
                "method": "Page.screencastFrame",
                "sessionId": sid,
                "params": {
                    "data": base64.b64encode(_TINY_JPEG).decode("ascii"),
                    "sessionId": 42,
                    "metadata": {"deviceWidth": 1024, "deviceHeight": 768, "scrollOffsetX": 0, "scrollOffsetY": 10},
                },
            }))

        def _ack(mid):
            conn.send(json.dumps({"id": mid, "result": {}}))
            self.acked.set()

        dispatch = {
            "Target.attachToTarget": _attach,
            "Target.getTargetInfo": _target_info,
            "Page.getLayoutMetrics": _layout,
            "Page.captureScreenshot": _screenshot,
            "Page.startScreencast": _start,
            "Page.screencastFrameAck": _ack,
        }
        for raw in conn:
            msg = json.loads(raw)
            mid, method = msg["id"], msg["method"]
            if handler := dispatch.get(method):
                handler(mid)
            else:
                conn.send(json.dumps({"id": mid, "result": {}}))

    def stop(self) -> None:
        self._server.shutdown()


@pytest.fixture
def boundary(monkeypatch):
    from hermes_cli import web_server

    monkeypatch.setattr(web_server.app.state, "auth_required", False, raising=False)
    monkeypatch.setattr(web_server.app.state, "bound_host", None, raising=False)
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "a" * 43)
    ws_tickets._reset_for_tests()
    yield web_server
    ws_tickets._reset_for_tests()


def _app() -> FastAPI:
    app = FastAPI()
    app.include_router(browser_ws_router.router)
    return app


def _mint(tmp_path, cdp_url: str, *, viewer_id: str = "viewer-1", target_id: str = "T1", extra_overrides: dict | None = None) -> str:
    extra = {
        "socket": "browser-screen",
        "hermes_home": str(tmp_path),
        "viewer_id": viewer_id,
        "target_id": target_id,
        "cdp_url": cdp_url,
        "max_width": 1024,
        "max_height": 768,
        "quality": 70,
    }
    if extra_overrides:
        extra.update(extra_overrides)
    return ws_tickets.mint_ticket(
        user_id=f"browser:{viewer_id}",
        provider="browser-screen",
        extra=extra,
    )


def _decode_frame(packet: bytes) -> tuple[dict, bytes]:
    header_len = struct.unpack(">I", packet[:4])[0]
    header = json.loads(packet[4 : 4 + header_len].decode("utf-8"))
    return header, packet[4 + header_len :]


def test_hidden_tab_refreshes_without_activation(tmp_path, boundary):
    cdp = _FakeScreencastCDP()
    try:
        ticket = _mint(tmp_path, cdp.url)
        with TestClient(_app()).websocket_connect(f"/api/browser/ws?browser_ticket={ticket}") as ws:
            assert json.loads(ws.receive_text())["type"] == "ready"
            ws.receive_bytes()
            cdp._conn.send(json.dumps({"method": "Page.screencastVisibilityChanged", "sessionId": "sid-T1",
                                       "params": {"visible": False}}))
            assert cdp.background_refresh.wait(3.0)
    finally:
        cdp.stop()


def test_browser_ws_streams_ready_and_framed_jpegs_and_closes_4004_on_tab_close(tmp_path, boundary):
    cdp = _FakeScreencastCDP()
    try:
        ticket = _mint(tmp_path, cdp.url)
        client = TestClient(_app())
        with client.websocket_connect(f"/api/browser/ws?browser_ticket={ticket}") as ws:
            ready = json.loads(ws.receive_text())
            assert ready == {"type": "ready", "target_id": "T1", "url": "https://example.com/", "title": "Example"}
            packet = ws.receive_bytes()
            header, jpeg = _decode_frame(packet)
            assert header["css_width"] == 1024
            assert header["css_height"] == 768
            assert jpeg == _TINY_JPEG
            assert cdp.acked.wait(3.0)
            cdp.trigger_tab_close()
            # Subsequent read sees tab-closed 4004 once Target.targetDestroyed arrives.
            with pytest.raises(WebSocketDisconnect) as exc_info:
                while True:
                    ws.receive_bytes()
            assert exc_info.value.code == 4004

        # Single-use ticket cannot be redeemed twice.
        with pytest.raises(WebSocketDisconnect) as replay:
            with client.websocket_connect(f"/api/browser/ws?browser_ticket={ticket}") as ws:
                ws.receive_text()
        assert replay.value.code == 4401
    finally:
        cdp.stop()


def test_browser_ws_enforces_holder_privacy_for_non_holders(tmp_path, boundary):
    cdp = _FakeScreencastCDP()
    try:
        screen_lease.acquire("holder-1", profile_key=str(tmp_path))
        non_holder_ticket = _mint(tmp_path, cdp.url, viewer_id="watcher-2")
        holder_ticket = _mint(tmp_path, cdp.url, viewer_id="holder-1")
        client = TestClient(_app())

        # Non-holder is refused immediately with 4000 human-has-control (zero frames leaked).
        with pytest.raises(WebSocketDisconnect) as exc_info:
            with client.websocket_connect(f"/api/browser/ws?browser_ticket={non_holder_ticket}") as ws:
                ws.receive_text()
        assert exc_info.value.code == 4000

        # The holder itself connects and receives frames normally.
        with client.websocket_connect(f"/api/browser/ws?browser_ticket={holder_ticket}") as ws:
            ready = json.loads(ws.receive_text())
            assert ready["type"] == "ready"
            packet = ws.receive_bytes()
            _, jpeg = _decode_frame(packet)
            assert jpeg == _TINY_JPEG
    finally:
        screen_lease.release("holder-1", profile_key=str(tmp_path))
        cdp.stop()


def test_standalone_relay_pipes_browser_ws_and_rejects_display_ticket(tmp_path, boundary, monkeypatch):
    received: list[str] = []

    def _gw(conn):
        received.append(conn.request.path)
        if conn.request.path.startswith("/api/browser/ws"):
            conn.send(json.dumps({"type": "ready", "target_id": "T1", "url": "https://example.com/", "title": "Relayed"}))
            conn.send(_TINY_JPEG)
            conn.close(code=4004, reason="tab-closed")

    gw = serve(_gw, "127.0.0.1", 0)
    gw_port = gw.socket.getsockname()[1]
    threading.Thread(target=gw.serve_forever, daemon=True).start()
    monkeypatch.setattr(
        relay_mod,
        "_resolve_gateway",
        lambda home, settle_s=None, *, start=True: GatewayDiscovery(
            "ready",
            endpoint=SimpleNamespace(api_origin=f"http://127.0.0.1:{gw_port}"),
        ),
    )
    try:
        app = _app()
        relay = relay_mod.SessionRelay(tmp_path)
        app.state.session_relay = relay
        # Admit a browser ticket (via ObserveWatch path) and a display ticket (wrong path).
        watch = relay.display_admissions.watch(f"http://127.0.0.1:{gw_port}", None)
        watch.request(json.dumps({"jsonrpc": "2.0", "id": 9, "method": "browser.observe", "params": {"target_id": "T1"}}))
        watch.reply(json.dumps({"jsonrpc": "2.0", "id": 9, "result": {"ticket": "btok-1", "path": "/api/browser/ws", "viewer_id": "v"}}))
        relay.display_admissions.add("dtok-1", f"http://127.0.0.1:{gw_port}", None)  # default path is /api/display/ws

        client = TestClient(app)
        # Display ticket must NOT dial /api/browser/ws.
        with pytest.raises(WebSocketDisconnect) as wrong_path:
            with client.websocket_connect("/api/browser/ws?browser_ticket=dtok-1") as ws:
                ws.receive_text()
        assert wrong_path.value.code == 4401
        assert wrong_path.value.reason == "browser ticket missing, expired or used"
        assert received == []

        # Browser ticket relays cleanly to gateway /api/browser/ws with exact close code.
        with client.websocket_connect("/api/browser/ws?browser_ticket=btok-1") as ws:
            ready = json.loads(ws.receive_text())
            assert ready["title"] == "Relayed"
            assert ws.receive_bytes() == _TINY_JPEG
            with pytest.raises(WebSocketDisconnect) as closed:
                ws.receive_bytes()
            assert closed.value.code == 4004
        assert any(p == "/api/browser/ws?" + urllib.parse.urlencode({"browser_ticket": "btok-1"}) for p in received)
    finally:
        gw.shutdown()


def test_browser_ticket_cannot_authenticate_gateway_ws_or_survive_signout(tmp_path, boundary):
    from hermes_cli import browser_credential
    from hermes_cli.web_server_chat import _consume_ws_ticket
    from hermes_cli.web_session_sockets import GATEWAY_SOCKET, PLUGIN_SOCKET, ticket_refusal

    # Browser-screen ticket must be rejected by gateway, plugin, and untyped socket guards.
    ticket = _mint(tmp_path, "ws://127.0.0.1:9222/browser")
    info = ws_tickets.consume_ticket(ticket)
    assert ticket_refusal(info, GATEWAY_SOCKET, auth_required=True) is not None
    assert ticket_refusal(info, PLUGIN_SOCKET, auth_required=True) is not None
    assert ticket_refusal(info, None, auth_required=True) is not None

    ticket2 = _mint(tmp_path, "ws://127.0.0.1:9222/browser")
    fake_ws = SimpleNamespace(headers={"sec-websocket-protocol": f"hermes-gateway-v1, hermes-gateway-ticket.{ticket2}"}, query_params={})
    reasons: list[str] = []
    res = _consume_ws_ticket(fake_ws, reasons.append, socket=GATEWAY_SOCKET, auth_required=True)
    assert res is not None and res[0] == "ticket_invalid"

    # A ticket bound to a rotated browser credential (admitted_with) is refused on /api/browser/ws.
    gen_before = browser_credential.generation()
    rotated_ticket = _mint(tmp_path, "ws://127.0.0.1:9222/browser", extra_overrides={"admitted_with": gen_before})
    browser_credential.rotate("b" * 43)
    client = TestClient(_app())
    with pytest.raises(WebSocketDisconnect) as closed:
        with client.websocket_connect(f"/api/browser/ws?browser_ticket={rotated_ticket}") as ws:
            ws.receive_text()
    assert closed.value.code == 4401


def test_cross_process_takeover_on_disk_stops_active_non_holder_stream(tmp_path, boundary):
    cdp = _FakeScreencastCDP()
    try:
        ticket = _mint(tmp_path, cdp.url, viewer_id="watcher-x")
        client = TestClient(_app())
        with client.websocket_connect(f"/api/browser/ws?browser_ticket={ticket}") as ws:
            ready = json.loads(ws.receive_text())
            assert ready["type"] == "ready"
            _decode_frame(ws.receive_bytes())
            # Simulate another OS process acquiring control directly on disk (no in-process on_change).
            lease_path = tmp_path / "cache" / "browser" / "control-lease.json"
            lease_path.parent.mkdir(parents=True, exist_ok=True)
            lease_path.write_text(
                json.dumps(
                    {
                        "holder": "human",
                        "viewer_id": "other-process-holder",
                        "target_id": "T1",
                        "since": 9_999_999_999.0,
                        "last_activity": 9_999_999_999.0,
                        "idle_timeout_s": 300.0,
                        "reason": "cross-process",
                        "epoch": 7,
                    }
                ),
                encoding="utf-8",
            )
            with pytest.raises(WebSocketDisconnect) as closed:
                for _ in range(5):
                    ws.receive_bytes()
            assert closed.value.code == 4000
    finally:
        cdp.stop()


class _FakeWebSocket:
    def __init__(self):
        import asyncio

        self.sent_bytes: list[bytes] = []
        self.sent_text: list[str] = []
        self.closed: list[tuple[int, str]] = []
        self.disconnect_ev = asyncio.Event()

    async def send_bytes(self, data: bytes) -> None:
        self.sent_bytes.append(data)

    async def send_text(self, text: str) -> None:
        self.sent_text.append(text)

    async def receive(self) -> dict:
        await self.disconnect_ev.wait()
        return {"type": "websocket.disconnect", "code": 1000}

    async def close(self, code: int = 1000, reason: str = "") -> None:
        self.closed.append((code, reason))


@pytest.mark.asyncio
async def test_desktop_takeover_invalidates_an_open_local_stream_even_after_handback(tmp_path, boundary, monkeypatch):
    from bots.desktop import lease as desktop
    from browser.screen import stream

    home = str(tmp_path)
    ws = _FakeWebSocket()

    async def stream_frame(*args, capture_epoch, on_frame, **kwargs):
        captured = await capture_epoch()
        desktop.acquire("desktop", profile_key=home)
        desktop.release("desktop", profile_key=home)
        await on_frame(b"buffered", captured)

    monkeypatch.setattr(stream, "stream_target", stream_frame)
    await browser_ws_router._bridge_browser(ws, {
        "hermes_home": home, "target_id": "T1", "viewer_id": "observer",
        "cdp_url": "ws://localhost:9222/browser", "desktop_epoch": desktop.get(home).epoch,
    })
    assert not ws.sent_bytes
    assert ws.closed[0][0] == 4000


def test_cross_process_takeover_and_release_never_leaks_private_frame_and_cancel_cleans_tasks(tmp_path, boundary):
    import asyncio

    from browser.screen import stream as _bs_screen

    # 1. Cross-process takeover + release between watcher start and frame delivery drops private frame and closes 4000.

    async def _scenario_takeover_release() -> tuple[list[bytes], list[tuple[int, str]]]:
        ws = _FakeWebSocket()
        orig_stream = _bs_screen.stream_target

        async def _fake_stream(cdp_url, target_id, *, on_ready, on_meta, on_frame, stop_event, capture_epoch=None, **kw):
            # Capture initial epoch at E0, then simulate another process taking control (E1) and releasing (E2).
            cap = await capture_epoch() if capture_epoch else None
            lease_path = tmp_path / "cache" / "browser" / "control-lease.json"
            lease_path.parent.mkdir(parents=True, exist_ok=True)
            lease_path.write_text(
                json.dumps(
                    {
                        "holder": "agent",
                        "viewer_id": None,
                        "last_holder_viewer_id": "other-human",
                        "target_id": None,
                        "since": 1_800_000_001.0,
                        "last_activity": 1_800_000_001.0,
                        "idle_timeout_s": 300.0,
                        "reason": "",
                        "epoch": 2,
                    }
                ),
                encoding="utf-8",
            )
            await on_frame(b"private-frame-from-takeover", cap)
            await asyncio.wait_for(stop_event.wait(), timeout=2.0)

        _bs_screen.stream_target = _fake_stream
        try:
            await browser_ws_router._bridge_browser(
                ws,
                {
                    "hermes_home": str(tmp_path),
                    "viewer_id": "watcher-1",
                    "target_id": "T1",
                    "cdp_url": "ws://127.0.0.1:9222/browser",
                },
            )
            return ws.sent_bytes, ws.closed
        finally:
            _bs_screen.stream_target = orig_stream

    sent, closed = asyncio.run(_scenario_takeover_release())
    assert sent == []
    assert closed and closed[0][0] == 4000

    # 1b. A -> B -> A jump (delayed private frame from B arriving after A reacquires) closes A's stream with 4000.
    async def _scenario_a_b_a() -> tuple[list[bytes], list[tuple[int, str]]]:
        ws = _FakeWebSocket()
        orig_stream = _bs_screen.stream_target
        screen_lease.acquire("viewer-A", profile_key=str(tmp_path))

        async def _fake_stream(cdp_url, target_id, *, on_ready, on_meta, on_frame, stop_event, capture_epoch=None, **kw):
            # Another process lets B take control (+1) and then A reacquire (+2) before a delayed frame arrives.
            lease_path = tmp_path / "cache" / "browser" / "control-lease.json"
            cur = json.loads(lease_path.read_text(encoding="utf-8-sig"))
            cur["epoch"] = cur["epoch"] + 2
            cur["viewer_id"] = "viewer-A"
            cur["last_holder_viewer_id"] = "viewer-A"
            lease_path.write_text(json.dumps(cur), encoding="utf-8")
            cap = await capture_epoch() if capture_epoch else None
            if cap is not None:
                await on_frame(b"delayed-private-frame-from-B", cap)
            await asyncio.wait_for(stop_event.wait(), timeout=2.0)

        _bs_screen.stream_target = _fake_stream
        try:
            await browser_ws_router._bridge_browser(
                ws,
                {
                    "hermes_home": str(tmp_path),
                    "viewer_id": "viewer-A",
                    "target_id": "T1",
                    "cdp_url": "ws://127.0.0.1:9222/browser",
                },
            )
            return ws.sent_bytes, ws.closed
        finally:
            _bs_screen.stream_target = orig_stream
            screen_lease.release("viewer-A", profile_key=str(tmp_path))

    sent_aba, closed_aba = asyncio.run(_scenario_a_b_a())
    assert sent_aba == []
    assert closed_aba and closed_aba[0][0] == 4000

    # 2. Cancelling _bridge_browser cancels all child tasks cleanly (zero leaked tasks).
    async def _scenario_cancel() -> list[str]:
        ws = _FakeWebSocket()
        orig_stream = _bs_screen.stream_target
        started = asyncio.Event()

        async def _blocking_stream(cdp_url, target_id, *, stop_event, **kw):
            started.set()
            await stop_event.wait()

        _bs_screen.stream_target = _blocking_stream
        try:
            bridge = asyncio.create_task(
                browser_ws_router._bridge_browser(
                    ws,
                    {
                        "hermes_home": str(tmp_path),
                        "viewer_id": "watcher-cancel",
                        "target_id": "T1",
                        "cdp_url": "ws://127.0.0.1:9222/browser",
                    },
                )
            )
            await asyncio.wait_for(started.wait(), timeout=2.0)
            bridge.cancel()
            with pytest.raises(asyncio.CancelledError):
                await bridge
            await asyncio.sleep(0)
            leaked = [
                t.get_name()
                for t in asyncio.all_tasks()
                if t.get_name().startswith("browser-ws-") and not t.done()
            ]
            return leaked
        finally:
            _bs_screen.stream_target = orig_stream

    assert asyncio.run(_scenario_cancel()) == []


def test_holder_stream_survives_idle_expiry_and_same_viewer_reacquire(tmp_path, boundary):
    """When the holder's own lease expires in place (same epoch) and the same viewer re-acquires
    (epoch + 1), their stream must stay open rather than closing with 4000 control-taken."""
    import asyncio

    from browser.screen import stream as _bs_screen

    async def _run() -> tuple[list[bytes], list[tuple[int, str]]]:
        ws = _FakeWebSocket()
        orig_stream = _bs_screen.stream_target
        lease_path = tmp_path / "cache" / "browser" / "control-lease.json"
        screen_lease.acquire("viewer-reacq", profile_key=str(tmp_path), target_id="T1")

        async def _fake_stream(cdp_url, target_id, *, on_frame, stop_event, capture_epoch=None, **kw):
            # 1. Idle-expire in place (epoch stays 1, holder becomes agent on read).
            cur = json.loads(lease_path.read_text(encoding="utf-8-sig"))
            cur["since"] = 1.0
            cur["last_activity"] = 1.0
            cur["idle_timeout_s"] = 5.0
            lease_path.write_text(json.dumps(cur), encoding="utf-8")
            cap1 = await capture_epoch() if capture_epoch else None
            assert cap1 == 1
            # 2. Same viewer re-acquires (epoch becomes 2).
            screen_lease.acquire("viewer-reacq", profile_key=str(tmp_path), target_id="T1")
            cap2 = await capture_epoch() if capture_epoch else None
            assert cap2 == 2
            await on_frame(b"frame-after-reacquire", cap2)
            stop_event.set()

        _bs_screen.stream_target = _fake_stream
        try:
            await browser_ws_router._bridge_browser(
                ws,
                {
                    "hermes_home": str(tmp_path),
                    "viewer_id": "viewer-reacq",
                    "target_id": "T1",
                    "cdp_url": "ws://127.0.0.1:9222/browser",
                },
            )
            return ws.sent_bytes, ws.closed
        finally:
            _bs_screen.stream_target = orig_stream
            screen_lease.release("viewer-reacq", profile_key=str(tmp_path))

    sent, closed = asyncio.run(_run())
    assert sent == [b"frame-after-reacquire"]
    assert all(code != 4000 for code, _reason in closed)


@pytest.mark.asyncio
async def test_cancel_during_first_heartbeat_does_not_pin_the_browser(tmp_path, monkeypatch):
    import asyncio
    from browser.screen import activity
    from tests.waiting import async_wait_until

    ws = _FakeWebSocket()
    home, url = str(tmp_path), "ws://localhost:9222/browser"
    started, finish, written = threading.Event(), threading.Event(), threading.Event()
    write = activity._write_deadline

    def slow_write(path, ttl):
        started.set()
        assert finish.wait(5)
        write(path, ttl)
        written.set()

    monkeypatch.setattr(activity, "_write_deadline", slow_write)
    task = asyncio.create_task(browser_ws_router._bridge_browser(ws, {
        "hermes_home": home, "target_id": "T1", "viewer_id": "viewer", "cdp_url": url,
    }))
    try:
        assert await asyncio.to_thread(started.wait, 3)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        finish.set()
    assert await asyncio.to_thread(written.wait, 3)
    await async_wait_until(lambda: not activity.has_active_viewer(home, cdp_url=url), timeout=3)
