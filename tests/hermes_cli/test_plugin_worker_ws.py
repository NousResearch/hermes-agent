"""Tests for the plugin worker WebSocket seam and ``device-worker`` ticket purpose."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace

import pytest
from starlette.datastructures import Headers
from starlette.websockets import WebSocket

from gateway.run_api import GatewayRuntimeAPI
from gateway.runtime_bootstrap import DASHBOARD_LOGIN, TicketStore
from hermes_cli import plugin_worker_ws
from hermes_cli.plugin_isolation import HOST_OBJECT_BASES, HOST_UNSUPPORTED_CTX_METHODS
from hermes_cli.plugin_worker_ws import (
    WorkerPrincipal,
    WorkerUpgrade,
    build_worker_upgrade,
    invoke_worker_authorize,
    resolve_worker_ws_handler,
    wrap_worker_ws,
)
from hermes_cli.plugins import PluginContext, PluginManager
from hermes_cli.plugins_manifest import PluginManifest
from hermes_cli.web_routers import chat_ws
from hermes_cli.web_server_boundary import (
    _DEVICE_WORKER_WS_PROTOCOL,
    _DEVICE_WORKER_WS_TICKET_PROTOCOL_PREFIX,
)
from hermes_cli.web_server_session_relay import (
    CLOSE_GATEWAY_UNAVAILABLE,
    GatewayUnavailable,
    SessionRelay,
    dial_device_worker,
)
from hermes_constants import hermes_home_key


def _make_ctx(name: str = "demo", *, manager: PluginManager | None = None, scope_key: str | None = None):
    mgr = manager if manager is not None else PluginManager(scope_key=scope_key)
    ctx = PluginContext(PluginManifest(name=name, version="1.0.0", description="test"), mgr)
    return mgr, ctx


def _make_scope(
    *,
    path: str = "/api/ws",
    headers: list[tuple[bytes, bytes]] | None = None,
    query_string: bytes = b"",
    client: tuple[str, int] | None = ("127.0.0.1", 41234),
    subprotocols: list[str] | None = None,
) -> dict:
    return {
        "type": "websocket",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "scheme": "ws",
        "path": path,
        "raw_path": path.encode("latin-1"),
        "query_string": query_string,
        "root_path": "",
        "headers": headers if headers is not None else [],
        "client": client,
        "server": ("127.0.0.1", 9119),
        "subprotocols": subprotocols if subprotocols is not None else [],
    }


def _make_ws(
    *,
    protocols: str | None = None,
    extra_headers: list[tuple[str, str]] | None = None,
    query: str = "",
    client: tuple[str, int] | None = ("127.0.0.1", 41234),
    app_state: SimpleNamespace | None = None,
    extra_scope: dict | None = None,
    incoming: list[dict] | None = None,
) -> tuple[WebSocket, list[dict]]:
    raw_headers: list[tuple[bytes, bytes]] = [(b"host", b"127.0.0.1:9119")]
    subs: list[str] = []
    if protocols is not None:
        raw_headers.append((b"sec-websocket-protocol", protocols.encode("latin-1")))
        subs = [p.strip() for p in protocols.split(",") if p.strip()]
    for k, v in extra_headers or ():
        raw_headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))
        if k.lower() == "sec-websocket-protocol":
            subs.extend(p.strip() for p in v.split(",") if p.strip())
    scope = _make_scope(
        headers=raw_headers,
        query_string=query.encode("latin-1"),
        client=client,
        subprotocols=subs,
    )
    if app_state is not None:
        scope["app"] = SimpleNamespace(state=app_state)
    if extra_scope:
        scope.update(extra_scope)
    queue = list(incoming or [{"type": "websocket.connect"}])
    sent: list[dict] = []

    async def receive():
        if queue:
            return queue.pop(0)
        return {"type": "websocket.disconnect", "code": 1000}

    async def send(msg):
        sent.append(msg)

    return WebSocket(scope, receive, send), sent


async def _noop_handler(ws, principal):
    await ws.accept()


def _ok_auth(upgrade: WorkerUpgrade) -> WorkerPrincipal:
    return WorkerPrincipal(device_id="dev-1", plugin_id="demo", token_id="tok-1")


def test_isolation_table_marks_worker_ws_unsupported():
    assert "register_worker_ws_handler" in HOST_UNSUPPORTED_CTX_METHODS
    assert "register_worker_ws_handler" not in HOST_OBJECT_BASES


def test_registration_validation_and_unload(monkeypatch, tmp_path):
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.setattr("hermes_cli.plugins.get_process_hermes_home", lambda: launch)

    mgr, ctx = _make_ctx("demo", scope_key=hermes_home_key(launch))

    with pytest.raises(TypeError, match="handler"):
        ctx.register_worker_ws_handler("hermes-worker.demo.v1", "not-callable", authorize=_ok_auth)
    with pytest.raises(TypeError, match="authorize"):
        ctx.register_worker_ws_handler("hermes-worker.demo.v1", _noop_handler, authorize=None)

    for bad_proto in (
        "hermes-worker.other.v1",
        "hermes-worker.demo.v0",
        "hermes-worker.demo.v01",
        "hermes-worker.demo",
        "hermes-worker.demo.v1.extra",
        "hermes-gateway-v1",
        "",
        123,
    ):
        with pytest.raises(ValueError, match="protocol"):
            ctx.register_worker_ws_handler(bad_proto, _noop_handler, authorize=_ok_auth)

    for bad_header in (
        "cookie",
        "Cookie",
        "authorization",
        "Authorization",
        "host",
        "x-hermes-gateway-ticket",
        "X-Hermes-Session-Token",
        "",
        "   ",
        "x-bad\r\nheader",
        "x-bad header",
        123,
    ):
        with pytest.raises(ValueError, match="auth_header"):
            ctx.register_worker_ws_handler(
                "hermes-worker.demo.v1", _noop_handler, authorize=_ok_auth, auth_header=bad_header,
            )

    reg = ctx.register_worker_ws_handler(
        "hermes-worker.demo.v12", _noop_handler, authorize=_ok_auth, auth_header="X-Custom-Worker",
    )
    assert reg is not None
    assert "hermes-worker.demo.v12" in mgr._worker_ws_handlers
    assert mgr._worker_ws_handlers["hermes-worker.demo.v12"].auth_header == "x-custom-worker"

    reg.dispose()
    assert "hermes-worker.demo.v12" not in mgr._worker_ws_handlers

    ctx.register_worker_ws_handler("hermes-worker.demo.v1", _noop_handler, authorize=_ok_auth)
    assert "hermes-worker.demo.v1" in mgr._worker_ws_handlers
    mgr.unload()
    assert mgr._worker_ws_handlers == {}


def test_registration_rejected_on_non_launch_profile(monkeypatch, tmp_path):
    launch = tmp_path / "launch"
    secondary = tmp_path / "secondary"
    launch.mkdir()
    secondary.mkdir()
    monkeypatch.setattr("hermes_cli.plugins.get_process_hermes_home", lambda: launch)

    mgr, ctx = _make_ctx("demo", scope_key=hermes_home_key(secondary))
    reg = ctx.register_worker_ws_handler("hermes-worker.demo.v1", _noop_handler, authorize=_ok_auth)
    assert reg is None
    assert mgr._worker_ws_handlers == {}
    assert mgr._ownership_ledger == {}


@pytest.mark.asyncio
async def test_resolve_fast_path_and_discovery(monkeypatch, tmp_path):
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.setattr("hermes_cli.plugins.get_process_hermes_home", lambda: launch)

    mgr, ctx = _make_ctx("demo", scope_key=hermes_home_key(launch))
    discovered_calls: list[bool] = []

    def fake_ensure():
        discovered_calls.append(True)
        mgr._discovered = True
        return mgr

    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: mgr)
    monkeypatch.setattr("hermes_cli.plugins._ensure_plugins_discovered", fake_ensure)

    assert await resolve_worker_ws_handler([]) is None
    assert await resolve_worker_ws_handler(["hermes-gateway-v1", "hermes-plugin-v1"]) is None
    assert discovered_calls == []

    assert await resolve_worker_ws_handler(["hermes-worker.demo.v1"]) is None
    assert discovered_calls == [True]

    ctx.register_worker_ws_handler("hermes-worker.demo.v1", _noop_handler, authorize=_ok_auth)
    entry = await resolve_worker_ws_handler(["hermes-worker.demo.v1"])
    assert entry is not None and entry.protocol == "hermes-worker.demo.v1"
    assert discovered_calls == [True]


@pytest.mark.asyncio
async def test_invoke_worker_authorize_sync_async_and_fail_closed(monkeypatch, tmp_path):
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.setattr("hermes_cli.plugins.get_process_hermes_home", lambda: launch)
    mgr, ctx = _make_ctx("demo", scope_key=hermes_home_key(launch))
    upgrade = WorkerUpgrade(
        protocol="hermes-worker.demo.v1",
        path="/api/ws",
        headers={"x-hermes-device-token": "t"},
        query_params={},
        client=("127.0.0.1", 1234),
        profile_home=str(launch),
    )

    loop_tid = threading.get_ident()
    seen_sync_tid: list[int] = []

    def sync_ok(u):
        seen_sync_tid.append(threading.get_ident())
        return WorkerPrincipal(device_id="d-sync", plugin_id="demo")

    async def async_ok(u):
        assert asyncio.get_running_loop() is not None
        return WorkerPrincipal(device_id="d-async", plugin_id="demo", token_id="tk")

    def sync_raises(u):
        raise RuntimeError("boom")

    async def async_raises(u):
        raise ValueError("async-boom")

    for idx, (fn, expected_id) in enumerate(
        [
            (sync_ok, "d-sync"),
            (async_ok, "d-async"),
            (lambda u: None, None),
            (sync_raises, None),
            (async_raises, None),
            (lambda u: {"device_id": "raw"}, None),
            (lambda u: WorkerPrincipal(device_id="spoof", plugin_id="other"), None),
        ],
        start=1,
    ):
        proto = f"hermes-worker.demo.v{idx}"
        ctx.register_worker_ws_handler(proto, _noop_handler, authorize=fn)
        entry = mgr._worker_ws_handlers[proto]
        res = await invoke_worker_authorize(entry, upgrade)
        if expected_id is None:
            assert res is None
        else:
            assert isinstance(res, WorkerPrincipal) and res.device_id == expected_id

    assert seen_sync_tid and seen_sync_tid[0] != loop_tid


@pytest.mark.asyncio
async def test_upgrade_and_wrap_worker_ws_strip_credentials_and_pin_subprotocol():
    ws, sent = _make_ws(
        protocols="hermes-device-worker-v1, hermes-device-worker-ticket.SECRET, hermes-worker.demo.v1",
        extra_headers=[
            ("Cookie", "sid=1"),
            ("Authorization", "Bearer topsecret"),
            ("X-Hermes-Session-Token", "sess"),
            ("X-Hermes-Gateway-Ticket", "gt"),
            ("X-Hermes-Device-Token", "devtok"),
        ],
        extra_scope={"hermes.release_live_ws": lambda: None},
    )
    upgrade = build_worker_upgrade(ws, "hermes-worker.demo.v1", "/tmp/home")
    assert set(upgrade.headers) == {"host", "sec-websocket-protocol", "x-hermes-device-token"}
    assert "SECRET" not in upgrade.headers["sec-websocket-protocol"]
    assert upgrade.headers["x-hermes-device-token"] == "devtok"

    wrapped = wrap_worker_ws(ws.scope, ws.receive, ws.send, "hermes-worker.demo.v1")
    assert "hermes.release_live_ws" not in wrapped.scope
    assert all("SECRET" not in p for p in wrapped.scope["subprotocols"])
    assert "cookie" not in wrapped.headers
    assert "authorization" not in wrapped.headers
    assert "x-hermes-session-token" not in wrapped.headers
    assert "x-hermes-gateway-ticket" not in wrapped.headers
    assert wrapped.headers["x-hermes-device-token"] == "devtok"
    assert "SECRET" not in wrapped.headers.get("sec-websocket-protocol", "")

    await wrapped.accept(subprotocol="wrong-proto")
    assert sent[-1]["type"] == "websocket.accept"
    assert sent[-1]["subprotocol"] == "hermes-worker.demo.v1"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("protocols", "extra_headers", "query", "allowed"),
    [
        ("hermes-worker.demo.v1", [("Origin", "https://evil.example")], "", True),
        ("hermes-worker.demo.v1", [("Origin", "http://127.0.0.1:9119")], "", True),
        ("hermes-worker.demo.v1", [("Sec-Fetch-Site", "cross-site")], "", True),
        ("hermes-worker.demo.v1", [("Sec-Fetch-Site", "same-origin")], "", True),
        ("hermes-worker.demo.v1", [], "", False),
        ("hermes-worker.demo.v1, hermes-worker.other.v1", [], "", True),
        ("hermes-worker.demo.v1, hermes-gateway-ticket.abc", [], "", True),
        ("hermes-worker.demo.v1, hermes-plugin-ticket.abc", [], "", True),
        ("hermes-worker.demo.v1, hermes-device-worker-ticket.abc", [], "", True),
        ("hermes-worker.demo.v1", [("Sec-WebSocket-Protocol", "hermes-device-worker-ticket.abc")], "", True),
        ("hermes-worker.demo.v1", [], "token=abc", True),
        ("hermes-worker.demo.v1", [], "ticket=abc", True),
        ("hermes-worker.demo.v1", [], "internal=1", True),
        ("hermes-worker.demo.v1", [("X-Hermes-Gateway-Ticket", "abc")], "", True),
        ("hermes-worker.demo.v1", [("X-Hermes-Gateway-Ticket", "")], "", True),
    ],
)
async def test_chat_ws_pre_accept_4403_guards(monkeypatch, protocols, extra_headers, query, allowed):
    monkeypatch.setattr(chat_ws, "_ws_request_is_allowed", lambda _ws: allowed)
    monkeypatch.setattr(chat_ws, "_close_unless_sidecar_allowed", lambda *a, **kw: pytest.fail("must not reach sidecar"))

    async def fail_resolve(_protos):
        pytest.fail("must not resolve handler on 4403")

    monkeypatch.setattr(plugin_worker_ws, "resolve_worker_ws_handler", fail_resolve)

    ws, sent = _make_ws(
        protocols=protocols,
        extra_headers=extra_headers,
        query=query,
        app_state=SimpleNamespace(session_authority=None, session_relay=None),
    )
    await chat_ws.gateway_ws(ws)
    assert sent == [{"type": "websocket.close", "code": 4403, "reason": ""}]


@pytest.mark.asyncio
async def test_chat_ws_unknown_protocol_and_auth_denied_close_4401(monkeypatch, tmp_path):
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.setattr("hermes_cli.plugins.get_process_hermes_home", lambda: launch)
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: launch)
    monkeypatch.setattr(chat_ws, "_ws_request_is_allowed", lambda _ws: True)

    mgr, ctx = _make_ctx("demo", scope_key=hermes_home_key(launch))
    mgr._discovered = True
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: mgr)

    ws_unknown, sent_unknown = _make_ws(
        protocols="hermes-worker.demo.v99",
        app_state=SimpleNamespace(session_authority=None, session_relay=None),
    )
    await chat_ws.gateway_ws(ws_unknown)
    assert sent_unknown == [{"type": "websocket.close", "code": 4401, "reason": ""}]

    ctx.register_worker_ws_handler("hermes-worker.demo.v1", _noop_handler, authorize=lambda u: None)
    ws_denied, sent_denied = _make_ws(
        protocols="hermes-worker.demo.v1",
        app_state=SimpleNamespace(session_authority=None, session_relay=None),
    )
    await chat_ws.gateway_ws(ws_denied)
    assert sent_denied == [{"type": "websocket.close", "code": 4401, "reason": ""}]


@pytest.mark.asyncio
async def test_chat_ws_dispatch_local_and_relay(monkeypatch, tmp_path):
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.setattr("hermes_cli.plugins.get_process_hermes_home", lambda: launch)
    monkeypatch.setattr("hermes_constants.get_hermes_home", lambda: launch)
    monkeypatch.setattr(chat_ws, "_ws_request_is_allowed", lambda _ws: True)

    mgr, ctx = _make_ctx("demo", scope_key=hermes_home_key(launch))
    mgr._discovered = True
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: mgr)

    handled: list[tuple[str, str, int]] = []
    released_count = 0

    def release():
        nonlocal released_count
        released_count += 1

    async def handler(wrapped_ws, principal):
        assert "cookie" not in wrapped_ws.headers
        await wrapped_ws.accept()
        handled.append((principal.device_id, wrapped_ws.headers["x-worker-tok"], released_count))

    ctx.register_worker_ws_handler(
        "hermes-worker.demo.v1", handler, authorize=_ok_auth, auth_header="x-worker-tok",
    )

    ws_local, sent_local = _make_ws(
        protocols="hermes-worker.demo.v1",
        extra_headers=[("Sec-Fetch-Site", "none"), ("X-Worker-Tok", "abc"), ("Cookie", "c=1")],
        app_state=SimpleNamespace(session_authority=None, session_relay=None),
        extra_scope={"hermes.release_live_ws": release},
    )
    await chat_ws.gateway_ws(ws_local)
    assert handled == [("dev-1", "abc", 1)]
    assert sent_local[0]["type"] == "websocket.accept"
    assert sent_local[0]["subprotocol"] == "hermes-worker.demo.v1"

    relayed: list[tuple] = []

    class FakeRelay:
        home = launch

        async def relay_device_worker(self, ws, protocol, *, auth_header, local=None):
            relayed.append((protocol, auth_header, callable(local)))

    ws_rel, _ = _make_ws(
        protocols="hermes-worker.demo.v1",
        extra_headers=[("X-Worker-Tok", "abc")],
        app_state=SimpleNamespace(session_authority=None, session_relay=FakeRelay()),
    )
    await chat_ws.gateway_ws(ws_rel)
    assert relayed == [("hermes-worker.demo.v1", "x-worker-tok", True)]


def test_device_worker_ticket_store_capabilities_and_restrictions():
    store = TicketStore("inst-1", frozenset({"/tmp/p1"}))

    with pytest.raises(PermissionError):
        store.mint(profile_id="/tmp/p1", subject="uid:1", purpose="device-worker", scope="host")
    with pytest.raises(PermissionError):
        store.mint(profile_id="/tmp/p1", subject="uid:1", purpose="device-worker", via=DASHBOARD_LOGIN)

    ticket = store.mint(
        profile_id="/tmp/p1", subject="uid:1", purpose="device-worker", refuse_restart_wait=True,
    )
    with pytest.raises(PermissionError):
        store.redeem(ticket, profile_id="/tmp/p1", purpose="interactive")
    with pytest.raises(PermissionError):
        store.redeem(ticket, profile_id="/tmp/p1", purpose="worker-adoption")

    grant = store.redeem(ticket, profile_id="/tmp/p1", purpose="device-worker")
    assert grant["capabilities"] == frozenset({"device:worker"})
    assert not any(cap.startswith("session:") for cap in grant["capabilities"])
    assert grant["scope"] == "profile"
    assert grant["refuse_restart_wait"] is True


@pytest.mark.asyncio
async def test_session_relay_raw_pipe_passthrough_and_dial_options(monkeypatch, tmp_path):
    relay = SessionRelay(tmp_path)

    # Verify _pipe(raw=True) skips fix_up_old_shape, OldPromptWire, and watch for text & binary.
    monkeypatch.setattr(
        "hermes_cli.web_server_session_relay.fix_up_old_shape",
        lambda _frame: pytest.fail("fix_up_old_shape must not run in raw mode"),
    )

    class FailWatch:
        def request(self, _data):
            pytest.fail("watch.request must not run in raw mode")

        def reply(self, _data):
            pytest.fail("watch.reply must not run in raw mode")

    old_shape_text = '{"jsonrpc":"2.0","id":1,"method":"prompt.submit","params":{"text":"hi"}}'
    raw_bytes = b"\x00\x01\x02binary"
    gw_text = '{"jsonrpc":"2.0","id":1,"result":{"ok":true}}'
    gw_bytes = b"\xff\xfereply"

    class FakeClientWS:
        def __init__(self):
            self._incoming = [
                {"type": "websocket.receive", "text": old_shape_text},
                {"type": "websocket.receive", "bytes": raw_bytes},
            ]
            self.sent_text: list[str] = []
            self.sent_bytes: list[bytes] = []
            self.closed: list[int] = []
            self.done = asyncio.Event()

        async def receive(self):
            if self._incoming:
                return self._incoming.pop(0)
            await self.done.wait()
            return {"type": "websocket.disconnect", "code": 1000}

        async def send_text(self, data):
            self.sent_text.append(data)

        async def send_bytes(self, data):
            self.sent_bytes.append(data)

        async def close(self, code=1000, reason=""):
            self.closed.append(code)

    class FakeGatewayWS:
        def __init__(self):
            self.sent: list = []
            self.got_both = asyncio.Event()
            self.close_code = 1000
            self.close_reason = ""
            self.closed = False

        async def send(self, data):
            self.sent.append(data)
            if len(self.sent) == 2:
                self.got_both.set()

        def __aiter__(self):
            return self._gen()

        async def _gen(self):
            await self.got_both.wait()
            yield gw_text
            yield gw_bytes

        async def close(self, code=1000, reason=""):
            self.closed = True

    client_ws = FakeClientWS()
    gw_ws = FakeGatewayWS()
    await relay._pipe(client_ws, gw_ws, FailWatch(), raw=True)
    assert gw_ws.sent == [old_shape_text, raw_bytes]
    assert client_ws.sent_text == [gw_text]
    assert client_ws.sent_bytes == [gw_bytes]
    assert client_ws.closed == [1000]

    # Verify dial_device_worker uses start=False, device-worker ticket, compression=None, and subprotocol check.
    connect_calls: list[dict] = []
    ticket_calls: list[dict] = []
    resolve_calls: list[bool] = []

    endpoint = SimpleNamespace(api_origin="http://127.0.0.1:9119", profile_id=str(tmp_path), instance_id="i1")

    def fake_resolve(home, settle_s=None, *, start=True):
        resolve_calls.append(start)
        return SimpleNamespace(state="ready", endpoint=endpoint, reason_code=None, detail=None)

    def fake_ticket(home, ep, **kwargs):
        ticket_calls.append(kwargs)
        return "dw-tok-1"

    class FakeConnected:
        def __init__(self, subprotocol):
            self.subprotocol = subprotocol
            self.closed = False

        async def close(self):
            self.closed = True

    async def fake_connect(url, **kwargs):
        connect_calls.append({"url": url, **kwargs})
        return FakeConnected(kwargs["subprotocols"][-1])

    monkeypatch.setattr("hermes_cli.web_server_session_relay._resolve_gateway", fake_resolve)
    monkeypatch.setattr("hermes_cli.gateway_runtime.attachable", lambda f: f.state == "ready")
    monkeypatch.setattr("hermes_cli.gateway_client._session_ticket", fake_ticket)
    monkeypatch.setattr("websockets.asyncio.client.connect", fake_connect)

    conn = await dial_device_worker(tmp_path, "hermes-worker.demo.v1", forward_headers={"x-worker": "v"})
    assert conn.subprotocol == "hermes-worker.demo.v1"
    assert resolve_calls == [False]
    assert ticket_calls == [{"purpose": "device-worker", "refuse_restart_wait": True}]
    assert connect_calls[0]["subprotocols"] == [
        _DEVICE_WORKER_WS_PROTOCOL,
        f"{_DEVICE_WORKER_WS_TICKET_PROTOCOL_PREFIX}dw-tok-1",
        "hermes-worker.demo.v1",
    ]
    assert connect_calls[0]["additional_headers"] == {"x-worker": "v"}
    assert connect_calls[0]["compression"] is None
    assert connect_calls[0]["proxy"] is None
    assert connect_calls[0]["ping_interval"] is None
    assert connect_calls[0]["ping_timeout"] is None
    assert connect_calls[0]["max_size"] == 16 * 1024 * 1024

    # Subprotocol mismatch fails closed and closes gateway socket.
    bad_conn = FakeConnected("wrong-proto")

    async def fake_connect_bad(url, **kwargs):
        return bad_conn

    monkeypatch.setattr("websockets.asyncio.client.connect", fake_connect_bad)
    with pytest.raises(GatewayUnavailable, match="protocol_mismatch"):
        await dial_device_worker(tmp_path, "hermes-worker.demo.v1")
    assert bad_conn.closed is True

    # relay_device_worker forwards ONLY auth_header and closes 4513 on GatewayUnavailable.
    forwarded: list[dict | None] = []

    async def fake_dial_unavailable(home, protocol, *, forward_headers=None, max_size=16 * 1024 * 1024):
        forwarded.append(forward_headers)
        raise GatewayUnavailable("down")

    monkeypatch.setattr("hermes_cli.web_server_session_relay.dial_device_worker", fake_dial_unavailable)
    ws_edge = SimpleNamespace(
        headers=Headers({"x-worker": "only-this", "cookie": "secret", "x-other": "nope"}),
        accepted=[],
        closed=[],
    )

    async def accept(subprotocol=None):
        ws_edge.accepted.append(subprotocol)

    async def close(code=1000, reason=""):
        ws_edge.closed.append(code)

    ws_edge.accept = accept
    ws_edge.close = close
    await relay.relay_device_worker(ws_edge, "hermes-worker.demo.v1", auth_header="x-worker")
    assert ws_edge.accepted == ["hermes-worker.demo.v1"]
    assert forwarded == [{"x-worker": "only-this"}]
    assert ws_edge.closed == [CLOSE_GATEWAY_UNAVAILABLE]


@pytest.mark.asyncio
async def test_gateway_runtime_api_device_worker_guards_and_live_ws_release(monkeypatch, tmp_path):
    launch = tmp_path / "launch"
    launch.mkdir()
    monkeypatch.setattr("hermes_cli.plugins.get_process_hermes_home", lambda: launch)
    monkeypatch.setattr("gateway.drain_control.restart_wait_open", lambda _r: False)

    import gateway.run_idle_exit as idle_exit

    def fail_attached(_runner):
        pytest.fail("attached_client must not be called for device-worker sockets")

    monkeypatch.setattr(idle_exit, "attached_client", fail_attached)

    mgr, ctx = _make_ctx("demo", scope_key=hermes_home_key(launch))
    mgr._discovered = True
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: mgr)

    store = TicketStore("inst-1", frozenset({str(launch)}))
    authority = SimpleNamespace(profile_id=str(launch), instance_id="inst-1", runner=None)
    runner = SimpleNamespace(
        _draining=False,
        _running=True,
        _live_websockets=0,
        session_runtime_descriptor={"state": "ready"},
        session_ticket_store=store,
    )
    monkeypatch.setattr("gateway.session_authorities.authority_for_profile_id", lambda _r, pid: authority)

    observed: list[dict] = []

    async def worker_handler(wrapped_ws, principal):
        observed.append({
            "live_during": runner._live_websockets,
            "device_id": principal.device_id,
            "subprotocols": list(wrapped_ws.scope["subprotocols"]),
            "header_token": wrapped_ws.headers.get("x-hermes-device-token"),
        })
        await wrapped_ws.accept()

    ctx.register_worker_ws_handler("hermes-worker.demo.v1", worker_handler, authorize=_ok_auth)

    async def webapp(scope, receive, send):
        pytest.fail("device-worker ticket must not fall through to webapp")

    api = GatewayRuntimeAPI(webapp, runner, SimpleNamespace(state=None))

    def _mint():
        return store.mint(profile_id=str(launch), subject="uid:1", purpose="device-worker", refuse_restart_wait=True)

    async def _call(protocols, *, peer="127.0.0.1", extra_headers=None):
        headers = [(b"host", b"127.0.0.1:9119"), (b"sec-websocket-protocol", protocols.encode("latin-1"))]
        for k, v in extra_headers or ():
            headers.append((k.lower().encode("latin-1"), v.encode("latin-1")))
        scope = _make_scope(
            headers=headers,
            client=(peer, 40000),
            subprotocols=[p.strip() for p in protocols.split(",") if p.strip()],
        )
        sent: list[dict] = []
        called = False

        async def receive():
            nonlocal called
            if not called:
                called = True
                return {"type": "websocket.connect"}
            return {"type": "websocket.disconnect", "code": 1000}

        async def send(msg):
            sent.append(msg)

        await api(scope, receive, send)
        assert runner._live_websockets == 0
        return sent

    # Remote peer (RFC 5737 TEST-NET-2) rejected 4403 without redeeming ticket.
    t_remote = _mint()
    sent = await _call(f"hermes-device-worker-v1, hermes-device-worker-ticket.{t_remote}, hermes-worker.demo.v1",
                       peer="198.51.100.10")
    assert sent[0]["code"] == 4403
    assert store.redeem(t_remote, profile_id=str(launch), purpose="device-worker")["purpose"] == "device-worker"

    # Relay header and Origin rejected 4403.
    t_xff = _mint()
    sent = await _call(f"hermes-device-worker-v1, hermes-device-worker-ticket.{t_xff}, hermes-worker.demo.v1",
                       extra_headers=[("X-Forwarded-For", "198.51.100.10")])
    assert sent[0]["code"] == 4403
    sent = await _call(f"hermes-device-worker-v1, hermes-device-worker-ticket.{t_xff}, hermes-worker.demo.v1",
                       extra_headers=[("Origin", "http://127.0.0.1:9119")])
    assert sent[0]["code"] == 4403
    assert store.redeem(t_xff, profile_id=str(launch), purpose="device-worker")["purpose"] == "device-worker"

    # Missing base protocol rejected 4403.
    sent = await _call("hermes-device-worker-ticket.abc, hermes-worker.demo.v1")
    assert sent[0]["code"] == 4403

    # Wrong purpose ticket rejected 4403.
    t_interactive = store.mint(profile_id=str(launch), subject="uid:1", purpose="interactive")
    sent = await _call(f"hermes-device-worker-v1, hermes-device-worker-ticket.{t_interactive}, hermes-worker.demo.v1")
    assert sent[0]["code"] == 4403

    # restart_wait_open rejected 1013 without redeeming.
    t_wait = _mint()
    monkeypatch.setattr("gateway.drain_control.restart_wait_open", lambda _r: True)
    sent = await _call(f"hermes-device-worker-v1, hermes-device-worker-ticket.{t_wait}, hermes-worker.demo.v1")
    assert sent[0]["code"] == 1013
    assert store.redeem(t_wait, profile_id=str(launch), purpose="device-worker")["purpose"] == "device-worker"
    monkeypatch.setattr("gateway.drain_control.restart_wait_open", lambda _r: False)

    # Valid ticket: redeemed, ticket stripped, subprotocol pinned, _live_websockets released during handler and not double-decremented.
    t_ok = _mint()
    sent = await _call(
        f"hermes-device-worker-v1, hermes-device-worker-ticket.{t_ok}, hermes-worker.demo.v1",
        extra_headers=[("X-Hermes-Device-Token", "dev-secret")],
    )
    assert sent[0] == {"type": "websocket.accept", "subprotocol": "hermes-worker.demo.v1", "headers": []}
    assert observed == [{
        "live_during": 0,
        "device_id": "dev-1",
        "subprotocols": ["hermes-device-worker-v1", "hermes-worker.demo.v1"],
        "header_token": "dev-secret",
    }]
    assert runner._live_websockets == 0
    with pytest.raises(PermissionError):
        store.redeem(t_ok, profile_id=str(launch), purpose="device-worker")

    # Embedded path (no device-worker ticket): falls through to chat_ws.gateway_ws and still releases once.
    observed.clear()
    monkeypatch.setattr(chat_ws, "_ws_request_is_allowed", lambda _ws: True)

    async def embedded_app(scope, receive, send):
        await chat_ws.gateway_ws(WebSocket(scope, receive, send))

    embedded_api = GatewayRuntimeAPI(
        embedded_app, runner, SimpleNamespace(state=SimpleNamespace(session_authority=authority, session_relay=None)),
    )
    scope = _make_scope(
        headers=[
            (b"host", b"127.0.0.1:9119"),
            (b"sec-websocket-protocol", b"hermes-worker.demo.v1"),
            (b"x-hermes-device-token", b"embedded-secret"),
        ],
        subprotocols=["hermes-worker.demo.v1"],
    )
    sent_emb: list[dict] = []

    async def recv_emb():
        return {"type": "websocket.connect"}

    async def send_emb(msg):
        sent_emb.append(msg)

    await embedded_api(scope, recv_emb, send_emb)
    assert observed == [{
        "live_during": 0,
        "device_id": "dev-1",
        "subprotocols": ["hermes-worker.demo.v1"],
        "header_token": "embedded-secret",
    }]
    assert runner._live_websockets == 0
    assert sent_emb[0]["subprotocol"] == "hermes-worker.demo.v1"
