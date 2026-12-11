"""A plugin screen provider serves a profile's Bot Screen through core's own contracts.

``ctx.register_screen_provider`` puts a :class:`bots.desktop.screen_provider.BotScreenProvider` in
``bots.desktop.screen_registry``; ``bots.desktop.runtime``, ``bots.desktop.thumbnail`` and the
``/api/display/ws`` bridge ask it first and keep their Linux path otherwise. These tests pin the
properties the hook promises:

* per-profile opt-in: a profile the provider does not claim keeps byte-identical core behaviour;
* no provider registered = nothing changes;
* a raising provider falls back to core with one logged warning;
* core's Host/Origin policy, single-use display ticket and control lease run BEFORE any provider
  stream is opened, and stay authoritative over the bytes that do flow (Take Over still gates input);
* unload / force-reload unregisters.
"""

from __future__ import annotations

import asyncio
import contextlib
import os
import time
from pathlib import Path

import pytest

from bots.desktop import lease, runtime, screen_registry, thumbnail
from bots.desktop.screen_provider import BotScreenProvider
from tests.bot_desktop_lease import reset_lease

HOME = "/srv/hermes/bot-a"


class RecordingScreen(BotScreenProvider):
    """A screen that reports exactly what the test tells it to, and records every call."""

    def __init__(self, name="fake-screen", *, serves=(HOME,), running=False, socket=None,
                 status_error=None, thumbnail_url=None):
        self._name = name
        self.claimed = set(serves)
        self.running = running
        self.socket = socket
        self.status_error = status_error
        self.thumbnail_url = thumbnail_url
        self.calls: list[tuple] = []

    @property
    def name(self):
        return self._name

    def serves(self, profile_key):
        self.calls.append(("serves", profile_key))
        return profile_key in self.claimed

    def status(self, profile_key):
        self.calls.append(("status", profile_key))
        if self.status_error is not None:
            raise self.status_error
        return {"running": self.running, "display": "Test Desk", "geometry": "800x600",
                "socket": self.socket}

    def start(self, *, wait_seconds):
        self.calls.append(("start", wait_seconds))
        self.running = True

    def stop(self):
        self.calls.append(("stop",))
        was, self.running = self.running, False
        return was

    def socket_path(self):
        return Path(self.socket) if self.socket and self.running else None

    def thumbnail(self, max_size, quality):
        self.calls.append(("thumbnail", max_size, quality))
        return self.thumbnail_url


class FakeScreen(RecordingScreen):
    """Same, but a screen whose default ``open_rfb()`` is deliberately never used (no socket)."""

    async def open_rfb(self):
        self.calls.append(("open_rfb",))
        raise OSError("this test does not serve frames")


@pytest.fixture
def home(tmp_path, monkeypatch):
    """The served profile's home, and the ACTIVE home the registry resolves against."""
    served = tmp_path / "bot-a"
    served.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(served))
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]
    yield str(served.resolve())  # /var -> /private/var: the bridge and the lease must agree on the home
    screen_registry._reset_for_tests()  # type: ignore[attr-defined]


def _ctx():
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    return PluginContext(PluginManifest(name="probe-screen", source="user"), PluginManager())


def _register(provider):
    """Register through the public plugin API (the path a plugin's ``register(ctx)`` takes)."""
    return _ctx().register_screen_provider(provider)  # type: ignore[attr-defined]


# -- the hook registers, and the runtime reads through it -------------------------------------------

def test_a_registered_provider_supplies_status_start_and_stop(home):
    fake = FakeScreen(serves=(home,))
    handle = _register(fake)
    try:
        assert screen_registry.active() is fake

        st = runtime.status()
        assert (st.supported, st.running, st.display, st.geometry) == (True, False, "Test Desk", "800x600")
        assert st.placement == "gateway"

        started = runtime.start(wait_seconds=3)
        assert started.running is True and ("start", 3) in fake.calls
        assert runtime.screen_available() is True

        assert runtime.stop() is True
        assert runtime.status().running is False
    finally:
        handle.dispose()
    assert screen_registry.active() is None


def test_a_providers_refusal_reaches_the_caller_as_core_s_own_would(home):
    fake = FakeScreen(serves=(home,))

    def refuse(*, wait_seconds):
        raise RuntimeError("Screen Recording permission is not granted")

    fake.start = refuse  # type: ignore[method-assign]
    handle = _register(fake)
    try:
        with pytest.raises(RuntimeError, match="Screen Recording"):
            runtime.start()
    finally:
        handle.dispose()


# -- per profile ------------------------------------------------------------------------------------

def test_a_profile_the_provider_does_not_claim_keeps_core_behaviour(home):
    fake = FakeScreen(serves=("/srv/hermes/somewhere-else",))
    handle = _register(fake)
    try:
        assert screen_registry.active() is None
        st = runtime.status()  # core's own answer for this profile
        assert st.display is None and st.running is False
        assert runtime.stop() is False
        assert [c for c in fake.calls if c[0] != "serves"] == [], "core never called the provider"
    finally:
        handle.dispose()


def test_several_providers_resolve_deterministically_and_skip_a_raising_serves(home):
    broken = FakeScreen(name="aaa-broken", serves=(home,))

    def boom(profile_key):
        raise RuntimeError("config unreadable")

    broken.serves = boom  # type: ignore[method-assign]
    good = FakeScreen(name="zzz-good", serves=(home,))
    first, second = _register(broken), _register(good)
    try:
        assert screen_registry.active() is good
        assert ("serves", home) in good.calls
    finally:
        first.dispose()
        second.dispose()


# -- fail-safe --------------------------------------------------------------------------------------

def test_a_provider_whose_status_fails_reports_the_failure_not_core_state(home):
    """A claimed profile never silently shows the host's own desktop: the failure is the status."""
    fake = FakeScreen(serves=(home,), status_error=RuntimeError("driver died"))
    handle = _register(fake)
    try:
        st = runtime.status()
        assert st.supported is False and st.running is False
        assert "driver died" in (st.blocker or "")
    finally:
        handle.dispose()


def test_a_provider_failing_anything_else_falls_back_to_core_and_is_logged(home, caplog):
    """An unexpected error (not a provider's own refusal) is a broken plugin: log it, run core's path."""
    fake = FakeScreen(serves=(home,), running=True)

    def explode():
        raise OSError("socket vanished")

    fake.stop = explode  # type: ignore[method-assign]
    handle = _register(fake)
    try:
        with caplog.at_level("WARNING"):
            runtime.stop()  # core's own path answers for this (non-Linux) host
        assert any("failed stop()" in r.getMessage() for r in caplog.records)
    finally:
        handle.dispose()


def test_a_raising_thumbnail_falls_back_to_core(home, caplog):
    fake = FakeScreen(serves=(home,), running=True)

    def grab(max_size, quality):
        raise RuntimeError("grab failed")

    fake.thumbnail = grab  # type: ignore[method-assign]
    handle = _register(fake)
    try:
        with caplog.at_level("WARNING"):
            assert thumbnail.thumbnail_data_url() is None  # core: no DISPLAY published on this host
        assert any("failed thumbnail()" in r.getMessage() for r in caplog.records)
    finally:
        handle.dispose()


# -- no provider = unchanged ------------------------------------------------------------------------

def test_no_provider_registered_registers_nothing_and_answers_as_before(home):
    assert screen_registry.list_providers() == []  # type: ignore[attr-defined]
    assert screen_registry.active() is None
    st = runtime.status()
    assert st.profile and st.running is False
    assert runtime.screen_available() == (runtime.rfb_socket_path() is not None
                                          or runtime.sandbox_screen_running())


def test_a_wrong_object_is_refused_by_the_registrar(home, caplog):
    with caplog.at_level("WARNING"):
        assert _ctx().register_screen_provider(object()) is None  # type: ignore[attr-defined]
    assert screen_registry.list_providers() == []  # type: ignore[attr-defined]
    assert any("does not inherit from BotScreenProvider" in r.getMessage() for r in caplog.records)


# -- the display side: ticket first, provider second ------------------------------------------------

def test_observe_refuses_while_the_provider_screen_is_down(home):
    """``display.observe``'s precondition is the provider's own ``running``: no host socket required."""
    from tui_gateway import methods_display

    fake = FakeScreen(serves=(home,), running=False)
    handle = _register(fake)
    try:
        assert runtime.screen_available() is False
        assert runtime.rfb_socket_path() is None and runtime.sandbox_screen_running() is False

        fake.running = True
        assert runtime.screen_available() is True
        assert runtime.rfb_socket_path() is None, "the provider owns the stream, not the host"

        # The handler asks runtime, not the host layout it used to read directly.
        import inspect
        source = inspect.getsource(methods_display)
        observe = source[source.index('@method("display.observe")'):]
        observe = observe[:observe.index('@method(', 1)]
        assert "_bd_runtime.screen_available()" in observe
    finally:
        handle.dispose()


@pytest.fixture
def webapp(monkeypatch):
    from starlette.testclient import TestClient

    from hermes_cli import web_server
    from hermes_cli.dashboard_auth import ws_tickets

    ws_tickets._reset_for_tests()
    prev = {k: getattr(web_server.app.state, k, None) for k in ("auth_required", "bound_host")}
    monkeypatch.setattr(web_server, "_SESSION_TOKEN", "a" * 43)
    web_server.app.state.auth_required = False
    web_server.app.state.bound_host = None
    client = TestClient(web_server.app)
    yield ws_tickets, client
    client.close()
    ws_tickets._reset_for_tests()
    for k, v in prev.items():
        if v is None:
            if hasattr(web_server.app.state, k):
                delattr(web_server.app.state, k)
        else:
            setattr(web_server.app.state, k, v)


def _mint(ws_tickets, served_home, viewer_id="viewer-1"):
    return ws_tickets.mint_ticket(user_id=f"display:{viewer_id}", provider="bot-desktop",
                                  extra={"hermes_home": served_home, "viewer_id": viewer_id})


def test_a_missing_or_reused_ticket_never_reaches_the_provider(home, webapp):
    ws_tickets, client = webapp
    fake = FakeScreen(serves=(home,), running=True)
    handle = _register(fake)
    try:
        with client.websocket_connect("/api/display/ws") as conn:
            with pytest.raises(Exception):
                conn.receive_bytes()
        used = _mint(ws_tickets, home)
        ws_tickets.consume_ticket(used)
        with client.websocket_connect(f"/api/display/ws?display_ticket={used}") as conn:
            with pytest.raises(Exception):
                conn.receive_bytes()
        assert ("open_rfb",) not in fake.calls
    finally:
        handle.dispose()


# -- end to end over the real bridge ----------------------------------------------------------------

_VERSION = b"RFB 003.008\n"
# version(12) + security choice(1) + ClientInit(1): the handshake the core filter rewrites in place
_HANDSHAKE = b"RFB 003.008\n\x01\x01"
_SET_PIXEL_FORMAT = bytes([0]) + bytes(19)   # SetPixelFormat (20 bytes): non-input, always forwarded
# NOTE: core's RfbClientFilter frames a FramebufferUpdateRequest as 10 bytes, not RFC 6143's 8
# (bots/desktop/rfb_filter.py _FIXED), so the padding message here is a fixed 20-byte one instead.
_KEY_EVENT = bytes([4]) + bytes(6) + b"a"     # KeyEvent "a" (8 bytes): only a lease holder may send it


class _RfbWs:
    """Just enough of a Starlette WebSocket to drive ``display._bridge`` with real bytes."""

    def __init__(self):
        self.received = bytearray()
        self.incoming: asyncio.Queue = asyncio.Queue()
        self.close_code = None

    def queue_params(self):  # pragma: no cover - not read by the bridge
        return {}

    @property
    def query_params(self):
        return {}

    @property
    def headers(self):
        return {"user-agent": "test"}

    async def accept(self):
        pass

    async def send_bytes(self, data):
        self.received.extend(data)

    async def close(self, code=1000, reason=""):
        self.close_code = code
        await self.incoming.put({"type": "websocket.disconnect", "code": code})

    async def receive(self):
        return await self.incoming.get()


async def _fake_screen(reader: asyncio.StreamReader, writer: asyncio.StreamWriter, seen: bytearray):
    """A minimal RFB 3.8 server: it announces itself, then records everything the client sends."""
    writer.write(_VERSION)
    await writer.drain()
    try:
        while (chunk := await reader.read(4096)):
            seen.extend(chunk)
    finally:
        writer.close()


async def _drive_bridge(ws: _RfbWs, home: str, script) -> None:
    from hermes_cli.web_routers import display

    task = asyncio.create_task(display._bridge(ws, {"hermes_home": home, "viewer_id": "viewer-1"}))
    await script(ws)
    for pending in asyncio.all_tasks():
        if pending is not task and pending is not asyncio.current_task():
            pending.cancel()
    task.cancel()
    await asyncio.gather(task, return_exceptions=True)


def _short_socket() -> str:
    """AF_UNIX caps a socket path at ~104 bytes; a pytest tmp_path is longer than that."""
    import tempfile
    handle = tempfile.NamedTemporaryFile(prefix="hsprov-", suffix=".sock", delete=True)
    path = handle.name
    handle.close()
    with contextlib.suppress(OSError):
        os.unlink(path)
    return path


def test_the_core_bridge_serves_a_providers_frames_and_keeps_the_lease_authoritative(home):
    """The provider hands core a plain RFB stream; core keeps the lease gate over the client bytes."""
    reset_lease()
    sock = _short_socket()
    seen = bytearray()
    fake = RecordingScreen(serves=(home,), running=True, socket=sock)
    handle = _register(fake)
    ws = _RfbWs()

    async def script(conn: _RfbWs) -> None:
        # The provider's own bytes reach the viewer through the core bridge, untouched.
        deadline = time.monotonic() + 3
        while not conn.received and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert bytes(conn.received).startswith(_VERSION)
        conn.received.clear()

        await conn.incoming.put({"type": "websocket.receive", "bytes": _HANDSHAKE})
        await conn.incoming.put({"type": "websocket.receive", "bytes": _SET_PIXEL_FORMAT})
        await conn.incoming.put({"type": "websocket.receive", "bytes": _KEY_EVENT})  # the agent's lease
        expected = len(_HANDSHAKE) + len(_SET_PIXEL_FORMAT)
        deadline = time.monotonic() + 3
        while len(seen) < expected and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.2)  # a forwarded key event would land in this window
        assert bytes(seen) == _HANDSHAKE + _SET_PIXEL_FORMAT, "core's filter dropped non-holder input"

        # A human takes over: the very next key event crosses, still through core's filter.
        lease.acquire("viewer-1", profile_key=str(Path(home).resolve()))
        await conn.incoming.put({"type": "websocket.receive", "bytes": _KEY_EVENT})
        deadline = time.monotonic() + 3
        while len(seen) < expected + len(_KEY_EVENT) and time.monotonic() < deadline:
            await asyncio.sleep(0.02)
        assert bytes(seen) == _HANDSHAKE + _SET_PIXEL_FORMAT + _KEY_EVENT

    async def run() -> None:
        server = await asyncio.start_unix_server(lambda r, w: _fake_screen(r, w, seen), path=sock)
        try:
            await _drive_bridge(ws, home, script)
        finally:
            server.close()

    try:
        asyncio.run(run())
        # The default ``open_rfb()`` dialled ``socket_path()``: the provider needed no stream adapter.
        assert ("open_rfb",) not in fake.calls
    finally:
        lease.release("viewer-1", profile_key=str(Path(home).resolve()))
        handle.dispose()
        reset_lease()
        with contextlib.suppress(OSError):
            os.unlink(sock)