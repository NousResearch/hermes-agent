"""Shared-screen viewer bridge lease behavior."""

import asyncio
import contextlib
from pathlib import Path

from bots.desktop import lease, screen_registry
from tests.bot_desktop_lease import reset_lease
from tests.bots.desktop.test_bot_desktop_screen_provider import (
    _HANDSHAKE,
    _KEY_EVENT,
    _SET_PIXEL_FORMAT,
    _VERSION,
    _drive_bridge,
    _mint,
    _register,
    _RfbWs,
    _short_socket,
    RecordingScreen,
    webapp,
)


def test_takeover_by_second_profile_closes_first_viewer_and_gates_input(monkeypatch, tmp_path, webapp):  # health: allow F811 -- pytest injects the imported webapp fixture by parameter name
    """Fails if the bridge ignores same-screen lease notifications from another profile."""
    from hermes_constants import reset_hermes_home_override, set_hermes_home_override
    from tui_gateway import server

    ws_tickets, _client = webapp
    a, b = tmp_path / "profile-a", tmp_path / "profile-b"
    a.mkdir()
    b.mkdir()
    home_a, home_b = str(a.resolve()), str(b.resolve())
    monkeypatch.setenv("HERMES_HOME", home_a)
    screen_registry._reset_for_tests()
    reset_lease()
    socket_path = _short_socket()
    seen = bytearray()
    fake = RecordingScreen(name="shared", serves=(home_a, home_b), running=True,
                           socket=socket_path, sid="vm-screen")
    handle = _register(fake)
    lease.bind_screen(fake.name, "shared:vm-screen", profile_key=home_a)
    lease.bind_screen(fake.name, "shared:vm-screen", profile_key=home_b)
    lease.acquire("viewer-1", profile_key=home_a)

    events = []
    monkeypatch.setattr(server, "_hermes_home", home_a)
    monkeypatch.setattr(server, "_served_profile_homes", [Path(home_a)])
    monkeypatch.setattr(server, "_broadcast_global_event", lambda event, payload=None: events.append((event, payload)))
    server._lease_listener_installed.clear()
    server._install_lease_listener()
    server._lease_epochs.pop(home_a, None)
    server._lease_epochs.pop(home_b, None)

    ticket = _mint(ws_tickets, home_a, "viewer-1")
    info = ws_tickets.consume_ticket(ticket)
    ws = _RfbWs()
    close_codes = []
    closed = asyncio.Event()
    original_close = ws.close

    async def close_and_signal(code=1000, reason=""):
        close_codes.append(code)
        await original_close(code=code, reason=reason)
        if code == 4000:
            closed.set()

    ws.close = close_and_signal

    input_seen = asyncio.Event()

    async def fake_rfb(reader, writer):
        writer.write(_VERSION)
        await writer.drain()
        try:
            while chunk := await reader.read(4096):
                seen.extend(chunk)
                if len(seen) >= len(_HANDSHAKE) + len(_SET_PIXEL_FORMAT) + len(_KEY_EVENT):
                    input_seen.set()
        finally:
            writer.close()

    async def script(conn):
        await conn.incoming.put({"type": "websocket.receive", "bytes": _HANDSHAKE})
        await conn.incoming.put({"type": "websocket.receive", "bytes": _SET_PIXEL_FORMAT})
        await conn.incoming.put({"type": "websocket.receive", "bytes": _KEY_EVENT})
        await input_seen.wait()
        assert bytes(seen) == _HANDSHAKE + _SET_PIXEL_FORMAT + _KEY_EVENT
        token = set_hermes_home_override(home_b)
        try:
            lease.acquire("viewer-b", reason="second profile takeover")
        finally:
            reset_hermes_home_override(token)
        await conn.incoming.put({"type": "websocket.receive", "bytes": _KEY_EVENT})
        await asyncio.wait_for(closed.wait(), timeout=3)
        assert bytes(seen) == _HANDSHAKE + _SET_PIXEL_FORMAT + _KEY_EVENT

    async def run():
        rfb_server = await asyncio.start_unix_server(fake_rfb, path=socket_path)
        try:
            await _drive_bridge(ws, info["hermes_home"], script)
        finally:
            rfb_server.close()
            await rfb_server.wait_closed()

    try:
        asyncio.run(run())
        assert 4000 in close_codes
        from hermes_constants import hermes_home_key
        key_a = hermes_home_key(home_a)
        profile_a_events = [p for event, p in events if event == "display.lease" and p["profile_key"] == key_a]
        assert len(profile_a_events) == 1
        assert profile_a_events[0]["lease"]["reason"] == "second profile takeover"
    finally:
        handle.dispose()
        reset_lease()
        server._lease_listener_installed.clear()
        server._lease_epochs.pop(home_a, None)
        server._lease_epochs.pop(home_b, None)
        with contextlib.suppress(OSError):
            Path(socket_path).unlink()
        screen_registry._reset_for_tests()


def test_handback_stops_eviction_and_forgets_prior_holder():
    from hermes_cli.web_routers.display import _should_evict

    held = {"ever": True}
    assert _should_evict(held, lease.Lease(holder=lease.AGENT, epoch=3), "viewer-a") is False
    assert held["ever"] is False
