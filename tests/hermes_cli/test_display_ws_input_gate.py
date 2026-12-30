"""End-to-end input gating through ``display._bridge``: the WebSocket-to-Xvnc path runs every client
byte through :class:`RfbClientFilter`, so a watcher (no input lease) can watch but cannot type. These
tests stand up a real Unix socket as Xvnc, drive the bridge with a fake WebSocket, and assert on the
bytes that actually reach Xvnc."""

from __future__ import annotations

import asyncio
import os
import tempfile

import pytest

from bots.desktop import lease
from hermes_cli.web_routers import display
from tests.bot_desktop_lease import reset_lease
from tests.bots.desktop.test_bot_desktop_rfb_filter_limits import fence

pytestmark = pytest.mark.platforms("posix")  # the bridge and fake Xvnc need Unix sockets

_HANDSHAKE = b"RFB 003.008\n\x01\x01"
_KEY_EVENT = b"\x04\x00\x61\x00\x00\x00\x00\x00"  # KeyEvent, key 'a'


class _SendingWs:
    """Just enough of a Starlette WebSocket: replays binary frames, then disconnects."""

    def __init__(self, chunks: list[bytes]):
        self._chunks = list(chunks)
        self.close_codes: list[int] = []

    async def accept(self):
        pass

    async def receive(self):
        if self._chunks:
            return {"type": "websocket.receive", "bytes": self._chunks.pop(0)}
        return {"type": "websocket.disconnect", "code": 1000}

    async def send_bytes(self, data):
        pass

    async def close(self, code=1000, reason=""):
        self.close_codes.append(code)


async def _bridge_capture(home: str, ws: _SendingWs, viewer_id: str = "desk-1") -> bytes:
    """Run the real bridge against a fake Xvnc that records every byte it receives."""
    sock_dir = os.path.join(home, "bot-desktop")
    os.makedirs(sock_dir, exist_ok=True)
    received = bytearray()
    eof = asyncio.Event()

    async def _xvnc(reader, writer):
        while True:
            data = await reader.read(65536)
            if not data:
                eof.set()
                return
            received.extend(data)

    server = await asyncio.start_unix_server(_xvnc, path=os.path.join(sock_dir, "rfb.sock"))
    try:
        await display._bridge(ws, {"hermes_home": home, "viewer_id": viewer_id})
        await asyncio.wait_for(eof.wait(), timeout=2)
        return bytes(received)
    finally:
        server.close()


@pytest.mark.parametrize("holds_lease", [False, True])
def test_ws_input_gate_reaches_xvnc(holds_lease):
    """A Request-flagged fence followed by a KeyEvent, in a single WebSocket frame: the watcher gets
    only the fence through to Xvnc; the holder gets both. Runs the production ``_bridge`` path, not
    the filter in isolation."""
    reset_lease()
    with tempfile.TemporaryDirectory() as home:
        if holds_lease:
            lease.acquire("desk-1", profile_key=home)
        try:
            client_bytes = _HANDSHAKE + fence(flags=0x80000007) + _KEY_EVENT
            got = asyncio.run(_bridge_capture(home, _SendingWs([client_bytes])))
        finally:
            reset_lease()
    expected = _HANDSHAKE + fence(flags=0x80000007) + (_KEY_EVENT if holds_lease else b"")
    assert got == expected


@pytest.mark.parametrize("holds_lease", [False, True])
def test_ws_unframeable_message_closes_the_socket(holds_lease):
    """An unframeable client message (QEMU sub-type 1, audio) makes the filter raise;
    the bridge must close that viewer's WebSocket instead of forwarding blind, and
    nothing past it may reach Xvnc. Holder and watcher alike: a misframe is not an
    input path."""
    reset_lease()
    with tempfile.TemporaryDirectory() as home:
        if holds_lease:
            lease.acquire("desk-1", profile_key=home)
        try:
            ws = _SendingWs([_HANDSHAKE, bytes([255, 1, 0, 0]) + _KEY_EVENT])
            got = asyncio.run(_bridge_capture(home, ws))
        finally:
            reset_lease()
    assert ws.close_codes[0] == 1003  # the bridge also closes with its own code on the way out
    assert got == _HANDSHAKE


@pytest.mark.parametrize("holds_lease", [False, True])
def test_ws_handshake_below_37_keeps_the_gate_aligned(holds_lease):
    """A client that answers RFB 3.3 sends ClientInit right after the version, 13 bytes. Through the
    real bridge the watcher's KeyEvent is dropped whole and the holder's arrives unchanged: none of
    its bytes is taken for the handshake, and the fence behind it is still framed."""
    handshake_33 = b"RFB 003.003\n\x01"
    reset_lease()
    with tempfile.TemporaryDirectory() as home:
        if holds_lease:
            lease.acquire("desk-1", profile_key=home)
        try:
            ws = _SendingWs([handshake_33 + _KEY_EVENT + fence()])
            got = asyncio.run(_bridge_capture(home, ws))
        finally:
            reset_lease()
    assert got == handshake_33 + (_KEY_EVENT if holds_lease else b"") + fence()
