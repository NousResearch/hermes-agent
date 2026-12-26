"""The bridge records the desktop's size before the lease holder's resize reaches the VNC server
(bots/desktop/screen_size.py), so it can be given back when control returns. A watcher's resize is dropped, and
nothing is recorded."""

from __future__ import annotations

import asyncio
import os
import tempfile

import pytest

from bots.desktop import lease, screen_size
from hermes_cli.web_routers import display
from tests.bot_desktop_lease import reset_lease

_HANDSHAKE = b"RFB 003.008\n\x01\x01"


def _set_desktop_size(width: int, height: int) -> bytes:
    head = bytes([251, 0]) + width.to_bytes(2, "big") + height.to_bytes(2, "big") + bytes([1, 0])
    return head + (1).to_bytes(4, "big") + b"\x00" * 4 + width.to_bytes(2, "big") + height.to_bytes(2, "big") + b"\x00" * 4


# Never gated: once the server has it, everything the bridge let through before it has arrived too.
_UPDATE_REQUEST = b"\x03\x00" + b"\x00" * 8


class _Ws:
    """Delivers the given binary frames, then (once ``delivered`` is set) a dropped link, 1006, which keeps the lease."""

    def __init__(self, frames: list[bytes], delivered: asyncio.Event):
        self._frames = list(frames)
        self._delivered = delivered

    async def receive(self):
        if self._frames:
            return {"type": "websocket.receive", "bytes": self._frames.pop(0)}
        await self._delivered.wait()
        return {"type": "websocket.disconnect", "code": 1006}

    async def send_bytes(self, data):
        pass

    async def close(self, code=1000, reason=""):
        pass


def _run(home: str, viewer: str, frames: list[bytes], seen: bytearray) -> None:
    async def main():
        sd = os.path.join(home, "bot-desktop")
        os.makedirs(sd, exist_ok=True)
        delivered = asyncio.Event()

        async def xvnc(reader, writer):
            while chunk := await reader.read(4096):
                seen.extend(chunk)
                if seen.endswith(_UPDATE_REQUEST):
                    delivered.set()

        server = await asyncio.start_unix_server(xvnc, path=os.path.join(sd, "rfb.sock"))
        try:
            ws = _Ws([*frames, _UPDATE_REQUEST], delivered)
            await display._bridge(ws, {"hermes_home": home, "viewer_id": viewer})
        finally:
            server.close()

    asyncio.run(main())


@pytest.mark.parametrize(("viewer", "holds"), [("desk-1", True), ("watcher", False)])
def test_the_size_is_recorded_before_the_holders_resize_reaches_the_server(monkeypatch, viewer, holds):
    reset_lease()
    screen_size._watch.clear()
    seen = bytearray()
    prepared: list[bytes] = []
    monkeypatch.setattr(screen_size, "prepare", lambda home: prepared.append(bytes(seen)))
    resize = _set_desktop_size(412, 846)
    try:
        with tempfile.TemporaryDirectory() as home:
            lease.acquire("desk-1", profile_key=home)
            _run(home, viewer, [_HANDSHAKE, resize], seen)
    finally:
        reset_lease()
        screen_size._watch.clear()
    if holds:
        assert len(prepared) == 1
        assert resize not in prepared[0], "the server saw the resize before its size was recorded"
        assert bytes(seen).endswith(resize + _UPDATE_REQUEST)
    else:
        assert prepared == [] and resize not in bytes(seen)
