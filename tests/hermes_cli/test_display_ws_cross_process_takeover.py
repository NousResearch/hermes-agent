"""Bot Screen: a takeover made by ANOTHER process withholds the screen from other viewers at once.

The gateway only gets lease callbacks for transitions made in its own process; a takeover from the CLI
or a second gateway reaches it as a changed ``lease.json`` and nothing else. The screen a non-holder
receives must stop at the first frame produced after that write, including when the takeover lands
while the viewer's RFB connection is still being set up, never "within the input gate's cache window".

Real uvicorn listener, real RFB bridge over a fake Xvnc unix socket, real on-disk lease, and a real
second Python process that performs ``lease.acquire`` (pre-started so its import time is outside the
window being measured).
"""

from __future__ import annotations

import asyncio
import contextlib
import sys
import tempfile
from pathlib import Path

import pytest
from fastapi import FastAPI, WebSocket
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from bots.desktop import lease
from hermes_cli.web_routers import display
from tests.bot_desktop_lease import reset_lease
from tests.loopback_ports import listen_port
from tests.waiting import async_wait_until

_REPO = Path(__file__).resolve().parents[2]
_FILLER = b"\x11" * 2048          # what was on screen while the agent held it
_SECRET = b"\xee" * 2048          # what appears after the human took over (a 2FA code, a card number)

_TAKEOVER = (
    "import sys\n"
    "from bots.desktop import lease\n"
    "sys.stdout.write('ready\\n'); sys.stdout.flush()\n"
    "sys.stdin.readline()\n"
    "lease.acquire('laptop', profile_key=sys.argv[1])\n"
    "sys.stdout.write('done\\n'); sys.stdout.flush()\n"
)


async def _other_process(home: str):
    proc = await asyncio.create_subprocess_exec(
        sys.executable, "-c", _TAKEOVER, home, cwd=str(_REPO),
        stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE)
    assert proc.stdin is not None and proc.stdout is not None
    stdin, stdout = proc.stdin, proc.stdout
    assert (await asyncio.wait_for(stdout.readline(), 60)).strip() == b"ready"

    async def take_over() -> None:
        stdin.write(b"go\n")
        await stdin.drain()
        assert (await asyncio.wait_for(stdout.readline(), 30)).strip() == b"done"
        await proc.wait()
    return take_over


@pytest.mark.parametrize("when", ["while-connecting", "mid-stream"])
def test_cross_process_takeover_sends_the_other_viewer_nothing_drawn_after_it(when):
    async def main(home: str):
        take_over = await _other_process(home)
        filler_seen = asyncio.Event()
        taken = asyncio.Event()

        async def xvnc(reader, writer):
            with contextlib.suppress(OSError, asyncio.CancelledError):
                if when == "while-connecting":
                    await take_over()            # lands while the bridge is opening this connection
                    taken.set()
                writer.write(b"RFB 003.008\n")
                await writer.drain()
                if when == "mid-stream":
                    while not filler_seen.is_set():
                        writer.write(_FILLER)
                        await writer.drain()
                        with contextlib.suppress(TimeoutError):  # repaint until the viewer has a frame
                            await asyncio.wait_for(filler_seen.wait(), 0.02)
                    await take_over()
                    taken.set()
                writer.write(_SECRET)  # drawn after the takeover: must reach only the holder
                await writer.drain()
                await reader.read()
            with contextlib.suppress(Exception):
                writer.close()

        (Path(home) / "bot-desktop").mkdir()
        server_x = await asyncio.start_unix_server(xvnc, path=str(Path(home) / "bot-desktop" / "rfb.sock"))
        app = FastAPI()

        @app.websocket("/api/display/ws")
        async def gw_display(ws: WebSocket) -> None:
            await ws.accept()
            await display._bridge(ws, {"hermes_home": home, "viewer_id": "phone"})

        import uvicorn
        port = listen_port()
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error",
                                               lifespan="off"))
        task = asyncio.create_task(server.serve())
        await async_wait_until(lambda: server.started, timeout=5, what="uvicorn listening")
        secret = 0
        try:
            phone = await connect(f"ws://127.0.0.1:{port}/api/display/ws", open_timeout=5, proxy=None,
                                  max_size=None, compression=None)
            try:
                while True:
                    frame = await asyncio.wait_for(phone.recv(), 10.0)
                    assert isinstance(frame, bytes)
                    if frame[:1] == _FILLER[:1]:
                        filler_seen.set()
                    secret += frame.count(_SECRET[:1])
            except (ConnectionClosed, TimeoutError):
                pass
            return taken.is_set(), secret, phone.close_code, phone.close_reason, lease.get(profile_key=home)
        finally:
            server.should_exit = True
            await asyncio.gather(task, return_exceptions=True)
            server_x.close()

    reset_lease()
    try:
        with tempfile.TemporaryDirectory() as home:
            taken, secret, code, reason, held = asyncio.run(main(home))
    finally:
        reset_lease()
    assert taken
    assert held.holder == lease.HUMAN and held.viewer_id == "laptop"
    assert secret == 0, f"{secret} bytes drawn after the takeover reached the non-holder"
    assert (code, reason) == (4000, "human-has-control")
