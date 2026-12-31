"""Bot Screen while a human holds control: a second device sees who holds it, never the screen.

The person in control may be typing a 2FA code or a card number, which is why ``display.thumbnail``
already returns nothing while a human holds the lease. The live RFB stream is the same picture, so a
viewer that does not hold the lease (a phone opening the pane while the laptop has control, or the
previous holder after another device took over) is closed with 4000 ``human-has-control`` before
any framebuffer byte reaches it. The holder keeps streaming, and nothing a refused device does
(retrying, closing cleanly) hands control back to the agent early.

Real uvicorn listener, real RFB bridge over a fake Xvnc unix socket, real on-disk lease.
"""

from __future__ import annotations

import asyncio
import contextlib
import tempfile
from pathlib import Path
from typing import Any

from fastapi import FastAPI, WebSocket
from websockets.asyncio.client import connect
from websockets.exceptions import ConnectionClosed

from bots.desktop import lease
from hermes_cli.web_routers import display
from tests.bot_desktop_lease import reset_lease
from tests.loopback_ports import listen_port
from tests.waiting import async_wait_until

_SCREEN = b"\xab" * 4096  # stands in for framebuffer bytes (what is on the screen)


async def _start(app: FastAPI, port: int):
    import uvicorn
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error", lifespan="off"))
    task = asyncio.create_task(server.serve())
    await async_wait_until(lambda: server.started, timeout=5, what="uvicorn listening")
    return server, task


async def _screen_bytes_until_closed(viewer, within: float = 5.0) -> tuple[int, int | None, str | None]:
    """(screen bytes received after the RFB banner, close code, close reason); a socket still open after
    ``within`` seconds reports code None (it kept streaming)."""
    got = 0
    loop = asyncio.get_running_loop()
    deadline = loop.time() + within
    try:
        while (left := deadline - loop.time()) > 0:
            frame = await asyncio.wait_for(viewer.recv(), left)
            if not frame.startswith(b"RFB"):
                got += len(frame)
    except (ConnectionClosed, TimeoutError):
        pass
    return got, viewer.close_code, viewer.close_reason


def _run(scenario) -> Any:
    """Run ``scenario(home, dial)`` against a gateway bridging ``home``'s fake Xvnc; ``dial(viewer_id)``
    opens a viewer socket for that (already-minted) viewer id."""

    async def main(home: str):
        async def xvnc(reader, writer):
            with contextlib.suppress(OSError, asyncio.CancelledError):
                writer.write(b"RFB 003.008\n")
                await writer.drain()
                for _ in range(256):  # a screen repainting, then idle until the bridge hangs up
                    writer.write(_SCREEN)
                    await writer.drain()  # the bridge's backpressure paces the repaint
                await reader.read()
            with contextlib.suppress(Exception):
                writer.close()

        (Path(home) / "bot-desktop").mkdir()
        xvnc_server = await asyncio.start_unix_server(xvnc, path=str(Path(home) / "bot-desktop" / "rfb.sock"))
        app = FastAPI()

        @app.websocket("/api/display/ws")
        async def gw_display(ws: WebSocket) -> None:
            await ws.accept()
            await display._bridge(ws, {"hermes_home": home, "viewer_id": ws.query_params["viewer"]})

        port = listen_port()
        server, task = await _start(app, port)

        async def dial(viewer_id: str):
            return await connect(f"ws://127.0.0.1:{port}/api/display/ws?viewer={viewer_id}", open_timeout=5,
                                 proxy=None, max_size=None, compression=None)
        try:
            return await scenario(home, dial)
        finally:
            server.should_exit = True
            await asyncio.gather(task, return_exceptions=True)
            xvnc_server.close()

    reset_lease()
    try:
        with tempfile.TemporaryDirectory() as home:
            return asyncio.run(main(home))
    finally:
        reset_lease()


def test_a_second_device_sees_no_screen_while_another_viewer_holds_control_and_cannot_hand_back():
    async def scenario(home, dial):
        lease.acquire("laptop", profile_key=home)
        outcomes = []
        for close_cleanly in (False, True):  # a retrying phone, then one that closes its sheet
            phone = await dial("phone")
            if close_cleanly:
                with contextlib.suppress(ConnectionClosed):
                    await phone.close(code=1000)
            outcomes.append(await _screen_bytes_until_closed(phone))
        laptop = await dial("laptop")
        holder_bytes = 0
        while holder_bytes == 0:
            frame = await asyncio.wait_for(laptop.recv(), 10.0)
            holder_bytes += 0 if frame.startswith(b"RFB") else len(frame)
        assert lease.get(profile_key=home).viewer_id == "laptop"  # the phone's attempts changed nothing
        await laptop.close(code=1000)
        await async_wait_until(lambda: lease.get(profile_key=home).holder == "agent", timeout=10,
                               what="the holder's clean close hands back")
        return outcomes, holder_bytes, lease.get(profile_key=home)

    outcomes, holder_bytes, after = _run(scenario)
    retry, closed = outcomes
    assert retry == (0, 4000, "human-has-control"), retry
    assert closed[0] == 0, closed
    assert holder_bytes > 0  # the person in control still sees their screen
    # Neither phone attempt handed the screen back; only the holder's own clean close did.
    assert after.holder == "agent" and after.viewer_id is None


def test_a_watcher_is_cut_off_the_moment_another_device_takes_control():
    async def scenario(home, dial):
        phone = await dial("phone")
        before = 0
        while before == 0:  # the agent holds: watching is allowed
            frame = await asyncio.wait_for(phone.recv(), 10.0)
            before += 0 if frame.startswith(b"RFB") else len(frame)
        lease.acquire("laptop", profile_key=home)
        # Frames already in flight when the takeover landed may still arrive; none sent after it.
        after_takeover = await _screen_bytes_until_closed(phone)
        return before, after_takeover, lease.get(profile_key=home)

    before, (_, code, reason), held = _run(scenario)
    assert before > 0
    assert (code, reason) == (4000, "human-has-control")
    assert held.holder == "human" and held.viewer_id == "laptop"
