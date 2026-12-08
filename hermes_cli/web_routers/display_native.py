"""Native window frames over the existing ticketed display WebSocket; no extra listener."""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import WebSocketDisconnect

# Server-side bounds, symmetric with the RFB sibling: a viewer may hold at most one capture per
# FRAME_INTERVAL (the client polls at 10 fps, 1 fps when hidden), an idle or half-open socket is
# closed after IDLE_TIMEOUT so it cannot pin a driver session, and each profile serves at most
# MAX_VIEWERS live native viewers (Desktop + phone + a reconnect still draining).
FRAME_INTERVAL = 0.1
IDLE_TIMEOUT = 60
MAX_VIEWERS = 4
_live: dict[str, int] = {}


def claim_viewer(home: str) -> bool:
    """Take one of the profile's live-viewer slots (shared by the window and RFB transports)."""
    if _live.get(home, 0) >= MAX_VIEWERS:
        return False
    _live[home] = _live.get(home, 0) + 1
    return True


def release_viewer(home: str) -> None:
    _live[home] -= 1
    if not _live[home]:
        del _live[home]


async def bridge_native(ws, info: dict) -> None:
    from bots.desktop.native import NativeViewer
    from tui_gateway.server import _session_profile_runtime_scope  # ty: ignore[missing-module-member]  # rebound onto server.py globals
    from bots.desktop import lease
    from hermes_cli.web_routers.display import _signed_out

    home, viewer_id = info["hermes_home"], info["viewer_id"]
    if not claim_viewer(home):
        await ws.close(code=1013, reason="Too many screen viewers for this bot; close one and retry")
        return
    viewer = NativeViewer(viewer_id)
    clean_close = False
    last_frame = 0.0
    loop = asyncio.get_running_loop()

    def scoped(call, *args):
        # Home, terminal policy AND secret scope survive the worker-thread hop.
        with _session_profile_runtime_scope({"profile_home": home}):
            return call(*args)

    try:
        while True:
            try:
                event = await asyncio.wait_for(ws.receive(), timeout=IDLE_TIMEOUT)
            except TimeoutError:
                # Even a hidden tab polls once a second, so 60 s of silence means the viewer is gone:
                # hand its control back to the agent instead of pinning the lease.
                clean_close = True
                await ws.close(code=1001, reason="Idle screen viewer; reconnect")
                break
            if event.get("type") == "websocket.disconnect":
                clean_close = event.get("code") in (1000, 1001)
                break
            if _signed_out(ws, info):
                await ws.close(code=4401, reason="Signed out")
                break
            raw = event.get("text")
            if raw is None or len(raw) > 65536:
                await ws.close(code=1003, reason="Native screen expects bounded JSON messages")
                break
            try:
                message = json.loads(raw)
                if not isinstance(message, dict):
                    raise ValueError("Expected a message object")
                if message.get("type") == "frame":
                    wait = last_frame + FRAME_INTERVAL - loop.time()
                    if wait > 0:
                        await asyncio.sleep(wait)
                    last_frame = loop.time()
                result = await asyncio.to_thread(scoped, viewer.dispatch, message)
            except Exception as exc:
                logging.getLogger(__name__).exception("Native screen operation failed")
                result = {"type": "error", "message": str(exc)[:500]}
            await ws.send_json(result)
    except WebSocketDisconnect as exc:
        clean_close = exc.code in (1000, 1001)
    finally:
        release_viewer(home)
        await asyncio.to_thread(scoped, viewer.close)
        if clean_close and lease.viewer_may_send_input(viewer_id, profile_key=home):
            lease.release(viewer_id, profile_key=home)
