"""Native window frames over the existing ticketed display WebSocket; no extra listener."""
from __future__ import annotations

import asyncio
import json
import logging

from fastapi import WebSocketDisconnect


async def bridge_native(ws, info: dict) -> None:
    from bots.desktop.native import NativeViewer
    from tui_gateway.server import _session_profile_runtime_scope
    from bots.desktop import lease
    from hermes_cli.web_routers.display import _signed_out

    home, viewer_id = info["hermes_home"], info["viewer_id"]
    viewer = NativeViewer(viewer_id)
    clean_close = False

    def scoped(call, *args):
        # Home, terminal policy AND secret scope survive the worker-thread hop.
        with _session_profile_runtime_scope({"profile_home": home}):
            return call(*args)

    try:
        while True:
            event = await ws.receive()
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
                result = await asyncio.to_thread(scoped, viewer.dispatch, message)
            except Exception as exc:
                logging.getLogger(__name__).exception("Native screen operation failed")
                result = {"type": "error", "message": str(exc)[:500]}
            await ws.send_json(result)
    except WebSocketDisconnect as exc:
        clean_close = exc.code in (1000, 1001)
    finally:
        await asyncio.to_thread(scoped, viewer.close)
        if clean_close and lease.viewer_may_send_input(viewer_id, profile_key=home):
            lease.release(viewer_id, profile_key=home)
