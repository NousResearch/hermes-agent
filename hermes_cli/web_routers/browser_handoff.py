"""Token-authenticated Live Browser Takeover + Model-Blind Secret Fill HTTP/WS endpoints.

Routes under ``/api/browser-handoff/{token}...`` are authenticated by the 256-bit capability token
itself (verified via constant-time SHA-256 digest lookup in ``HANDOFF_REGISTRY``), allowing
zero-friction opening inside Telegram Mini Apps, iOS/Android mobile browsers, and Hermes Desktop
while remaining fail-closed against unauthorized callers and automatically revoking on "I'm done".
"""
from __future__ import annotations

import asyncio
import json
import logging
import math
from typing import Any, Optional

from fastapi import APIRouter, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, JSONResponse

from browser.handoff import (
    HANDOFF_REGISTRY,
    HandoffSession,
    complete_handoff_with_snapshot,
    inject_blind_secrets_into_supervisor,
    register_live_typed_secret,
)
from hermes_cli.web_routers.browser_handoff_ui import (
    render_completed_readonly_page,
    render_expired_page,
    render_handoff_page,
)

logger = logging.getLogger(__name__)
router = APIRouter()

_CSP_HEADER = (
    "default-src 'none'; "
    "style-src 'unsafe-inline'; "
    "script-src 'unsafe-inline'; "
    "img-src data:; "
    "connect-src 'self' ws: wss:; "
    "base-uri 'none'; "
    "form-action 'self'; "
    "frame-ancestors 'self' file: http://127.0.0.1:* http://localhost:* https://web.telegram.org https://*.telegram.org"
)

_NO_STORE_HEADERS = {
    "Cache-Control": "no-store, no-cache, must-revalidate, max-age=0",
    "Pragma": "no-cache",
    "Referrer-Policy": "no-referrer",
    "X-Content-Type-Options": "nosniff",
    "Content-Security-Policy": _CSP_HEADER,
}


def _get_supervisor_for(sess: HandoffSession) -> Any:
    from browser.supervisor import SUPERVISOR_REGISTRY
    return SUPERVISOR_REGISTRY.get(sess.task_id)


def _safe_float(raw: Any, default: float = 0.0) -> Optional[float]:
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return None
    try:
        val = float(raw)
    except (ValueError, TypeError):
        return None
    return val if math.isfinite(val) else None


def _safe_int(raw: Any, default: int = 0) -> Optional[int]:
    if raw is None or raw == "":
        return default
    if isinstance(raw, bool):
        return None
    try:
        return int(raw)
    except (ValueError, TypeError):
        return None


def _origin_is_allowed_for_handoff(headers: Any, state: Any) -> bool:
    """Validate Origin/Sec-Fetch-Site for mutating handoff HTTP & WebSocket calls.

    Explicitly rejects ``Origin: null`` (sandboxed iframes) and cross-site origins while
    permitting same-origin, packaged Electron ``file:``, and listener-trusted hosts.
    """
    origin = (headers.get("origin") or "").strip()
    if origin.lower() == "null":
        return False
    sec_fetch = (headers.get("sec-fetch-site") or "").strip().lower()
    if sec_fetch == "cross-site" and not origin.startswith("file:"):
        return False
    if not origin or origin.startswith("file:"):
        return True
    try:
        from urllib.parse import urlparse

        parsed = urlparse(origin)
        if parsed.scheme not in ("http", "https") or not parsed.netloc:
            return False
        host_header = (headers.get("host") or "").strip().lower()
        if host_header and parsed.netloc.lower() == host_header:
            return True
        if parsed.hostname in ("127.0.0.1", "localhost", "::1"):
            return True
        trusted = getattr(state, "trusted_public_hosts", frozenset()) if state is not None else frozenset()
        return bool(parsed.hostname and parsed.hostname.lower() in {h.lower() for h in trusted})
    except Exception:  # health: allow BLE001 -- fail closed on origin parse error
        return False


def _mutating_request_error(request: Request, *, require_json: bool = True) -> Optional[JSONResponse]:
    """Reject cross-site/null-origin POSTs and non-JSON simple CORS POSTs."""
    state = getattr(request.app, "state", None)
    if not _origin_is_allowed_for_handoff(request.headers, state):
        return JSONResponse({"error": "origin_not_allowed"}, status_code=403, headers=_NO_STORE_HEADERS)
    if require_json:
        ct = (request.headers.get("content-type") or "").split(";")[0].strip().lower()
        if ct != "application/json":
            return JSONResponse({"error": "content_type_must_be_json"}, status_code=415, headers=_NO_STORE_HEADERS)
    return None


def _ws_origin_allowed(websocket: WebSocket) -> bool:
    """Enforce Host/Origin checks on WebSocket upgrades and explicitly reject ``Origin: null``."""
    origin = (websocket.headers.get("origin") or "").strip()
    if origin.lower() == "null":
        return False
    try:
        from hermes_cli.web_server_boundary import ws_host_origin_reason
        state = getattr(websocket.app, "state", None)
        if state is None:
            return True
        return ws_host_origin_reason(websocket, state) is None
    except Exception:  # health: allow BLE001 -- fail closed on origin check error
        logger.debug("handoff ws origin check failed", exc_info=True)
        return False


@router.get("/api/browser-handoff/{token}", response_class=HTMLResponse)
async def get_handoff_page(token: str):
    sess = HANDOFF_REGISTRY.verify_token(token, require_active=False)
    if sess is None:
        return HTMLResponse("Invalid or expired handoff link.", status_code=403, headers=_NO_STORE_HEADERS)
    if not sess.is_active():
        if sess.can_view_completed():
            # Serve ONLY the single frozen snapshot captured at completion time — never a live
            # camera on pages the agent visits after regaining control.
            return HTMLResponse(
                content=render_completed_readonly_page(sess.site, sess.completed_snapshot or {}),
                status_code=200,
                headers=_NO_STORE_HEADERS,
            )
        return HTMLResponse(content=render_expired_page(sess.status), status_code=410, headers=_NO_STORE_HEADERS)
    return HTMLResponse(content=render_handoff_page(sess, token), headers=_NO_STORE_HEADERS)


@router.get("/api/browser-handoff/{token}/state")
async def get_handoff_state(token: str):
    sess = HANDOFF_REGISTRY.verify_token(token, require_active=False)
    if sess is None:
        return JSONResponse({"error": "invalid_token"}, status_code=403, headers=_NO_STORE_HEADERS)
    sess.is_active()
    return JSONResponse(sess.public_summary(), headers=_NO_STORE_HEADERS)


@router.get("/api/browser-handoff/{token}/frame")
async def get_handoff_frame(token: str):
    sess = HANDOFF_REGISTRY.verify_token(token, require_active=True)
    if sess is None:
        return JSONResponse({"error": "handoff_ended"}, status_code=410, headers=_NO_STORE_HEADERS)
    sup = _get_supervisor_for(sess)
    if sup is None:
        return JSONResponse({"error": "browser_unavailable"}, status_code=503, headers=_NO_STORE_HEADERS)
    frame = await asyncio.to_thread(sup.capture_handoff_frame)
    if not frame.get("ok"):
        return JSONResponse({"error": frame.get("error", "capture_failed")}, status_code=503, headers=_NO_STORE_HEADERS)
    return JSONResponse(
        {
            "jpeg_b64": frame["jpeg_b64"],
            "url": frame["url"],
            "title": frame["title"],
            "width": frame["width"],
            "height": frame["height"],
        },
        headers=_NO_STORE_HEADERS,
    )


def _apply_input_payload(sup: Any, msg: dict[str, Any]) -> dict[str, Any]:
    kind = str(msg.get("type") or "")
    if kind == "mouse":
        x = _safe_float(msg.get("x"), 0.0)
        y = _safe_float(msg.get("y"), 0.0)
        dx = _safe_float(msg.get("delta_x"), 0.0)
        dy = _safe_float(msg.get("delta_y"), 0.0)
        clicks = _safe_int(msg.get("click_count"), 1)
        mods = _safe_int(msg.get("modifiers"), 0)
        if None in (x, y, dx, dy, clicks, mods):
            return {"ok": False, "error": "invalid_numeric_field"}
        assert x is not None and y is not None and dx is not None and dy is not None
        assert clicks is not None and mods is not None
        return sup.dispatch_handoff_mouse(
            str(msg.get("event_type") or ""),
            x,
            y,
            button=str(msg.get("button") or "left"),
            click_count=clicks,
            delta_x=dx,
            delta_y=dy,
            modifiers=mods,
        )
    if kind == "key":
        key_code = _safe_int(msg.get("key_code"), 0)
        mods = _safe_int(msg.get("modifiers"), 0)
        if key_code is None or mods is None:
            return {"ok": False, "error": "invalid_numeric_field"}
        return sup.dispatch_handoff_key(
            str(msg.get("event_type") or ""),
            key=str(msg.get("key") or ""),
            code=str(msg.get("code") or ""),
            text=str(msg.get("text") or ""),
            windows_virtual_key_code=key_code,
            modifiers=mods,
        )
    if kind == "text":
        return sup.dispatch_handoff_text(str(msg.get("text") or ""))
    if kind == "nav":
        return sup.dispatch_handoff_nav(str(msg.get("action") or ""))
    return {"ok": False, "error": "unknown_input_type"}


@router.post("/api/browser-handoff/{token}/input")
async def post_handoff_input(token: str, request: Request):
    if err := _mutating_request_error(request, require_json=True):
        return err
    sess = HANDOFF_REGISTRY.verify_token(token, require_active=True)
    if sess is None:
        return JSONResponse({"error": "handoff_ended"}, status_code=410, headers=_NO_STORE_HEADERS)
    sup = _get_supervisor_for(sess)
    if sup is None:
        return JSONResponse({"error": "browser_unavailable"}, status_code=503, headers=_NO_STORE_HEADERS)
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        return JSONResponse({"error": "invalid_json"}, status_code=400, headers=_NO_STORE_HEADERS)
    if not isinstance(payload, dict):
        return JSONResponse({"error": "invalid_payload"}, status_code=400, headers=_NO_STORE_HEADERS)
    if payload.get("type") == "text":
        await asyncio.to_thread(register_live_typed_secret, str(payload.get("text") or ""), profile_home=sess.profile_home)
    res = await asyncio.to_thread(_apply_input_payload, sup, payload)
    if res.get("ok"):
        await asyncio.to_thread(sess.touch)
    return JSONResponse(res, status_code=200 if res.get("ok") else 400, headers=_NO_STORE_HEADERS)


@router.post("/api/browser-handoff/{token}/secret")
async def post_handoff_secret(token: str, request: Request):
    """Model-blind secret injection: registers values for redaction, writes directly to CDP."""
    if err := _mutating_request_error(request, require_json=True):
        return err
    sess = HANDOFF_REGISTRY.verify_token(token, require_active=True)
    if sess is None:
        return JSONResponse({"error": "handoff_ended"}, status_code=410, headers=_NO_STORE_HEADERS)
    sup = _get_supervisor_for(sess)
    if sup is None:
        return JSONResponse({"error": "browser_unavailable"}, status_code=503, headers=_NO_STORE_HEADERS)
    try:
        payload = await request.json()
    except (ValueError, UnicodeDecodeError):
        return JSONResponse({"error": "invalid_json"}, status_code=400, headers=_NO_STORE_HEADERS)
    if not isinstance(payload, dict):
        return JSONResponse({"error": "invalid_payload"}, status_code=400, headers=_NO_STORE_HEADERS)

    res = await asyncio.to_thread(
        inject_blind_secrets_into_supervisor,
        sup,
        identifier=str(payload.get("identifier") or ""),
        password=str(payload.get("password") or ""),
        code=str(payload.get("code") or ""),
        card_number=str(payload.get("card_number") or ""),
        card_exp=str(payload.get("card_exp") or ""),
        card_cvc=str(payload.get("card_cvc") or ""),
        save_to_vault=bool(payload.get("save_to_vault", False)),
        profile_home=sess.profile_home,
    )
    if res.get("ok"):
        sess.record_blind_fill(res.get("filled_fields", []), saved_to_vault=bool(res.get("saved_to_vault")))
        await asyncio.to_thread(sess.touch)
    return JSONResponse(res, status_code=200 if res.get("ok") else 400, headers=_NO_STORE_HEADERS)


@router.post("/api/browser-handoff/{token}/done")
async def post_handoff_done(token: str, request: Request):
    if err := _mutating_request_error(request, require_json=False):
        return err
    sess = HANDOFF_REGISTRY.verify_token(token, require_active=False)
    if sess is None:
        return JSONResponse({"error": "invalid_token"}, status_code=403, headers=_NO_STORE_HEADERS)
    sup = _get_supervisor_for(sess) if sess.is_active() else None
    changed = await asyncio.to_thread(complete_handoff_with_snapshot, sess, completed_by="webapp", supervisor=sup)
    return JSONResponse({"ok": True, "completed": changed, "status": sess.status}, headers=_NO_STORE_HEADERS)


@router.websocket("/api/browser-handoff/{token}/ws")
async def ws_handoff_stream(websocket: WebSocket, token: str):
    """Bidirectional live JPEG frame stream + human pointer/keyboard dispatch."""
    if not _ws_origin_allowed(websocket):
        await websocket.close(code=4403)
        return
    sess = HANDOFF_REGISTRY.verify_token(token, require_active=True)
    if sess is None:
        await websocket.close(code=4403)
        return
    sup = _get_supervisor_for(sess)
    if sup is None:
        await websocket.close(code=4503)
        return
    await websocket.accept()

    async def _send_frames() -> None:
        while sess.is_active():
            frame = await asyncio.to_thread(sup.capture_handoff_frame)
            if frame.get("ok") and sess.is_active():
                await websocket.send_json({
                    "type": "frame",
                    "jpeg_b64": frame["jpeg_b64"],
                    "url": frame["url"],
                    "title": frame["title"],
                    "width": frame["width"],
                    "height": frame["height"],
                })
            await asyncio.sleep(0.25)
        try:
            await websocket.send_json({"type": "ended", "status": sess.status})
        except (RuntimeError, WebSocketDisconnect):
            logger.debug("handoff ws ended notice skipped on closed socket")

    async def _recv_inputs() -> None:
        while sess.is_active():
            raw = await websocket.receive_text()
            if not sess.is_active():
                break
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if isinstance(msg, dict) and sess.is_active():
                if msg.get("type") == "text":
                    await asyncio.to_thread(
                        register_live_typed_secret,
                        str(msg.get("text") or ""),
                        profile_home=sess.profile_home,
                    )
                res = await asyncio.to_thread(_apply_input_payload, sup, msg)
                if res.get("ok"):
                    await asyncio.to_thread(sess.touch)

    sender = asyncio.create_task(_send_frames())
    receiver = asyncio.create_task(_recv_inputs())
    try:
        done, pending = await asyncio.wait({sender, receiver}, return_when=asyncio.FIRST_COMPLETED)
        for task in pending:
            task.cancel()
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            _ = task.exception() if not task.cancelled() else None
    except WebSocketDisconnect:
        sender.cancel()
        receiver.cancel()
        await asyncio.gather(sender, receiver, return_exceptions=True)
    finally:
        try:
            await websocket.close()
        except RuntimeError:
            logger.debug("handoff ws already closed")
