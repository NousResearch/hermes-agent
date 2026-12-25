"""``/api/browser/ws`` — live CDP screencast stream for the cross-platform browser screen.

Clients call ``browser.observe`` on their authenticated ``/api/ws`` connection, receive a
single-use 30 s ticket pinned to one profile and tab target, and connect here with
``?browser_ticket=``. Text frames carry JSON lifecycle updates (``ready``, ``meta``, ``lease``);
binary frames carry ``[4-byte big-endian header len][UTF-8 JSON header][JPEG]``.

Holder privacy mirrors Bot Desktop: while a human holds control of a profile's browser, non-holder
viewers receive no frames and are closed with ``4000`` (``human-has-control`` / ``control-taken``).
Browser-tab viewers sign out when their tab's credential rotates (``4401 Signed out``).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import secrets
import threading
from typing import Any, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from hermes_cli.web_routers.display import _signed_out
from hermes_cli.web_server_chat import _ws_request_is_allowed

_log = logging.getLogger(__name__)
router = APIRouter()

_CLOSE_CONTROL_TAKEN = 4000
_CLOSE_TAB_CLOSED = 4004
_CLOSE_BAD_TICKET = 4401
_CLOSE_NOT_ALLOWED = 4403
_ACTIVITY_STAMP_S = 15.0
_LEASE_POLL_S = 0.25


def _consume_browser_ticket(ws: WebSocket) -> Optional[dict]:
    from hermes_cli.dashboard_auth.ws_tickets import TicketInvalid, consume_ticket
    from hermes_cli.web_session_sockets import BROWSER_SCREEN_SOCKET, ticket_refusal

    ticket = ws.query_params.get("browser_ticket", "")
    if not ticket:
        return None
    try:
        info = consume_ticket(ticket)
    except TicketInvalid:
        return None
    if (
        info.get("provider") != "browser-screen"
        or info.get("socket") != BROWSER_SCREEN_SOCKET
        or not info.get("hermes_home")
        or not info.get("target_id")
        or not info.get("cdp_url")
    ):
        return None
    if ticket_refusal(info, BROWSER_SCREEN_SOCKET, auth_required=False) is not None:
        return None
    return info


def _privacy_block_reason(held_before: bool, lease, viewer_id: str) -> Optional[str]:
    """Return a close reason when another human holds control (holder privacy), else None."""
    from browser import screen_lease as _lease

    if lease.holder != _lease.HUMAN:
        return None
    if lease.viewer_id == viewer_id:
        return None
    return "control-taken" if held_before else "human-has-control"


@router.websocket("/api/browser/ws")
async def browser_ws(ws: WebSocket) -> None:
    if not _ws_request_is_allowed(ws):
        await ws.close(code=_CLOSE_NOT_ALLOWED)
        return
    await ws.accept()
    info = _consume_browser_ticket(ws)
    relay = getattr(ws.app.state, "session_relay", None)
    if info is None and relay is not None and ws.query_params.get("browser_ticket"):
        await relay.relay_browser(ws, ws.query_params["browser_ticket"])
        return
    if info is None:
        await ws.close(code=_CLOSE_BAD_TICKET, reason="browser ticket missing, expired or used")
        return
    if _signed_out(ws, info):
        await ws.close(code=_CLOSE_BAD_TICKET, reason="Signed out")
        return
    await _bridge_browser(ws, info)


async def _bridge_browser(ws: WebSocket, info: dict[str, Any]) -> None:
    from agent.redaction.cdp_path import redact_cdp_url
    from browser import screen as _bs_screen, screen_lease as _lease
    from hermes_constants import hermes_home_key

    profile_home = str(info["hermes_home"])
    profile_key = hermes_home_key(profile_home)
    viewer_id = str(info.get("viewer_id") or info.get("user_id") or "viewer")
    target_id = str(info["target_id"])
    cdp_url = str(info["cdp_url"])
    max_width, max_height, quality = _bs_screen.clamp_screencast_options(
        info.get("max_width"),
        info.get("max_height"),
        info.get("quality"),
    )

    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    blocked_reason: list[Optional[str]] = [None]
    held_state = {"ever": False, "now": False}
    seen_epoch: list[Optional[int]] = [None]
    send_lock = asyncio.Lock()
    last_stamp = [0.0]
    lease_tasks: set[asyncio.Task] = set()

    backend = str(info.get("backend") or "local")
    shares_desktop = backend not in ("cloud", "cdp_override")

    def _bd_human_holds() -> bool:
        if not shares_desktop:
            return False
        with contextlib.suppress(Exception):  # health: allow BLE001 -- optional Linux Bot Desktop module
            from bots.desktop import lease as _bd_lease
            return bool(_bd_lease.human_holds(profile_key=profile_home))
        return False

    lease_state_lock = threading.Lock()

    def _block(reason: str) -> bool:
        blocked_reason[0] = reason
        loop.call_soon_threadsafe(stop_event.set)
        return False

    def _check_lease(lease) -> bool:
        with lease_state_lock:
            if _bd_human_holds():
                return _block("control-taken" if held_state["ever"] else "human-has-control")
            is_mine = lease.holder == _lease.HUMAN and lease.viewer_id == viewer_id
            if lease.holder == _lease.HUMAN and not is_mine:
                return _block("control-taken" if held_state["ever"] else "human-has-control")
            prev_epoch = seen_epoch[0]
            if prev_epoch is None:
                seen_epoch[0] = lease.epoch
                held_state["now"] = is_mine
                if is_mine:
                    held_state["ever"] = True
                return True
            if lease.epoch < prev_epoch:
                # Stale queued callback or late thread read from an epoch we already moved past;
                # foreign human leases are already blocked above, and skipped epochs are blocked below.
                return True
            if lease.epoch == prev_epoch:
                held_state["now"] = is_mine
                if is_mine:
                    held_state["ever"] = True
                return True
            # Only a single unambiguous step of our own viewer (agent -> mine, mine -> agent, or our
            # own expired lease -> mine without any intervening foreign holder) is allowed on an open
            # stream. Any skipped epoch (e.g. A -> B -> A, or agent -> B -> agent) closes with 4000 so
            # a buffered private frame from the skipped epoch can never escape.
            if lease.epoch == prev_epoch + 1:
                if is_mine:
                    seen_epoch[0] = lease.epoch
                    held_state["now"] = True
                    held_state["ever"] = True
                    return True
                if held_state["now"] and not is_mine and lease.last_holder_viewer_id == viewer_id:
                    seen_epoch[0] = lease.epoch
                    held_state["now"] = False
                    return True
            return _block("control-taken" if held_state["ever"] else "human-has-control")

    def _schedule_lease_send(payload: dict[str, Any]) -> None:
        task = asyncio.create_task(_safe_send_lease(payload))
        lease_tasks.add(task)
        task.add_done_callback(lease_tasks.discard)

    def _on_lease(key: str, lease) -> None:
        if key != profile_key:
            return
        loop.call_soon_threadsafe(_apply_lease_update, lease, True)

    def _apply_lease_update(lease, broadcast: bool) -> bool:
        with lease_state_lock:
            is_stale = seen_epoch[0] is not None and lease.epoch < seen_epoch[0]
        allowed = _check_lease(lease)
        if broadcast and allowed and not is_stale and not stop_event.is_set():
            payload = {"type": "lease", "lease": _lease.public_view(lease)}
            _schedule_lease_send(payload)
        return allowed

    async def _safe_send_lease(payload: dict[str, Any]) -> None:
        try:
            if not stop_event.is_set():
                async with send_lock:
                    if not stop_event.is_set():
                        await ws.send_text(json.dumps(payload, separators=(",", ":")))
        except Exception as exc:  # health: allow BLE001 -- socket may already be closing
            _log.debug("browser ws lease update skipped: %s", redact_cdp_url(exc))

    # Subscribe BEFORE reading the initial lease so no in-process takeover can slip between read and subscribe.
    unsubscribe = _lease.on_change(_on_lease)
    unsubscribe_bd = lambda: None
    if shares_desktop:
        with contextlib.suppress(Exception):  # health: allow BLE001 -- optional Linux Bot Desktop module
            from bots.desktop import lease as _bd_lease

            def _on_bd_lease(key: str, bd_lease) -> None:
                if key == profile_key and bd_lease.holder == _bd_lease.HUMAN:
                    _block("control-taken" if held_state["ever"] else "human-has-control")

            unsubscribe_bd = _bd_lease.on_change(_on_bd_lease)
    stream_token: Optional[str] = None
    try:
        initial_lease = await asyncio.to_thread(_lease.get, profile_home)
        if not _apply_lease_update(initial_lease, False):
            unsubscribe()
            unsubscribe_bd()
            await ws.close(code=_CLOSE_CONTROL_TAKEN, reason=blocked_reason[0] or "human-has-control")
            return
        stream_token = f"s-{secrets.token_urlsafe(12)}"
        await asyncio.to_thread(_bs_screen.register_viewer, profile_key, stream_token, cdp_url=cdp_url)
    except BaseException:
        unsubscribe()
        unsubscribe_bd()
        if stream_token is not None:
            _bs_screen.unregister_viewer(profile_key, stream_token)
        raise

    def _stamp_activity() -> None:
        now = loop.time()
        if now - last_stamp[0] < _ACTIVITY_STAMP_S:
            return
        last_stamp[0] = now
        _bs_screen.touch_profile_browser_activity(profile_key, cdp_url=cdp_url)
        if stream_token is not None:
            task = asyncio.create_task(asyncio.to_thread(_bs_screen.heartbeat_viewer, profile_key, stream_token))
            lease_tasks.add(task)
            task.add_done_callback(lease_tasks.discard)

    def _authoritative_epoch(expected_epoch: Optional[int] = None, lease: Any = None) -> Optional[int]:
        if stop_event.is_set():
            return None
        current = _lease.get(profile_home) if lease is None else lease
        if not _check_lease(current):
            return None
        with lease_state_lock:
            if seen_epoch[0] is not None and current.epoch < seen_epoch[0]:
                return None
        if expected_epoch is not None and current.epoch != expected_epoch:
            return None
        return current.epoch

    async def _send_json(payload: dict[str, Any], cap_epoch: Optional[int]) -> None:
        async with send_lock:
            if stop_event.is_set():
                return
            current = await asyncio.to_thread(_lease.get, profile_home)
            if _authoritative_epoch(cap_epoch, lease=current) is None:
                return
            await ws.send_text(json.dumps(payload, separators=(",", ":")))

    async def _send_frame(packet: bytes, cap_epoch: Optional[int]) -> None:
        async with send_lock:
            if stop_event.is_set():
                return
            current = await asyncio.to_thread(_lease.get, profile_home)
            if _authoritative_epoch(cap_epoch, lease=current) is None:
                return
            _stamp_activity()
            await ws.send_bytes(packet)

    async def _watch_client() -> None:
        while not stop_event.is_set():
            msg = await ws.receive()
            if msg.get("type") == "websocket.disconnect":
                stop_event.set()
                return

    async def _poll_cross_process_lease() -> None:
        while not stop_event.is_set():
            try:
                await asyncio.wait_for(stop_event.wait(), timeout=_LEASE_POLL_S)
                return
            except TimeoutError:
                lease = await asyncio.to_thread(_lease.get, profile_home)
                _apply_lease_update(lease, False)
                _stamp_activity()

    stream_task = asyncio.create_task(
        _bs_screen.stream_target(
            cdp_url,
            target_id,
            max_width=max_width,
            max_height=max_height,
            quality=quality,
            on_ready=_send_json,
            on_meta=_send_json,
            on_frame=_send_frame,
            stop_event=stop_event,
            capture_epoch=lambda: _authoritative_epoch(None),
        ),
        name="browser-ws-stream",
    )
    client_task = asyncio.create_task(_watch_client(), name="browser-ws-client")
    lease_poll_task = asyncio.create_task(_poll_cross_process_lease(), name="browser-ws-lease-poll")
    tasks = (stream_task, client_task, lease_poll_task)
    close_code: Optional[int] = None
    close_reason = ""
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        stop_event.set()
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        for task in done:
            if task.cancelled():
                continue
            exc = task.exception()
            if isinstance(exc, _bs_screen.TabClosedError):
                close_code, close_reason = _CLOSE_TAB_CLOSED, "tab-closed"
            elif exc is not None and not isinstance(exc, (WebSocketDisconnect, ConnectionError)):
                _log.debug("browser ws ended: %s", redact_cdp_url(exc))
        if blocked_reason[0] is not None:
            close_code, close_reason = _CLOSE_CONTROL_TAKEN, blocked_reason[0]
    finally:
        stop_event.set()
        for task in tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        unsubscribe()
        unsubscribe_bd()
        for t in list(lease_tasks):
            t.cancel()
        if lease_tasks:
            await asyncio.gather(*list(lease_tasks), return_exceptions=True)
        if stream_token is not None:
            await asyncio.to_thread(_bs_screen.unregister_viewer, profile_key, stream_token)
        with contextlib.suppress(Exception):  # health: allow BLE001 -- peer may have closed first
            if close_code is not None:
                await ws.close(code=close_code, reason=close_reason)
            else:
                await ws.close()
