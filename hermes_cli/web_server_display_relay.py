"""Standalone ``hermes serve`` / ``hermes dashboard``: the Bot Desktop viewer socket piped to the gateway.

With ``/api/ws`` relayed (``web_server_session_relay``), ``display.observe`` runs on the gateway, which
mints the single-use display ticket in its own process. The viewer then opens ``/api/display/ws`` on
this process's origin; a ticket this process did not mint is piped here, unchanged, to the gateway's
own ``/api/display/ws``, which redeems it and bridges the screen. Frames pass both ways as they are
(RFB is binary) and each end's close code reaches the other.

Only discovered, never started: the socket authenticates on the ticket alone, so a stranger's made-up
ticket must not bring a gateway up, and the gateway that minted a real one answered seconds ago. A
viewer a browser tab asked for signs out with that tab, as the local bridge does: the relayed
``/api/ws`` notes which browser credential each ``display.observe`` answer went to
(:class:`DisplayAdmissions`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import urllib.parse
from pathlib import Path
from typing import Any

_log = logging.getLogger("hermes_cli.web_server")

_DISPLAY_PATH = "/api/display/ws"
_CLOSE_BAD_TICKET = 4401
#: A display ticket lives 30 s (``ws_tickets.TTL_SECONDS``); the note of who asked for it no longer.
_ADMISSION_TTL_S = 30.0
#: The gateway answered ``display.observe`` seconds ago: a short wait covers a restart under the viewer.
_DISCOVER_S = 5.0
_UNSENDABLE = frozenset({1005, 1006, 1015})


class DisplayAdmissions:
    """Display ticket -> the browser credential generation of the relayed ``/api/ws`` that asked for it."""

    def __init__(self) -> None:
        self._by_ticket: dict[str, tuple[float, str]] = {}

    def note(self, frame: str, client: Any) -> None:
        """Record a ``display.observe`` answer the gateway sent to ``client`` (a relayed ``/api/ws``)."""
        if _DISPLAY_PATH not in frame:
            return  # the cheap test first: most frames are not display answers
        from hermes_cli.web_session_sockets import admission_of
        if (admitted := admission_of(client)) is None:
            return  # a native client: signing out of a browser does not close its viewer
        try:
            result = json.loads(frame).get("result")
        except (ValueError, AttributeError):
            return
        if not isinstance(result, dict) or result.get("path") != _DISPLAY_PATH:
            return
        if isinstance(ticket := result.get("ticket"), str) and ticket:
            self._prune()
            self._by_ticket[ticket] = (time.monotonic() + _ADMISSION_TTL_S, admitted)

    def get(self, ticket: str) -> str | None:
        """Kept for the ticket's whole life, not taken: a retry after a sign-out or a gateway that was
        briefly away must meet the same check, and the gateway's ticket is single-use anyway."""
        self._prune()
        entry = self._by_ticket.get(ticket)
        return entry[1] if entry is not None else None

    def _prune(self) -> None:
        now = time.monotonic()
        self._by_ticket = {key: value for key, value in self._by_ticket.items() if value[0] > now}


def display_ws_url(api_origin: str, ticket: str) -> str:
    """The gateway's ``/api/display/ws`` carrying ``ticket`` as its only query parameter."""
    origin = api_origin.replace("https:", "wss:", 1).replace("http:", "ws:", 1)
    return f"{origin}{_DISPLAY_PATH}?{urllib.parse.urlencode({'display_ticket': ticket})}"


async def dial_display(home: Path, ticket: str):
    """Discover (never start) the gateway serving ``home`` and open its ``/api/display/ws`` with
    ``ticket``. No credential of this process rides along: the gateway admits the viewer on the
    ticket it minted."""
    from websockets.asyncio.client import connect

    from hermes_cli.gateway_runtime import attachable
    from hermes_cli.web_server_session_relay import GatewayUnavailable, _resolve_gateway

    found = await asyncio.to_thread(_resolve_gateway, home, _DISCOVER_S, start=False)
    if not attachable(found) or (endpoint := found.endpoint) is None:
        raise GatewayUnavailable(f"gateway_{found.state}:{found.reason_code or 'not_ready'}", found.detail)
    try:
        # Xvnc's updates reach the gateway's bridge in 64 KiB reads; no frame limit beyond the gateway's own.
        return await connect(display_ws_url(endpoint.api_origin, ticket), open_timeout=10, proxy=None,
                             max_size=None, compression=None)
    except (OSError, TimeoutError, ValueError) as exc:
        raise GatewayUnavailable("dial_failed", type(exc).__name__) from exc
    except Exception as exc:  # health: allow BLE001 -- websockets handshake refusals have no common base
        raise GatewayUnavailable("dial_refused", type(exc).__name__) from exc


async def relay_display(relay: Any, ws: Any, ticket: str) -> None:
    """Pipe the accepted viewer socket ``ws`` to the gateway that minted ``ticket``."""
    from hermes_cli.browser_credential import is_current
    from hermes_cli.web_server_session_relay import GatewayUnavailable, _reason_text
    from hermes_cli.web_session_sockets import track

    admitted = relay.display_admissions.get(ticket)
    if admitted is not None and not is_current(admitted):
        await ws.close(code=_CLOSE_BAD_TICKET, reason="Signed out")
        return
    try:
        upstream = await dial_display(relay._home_for(ws), ticket)
    except GatewayUnavailable as exc:
        _log.warning("display relay: no gateway for the viewer: %s", exc)
        # 4401 sends the viewer back to ``display.observe``, which names what is wrong.
        await ws.close(code=_CLOSE_BAD_TICKET, reason=_reason_text(f"gateway_unavailable: {exc.reason}"))
        return
    if admitted is not None:
        if not is_current(admitted):  # signed out while dialing: the gateway's bridge keeps the lease
            with contextlib.suppress(Exception):
                await upstream.close(code=_CLOSE_BAD_TICKET, reason="Signed out")
            await ws.close(code=_CLOSE_BAD_TICKET, reason="Signed out")
            return
        track(ws, admitted)  # closes the viewer at once if a sign-out lands from here on
    try:
        await _pipe(ws, upstream)
    except asyncio.CancelledError:
        _abort(upstream)  # this process is going away, not the viewer: the human keeps the lease
        raise
    finally:
        with contextlib.suppress(Exception):  # cancelled mid-pipe (shutdown): never leak the gateway socket
            await asyncio.shield(upstream.close())


async def _pipe(ws: Any, upstream: Any) -> None:
    """Frames both ways as they are; the end that closes first passes its code to the other. A viewer
    that drops (1006) drops the gateway leg too, so the gateway's bridge keeps the human's lease the
    way a dropped direct viewer does; a clean close (1000/1001) hands control back."""
    from websockets.exceptions import ConnectionClosed

    from hermes_cli.web_server_session_relay import CLOSE_GATEWAY_LOST, _reason_text

    async def viewer_to_gateway() -> tuple[str, int, str]:
        while True:
            msg = await ws.receive()
            if msg["type"] == "websocket.disconnect":
                return "client", int(msg.get("code") or 1006), str(msg.get("reason") or "")
            data = msg.get("bytes")
            if data is None:
                data = msg.get("text")
            if data is None:
                continue
            try:
                await upstream.send(data)  # waits while the gateway's socket is backed up
            except ConnectionClosed:
                return "gateway", upstream.close_code or 1006, upstream.close_reason or ""

    async def gateway_to_viewer() -> tuple[str, int, str]:
        with contextlib.suppress(ConnectionClosed):
            async for data in upstream:  # not read again until the viewer took the last frame
                await (ws.send_text(data) if isinstance(data, str) else ws.send_bytes(data))
        return "gateway", upstream.close_code or 1006, upstream.close_reason or ""

    tasks = (asyncio.create_task(viewer_to_gateway()), asyncio.create_task(gateway_to_viewer()))
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        side, code, reason = (tasks[1] if tasks[1] in done else tasks[0]).result()
    except Exception as exc:  # health: allow BLE001 -- a broken pipe (viewer send failed) closes both ends
        side, code, reason = "relay", 1011, type(exc).__name__
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
    _log.debug("display relay: %s closed code=%s", side, code)
    if side == "client":
        # Only a close the viewer sent with a code goes on as that close. A drop or a code-less close
        # (1005/1006, uvicorn reports a TCP drop as 1005) reaches the gateway as a dropped link, so its
        # bridge keeps the human's lease as it would for a direct viewer.
        if code in _UNSENDABLE:
            _abort(upstream)
            return
        try:
            await upstream.close(code=code, reason=_reason_text(reason))
        except Exception:  # health: allow BLE001 -- a code the client library refuses to send is a drop
            _abort(upstream)
        return
    if side == "relay":
        _abort(upstream)  # the viewer leg broke (a send to a dropped viewer): not a clean close either
    sendable = code if code not in _UNSENDABLE else CLOSE_GATEWAY_LOST
    with contextlib.suppress(Exception):
        await ws.close(code=sendable, reason=_reason_text(reason))


def _abort(upstream: Any) -> None:
    """Drop the gateway leg without a close frame: the gateway sees 1006, never a clean close."""
    if (transport := getattr(upstream, "transport", None)) is not None:
        transport.abort()
