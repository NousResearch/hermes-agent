"""Standalone ``hermes serve`` / ``hermes dashboard``: the Bot Desktop viewer socket piped to the gateway.

With ``/api/ws`` relayed (``web_server_session_relay``), ``display.observe`` runs on the gateway, which
mints the single-use display ticket in its own process. The viewer then opens ``/api/display/ws`` on
this process's origin; a ticket this process did not mint is piped here, unchanged, to the gateway's
own ``/api/display/ws``, which redeems it and bridges the screen. Frames pass both ways as they are
(RFB is binary) and each end's close code reaches the other.

Only a ticket an authenticated relayed ``/api/ws`` received as the answer to its own ``display.observe``
request is relayed (:class:`DisplayAdmissions`): a made-up ticket closes at once, nothing is discovered or
dialed. The admission pins the gateway that answered, so the viewer reaches the gateway that minted its
ticket whatever profile its URL names, and the browser credential generation the ``/api/ws`` socket was
admitted under, so a viewer a browser tab asked for signs out with that tab, as the local bridge does.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
import urllib.parse
from dataclasses import dataclass
from typing import Any

_log = logging.getLogger("hermes_cli.web_server")

_DISPLAY_PATH = "/api/display/ws"
_BROWSER_PATH = "/api/browser/ws"
_OBSERVE = "display.observe"
_BROWSER_OBSERVE = "browser.observe"
_OBSERVE_PATHS: dict[str, str] = {
    _OBSERVE: _DISPLAY_PATH,
    _BROWSER_OBSERVE: _BROWSER_PATH,
}
_CLOSE_BAD_TICKET = 4401
#: A display ticket lives 30 s in whole seconds (``ws_tickets.TTL_SECONDS``) and is still accepted
#: through its expiry second; the admission outlives it, so it never lapses while the ticket opens.
_ADMISSION_TTL_S = 35.0
#: Admissions kept at once; the oldest goes first (an authenticated client cannot grow it without bound).
_MAX_ADMISSIONS = 256
#: ``display.observe`` requests awaiting their answer on one relayed ``/api/ws``.
_MAX_PENDING = 32
#: Viewer dials in flight at once; extras close 4401 (the viewer asks ``display.observe`` again).
_MAX_DIALS = 32
#: How long a failed send to the viewer waits for the viewer's own close to arrive.
_CLOSE_GRACE_S = 0.2
_UNSENDABLE = frozenset({1005, 1006, 1015})


@dataclass(frozen=True)
class Admission:
    """One viewer ticket the gateway at ``api_origin`` minted for a relayed ``/api/ws``. ``admitted``:
    the browser credential generation that socket was admitted under; None for a native client."""

    expires: float
    api_origin: str
    admitted: str | None
    path: str = _DISPLAY_PATH


class DisplayAdmissions:
    """Display tickets the relayed ``/api/ws`` sockets received from ``display.observe``, bounded and
    expiring. Kept for the ticket's whole life, not taken: a retry after a sign-out or a refused dial
    must meet the same check, and the gateway stays the one that redeems a ticket once."""

    def __init__(self) -> None:
        self._by_ticket: dict[str, Admission] = {}
        self.dialing = 0

    def watch(self, api_origin: str | None, admitted: str | None) -> ObserveWatch:
        """For one relayed ``/api/ws`` to the gateway at ``api_origin``, admitted under ``admitted``
        (read once, when the relay starts: a sign-out clears the live record before it closes it)."""
        return ObserveWatch(self, api_origin, admitted)

    def add(self, ticket: str, api_origin: str, admitted: str | None, *, path: str = _DISPLAY_PATH) -> None:
        self._prune()
        self._by_ticket.pop(ticket, None)
        while len(self._by_ticket) >= _MAX_ADMISSIONS:
            del self._by_ticket[next(iter(self._by_ticket))]
        self._by_ticket[ticket] = Admission(time.monotonic() + _ADMISSION_TTL_S, api_origin, admitted, path=path)

    def get(self, ticket: str) -> Admission | None:
        self._prune()
        return self._by_ticket.get(ticket)

    def _prune(self) -> None:
        now = time.monotonic()
        for key in [key for key, entry in self._by_ticket.items() if entry.expires <= now]:
            del self._by_ticket[key]


def _rpc_id(value: Any) -> str | int | None:
    return value if isinstance(value, (str, int)) and not isinstance(value, bool) else None


class ObserveWatch:
    """Pairs a relayed ``/api/ws`` socket's ``display.observe`` requests with the gateway's answers."""

    def __init__(self, admissions: DisplayAdmissions, api_origin: str | None, admitted: str | None) -> None:
        self._admissions = admissions
        self._api_origin = api_origin
        self._admitted = admitted
        self._pending: dict[str | int, str] = {}

    def request(self, frame: str) -> None:
        """A client -> gateway text frame."""
        if self._api_origin is None or (_OBSERVE not in frame and _BROWSER_OBSERVE not in frame):
            return  # the cheap test first: most frames are not display/browser observe requests
        try:
            message = json.loads(frame)
        except ValueError:
            return
        if not isinstance(message, dict):
            return
        expected_path = _OBSERVE_PATHS.get(str(message.get("method") or ""))
        if expected_path is None:
            return
        if (rpc_id := _rpc_id(message.get("id"))) is None:
            return  # a notification gets no answer
        self._pending.pop(rpc_id, None)
        while len(self._pending) >= _MAX_PENDING:
            del self._pending[next(iter(self._pending))]
        self._pending[rpc_id] = expected_path

    def reply(self, frame: str) -> None:
        """A gateway -> client text frame."""
        if not self._pending or self._api_origin is None:
            return
        try:
            message = json.loads(frame)
        except ValueError:
            return
        if not isinstance(message, dict) or "method" in message:
            return
        if (rpc_id := _rpc_id(message.get("id"))) is None or rpc_id not in self._pending:
            return
        expected_path = self._pending.pop(rpc_id)
        result = message.get("result")
        if not isinstance(result, dict) or result.get("path") != expected_path:
            return
        if isinstance(ticket := result.get("ticket"), str) and ticket:
            self._admissions.add(ticket, self._api_origin, self._admitted, path=expected_path)


def display_ws_url(api_origin: str, ticket: str, *, path: str = _DISPLAY_PATH, query_key: str = "display_ticket") -> str:
    """The gateway's viewer WebSocket carrying ``ticket`` as its only query parameter."""
    origin = api_origin.replace("https:", "wss:", 1).replace("http:", "ws:", 1)
    return f"{origin}{path}?{urllib.parse.urlencode({query_key: ticket})}"


async def dial_display(api_origin: str, ticket: str, *, path: str = _DISPLAY_PATH, query_key: str = "display_ticket"):
    """Open a viewer WebSocket with ``ticket`` on the gateway at ``api_origin``, the one that minted it.
    No credential of this process rides along: the gateway admits the viewer on its ticket."""
    from websockets.asyncio.client import connect

    from hermes_cli.web_server_session_relay import GatewayUnavailable

    try:
        # Xvnc's updates reach the gateway's bridge in 64 KiB reads; no frame limit beyond the gateway's own.
        # No keepalive ping on this loopback hop (#164247): a gateway event loop held past one ping
        # cycle must not drop the viewer; a dead local gateway still ends TCP with FIN/RST.
        return await connect(display_ws_url(api_origin, ticket, path=path, query_key=query_key), open_timeout=10, proxy=None,
                             max_size=None, compression=None, ping_interval=None, ping_timeout=None)
    except (OSError, TimeoutError, ValueError) as exc:
        raise GatewayUnavailable("dial_failed", type(exc).__name__) from exc
    except Exception as exc:  # health: allow BLE001 -- websockets handshake refusals have no common base
        raise GatewayUnavailable("dial_refused", type(exc).__name__) from exc


async def _budgeted_dial(
    admissions: DisplayAdmissions,
    api_origin: str,
    ticket: str,
    *,
    path: str = _DISPLAY_PATH,
    query_key: str = "display_ticket",
):
    """The dial inside the in-flight budget, released only when this task itself has ended."""
    try:
        if path == _DISPLAY_PATH and query_key == "display_ticket":
            return await dial_display(api_origin, ticket)
        return await dial_display(api_origin, ticket, path=path, query_key=query_key)
    finally:
        admissions.dialing -= 1


async def _settle(task: asyncio.Task) -> None:
    """Cancel ``task``; anything it acquired in the race (a gateway socket) is dropped."""
    task.cancel()
    with contextlib.suppress(BaseException):
        if (upstream := await task) is not None:
            _abort(upstream)


async def relay_display(
    relay: Any,
    ws: Any,
    ticket: str,
    *,
    path: str = _DISPLAY_PATH,
    query_key: str = "display_ticket",
) -> None:
    """Pipe the accepted viewer socket ``ws`` to the gateway that minted ``ticket``."""
    from hermes_cli.browser_credential import is_current
    from hermes_cli.web_server_session_relay import GatewayUnavailable, _reason_text
    from hermes_cli.web_session_sockets import track

    admissions: DisplayAdmissions = relay.display_admissions
    kind = "browser" if path == _BROWSER_PATH else "display"
    if (admission := admissions.get(ticket)) is None or admission.path != path:
        # Not an answer a relayed ``/api/ws`` received for this path, or older than its ticket: nothing is dialed.
        await ws.close(code=_CLOSE_BAD_TICKET, reason=f"{kind} ticket missing, expired or used")
        return
    admitted = admission.admitted
    if admitted is not None and not is_current(admitted):
        await ws.close(code=_CLOSE_BAD_TICKET, reason="Signed out")
        return
    if admissions.dialing >= _MAX_DIALS:
        await ws.close(code=_CLOSE_BAD_TICKET, reason=f"{kind} relay busy")
        return
    admissions.dialing += 1
    dial = asyncio.create_task(_budgeted_dial(admissions, admission.api_origin, ticket, path=path, query_key=query_key))
    # The one reader of the viewer while the dial runs, handed on to the pipe: a viewer that leaves
    # now cancels the dial instead of spending its ticket on the gateway.
    reader: asyncio.Task | None = asyncio.create_task(ws.receive())
    early: list[dict] = []
    try:
        while not dial.done():
            await asyncio.wait({dial, reader} if reader is not None else {dial},
                               return_when=asyncio.FIRST_COMPLETED)
            if reader is None or not reader.done():
                continue
            message = reader.result()
            if message["type"] == "websocket.disconnect":
                await _settle(dial)
                return
            early.append(message)
            reader = asyncio.create_task(ws.receive()) if len(early) < 16 else None
        upstream = dial.result()
    except GatewayUnavailable as exc:
        if reader is not None:
            reader.cancel()
        _log.warning("display relay: no gateway for the viewer: %s", exc)
        # 4401 sends the viewer back to ``display.observe``, which names what is wrong.
        await ws.close(code=_CLOSE_BAD_TICKET, reason=_reason_text(f"gateway_unavailable: {exc.reason}"))
        return
    except BaseException:
        if reader is not None:
            reader.cancel()
        await asyncio.shield(_settle(dial))
        raise
    try:
        if admitted is not None:
            if not is_current(admitted):  # signed out while dialing: the gateway's bridge keeps the lease
                _abort(upstream)
                await ws.close(code=_CLOSE_BAD_TICKET, reason="Signed out")
                return
            track(ws, admitted)  # closes the viewer at once if a sign-out lands from here on
        await _pipe(ws, upstream, early, reader)
    except asyncio.CancelledError:
        _abort(upstream)  # this process is going away, not the viewer: the human keeps the lease
        raise
    finally:
        if reader is not None:
            reader.cancel()
        with contextlib.suppress(Exception):  # cancelled mid-pipe (shutdown): never leak the gateway socket
            await asyncio.shield(upstream.close())


async def _pipe(ws: Any, upstream: Any, early: list[dict] | None = None, reader: asyncio.Task | None = None) -> None:
    """Frames both ways as they are; the end that closes first passes its code to the other. A viewer
    that drops (1006) drops the gateway leg too, so the gateway's bridge keeps the human's lease the
    way a dropped direct viewer does; a clean close (1000/1001) hands control back, even when it lands
    while a screen update is being sent to the closing viewer. ``early``/``reader``: what the setup's
    single reader of the viewer already took, and its pending read."""
    from websockets.exceptions import ConnectionClosed

    from hermes_cli.web_server_session_relay import CLOSE_GATEWAY_LOST, _reason_text

    pending = reader

    async def viewer_to_gateway() -> tuple[str, int, str]:
        nonlocal pending
        backlog = list(early or ())
        while True:
            if backlog:
                msg = backlog.pop(0)
            elif pending is not None:
                msg, pending = await pending, None
            else:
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
                try:
                    await (ws.send_text(data) if isinstance(data, str) else ws.send_bytes(data))
                except Exception as exc:  # health: allow BLE001 -- the viewer leg broke, not the gateway's
                    return "relay", 1011, type(exc).__name__
        return "gateway", upstream.close_code or 1006, upstream.close_reason or ""

    to_gateway = asyncio.create_task(viewer_to_gateway())
    to_viewer = asyncio.create_task(gateway_to_viewer())
    tasks = (to_gateway, to_viewer)
    try:
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        # Both may finish together (the viewer echoed the gateway's close): the gateway's end wins.
        side, code, reason = (to_viewer if to_viewer in done else to_gateway).result()
        if side == "relay":
            # A send to the viewer failed: a viewer closing on its own says so on its next read. Its
            # explicit close must reach the gateway, or the gateway keeps the lease it meant to return.
            if not to_gateway.done():
                await asyncio.wait({to_gateway}, timeout=_CLOSE_GRACE_S)
            if to_gateway.done() and not to_gateway.cancelled() and to_gateway.exception() is None:
                if (viewer := to_gateway.result())[0] == "client":
                    side, code, reason = viewer
    except Exception as exc:  # health: allow BLE001 -- a broken viewer read closes both ends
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
