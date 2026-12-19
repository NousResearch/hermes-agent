"""``/api/display/ws`` — raw RFB over WebSocket for the Bot Desktop viewer.

The Desktop renderer calls ``display.observe`` on its authenticated ``/api/ws`` connection, gets a
single-use 30 s ticket pinned to that profile's RFB socket, then opens this route with
``?display_ticket=``. No websockify, no new port: the bridge splices the profile's 0600 Unix socket
into the WebSocket as binary frames with backpressure both ways, and runs the client stream through
:class:`bots.desktop.rfb_filter.RfbClientFilter` so keyboard, pointer and clipboard reach Xvnc
only from the viewer that currently holds the lease. noVNC's ``viewOnly`` is UX; this is the gate.

A lease change closes the evicted viewer's socket with 4000 ``control-taken`` so its UI drops back to
Watch mode and reconnects. While a human holds control only that viewer sees the screen: any other
viewer (a second device, the evicted holder re-attaching) is closed with 4000 ``human-has-control``
before a framebuffer byte reaches it — the person in control may be typing a 2FA code or a card
number, the same reason ``display.thumbnail`` returns nothing then. Its UI shows who holds control
from ``display.status`` and re-attaches when the lease moves. A viewer a browser tab asked for signs out with that tab: ``hermes webapp
--sign-out`` closes it with 4401, and its ticket opens nothing afterwards.

Design notes. The ticket rides in the query string on purpose: noVNC's Websock owns the socket and
cannot negotiate a subprotocol or add a header, and the ticket is single-use and expires in 30 s, so
a logged URL is spent by the time anyone reads it. The bridge's input gate re-reads ``lease.json`` at
most every ``_LEASE_REFRESH_S`` (250 ms) between in-process ``on_change`` callbacks: that bounds how
long another PROCESS's takeover can go unnoticed, and is the price of not stat-ing the lease file on
the event loop for every pointer move.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from hermes_cli.web_server_chat import _ws_request_is_allowed

_log = logging.getLogger(__name__)
router = APIRouter()

_ACTIVITY_STAMP_S = 60.0
_READ_CHUNK = 64 * 1024
_CLOSE_CONTROL_TAKEN = 4000
_CONTROL_TAKEN = "control-taken"
_HUMAN_HAS_CONTROL = "human-has-control"
_CLEAN_CLOSE = frozenset({1000, 1001})
_CLOSE_DESKTOP_GONE = 4001
_CLOSE_BAD_TICKET = 4401
_CLOSE_NOT_ALLOWED = 4403
_CLOSE_PROTOCOL = 1003
_LEASE_REFRESH_S = 0.25


def _should_evict(held: dict, lease, viewer_id: str) -> bool:
    """A viewer that held control during this connection and lost it to ANOTHER human is kicked so its
    UI repaints; a plain hand-back to the agent, pure watchers and the new holder stay connected. The
    hand-back also forgets that this viewer ever held: after it, they are a plain watcher again and a
    later takeover by someone else must not evict them. ``held`` is the per-connection memory."""
    from bots.desktop import lease as _lease
    if lease.holder != _lease.HUMAN:
        held["ever"] = False
        return False
    if lease.viewer_id == viewer_id:
        held["ever"] = True
        return False
    return bool(held["ever"])


def _withheld_from(lease, viewer_id: str) -> bool:
    """A human holds the screen and it is not this viewer: no framebuffer may reach it."""
    from bots.desktop import lease as _lease
    return lease.holder == _lease.HUMAN and lease.viewer_id != viewer_id


def _consume_display_ticket(ws: WebSocket) -> Optional[dict]:
    from hermes_cli.dashboard_auth.ws_tickets import TicketInvalid, consume_ticket
    ticket = ws.query_params.get("display_ticket", "")
    if not ticket:
        return None
    try:
        info = consume_ticket(ticket)
    except TicketInvalid:
        return None
    if info.get("provider") != "bot-desktop" or not info.get("hermes_home"):
        return None
    return info


@router.websocket("/api/display/ws")
async def display_ws(ws: WebSocket) -> None:
    # Host/Origin/client-IP policy is refused BEFORE accept, like every other dashboard route: a
    # cross-origin page never gets a completed handshake. Everything after that (ticket, desktop
    # state) is refused AFTER accept so the code + reason arrive in a close frame — a close before
    # accept surfaces in the browser as an opaque HTTP 403 and the renderer cannot tell "re-observe"
    # (4401) from "screen is gone" (4001).
    if not _ws_request_is_allowed(ws):
        await ws.close(code=_CLOSE_NOT_ALLOWED)
        return
    await ws.accept()
    info = _consume_display_ticket(ws)
    relay = getattr(ws.app.state, "session_relay", None)
    if info is None and relay is not None and ws.query_params.get("display_ticket"):
        # A standalone serve that relays ``/api/ws``: ``display.observe`` ran on the gateway, which holds
        # the ticket. A ticket this process minted (the attach-only local path) was consumed above.
        await relay.relay_display(ws, ws.query_params["display_ticket"])
        return
    if info is None:
        await ws.close(code=_CLOSE_BAD_TICKET, reason="display ticket missing, expired or used")
        return
    if _signed_out(ws, info):
        await ws.close(code=_CLOSE_BAD_TICKET, reason="Signed out")
        return
    await _bridge(ws, info)


def _signed_out(ws: WebSocket, info: dict) -> bool:
    """True when the browser tab that asked for this viewer has signed out since (the ticket's
    browser credential generation is no longer current); otherwise the viewer is tracked with that
    tab's sockets, so signing out closes it too. A ticket a native client minted carries no browser
    credential and is left alone."""
    from hermes_cli.browser_credential import is_current
    from hermes_cli.web_session_sockets import track
    admitted = info.get("admitted_with")
    if admitted is None:
        return False
    if not is_current(admitted):
        return True
    track(ws, admitted)
    return False


def _dial_sandbox(profile_home: Path):
    """The sandbox relay Popen for ``profile_home``'s screen, or None when the screen is gateway-hosted. Runs
    under the profile's whole scope (home, secrets, terminal policy), the one every ``display.*`` RPC gets:
    with the home alone the sandbox was looked up under the launch process's terminal settings, missed the
    container ``display.start`` registered, and the viewer stayed black. Blocking (config reads, ``docker
    inspect``, a re-attach), so the caller runs it off the event loop."""
    from agent.runtime_scope import bind_profile_scope
    from bots.desktop import runtime as _bd_runtime
    with bind_profile_scope(profile_home, hydrate_secrets=False):
        return _bd_runtime.open_rfb_stream() if _bd_runtime.sandbox_screen_running() else None


async def _open_rfb(profile_home: Path):
    """``(reader, writer, relay)`` for THIS profile's Xvnc. Gateway-hosted screen: its unix socket. Screen inside
    the terminal backend: a ``docker exec`` / ``ssh`` relay whose stdio IS the RFB stream (``relay`` is that
    Popen; None for a socket). Raises OSError / RuntimeError when nothing is reachable."""
    relay = await asyncio.to_thread(_dial_sandbox, profile_home)  # to_thread copies the context
    if relay is None:
        sock = profile_home / "bot-desktop" / "rfb.sock"
        if not sock.exists():
            raise OSError("rfb.sock missing")
        reader, writer = await asyncio.open_unix_connection(str(sock))
        return reader, writer, None
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), relay.stdout)
    # StreamReaderProtocol (not the bare FlowControlMixin) so ``writer.wait_closed()`` in the bridge's teardown has
    # a close waiter to await; on the bare mixin it raises NotImplementedError.
    w_transport, w_protocol = await loop.connect_write_pipe(lambda: asyncio.StreamReaderProtocol(asyncio.StreamReader()), relay.stdin)
    writer = asyncio.StreamWriter(w_transport, w_protocol, None, loop)
    return reader, writer, relay


async def _bridge(ws: WebSocket, info: dict) -> None:
    """Pump RFB bytes between the viewer socket (already accepted) and THIS profile's Xvnc, gated by
    the lease."""
    from hermes_constants import hermes_home_key
    from bots.desktop import lease as _lease
    from bots.desktop.rfb_filter import RfbClientFilter
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable

    profile_home = str(info["hermes_home"])
    profile_key = hermes_home_key(profile_home)
    viewer_id = str(info.get("viewer_id") or info.get("user_id") or "viewer")
    if _withheld_from(_lease.get(profile_key=profile_home), viewer_id):
        # Before the RFB socket opens: not even the server banner. Closing here releases nothing.
        await ws.close(code=_CLOSE_CONTROL_TAKEN, reason=_HUMAN_HAS_CONTROL)
        return
    try:
        reader, writer, relay = await _open_rfb(Path(profile_home))
    except (OSError, RuntimeError, TerminalPolicyUnavailable) as exc:
        # An unreachable sandbox is "screen is gone" (4001), never an unhandled error: that dropped the
        # socket (1006), left the pane black with nothing logged, and the mobile viewer reconnecting forever.
        _log.warning("display ws: cannot reach RFB endpoint for %s: %s", profile_home, exc)
        await ws.close(code=_CLOSE_DESKTOP_GONE, reason="Bot Desktop is not running")
        return

    loop = asyncio.get_running_loop()
    # Set with the close reason when this viewer must go: evicted holder, or a human took the screen.
    cut: dict[str, str] = {}
    control_moved = asyncio.Event()
    held = {"ever": _lease.viewer_may_send_input(viewer_id, profile_key=profile_home)}
    # Input gate cache: reading lease.json per client message (a stat + read on the event loop for
    # every pointer move) is replaced by a decision refreshed on this process's on_change callback
    # and by a file re-read at most every _LEASE_REFRESH_S, so another process's takeover still lands.
    allowed: dict[str, Any] = {"input": held["ever"], "withheld": False, "at": loop.time()}

    def _cut_off(reason: str) -> None:
        cut.setdefault("reason", reason)
        control_moved.set()

    def _refresh_allowed(lease=None) -> None:
        if lease is None:
            lease = _lease.get(profile_key=profile_home)
        allowed["input"] = lease.holder == _lease.HUMAN and lease.viewer_id == viewer_id
        allowed["withheld"] = _withheld_from(lease, viewer_id)
        allowed["at"] = loop.time()

    def _fresh(key: str) -> bool:
        if loop.time() - allowed["at"] > _LEASE_REFRESH_S:
            _refresh_allowed()
        return bool(allowed[key])

    def _may_send_input() -> bool:
        return _fresh("input")

    def _on_lease_here(lease) -> None:
        evict = _should_evict(held, lease, viewer_id)
        _refresh_allowed(lease)
        if evict:
            _cut_off(_CONTROL_TAKEN)
        elif allowed["withheld"]:
            _cut_off(_HUMAN_HAS_CONTROL)

    def _on_lease(key: str, lease) -> None:
        if key != profile_key:
            return
        loop.call_soon_threadsafe(_on_lease_here, lease)
    unsubscribe = _lease.on_change(_on_lease)

    rfb_filter = RfbClientFilter(_may_send_input)

    viewer_closed = asyncio.Event()
    activity_file = Path(profile_home) / "bot-desktop" / "activity"
    stamped = {"at": 0.0}

    def _stamp_activity() -> None:
        # An attached viewer is use: the idle auto-stop must not take a screen someone is watching.
        if loop.time() - stamped["at"] < _ACTIVITY_STAMP_S:
            return
        stamped["at"] = loop.time()
        try:
            activity_file.touch()
        except OSError:
            pass

    async def rfb_to_ws() -> None:
        while True:
            chunk = await reader.read(_READ_CHUNK)
            if not chunk:
                return
            # A takeover made by another process (CLI, a second gateway client) reaches no callback here,
            # and the input gate's cache may be up to _LEASE_REFRESH_S old: screen access re-reads the
            # lease (a few hundred bytes) before EVERY chunk, the first one (the banner, sent while the
            # connection is still being set up) included, so nothing drawn after a takeover goes out.
            _refresh_allowed()
            if control_moved.is_set() or allowed["withheld"]:
                _cut_off(_HUMAN_HAS_CONTROL)
                return
            _stamp_activity()
            await ws.send_bytes(chunk)  # awaiting the send is the backpressure toward Xvnc

    async def ws_to_rfb() -> None:
        while True:
            message = await ws.receive()
            if message.get("type") == "websocket.disconnect":
                # 1000/1001 = the viewer closed the window; anything else is a dropped link.
                if message.get("code") in _CLEAN_CLOSE:
                    viewer_closed.set()
                return
            data = message.get("bytes")
            if data is None:
                await ws.close(code=_CLOSE_PROTOCOL, reason="RFB is binary")
                return
            try:
                allowed = rfb_filter.feed(data)
            except ValueError as exc:
                await ws.close(code=_CLOSE_PROTOCOL, reason=str(exc)[:100])
                return
            if allowed:
                writer.write(allowed)
                await writer.drain()  # backpressure toward the browser

    async def watch_control() -> None:
        await control_moved.wait()

    tasks = [asyncio.create_task(rfb_to_ws()), asyncio.create_task(ws_to_rfb()),
             asyncio.create_task(watch_control())]
    try:
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in pending:
            t.cancel()
        # Cancelled pumps must finish before we tear down the socket they hold, or they outlive the
        # bridge on the loop (a viewer reconnecting in a loop piled them up).
        await asyncio.gather(*pending, return_exceptions=True)
        for t in done:
            exc = t.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, ConnectionError)):
                _log.debug("display ws ended: %r", exc)
    finally:
        unsubscribe()
        writer.close()
        try:
            await writer.wait_closed()
        except OSError:  # Xvnc already gone (ECONNRESET / EPIPE on the FIN)
            pass
        if relay is not None:
            relay.kill()  # the exec client; Xvnc inside the sandbox stays up
        # Closing the viewer window hands control back. A DROPPED link (laptop lid, Wi-Fi, 1006)
        # keeps the human's exclusion: they may be mid-login on that screen and the agent must not
        # resume into it. The Desktop reconnects into the same lease, or the human hands back.
        if viewer_closed.is_set() and _lease.viewer_may_send_input(viewer_id, profile_key=profile_home):
            _lease.release(viewer_id, profile_key=profile_home)
        try:
            if cut:
                await ws.close(code=_CLOSE_CONTROL_TAKEN, reason=cut["reason"])
            else:
                await ws.close()
        except Exception:  # already closed by the peer
            pass
