"""``/api/display/ws`` — raw RFB over WebSocket for the Bot Desktop viewer.

The Desktop renderer calls ``display.observe`` on its authenticated ``/api/ws`` connection, gets a
single-use 30 s ticket pinned to that profile's RFB socket, then opens this route with
``?display_ticket=``. No websockify, no new port: the bridge splices the profile's 0600 Unix socket
into the WebSocket as binary frames with backpressure both ways, and runs the client stream through
:class:`bots.desktop.rfb_filter.RfbClientFilter` so keyboard, pointer and clipboard reach Xvnc
only from the viewer that currently holds the lease. noVNC's ``viewOnly`` is UX; this is the gate.

A lease change closes the evicted viewer's socket with 4000 ``control-taken`` so its UI drops back to
Watch mode and reconnects. So does moving the profile to another screen: the old stream still shows the old
screen, and its lease no longer says who may drive that one. A viewer a browser tab asked for signs out
with that tab: ``hermes webapp --sign-out`` closes it with 4401, and its ticket opens nothing afterwards.

Design notes. The ticket rides in the query string on purpose: noVNC's Websock owns the socket and
cannot negotiate a subprotocol or add a header, and the ticket is single-use and expires in 30 s, so
a logged URL is spent by the time anyone reads it. The bridge's input gate re-reads ``lease.json`` at
most every ``_LEASE_REFRESH_S`` (250 ms) between in-process ``on_change`` callbacks: that bounds how
long another PROCESS's takeover can go unnoticed, and is the price of not stat-ing the lease file on
the event loop for every pointer move.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import threading
from pathlib import Path
from typing import Any, Optional

from fastapi import APIRouter, WebSocket, WebSocketDisconnect

from hermes_cli.web_server_chat import _ws_request_is_allowed

_log = logging.getLogger(__name__)
router = APIRouter()

_ACTIVITY_STAMP_S = 60.0
_READ_CHUNK = 64 * 1024
_CLOSE_CONTROL_TAKEN = 4000
_CLEAN_CLOSE = frozenset({1000, 1001})
_CLOSE_DESKTOP_GONE = 4001
_CLOSE_BAD_TICKET = 4401
_CLOSE_NOT_ALLOWED = 4403
_CLOSE_PROTOCOL = 1003
_LEASE_REFRESH_S = 0.25
_EVICTION_POLL_S = 1.0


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


def _apply_lease_to_viewer(held: dict, allowed: dict, lease, viewer_id: str) -> bool:
    """Update a viewer's input gate and report whether another holder displaced it."""
    from bots.desktop import lease as _lease
    allowed["input"] = lease.holder == _lease.HUMAN and lease.viewer_id == viewer_id
    evict = _should_evict(held, lease, viewer_id)
    if evict:
        allowed["input"] = False
    return evict


async def _watch_eviction(ws, evicted: asyncio.Event, refresh) -> None:
    """Poll the disk-backed lease off-loop so another gateway process can evict this viewer."""
    while True:
        await asyncio.to_thread(refresh)
        if evicted.is_set():
            await ws.close(code=_CLOSE_CONTROL_TAKEN, reason="control-taken")
            return
        with contextlib.suppress(asyncio.TimeoutError):  # a takeover in this process ends the wait at once
            await asyncio.wait_for(evicted.wait(), timeout=_EVICTION_POLL_S)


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
    """A viewer follows its browser or native login, including sign-out while viewing.
    Other grants have no login binding and are left alone."""
    from hermes_cli.webapp_sign_in import is_current
    from hermes_cli.web_session_sockets import track
    admitted = info.get("admitted_with")
    if admitted is None:
        return False
    if not is_current(admitted):
        return True
    track(ws, admitted)
    return False


def _dial_sandbox(profile_home: Path):
    """The plugin screen provider or the sandbox relay Popen for ``profile_home``'s screen, or None when the
    screen is gateway-hosted. Runs under the profile's whole scope (home, secrets, terminal policy), the one
    every ``display.*`` RPC gets: with the home alone the sandbox was looked up under the launch process's
    terminal settings, missed the container ``display.start`` registered, and the viewer stayed black. A
    provider comes back with a copy of that scope's context, so its ``open_rfb()`` runs for this profile.
    The second value is the screen the profile was on, for the bridge to notice a later move. Blocking
    (config reads, ``docker inspect``, a re-attach), so the caller runs it off the event loop."""
    import contextvars
    from agent.runtime_scope import bind_profile_scope
    from bots.desktop import lease as _lease, runtime as _bd_runtime, screen_registry
    with bind_profile_scope(profile_home, hydrate_secrets=False):
        for _ in range(3):
            screen = _bd_runtime.screen_provider()  # binds the profile, so the screen is read after it
            dialled = _lease.get_with_screen(str(profile_home))[1]
            owner = None if dialled is None else screen_registry.get_provider(  # ty: ignore[missing-attribute]  # bound by _registry.export(globals())
                dialled.provider)
            if owner is (screen[0] if screen else None):
                break  # else rebound in between: one screen's bytes would go with another's lease
        else:
            raise _bd_runtime.ScreenUnavailable("the profile keeps moving to another screen")
        if screen is not None:
            return (screen[0], contextvars.copy_context()), dialled
        return (_bd_runtime.open_rfb_stream() if _bd_runtime.sandbox_screen_running() else None), dialled


async def _open_rfb(profile_home: Path):
    """``(reader, writer, relay, dialled screen)`` for THIS profile's screen. A plugin provider serving it
    hands over the stream (default: a Unix connection to the socket it reports); gateway-hosted: its unix
    socket. Screen inside the terminal backend: a ``docker exec`` / ``ssh`` relay whose stdio IS the RFB stream (``relay`` is that
    Popen; None for a socket). Raises OSError / RuntimeError when nothing is reachable."""
    relay, dialled = await asyncio.to_thread(_dial_sandbox, profile_home)  # to_thread copies the context
    if isinstance(relay, tuple):
        provider, scope_ctx = relay
        reader, writer = await asyncio.create_task(provider.open_rfb(), context=scope_ctx)
        return reader, writer, None, dialled
    if relay is None:
        sock = profile_home / "bot-desktop" / "rfb.sock"
        if not sock.exists():
            raise OSError("rfb.sock missing")
        reader, writer = await asyncio.open_unix_connection(str(sock))
        return reader, writer, None, dialled
    loop = asyncio.get_running_loop()
    reader = asyncio.StreamReader()
    await loop.connect_read_pipe(lambda: asyncio.StreamReaderProtocol(reader), relay.stdout)
    # StreamReaderProtocol (not the bare FlowControlMixin) so ``writer.wait_closed()`` in the bridge's teardown has
    # a close waiter to await; on the bare mixin it raises NotImplementedError.
    w_transport, w_protocol = await loop.connect_write_pipe(lambda: asyncio.StreamReaderProtocol(asyncio.StreamReader()), relay.stdin)
    writer = asyncio.StreamWriter(w_transport, w_protocol, None, loop)
    return reader, writer, relay, dialled


async def _bridge(ws: WebSocket, info: dict) -> None:
    """Connect the viewer socket (already accepted) to THIS profile's screen, and close whatever was opened
    however the viewing ends."""
    from bots.desktop import lease as _lease
    from terminal_backends.terminal_scope import TerminalPolicyUnavailable

    profile_home = str(info["hermes_home"])
    viewer_id = str(info.get("viewer_id") or info.get("user_id") or "viewer")
    try:
        reader, writer, relay, dialled = await _open_rfb(Path(profile_home))
    except (OSError, RuntimeError, TerminalPolicyUnavailable) as exc:
        # An unreachable sandbox is "screen is gone" (4001), never an unhandled error: that dropped the
        # socket (1006), left the pane black with nothing logged, and the mobile viewer reconnecting forever.
        _log.warning("display ws: cannot reach RFB endpoint for %s: %s", profile_home, exc)
        await ws.close(code=_CLOSE_DESKTOP_GONE, reason="Bot Desktop is not running")
        return

    viewer_closed = asyncio.Event()
    try:
        await _pump(ws, reader, writer, profile_home, viewer_id, dialled, viewer_closed)
    finally:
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
            _lease.release(viewer_id, profile_key=profile_home, screen=dialled)
        try:
            await ws.close()
        except (RuntimeError, OSError, WebSocketDisconnect):  # already closed by the peer or by an eviction
            pass


async def _pump(ws: WebSocket, reader, writer, profile_home: str, viewer_id: str, dialled,
                viewer_closed: asyncio.Event) -> None:
    """Copy RFB bytes both ways, gated by the lease of the ``dialled`` screen, until either side ends, the
    viewer loses control or the profile moves to another screen."""
    from hermes_constants import hermes_home_key
    from bots.desktop import lease as _lease
    from bots.desktop.rfb_filter import RfbClientFilter

    profile_key = hermes_home_key(profile_home)
    loop = asyncio.get_running_loop()
    evicted = asyncio.Event()
    held = {"ever": False}
    # Input gate cache: reading lease.json per client message (a stat + read on the event loop for
    # every pointer move) is replaced by a decision refreshed on this process's on_change callback
    # and by a file re-read at most every _LEASE_REFRESH_S, so another process's takeover still lands.
    allowed: dict[str, Any] = {"input": False, "at": loop.time()}

    refresh_lock = threading.Lock()

    def _refresh_allowed() -> None:
        # Runs on the loop, the eviction poll's thread and the notifier's. Read and apply are one step, so
        # a slower thread cannot put an older lease back over a newer one.
        with refresh_lock:
            lease, screen = _lease.get_with_screen(profile_home)
            if screen not in (dialled, _lease.UNKNOWN_SCREEN):
                allowed["input"], evict = False, True  # that lease is about a screen this stream does not show
            else:
                evict = _apply_lease_to_viewer(held, allowed, lease, viewer_id)
            allowed["at"] = loop.time()
        if evict:
            loop.call_soon_threadsafe(evicted.set)

    def _may_send_input() -> bool:
        if loop.time() - allowed["at"] > _LEASE_REFRESH_S:
            _refresh_allowed()
        return bool(allowed["input"])

    def _on_lease(key: str, lease) -> None:
        if key != profile_key and not _lease.same_screen(key, profile_key):
            return
        # Close the input gate synchronously with the lease notification; scheduling this on
        # the event loop leaves a window in which the next client frame could pass.
        _refresh_allowed()

    rfb_filter = RfbClientFilter(_may_send_input)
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

    async def watch_eviction() -> None:
        await _watch_eviction(ws, evicted, _refresh_allowed)

    tasks: list[asyncio.Task] = []
    unsubscribe = _lease.on_change(_on_lease)
    try:
        _refresh_allowed()  # after subscribing, so no change falls between the two
        tasks += [asyncio.create_task(rfb_to_ws()), asyncio.create_task(ws_to_rfb()),
                  asyncio.create_task(watch_eviction())]
        done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for t in done:
            exc = t.exception()
            if exc and not isinstance(exc, (WebSocketDisconnect, ConnectionError)):
                _log.debug("display ws ended: %r", exc)
    finally:
        unsubscribe()
        # Also when the request itself is cancelled. Cancelled pumps must finish before the caller tears
        # down the socket they hold, or they outlive the bridge on the loop (a viewer reconnecting in a
        # loop piled them up).
        for t in tasks:
            t.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
