"""WebSocket keepalive for the serve/dashboard and gateway listeners (#165247, #88617).

Two decisions live here so ``web_server._build_uvicorn_server`` and
``web_server_lifecycle.build_listener_server`` (the gateway's session and Webapp listener) cannot
drift apart:

1. **Cadence** (``listener_ws_ping``): which ``ws_ping_interval`` / ``ws_ping_timeout`` a bind gets.
   Loopback never pings: the ping runs ON the agent event loop, a GIL-holding worker call can
   starve it, and a dead local client sends a real FIN/RST anyway. A non-loopback bind reads
   ``dashboard.ws_ping_interval`` / ``ws_ping_timeout`` (default 20/20); an explicit ``null`` or
   ``0`` for either turns the ping off, for a ``0.0.0.0`` bind that only local clients reach
   (#88617).

2. **Strike policy** (``strike_keepalive_protocol``): how many missed pongs fail a socket. Measured
   (#165247): laptop sockets died on a 40 s grid, exactly ``interval + timeout`` at the 20/20
   default, because a client whose process the OS suspends (App Nap, sleep, a backgrounded app)
   cannot answer pongs. One missed cycle is inconclusive for such a client: the kernel keeps
   ACKing while the process is frozen, and a waking client answers the buffered ping within
   milliseconds. So two consecutive misses are required before failing the connection, but only
   when the whole detection budget still fits under the proxy idle cap a non-loopback bind sits
   behind (the docs cite the Cloudflare Tunnel's ~100 s). Where one longer cycle already owns the
   budget (the SSH-tunnel path's 60/600), the transport's own single-strike arithmetic is kept.

3. **Drain guard** (``listener_ws_protocol``, what both builders hand uvicorn): on every bind,
   loopback included, a peer that drains nothing of a paused write queue for
   ``WS_WRITE_STALL_ABORT_S`` has its transport reset. A frozen client (SIGSTOP, a suspended
   terminal) sends no FIN, and no close can be written to it, so without this its socket and
   session are held indefinitely. Linux and macOS only: elsewhere the kernel send queue cannot be
   read, so a slow reader cannot be told from a frozen one and the transport is left as it was.

The strike policy overrides the sansio keepalive, so it applies only while uvicorn's own
``ws="auto"`` transport is a sansio that HAS that keepalive: on an older uvicorn there is nothing
to extend, and the listener keeps uvicorn's transport untouched rather than a subclass whose ping
never fires.
"""
from __future__ import annotations

import asyncio
import contextlib
import logging
import socket
import struct
import sys
from typing import Any, Mapping, Optional

_log = logging.getLogger(__name__)

#: Non-loopback binds sit behind proxies that drop idle connections at roughly this idle time;
#: a genuinely half-open connection must be detected before the proxy does.
WS_KEEPALIVE_DETECT_CAP_S = 100.0

#: Consecutive missed pong cycles that count as evidence the peer is gone.
DEFAULT_WS_PING_STRIKES = 2

#: ``dashboard.ws_ping_interval`` / ``ws_ping_timeout`` when the key is unset or unusable.
DEFAULT_WS_PING_S = 20.0

_PING_OFF = object()


def _ws_ping_setting(dash_cfg: Mapping[str, Any], key: str) -> Any:
    """One keepalive setting: a positive float, ``_PING_OFF`` for an explicit ``null`` / ``0`` /
    ``false``, or the default for an unset key or a value that is not a usable number."""
    if key not in dash_cfg:
        return DEFAULT_WS_PING_S
    value = dash_cfg[key]
    if value is None or value is False:
        return _PING_OFF
    if value is True:
        return DEFAULT_WS_PING_S
    try:
        number = float(value)
    except (TypeError, ValueError):
        return DEFAULT_WS_PING_S
    if number == 0:
        return _PING_OFF
    if number < 0 or number != number:  # negative or NaN: not a cadence
        return DEFAULT_WS_PING_S
    return number


def listener_ws_ping(host: str, dash_cfg: Mapping[str, Any]) -> tuple[Optional[float], Optional[float]]:
    """``(ws_ping_interval, ws_ping_timeout)`` for a listener bound to *host*.

    ``(None, None)`` (no protocol ping) on loopback, and on any bind whose config sets either key
    to ``null`` or ``0``. Otherwise the configured cadence, defaulting to 20/20.
    """
    from hermes_cli.web_server_boundary import _LOOPBACK_HOST_VALUES

    if host in _LOOPBACK_HOST_VALUES:
        return None, None
    if not isinstance(dash_cfg, Mapping):  # a malformed ``dashboard:`` section reads as unset
        dash_cfg = {}
    interval = _ws_ping_setting(dash_cfg, "ws_ping_interval")
    timeout = _ws_ping_setting(dash_cfg, "ws_ping_timeout")
    if interval is _PING_OFF or timeout is _PING_OFF:
        return None, None
    return interval, timeout


def ws_ping_strikes(ping_interval: Optional[float], ping_timeout: Optional[float]) -> int:
    """Missed pongs to tolerate for a listener with this cadence.

    Two cycles only buy rescue time if detection still lands under ``WS_KEEPALIVE_DETECT_CAP_S``
    (defaults 20/20: fail at 60 s). A cadence that cannot fit two cycles under the cap is one the
    operator chose for a slow link; keep its single long cycle (60/600: 660 s) rather than
    doubling it past every watchdog that depends on the detection.
    """
    if ping_interval is None or ping_timeout is None:  # pings off
        return 1
    if ping_interval + DEFAULT_WS_PING_STRIKES * ping_timeout <= WS_KEEPALIVE_DETECT_CAP_S:
        return DEFAULT_WS_PING_STRIKES
    return 1


def _make_strike_protocol(base: type, strikes: int) -> type:
    class KeepaliveStrikeProtocol(base):  # type: ignore[valid-type]
        """Sansio WebSocket transport failing a connection only after N consecutive missed pongs.

        A first timeout re-pings immediately (the next strike's pong deadline is re-armed by
        ``send_keepalive_ping``); an in-flight pong clears the counter through ``handle_pong``,
        so a client that wakes inside the grace keeps its socket. The final strike defers to the
        transport's own failure path, so the close the application sees is unchanged; only its
        timing moves.
        """

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._missed_pongs = 0

        def handle_pong(self, event) -> None:
            # Match against the pending payload BEFORE super() clears it: a matching pong means
            # the peer is alive however many strikes we have already counted.
            answered = (self.pending_ping_payload is not None
                        and bytes(event.data) == self.pending_ping_payload)
            super().handle_pong(event)
            if answered:
                self._missed_pongs = 0

        def keepalive_timeout(self) -> None:
            if (self._missed_pongs + 1 < strikes
                    and not self.close_sent and not self.transport.is_closing()):
                self._missed_pongs += 1
                self.pong_timer = None
                self.pending_ping_payload = None
                self.logger.debug("WebSocket keepalive ping timeout (strike %d/%d)",
                                  self._missed_pongs, strikes)
                self.send_keepalive_ping()  # arms the next pong deadline; handle_pong chains the rest
                return
            super().keepalive_timeout()

    return KeepaliveStrikeProtocol


_STRIKE_PROTOCOLS: dict[int, type[Any]] = {}

#: The three hooks ``_make_strike_protocol`` overrides. They arrived together with the sansio
#: keepalive, so their presence is the capability probe: no version table to keep current.
_KEEPALIVE_HOOKS = ("send_keepalive_ping", "keepalive_timeout", "handle_pong")

#: Warn-once latch for the fallback below: every listener build would otherwise repeat one
#: static verdict about this uvicorn install.
_no_base_fallback_logged = False


def _sansio_strike_base() -> Optional[Any]:
    """The transport the strike policy may extend, or ``None`` when this uvicorn has none.

    The base is uvicorn's OWN ``ws="auto"`` class, and only while that class carries the
    keepalive hooks the policy overrides. Both halves matter: subclassing a class uvicorn would
    not have run swaps the listener's transport, and subclassing a sansio that predates the
    keepalive (on older uvicorn ``auto`` resolves to the legacy ``websockets_impl`` protocol,
    whose own ping does the killing, and the sansio class has no ping at all) produces a
    transport that never pings: half-open detection silently OFF. ``None`` makes the callers hand
    uvicorn ``"auto"``, i.e. that uvicorn's own behavior, single-strike and intact.

    ``Any``, not ``type``: uvicorn annotates the ``auto`` alias as a callable, and the class it
    resolves to at import time is what we subclass.
    """
    try:
        from uvicorn.protocols.websockets.auto import AutoWebSocketsProtocol
    except ImportError:  # pragma: no cover -- a uvicorn build without websocket protocols
        return None
    if not all(callable(getattr(AutoWebSocketsProtocol, hook, None)) for hook in _KEEPALIVE_HOOKS):
        return None
    return AutoWebSocketsProtocol


def strike_keepalive_protocol(ws_ping: tuple[Optional[float], Optional[float]]) -> Any:
    """The ``uvicorn.Config(ws=...)`` value for a listener with cadence *ws_ping* (interval,
    timeout); ``"auto"`` keeps the transport untouched.

    ``"auto"`` means "no change to the transport": pings off, a single-strike policy, or a uvicorn
    whose auto-resolved transport has no sansio keepalive to extend (an older uvicorn, or no
    ``websockets`` package installed so uvicorn falls back to wsproto, whose keepalive is
    different code). In every one of those the transport uvicorn picks keeps its own detection
    working. Returns ``Any`` because the value IS the sansio subclass at runtime; uvicorn's own
    annotation wants ``type[Protocol]``, which a dynamic ``class X(base)`` is not statically.
    """
    strikes = ws_ping_strikes(ws_ping[0], ws_ping[1])
    if strikes <= 1:
        return "auto"
    cached = _STRIKE_PROTOCOLS.get(strikes)
    if cached is not None:
        return cached
    base = _sansio_strike_base()
    if base is None:
        global _no_base_fallback_logged
        if not _no_base_fallback_logged:
            _no_base_fallback_logged = True
            import uvicorn  # hard dependency; its version names which release we are on

            _log.warning(
                "uvicorn %s has no sansio keepalive to extend, so the two-strike tolerance is "
                "not applied to non-loopback listeners: a suspended peer still fails after ONE "
                "missed pong (half-open detection itself is unchanged; uvicorn's own transport "
                "runs). Upgrade uvicorn to get the rescue band.", uvicorn.__version__)
        return "auto"
    protocol = _make_strike_protocol(base, strikes)
    _STRIKE_PROTOCOLS[strikes] = protocol
    return protocol


#: A peer that has drained none of the server's write buffer for this long (flow control kept
#: writing paused the whole time, and the queue never shrank) is gone, and its transport is
#: aborted. Measured on a suspended CLI: the kernel kept ~2.6 MB unsent and ACKed zero-window
#: probes for 17 h, while the app's own 30 s send deadline had already given up on the socket and
#: asked for a close that could never be written. Above that deadline, so the app's graceful 1011
#: always gets its turn. A slow reader that is still draining a large reply renews the budget.
WS_WRITE_STALL_ABORT_S = 60.0

#: A stall timer that fires this late measured a stalled event loop, not the peer: the write-ready
#: event that would have resumed writing may be queued behind it, so it re-checks once first.
_WRITE_STALL_RECHECK_S = 1.0

#: The window's baseline is sampled this long after writing pauses, not at the pause: data already
#: in flight is still being acknowledged then (a frozen peer's kernel takes it into its receive
#: buffer), and counting that as reading would grant a frozen peer a second window.
_WRITE_STALL_SETTLE_S = 2.0

_DRAIN_GUARDED: dict[Any, type[Any]] = {}

#: ``SO_NWRITE`` (macOS): bytes still in a socket's send buffer. Not exported by ``socket``.
_SO_NWRITE = 0x1024


def _queued_bytes(transport: Any) -> Optional[int]:
    """Bytes sent to the peer and not yet taken by it: the transport's buffer plus the kernel send
    queue, or ``None`` where the kernel queue cannot be read (Windows, a closed socket).

    The kernel half is what makes progress visible. A selector transport only hands the kernel
    more once its queue drops under the writable threshold, so a peer reading a few KB/s drains
    the kernel for minutes while the transport's buffer never moves; a Proactor transport reports
    one pending overlapped send at full length until it completes. Without the kernel half a
    slow reader is indistinguishable from a frozen one, so the guard stays off.
    """
    with contextlib.suppress(OSError, AttributeError, TypeError, ValueError, ImportError):
        sock = transport.get_extra_info("socket")
        if sys.platform == "linux":
            import fcntl
            import termios
            kernel = struct.unpack("i", fcntl.ioctl(sock.fileno(), termios.TIOCOUTQ, b"\0" * 4))[0]
        elif sys.platform == "darwin":
            kernel = sock.getsockopt(socket.SOL_SOCKET, _SO_NWRITE)
        else:
            return None
        return transport.get_write_buffer_size() + kernel
    return None


def _make_drain_guard_protocol(base: type) -> type:
    class DrainGuardProtocol(base):  # type: ignore[valid-type]
        """A WebSocket transport that aborts a connection whose peer stopped reading.

        Neither a close frame nor ``transport.close()`` can end such a connection: uvicorn's
        ``send`` (``websocket.close`` included) waits for writing to resume, and asyncio's
        ``close`` waits for the buffer to flush, so the socket, its buffers and the app's session
        stay held for as long as the peer stays frozen. ``abort`` drops the buffer, and the app
        sees an ordinary disconnect. A peer that is merely idle never fills the buffer, and one
        that is slowly reading shrinks the queue. While writing is paused the app's sends wait,
        so only the peer's reading moves the queue (control frames can only grow it).
        """

        _write_stall_timer: Any = None
        _write_stall_mark: Optional[int] = None  # queued bytes when the current window opened

        def pause_writing(self) -> None:
            super().pause_writing()
            if self._write_stall_timer is None and _queued_bytes(self.transport) is not None:
                self._arm_write_stall(_WRITE_STALL_SETTLE_S, None)

        def resume_writing(self) -> None:
            self._disarm_write_stall()
            super().resume_writing()

        def connection_lost(self, exc: Optional[Exception]) -> None:
            self._disarm_write_stall()
            super().connection_lost(exc)

        def _arm_write_stall(self, delay: float, mark: Optional[int]) -> None:
            loop = asyncio.get_running_loop()  # flow-control callbacks run on the loop
            due = loop.time() + delay
            self._write_stall_mark = mark
            self._write_stall_timer = loop.call_at(due, self._write_stall_expired, due)

        def _disarm_write_stall(self) -> None:
            if self._write_stall_timer is not None:
                self._write_stall_timer.cancel()
                self._write_stall_timer = None

        def _write_stall_expired(self, due: float) -> None:
            self._write_stall_timer = None
            transport = self.transport
            queued = _queued_bytes(transport)
            if queued is None:  # the socket went away under us: nothing left to guard
                return
            if self._write_stall_mark is None:  # in-flight data settled: the window starts here
                self._arm_write_stall(max(WS_WRITE_STALL_ABORT_S - _WRITE_STALL_SETTLE_S, 0.0), queued)
                return
            if queued < self._write_stall_mark:  # the peer is reading, slowly: a new window
                self._arm_write_stall(WS_WRITE_STALL_ABORT_S, queued)
                return
            if asyncio.get_running_loop().time() - due > _WRITE_STALL_RECHECK_S:
                self._arm_write_stall(_WRITE_STALL_RECHECK_S, self._write_stall_mark)
                return
            _log.warning("ws peer %s drained nothing for %.0fs (%d bytes still queued): aborting the connection",
                         getattr(self, "client", None), WS_WRITE_STALL_ABORT_S, queued)
            # Zero linger: the close resets the connection. Without it the kernel keeps the
            # megabytes the peer never read, as an orphan still probing a zero window.
            with contextlib.suppress(OSError, AttributeError, TypeError):
                sock = transport.get_extra_info("socket")
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
            transport.abort()

    return DrainGuardProtocol


def listener_ws_protocol(ws_ping: tuple[Optional[float], Optional[float]]) -> Any:
    """The ``uvicorn.Config(ws=...)`` value for every Hermes listener: the transport the keepalive
    policy picks (``strike_keepalive_protocol``), with the drain guard on top. ``"auto"`` only when
    this uvicorn has no WebSocket transport at all.
    """
    chosen = strike_keepalive_protocol(ws_ping)
    if chosen == "auto":
        try:
            from uvicorn.protocols.websockets.auto import AutoWebSocketsProtocol
        except ImportError:  # pragma: no cover -- a uvicorn build without websocket protocols
            return "auto"
        if AutoWebSocketsProtocol is None:  # neither websockets nor wsproto installed
            return "auto"
        chosen = AutoWebSocketsProtocol
    guarded = _DRAIN_GUARDED.get(chosen)
    if guarded is None:
        guarded = _DRAIN_GUARDED[chosen] = _make_drain_guard_protocol(chosen)
    return guarded
