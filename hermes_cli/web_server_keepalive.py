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
   loopback included, a connection whose gateway-side TCP writes are stalled (bytes owed, and the
   peer acknowledged none of them for ``WS_WRITE_STALL_ABORT_S``) is reset. That periodic verdict
   is the only reset rule, and it applies only while the app owns the transport: a connection
   another path closes first is the kernel's: a frozen peer's unread backlog stays as a FIN-WAIT-1
   orphan until the kernel's orphan probes give up (measured on Linux 6.17 loopback:
   ~340 s for a 400 KiB backlog, aborted once the zero-window probe backoff reaches TCP_RTO_MAX).
   A frozen client
   (SIGSTOP, a suspended terminal) sends no FIN, and no close can be written to it, so without
   this its socket and session are held indefinitely. Linux only: elsewhere the kernel send queue
   is not a proven progress measure, so a slow reader cannot be told from a frozen one and the
   transport is left as it was.

   What it does NOT see: the guard judges only this socket's own TCP peer. A client behind a TCP
   proxy (Tailscale Serve terminates at tailscaled, which dials 127.0.0.1) has the proxy as that
   peer, and the proxy keeps draining our writes however frozen the client beyond it is; a frozen
   client that is owed nothing has no stalled write at all. Both rely on the proxy's and the
   client's own keepalives (Desktop runs its own liveness check), not on this guard.

The strike policy overrides the sansio keepalive, so it applies only while uvicorn's own
``ws="auto"`` transport is a sansio that HAS that keepalive: on an older uvicorn there is nothing
to extend, and the listener keeps uvicorn's transport untouched rather than a subclass whose ping
never fires.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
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


#: A peer that has taken none of what it was sent for this long is gone, and its connection is
#: reset. Measured on a suspended CLI: the kernel kept ~2.6 MB unsent and ACKed zero-window probes
#: for 17 h, while the app's own 30 s send deadline had already given up on the socket and asked
#: for a close that could never be written. Above that deadline, so the app's graceful 1011 always
#: gets its turn. Any acknowledged byte is progress, so a slow reader is never cut.
WS_WRITE_STALL_ABORT_S = 60.0

#: Offset of ``tcpi_bytes_acked`` (u64) in Linux's ``struct tcp_info`` (Linux 4.2+).
_TCP_INFO_BYTES_ACKED = 120

_DRAIN_GUARDED: dict[Any, type[Any]] = {}

#: ASGI scope extension, and the ``websocket.send`` key it announces: a text message as UTF-8 bytes.
#: ``text`` must be a str, which costs a 16 MiB reply a decode and then an encode on the event loop.
WS_UTF8_TEXT = "hermes.utf8_text"

#: Messages from this size are compressed in a worker (~0.5 ms of deflate; zlib drops the GIL).
WS_DEFLATE_OFFLOAD_BYTES = 32 * 1024
# Not asyncio.to_thread's pool: its workers can all be blocked on a send that waits for this one.
_deflate_pool = concurrent.futures.ThreadPoolExecutor(max_workers=2, thread_name_prefix="ws-deflate")


def _sock_counters(sock: Any) -> Optional[tuple[int, int]]:
    """``(unsent, acked)`` for one TCP socket: the kernel send queue (``SIOCOUTQ``: bytes not yet
    acknowledged) and the kernel's running count of bytes the peer acknowledged. ``None`` off
    Linux, or when either cannot be read.

    The kernel's ACK counter is the progress measure because nothing above it sees a slow reader
    reliably: a selector transport only hands the kernel more once its queue drops under the
    writable threshold (a peer reading a few KB/s moves nothing it can see for minutes), and a
    Proactor transport reports a pending send at full length until it completes. It also keeps
    counting while this event loop stalls. Off Linux there is no proven equivalent (macOS's
    ``SO_NWRITE`` did not move for a steady ~128 KB/s reader on its CI lane), so the guard is off.
    """
    if sys.platform != "linux":
        return None
    with contextlib.suppress(OSError, AttributeError, TypeError, ValueError, ImportError, struct.error):
        import fcntl
        import termios
        unsent = struct.unpack("i", fcntl.ioctl(sock.fileno(), termios.TIOCOUTQ, b"\0" * 4))[0]
        info = sock.getsockopt(socket.IPPROTO_TCP, socket.TCP_INFO, 256)
        return unsent, struct.unpack_from("Q", info, _TCP_INFO_BYTES_ACKED)[0]
    return None


def _drain_state(transport: Any) -> Optional[tuple[int, int]]:
    """``(outstanding, acked)`` for a live connection: the transport's own buffer plus the kernel
    send queue, and the kernel's ACK count (``_sock_counters``)."""
    with contextlib.suppress(AttributeError, TypeError):
        counters = _sock_counters(transport.get_extra_info("socket"))
        if counters is not None:
            return transport.get_write_buffer_size() + counters[0], counters[1]
    return None


def _zero_linger(sock: Any) -> None:
    """Make the next close reset the connection. Without it the kernel keeps the megabytes the peer
    never read, as a FIN-WAIT orphan still probing a zero window."""
    with contextlib.suppress(OSError, AttributeError, TypeError):
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))


class _StallClock:
    """The guard's ONE reset rule, fed by its periodic samples (every half window): a stall is
    confirmed when bytes are outstanding at two samples a full ``WS_WRITE_STALL_ABORT_S`` apart and
    the peer acknowledged nothing between them. Any ACK progress, or nothing owed, restarts it.
    Nothing else (a close, a missed pong, bytes written at close time) is evidence."""

    __slots__ = ("acked", "since")

    def __init__(self) -> None:
        self.acked: Optional[int] = None  # the ACK count when the current stall began
        self.since: Optional[float] = None

    def confirmed(self, outstanding: int, acked: int, now: float) -> bool:
        if outstanding == 0 or acked != self.acked or self.since is None:
            self.acked = acked
            self.since = None if outstanding == 0 else now
            return False
        return now - self.since >= WS_WRITE_STALL_ABORT_S


def _make_drain_guard_protocol(base: type) -> type:
    class DrainGuardProtocol(base):  # type: ignore[valid-type]
        """A WebSocket transport that resets a connection whose peer stopped reading.

        Neither a close frame nor ``transport.close()`` can end such a connection: uvicorn's
        ``send`` (``websocket.close`` included) waits for writing to resume, and asyncio's
        ``close`` waits for the buffer to flush, so the socket, its buffers and the app's session
        stay held for as long as the peer stays frozen. So each connection is sampled twice per
        window, and a stall ``_StallClock`` confirms resets it with zero linger. The app sees an
        ordinary disconnect. An idle peer has nothing outstanding; a reading one keeps
        acknowledging.

        The guard acts only while the app owns the transport. A close another path completes
        first (a LAN bind's missed-pong close, an app or shutdown close) is left as it is: the app
        has torn the session down and holds no socket, and any backlog the frozen peer never read
        is a kernel orphan that the kernel's own orphan probes reclaim (about 340 s measured on
        loopback; see the module docstring).

        Scope: a directly connected peer with queued output. A proxied client's frozen state is
        invisible here (the proxy is the TCP peer and keeps reading), as is a frozen client owed
        nothing; those rely on proxy and client keepalives.
        """

        _drain_timer: Any = None
        _drain_clock: Optional[_StallClock] = None

        def connection_made(self, transport: Any) -> None:
            super().connection_made(transport)
            if _drain_state(transport) is not None:
                self._drain_clock = _StallClock()
                self._schedule_drain_check()

        def connection_lost(self, exc: Optional[Exception]) -> None:
            if self._drain_timer is not None:
                self._drain_timer.cancel()
                self._drain_timer = None
            super().connection_lost(exc)

        def _schedule_drain_check(self) -> None:
            self._drain_timer = asyncio.get_running_loop().call_later(
                WS_WRITE_STALL_ABORT_S / 2, self._check_drain)

        def _check_drain(self) -> None:
            self._drain_timer = None
            state = _drain_state(self.transport)
            if state is None or self._drain_clock is None:  # the socket went away under us
                return
            outstanding, acked = state
            if self._drain_clock.confirmed(outstanding, acked, asyncio.get_running_loop().time()):
                _log.warning("ws peer %s acknowledged nothing for %.0fs (%d bytes outstanding): resetting the connection",
                             getattr(self, "client", None), WS_WRITE_STALL_ABORT_S, outstanding)
                _zero_linger(self.transport.get_extra_info("socket"))
                self.transport.abort()
                return
            self._schedule_drain_check()

    return DrainGuardProtocol


def _large_message(message: Mapping[str, Any]) -> tuple[Any, bytes] | None:
    """``(opcode, payload)`` of a data message worth compressing off the loop."""
    from websockets.frames import Opcode
    binary = message.get("bytes")
    data = message.get(WS_UTF8_TEXT) if binary is None else binary
    if data is None or len(data) < WS_DEFLATE_OFFLOAD_BYTES:
        return None
    return (Opcode.TEXT if binary is None else Opcode.BINARY), data


def _make_listener_send_protocol(base: type) -> type:
    """*base* (a sansio transport) that accepts ``WS_UTF8_TEXT`` messages (on the wire an ordinary text
    frame) and compresses large messages in a worker.

    The compressor's window spans messages, so its input order must be the wire order and a message it
    has taken must reach the peer, or no later one decodes. ``_send_order`` keeps the first; for the
    second, a cancelled sender leaves its compressing message to finish. Control frames are never
    compressed: pings and pongs go out meanwhile."""
    from uvicorn.protocols.utils import ClientDisconnected
    from websockets.frames import Frame
    from websockets.protocol import State

    class ListenerSendProtocol(base):  # type: ignore[valid-type]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self._send_order = asyncio.Lock()

        def handle_connect(self, event: Any) -> None:
            super().handle_connect(event)
            if self.response.status_code == 101:
                self.scope["extensions"][WS_UTF8_TEXT] = {}

        async def send(self, message: Any) -> None:
            if not self.conn.extensions:  # nothing compresses: each message is written in one step
                await self._send_now(message)
                return
            text = message.get("text") if message["type"] == "websocket.send" and message.get("bytes") is None else None
            # The limit is in UTF-8 bytes, up to four per character unless the text is ASCII. Text encoded to
            # measure it is sent as those bytes, whichever side of the limit it falls.
            if text is not None and len(text) * (1 if text.isascii() else 4) >= WS_DEFLATE_OFFLOAD_BYTES:
                message = {"type": "websocket.send", WS_UTF8_TEXT: text.encode()}
            large = _large_message(message)
            if large is None:
                async with self._send_order:
                    await self._send_now(message)
                return
            await self._send_order.acquire()
            try:
                await self.writable.wait()
                writing = self.loop.create_task(self._send_compressed(*large))
            except BaseException:
                self._send_order.release()
                raise
            writing.add_done_callback(lambda _done: self._send_order.release())
            await asyncio.shield(writing)

        def _require_open(self) -> None:
            # Not uvicorn's own ``disconnected`` flag: 0.50 to 0.52 have this transport without it.
            if self.transport.is_closing() or self.conn.state is not State.OPEN:
                raise ClientDisconnected()

        async def _send_compressed(self, opcode: Any, data: bytes) -> None:
            self._require_open()
            wire = await self.loop.run_in_executor(
                _deflate_pool, lambda: Frame(opcode, data).serialize(mask=False, extensions=self.conn.extensions))
            self._require_open()  # it can close while we compress
            self.transport.write(wire)

        async def _send_now(self, message: Any) -> None:
            data = message.get(WS_UTF8_TEXT)
            if data is None:
                await super().send(message)
                return
            await self.writable.wait()
            self._require_open()
            self.conn.send_text(data)
            self.transport.write(b"".join(self.conn.data_to_send()))

    return ListenerSendProtocol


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
        sansio = _sansio_strike_base()  # None: not the transport whose ``send`` this extends
        extended = _make_listener_send_protocol(chosen) if sansio and issubclass(chosen, sansio) else chosen
        guarded = _DRAIN_GUARDED[chosen] = _make_drain_guard_protocol(extended)
    return guarded
