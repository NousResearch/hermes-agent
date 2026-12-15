"""The keepalive strike policy for non-loopback WebSocket listeners, pinned on the REAL transport.

Measured (#165247): a client whose process the OS suspends answers no pong, and uvicorn's sansio
keepalive fails it at exactly ``ws_ping_interval + ws_ping_timeout``, so the 20/20 default is the
40 s churn grid laptop connections show. One missed cycle is inconclusive for a backgrounded
renderer (the kernel keeps ACKing; a waking client pongs within milliseconds), so
``hermes_cli.web_server_keepalive.strike_keepalive_protocol`` requires TWO consecutive missed pongs
before the transport's own failure path, and only when that whole budget still fits under the
~100 s proxy idle cap the non-loopback bind sits behind.

Every scenario is driven through real uvicorn + real ``handle_ws``. The server's ``ws closed``
line is time-stamped as it is logged, so a test measures WHEN the transport failed the socket.
"""

import base64
import contextlib
import logging
import os
import socket
import threading
import time

import pytest
import uvicorn
from fastapi import FastAPI, WebSocket

from hermes_cli.web_server_keepalive import (
    _sansio_strike_base,
    strike_keepalive_protocol,
    ws_ping_strikes,
)
from tests.waiting import wait_until
from tui_gateway import server as gateway_server
from tui_gateway.ws import handle_ws

#: Wide enough that every wall-clock bound and tolerance stays >= 2 s under busy-runner jitter,
#: and that one-strike (I + T = 5 s) and two-strike (I + 2*T = 8 s) sit 3 s apart while the
#: whole file still finishes in under a minute.
PING_INTERVAL_S = 2.0
PING_TIMEOUT_S = 3.0


class _CloseLines(logging.Handler):
    """The ``ws closed`` lines the served gateway logged, each with the monotonic time it was
    logged (append-only, safe to poll)."""

    def __init__(self):
        super().__init__(level=logging.INFO)
        self.lines: list[tuple[float, str]] = []

    def emit(self, record):
        message = record.getMessage()
        if message.startswith("ws closed "):
            self.lines.append((time.monotonic(), message))


@contextlib.contextmanager
def served_gateway(ws: "type | str" = "auto", ping=(PING_INTERVAL_S, PING_TIMEOUT_S)):
    """Real uvicorn on a loopback port serving the real ``handle_ws`` with an explicit transport.

    Unlike the production listeners this fixture passes ``ws=`` directly: the strike protocol is
    what is under test, and pinning it here keeps the cadence policy (``ws_ping_strikes``) a
    separate, unit-tested decision.
    """
    handler = _CloseLines()
    logger = logging.getLogger("tui_gateway.ws")
    previous_level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    app = FastAPI()

    async def endpoint(ws: WebSocket):
        await handle_ws(ws)

    app.add_api_websocket_route("/api/ws", endpoint)
    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    uvicorn_server = uvicorn.Server(uvicorn.Config(
        app, log_level="error", lifespan="off", ws=ws,
        ws_ping_interval=ping[0], ws_ping_timeout=ping[1], timeout_graceful_shutdown=3))
    thread = threading.Thread(target=uvicorn_server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    try:
        wait_until(lambda: uvicorn_server.started, what="uvicorn to serve the gateway route", timeout=15)
        # Warm it: the first connection of a fresh process pays boot costs that skew cadence.
        warm, _ = _upgraded_raw_socket(sock.getsockname()[1])
        warm.close()
        wait_until(lambda: len(handler.lines) >= 1, what="the warm connection's teardown", timeout=10)
        handler.lines.clear()
        yield uvicorn_server, sock.getsockname()[1], handler.lines
    finally:
        uvicorn_server.should_exit = True
        thread.join(timeout=10)
        sock.close()
        logger.removeHandler(handler)
        logger.setLevel(previous_level)
        gateway_server._sessions.clear()
        gateway_server._live_transports.clear()
        assert not thread.is_alive(), "the served gateway kept running after should_exit"


def _send_upgrade(port) -> socket.socket:
    client = socket.create_connection(("127.0.0.1", port))
    key = base64.b64encode(os.urandom(16)).decode()
    client.sendall(
        f"GET /api/ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
    return client


def _read_upgrade(client: socket.socket) -> tuple[socket.socket, bytes]:
    """Read the 101 response up to its blank line; return the socket and every byte read past it.

    Those bytes are frames: on a loaded host the ``gateway.ready`` frame (and even the first ping)
    is already queued behind the response when the first read runs, so dropping them would leave
    the frame parser mid-frame.
    """
    client.settimeout(10)
    received = b""
    while b"\r\n\r\n" not in received:
        chunk = client.recv(4096)
        assert chunk, f"the server closed the socket during the upgrade: {received!r}"
        received += chunk
    head, _, frames = received.partition(b"\r\n\r\n")
    assert b" 101 " in head.split(b"\r\n", 1)[0], f"the upgrade did not complete: {head!r}"
    return client, frames


def _upgraded_raw_socket(port) -> tuple[socket.socket, bytes]:
    """Complete the WebSocket upgrade by hand; no pong goes back unless a scripted client sends it."""
    return _read_upgrade(_send_upgrade(port))


def _masked_pong(payload: bytes) -> bytes:
    mask = b"\x01\x02\x03\x04"
    masked = bytes(b ^ mask[i % 4] for i, b in enumerate(payload))
    return bytes([0x8A, 0x80 | len(payload)]) + mask + masked


class _ScriptedWsClient:
    """Reads the server's frames and answers its keepalive pings per script.

    ``answer`` is consulted once per received PING with that ping's zero-based index; True
    returns the required pong, False silently drops it: the frame-level shape of a renderer
    the OS froze (the kernel still ACKs; the protocol stack answers nothing).
    """

    def __init__(self, sock: socket.socket, frames: bytes = b""):
        self.sock = sock
        self.buf = frames
        self.ping_times: list[float] = []
        self.text_frames: list[bytes] = []
        self.t0 = time.monotonic()
        self.died_at: float | None = None
        self._dropped = 0

    def pump(self, until: float) -> None:
        """Pump frames until wall time *until* (monotonic) or the wire ends."""
        self.sock.settimeout(0.1)
        if self.died_at is None:
            self._drain()  # frames that arrived with the upgrade reply are answered before any wait
        while time.monotonic() < until and self.died_at is None:
            try:
                data = self.sock.recv(4096)
            except TimeoutError:
                continue
            except OSError:
                data = b""
            if not data:
                self.died_at = time.monotonic() - self.t0
                return
            self.buf += data
            self._drain()

    def _drain(self) -> None:
        while len(self.buf) >= 2:
            op = self.buf[0] & 0x0F
            length = self.buf[1] & 0x7F
            offset = 2
            if length == 126:
                length = int.from_bytes(self.buf[offset:offset + 2], "big")
                offset += 2
            elif length == 127:
                length = int.from_bytes(self.buf[offset:offset + 8], "big")
                offset += 8
            if len(self.buf) < offset + length:
                return
            payload = self.buf[offset:offset + length]
            self.buf = self.buf[offset + length:]
            if op == 0x9:  # PING
                self.ping_times.append(time.monotonic() - self.t0)
                if self.answer(len(self.ping_times) - 1, payload):
                    self.sock.sendall(_masked_pong(payload))
                else:
                    self._dropped += 1
            elif op == 0x1:
                self.text_frames.append(payload)
            elif op == 0x8:  # the transport failed us: a Close reached the wire
                self.died_at = time.monotonic() - self.t0
                return

    def answer(self, ping_index: int, payload: bytes) -> bool:
        raise NotImplementedError


class _AlwaysAnswers(_ScriptedWsClient):
    def answer(self, ping_index, payload):
        return True


class _NeverAnswers(_ScriptedWsClient):
    def answer(self, ping_index, payload):
        return False


class _DropsFirstThenAnswers(_ScriptedWsClient):
    """Misses ping #0 (the strike), answers every ping after: a waking client."""

    def answer(self, ping_index, payload):
        return ping_index >= 1


class _MissesFirstAnswersSecondThenMisses(_ScriptedWsClient):
    """Misses ping #0 (strike 1), answers ping #1 (resets streak), then misses pings #2 and #3."""

    def answer(self, ping_index, payload):
        return ping_index == 1


def _budget(strikes: int) -> float:
    return PING_INTERVAL_S + strikes * PING_TIMEOUT_S


def _pump_until_logged(client: _ScriptedWsClient, lines, *, timeout: float, what: str) -> float:
    """Keep the scripted client answering (or dropping) pings until the server logs the socket's
    teardown; returns the socket's life in seconds, measured from the client's upgrade."""
    deadline = time.monotonic() + timeout
    while not lines and time.monotonic() < deadline:
        client.pump(until=min(deadline, time.monotonic() + 0.1))
        if client.died_at is not None:  # the wire ended: give the server's log line a moment
            wait_until(lambda: bool(lines), what=what, timeout=3)
    assert lines, f"timed out waiting for {what}"
    return lines[0][0] - client.t0


def _require_strike_transport():
    if _sansio_strike_base() is None:
        pytest.skip("this uvicorn's auto transport has no sansio keepalive to extend")
    protocol = strike_keepalive_protocol((PING_INTERVAL_S, PING_TIMEOUT_S))
    assert protocol != "auto", (
        f"a {PING_INTERVAL_S}/{PING_TIMEOUT_S} cadence fits the cap and must get the strike transport")
    return protocol


def test_one_missed_pong_is_not_evidence_the_client_is_gone():
    """The kill must NOT fire on the first miss: a suspended renderer pongs the moment it wakes.

    Single-strike, this client was killed at ``interval + timeout``. The strike protocol re-pings
    and the answering client lives, long past BOTH the old kill point and a second miss's budget,
    and the server keeps its chain alive well past ``interval + 2*timeout``.
    """
    protocol = _require_strike_transport()
    with served_gateway(ws=protocol) as (_uvicorn, port, lines):
        client = _DropsFirstThenAnswers(*_upgraded_raw_socket(port))
        try:
            client.pump(until=client.t0 + _budget(2) + 2.5)  # >= 2 s past the two-strike kill point
            assert not lines, f"the strike policy killed a recovering client: {lines[0][1]}"
            assert client.died_at is None, f"the socket ended at {client.died_at:.2f}s"
            assert len(client.ping_times) >= 3, f"the ping chain broke after the miss: {client.ping_times}"
            assert client._dropped == 1
        finally:
            client.sock.close()


def test_single_strike_transport_kills_a_waking_client_at_interval_plus_timeout():
    """The baseline the policy changes: uvicorn's own ``ws="auto"`` fails the same waking client
    after its FIRST missed pong, at ``interval + timeout``."""
    with served_gateway(ws="auto") as (_uvicorn, port, lines):
        client = _DropsFirstThenAnswers(*_upgraded_raw_socket(port))
        try:
            life = _pump_until_logged(client, lines, what="the single-strike teardown line",
                                      timeout=_budget(1) + 5.0)
            assert len(client.ping_times) == 1 and client._dropped == 1, client.ping_times
            assert life < _budget(2), f"single-strike transport kept the socket {life:.2f}s"
        finally:
            client.sock.close()


def test_two_consecutive_misses_kill_at_interval_plus_two_timeouts():
    """A client that answers nothing dies (the policy delays the verdict, never waives it) at
    ``interval + 2*timeout``: the default 20/20 cadence's 60 s."""
    protocol = _require_strike_transport()
    with served_gateway(ws=protocol) as (_uvicorn, port, lines):
        client = _NeverAnswers(*_upgraded_raw_socket(port))
        try:
            life = _pump_until_logged(client, lines, what="the second strike's teardown line",
                                      timeout=_budget(2) + 5.0)
            assert client._dropped == 2 and len(client.ping_times) == 2, client.ping_times
            assert life >= _budget(2) - 2.0, (
                f"killed at {life:.2f}s, before the two-strike budget: a single miss was treated as evidence")
            assert life <= _budget(2) + 3.0, f"kept a fully dead peer for {life:.2f}s"
        finally:
            client.sock.close()


def test_a_miss_reset_by_a_pong_does_not_count_toward_the_second_strike():
    """miss(strike 1) -> pong(reset) -> miss(strike 1) -> miss(strike 2) kills only after ping #3's
    timeout, proving handle_pong clears _missed_pongs back to zero."""
    protocol = _require_strike_transport()
    with served_gateway(ws=protocol) as (_uvicorn, port, lines):
        client = _MissesFirstAnswersSecondThenMisses(*_upgraded_raw_socket(port))
        try:
            # I + T (miss #0, immediate re-ping #1 answered) + I + 2*T (miss #2, miss #3) = 2*I + 3*T
            expected = 2 * PING_INTERVAL_S + 3 * PING_TIMEOUT_S
            life = _pump_until_logged(client, lines, what="the post-reset second consecutive miss's teardown",
                                      timeout=expected + 5.0)
            assert client._dropped == 3 and len(client.ping_times) == 4, client.ping_times
            assert expected - 2.0 <= life <= expected + 3.0, (
                f"kill at {life:.2f}s sits outside the post-reset consecutive-strike budget ({expected:.2f}s)")
        finally:
            client.sock.close()


def test_single_cycle_cadences_keep_the_transports_own_arithmetic():
    """The cap rule: a cadence whose second strike would land past the ~100 s proxy idle cap
    gets no strike protocol at all: half-open detection still has to beat the proxy, and the
    SSH-tunnel 60/600 watchdog budget (detect inside the 900 s idle grace) stays intact."""
    assert ws_ping_strikes(20.0, 20.0) == 2          # production default: kill at 60 s, under the cap
    assert ws_ping_strikes(10.0, 10.0) == 2
    assert ws_ping_strikes(60.0, 20.0) == 2          # exactly 100 s: still fits
    assert ws_ping_strikes(60.0, 40.0) == 1          # the documented remote value: ONE 100 s cycle
    assert ws_ping_strikes(60.0, 600.0) == 1         # SSH-tunnel path: its 660 s detection owns the budget
    assert ws_ping_strikes(None, None) == 1          # loopback / opted out: no pings at all
    assert strike_keepalive_protocol((None, None)) == "auto"
    assert strike_keepalive_protocol((60.0, 600.0)) == "auto"
    extended = strike_keepalive_protocol((20.0, 20.0))
    assert strike_keepalive_protocol((20.0, 20.0)) is extended  # one class per strike count
    base = _sansio_strike_base()
    if base is None:  # an older uvicorn has no sansio keepalive to extend
        assert extended == "auto"  # the fallback test below pins WHY, and that detection survives
    else:
        assert issubclass(extended, base)


def test_the_strike_class_extends_the_transport_uvicorn_actually_runs():
    """The policy is an override of the sansio keepalive hooks, so it is only sound while
    ``ws="auto"`` resolves to that same class. Subclassing anything else would swap the
    listener's transport rather than tune it."""
    from uvicorn.protocols.websockets.auto import AutoWebSocketsProtocol

    protocol = strike_keepalive_protocol((20.0, 20.0))
    if protocol == "auto":
        pytest.skip("this uvicorn's auto transport has no sansio keepalive to extend; "
                    "the fallback test below pins that verdict")
    assert AutoWebSocketsProtocol in protocol.__mro__


def test_a_transport_without_sansio_keepalive_keeps_its_own_ping_verdict(caplog):
    """The ``uvicorn>=0.31`` dependency floor predates the sansio keepalive. On such a uvicorn
    ``ws="auto"`` resolves to the LEGACY ``websockets_impl.WebSocketProtocol`` (whose own ping does
    the killing) and the sansio class carries no keepalive at all, so subclassing the sansio class
    would silently turn half-open detection OFF. Both shapes of that uvicorn must fall back to
    ``"auto"``.

    Each arm runs on a cold protocol cache: the class cache is the process's answer to "what does
    this uvicorn give us", so a warm entry would return the verdict of an earlier arm. And the
    fallback must SAY SO: one WARNING naming the uvicorn version, not a silent downgrade.
    """
    import uvicorn.protocols.websockets.auto as auto_mod
    from hermes_cli import web_server_keepalive as keepalive
    from uvicorn.protocols.websockets.websockets_impl import WebSocketProtocol as _Legacy

    class _SansioPreKeepalive:  # what the sansio class looked like before its ping existed
        pass

    # Arm 1: auto resolves to the legacy transport (uvicorn before the sansio switch).
    with _cold_strike_cache(keepalive), _fresh_fallback_warning(keepalive), \
            caplog.at_level(logging.WARNING, logger="hermes_cli.web_server_keepalive"):
        with _swapped(auto_mod, "AutoWebSocketsProtocol", _Legacy):
            assert strike_keepalive_protocol((20.0, 20.0)) == "auto"
        # Arm 2: auto IS sansio, but that sansio has no keepalive hooks to override (the floor).
        with _swapped(auto_mod, "AutoWebSocketsProtocol", _SansioPreKeepalive):
            assert strike_keepalive_protocol((20.0, 20.0)) == "auto"
        # Warn-once: one static verdict per uvicorn install, not one per listener build.
        warnings = [r for r in caplog.records
                    if r.levelno == logging.WARNING and "no sansio keepalive" in r.getMessage()]
        assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
        assert uvicorn.__version__ in warnings[0].getMessage()


@contextlib.contextmanager
def _cold_strike_cache(keepalive_module):
    """Empty the per-process strike-class cache for the duration of the block."""
    with _swapped(keepalive_module, "_STRIKE_PROTOCOLS", {}):
        yield


@contextlib.contextmanager
def _fresh_fallback_warning(keepalive_module):
    """Clear the warn-once latch so this arm sees the warning a cold process would emit."""
    with _swapped(keepalive_module, "_no_base_fallback_logged", False):
        yield


@contextlib.contextmanager
def _swapped(module, name, value):
    original = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, original)


def test_strike_policy_does_not_disturb_a_healthy_client():
    """A live client that always pongs rides the normal chain for many cycles: the policy must
    not kill, not stutter the cadence, and not change anything for everyone who never misses."""
    protocol = _require_strike_transport()
    with served_gateway(ws=protocol) as (_uvicorn, port, lines):
        client = _AlwaysAnswers(*_upgraded_raw_socket(port))
        try:
            window = _budget(2) + 2.0  # 10 s at 2/3 cadence: past the two-strike kill point
            client.pump(until=client.t0 + window)
            assert not lines, f"a healthy pinging client was closed: {lines[0][1]}"
            assert client.died_at is None, f"the healthy socket ended at {client.died_at:.2f}s"
            # interval - rtt chaining: 10 s at 2.0 s interval should carry 4-5 pings, never a burst.
            assert 3 <= len(client.ping_times) <= int(window / PING_INTERVAL_S) + 2, client.ping_times
            gaps = [b - a for a, b in zip(client.ping_times, client.ping_times[1:])]
            assert all(g < PING_INTERVAL_S + 2.5 for g in gaps), f"cadence stuttered: {gaps}"
        finally:
            client.sock.close()


def _queued_opcodes(sock: socket.socket) -> list[int]:
    """Opcodes of the complete frames queued behind the 101 response, read with MSG_PEEK."""
    _, _, frames = sock.recv(1 << 20, socket.MSG_PEEK).partition(b"\r\n\r\n")
    opcodes = []
    while len(frames) >= 2:
        length, offset = frames[1] & 0x7F, 2
        if length > 125:
            width = 2 if length == 126 else 8
            length, offset = int.from_bytes(frames[2:2 + width], "big"), 2 + width
        if len(frames) < offset + length:
            break
        opcodes.append(frames[0] & 0x0F)
        frames = frames[offset + length:]
    return opcodes


def test_frames_queued_behind_the_upgrade_response_keep_the_client_in_frame_sync():
    """On a loaded runner the 101 response, the ``gateway.ready`` frame and the first ping arrive in
    ONE read. Every byte past the response is a frame the scripted client must parse, and answer
    before it waits for more: dropping them left it mid-frame, so a payload byte read as a Close
    ended a healthy socket at 0.00 s and a bogus length swallowed every later ping (the strike
    tests' teardown waits then timed out). The first read is held until the ping is queued, so
    this worst case runs every time.
    """
    with served_gateway() as (_uvicorn, port, lines):
        raw = _send_upgrade(port)
        wait_until(lambda: 0x9 in _queued_opcodes(raw), what="the first ping queued behind the 101", timeout=10)
        client = _AlwaysAnswers(*_read_upgrade(raw))
        try:
            client.pump(until=client.t0 + PING_TIMEOUT_S + 2.0)  # past the buffered ping's pong deadline
            assert client.text_frames and b'"gateway.ready"' in client.text_frames[0], client.text_frames[:1]
            assert client.ping_times, "the ping queued with the upgrade reply was never parsed"
            assert client.died_at is None, f"the socket ended at {client.died_at:.2f}s"
            assert not lines, f"the healthy socket was closed: {lines[0][1]}"
        finally:
            client.sock.close()
