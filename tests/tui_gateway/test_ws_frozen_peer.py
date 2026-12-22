"""A client that stops reading (a suspended ``hermes`` CLI) must not hold its gateway socket forever.

Measured live: a SIGSTOPped CLI kept ``127.0.0.1:9120`` ESTABLISHED for 17 h with ~2.6 MB unsent.
The app's 30 s send deadline fired and asked for a close, but uvicorn's ``send`` waits for the
write buffer to drain before writing a close frame, and ``transport.close()`` waits for the same
flush, so nothing ever ended the connection or ran ``handle_ws``'s teardown. Loopback listeners
send no protocol ping, and the frozen process's kernel keeps ACKing, so nothing else notices.

Driven through the production listener builder (real uvicorn, real ``handle_ws``) with raw
sockets: the frozen client completes the upgrade and never reads again (a second one is sent too
little for writing to ever pause, then nothing more). The healthy one reads
slowly through one reply far larger than every buffer (writing stays paused for many guard
windows while it drains), then idles well past the guard and still gets its ``gateway.ping``
answered. A third reads so slowly that only the kernel's send queue moves; it stays connected.
"""

import asyncio
import base64
import contextlib
import gc
import os
import json
import logging
import os
import socket
import threading
import time

import pytest
from fastapi import FastAPI, WebSocket

from hermes_cli import web_server_keepalive
from hermes_cli.web_server_lifecycle import build_listener_server
from tests.waiting import wait_until
from tui_gateway import server as gateway_server
from tui_gateway import ws as ws_mod
from tui_gateway.ws import handle_ws

STALL_ABORT_S = 2.0
STREAM_BYTES = 8 * 1024 * 1024
FRAME_PAYLOAD = "x" * 65536
BIG_REPLY_BYTES = 12 * 1024 * 1024
QUIET_BYTES = 400 * 1024  # a backlog the kernel absorbs: writing never pauses
READ_CHUNK, READ_PACE_S = 128 * 1024, 0.1  # ~1.3 MB/s: the big reply takes several guard windows
CRAWL_CHUNK, CRAWL_PACE_S = 64 * 1024, 0.5  # ~128 KB/s: for several guard windows only the kernel queue moves


class _Lines(logging.Handler):
    def __init__(self):
        super().__init__(level=logging.INFO)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _upgrade(port: int) -> socket.socket:
    client = socket.socket()
    client.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536)
    client.connect(("127.0.0.1", port))
    key = base64.b64encode(os.urandom(16)).decode()
    client.sendall(
        f"GET /api/ws HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
        f"Sec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
    client.settimeout(10)
    head = b""
    while b"\r\n\r\n" not in head:
        chunk = client.recv(1)
        assert chunk, "the server closed the socket during the upgrade"
        head += chunk
    assert b" 101 " in head.split(b"\r\n", 1)[0], head
    return client


def _masked_text(text: str) -> bytes:
    data, mask = text.encode(), b"\x01\x02\x03\x04"
    assert len(data) < 126
    return bytes([0x81, 0x80 | len(data)]) + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data))


class _Reader(threading.Thread):
    """Reads every frame a healthy client is sent, as fast as it arrives."""

    def __init__(self, sock: socket.socket, *, chunk: int = 1 << 20, pace_s: float = 0.0,
                 delayed_acks: bool = False):
        super().__init__(daemon=True)
        self.sock, self.buf, self.texts, self.received, self.eof = sock, b"", [], 0, False
        self.chunk, self.pace_s, self.delayed_acks = chunk, pace_s, delayed_acks
        self.noise_frames, self.close_frames, self.reset = 0, [], False

    def run(self):
        self.sock.settimeout(0.2)
        while not self.eof:
            try:
                if self.delayed_acks:  # the kernel re-enters quick-ACK mode on its own: re-arm per read
                    self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_QUICKACK, 0)
                data = self.sock.recv(self.chunk)
                if self.pace_s:
                    time.sleep(self.pace_s)  # health: allow HX013 -- a slow reader's pace is the behaviour under test
            except TimeoutError:
                continue
            except ConnectionResetError:
                self.reset, data = True, b""
            except OSError:
                data = b""
            if not data:
                self.eof = True
                return
            self.received += len(data)
            self.buf += data
            while len(self.buf) >= 2:
                length, offset = self.buf[1] & 0x7F, 2
                if length == 126:
                    length, offset = int.from_bytes(self.buf[2:4], "big"), 4
                elif length == 127:
                    length, offset = int.from_bytes(self.buf[2:10], "big"), 10
                if len(self.buf) < offset + length:
                    break
                opcode = self.buf[0] & 0x0F
                if opcode == 0x1 and length >= len(FRAME_PAYLOAD):  # one ``_stream`` frame
                    self.noise_frames += 1
                elif opcode == 0x1 and length < 4096:
                    self.texts.append(self.buf[offset:offset + length].decode())
                elif opcode == 0x8:
                    self.close_frames.append(self.buf[offset:offset + length])
                self.buf = self.buf[offset + length:]


@contextlib.contextmanager
def _serving(monkeypatch, *, stall_abort_s: float, ws_ping=None):
    # raising=False: the unfixed tree has no guard constant, and must still reach the assertions.
    monkeypatch.setattr(web_server_keepalive, "WS_WRITE_STALL_ABORT_S", stall_abort_s, raising=False)
    monkeypatch.setattr(ws_mod, "_WS_SEND_DEADLINE_S", 1.0)
    monkeypatch.setattr(ws_mod, "_WS_WRITE_TIMEOUT_S", 0.5)
    lines = _Lines()
    logger = logging.getLogger("tui_gateway.ws")
    previous = logger.level
    logger.addHandler(lines)
    logger.setLevel(logging.INFO)

    app = FastAPI()

    async def endpoint(ws: WebSocket):
        await handle_ws(ws)

    app.add_api_websocket_route("/api/ws", endpoint)

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    _config, server = build_listener_server(app, "127.0.0.1", sock.getsockname()[1], auth_required=False,
                                           ws_ping=ws_ping, lifespan="off")
    thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
    thread.start()
    clients: list[socket.socket] = []
    try:
        wait_until(lambda: server.started, what="the listener to serve", timeout=15)
        yield sock.getsockname()[1], lines.lines, clients
    finally:
        for client in clients:  # a still-frozen client on the unfixed tree: let the server go
            client.close()
        server.should_exit = True
        thread.join(timeout=15)
        sock.close()
        logger.removeHandler(lines)
        logger.setLevel(previous)
        gateway_server._sessions.clear()
        gateway_server._live_transports.clear()


@pytest.fixture
def listener(monkeypatch):
    with _serving(monkeypatch, stall_abort_s=STALL_ABORT_S) as served:
        yield served


def _transport_for(port: int):
    peer = f"127.0.0.1:{port}"
    with gateway_server._live_transports_lock:
        return next((t for t in gateway_server._live_transports if getattr(t, "_peer", None) == peer), None)


def _server_side_backlog(server_port: int, client_port: int):
    """The listener's kernel socket for this client as ``(tcp state, send-queue bytes)``, or
    ``None`` once the kernel dropped it (what a reset does at once; a graceful close behind an
    unread backlog leaves it in FIN-WAIT-1 for as long as the peer stays frozen)."""
    with open("/proc/net/tcp", encoding="ascii") as table:
        for row in table.readlines()[1:]:
            fields = row.split()
            local, remote = fields[1].split(":"), fields[2].split(":")
            if int(local[1], 16) == server_port and int(remote[1], 16) == client_port:
                return fields[3], int(fields[4].split(":")[0], 16)
    return None


def _stream(transport, limit: int) -> int:
    """Push frames the way a pool worker does until *limit* bytes or the transport gives up; the
    number of frames written."""
    sent = frames = 0
    while sent < limit and transport.write({"jsonrpc": "2.0", "method": "event",
                                            "params": {"type": "probe.noise", "payload": FRAME_PAYLOAD}}):
        sent += len(FRAME_PAYLOAD)
        frames += 1
    return frames


@pytest.mark.platforms("linux")  # the guard reads the kernel send queue (SIOCOUTQ): Linux only
def test_a_frozen_client_is_disconnected_and_an_idle_healthy_one_is_kept(listener):
    port, lines, clients = listener
    frozen, quiet, healthy, crawling = _upgrade(port), _upgrade(port), _upgrade(port), _upgrade(port)
    clients += [frozen, quiet, healthy, crawling]
    reader = _Reader(healthy, chunk=READ_CHUNK, pace_s=READ_PACE_S)
    crawler = _Reader(crawling, chunk=CRAWL_CHUNK, pace_s=CRAWL_PACE_S)
    reader.start()
    crawler.start()
    frozen_peer, healthy_peer = (f"127.0.0.1:{c.getsockname()[1]}" for c in (frozen, healthy))
    frozen_t = wait_until(lambda: _transport_for(frozen.getsockname()[1]), what="the frozen peer's transport")
    quiet_t = wait_until(lambda: _transport_for(quiet.getsockname()[1]), what="the quiet frozen peer's transport")
    healthy_t = wait_until(lambda: _transport_for(healthy.getsockname()[1]), what="the healthy peer's transport")
    crawling_t = wait_until(lambda: _transport_for(crawling.getsockname()[1]), what="the crawling peer's transport")

    big_reply = {"jsonrpc": "2.0", "method": "event", "params": {"type": "probe.noise", "payload": "y" * BIG_REPLY_BYTES}}
    writers = [threading.Thread(target=_stream, args=(frozen_t, STREAM_BYTES), daemon=True),
               # Output that stops before writing ever pauses: only the kernel holds the backlog.
               threading.Thread(target=_stream, args=(quiet_t, QUIET_BYTES), daemon=True),
               threading.Thread(target=healthy_t.write, args=(big_reply,), daemon=True),
               threading.Thread(target=crawling_t.write, args=(big_reply,), daemon=True)]
    for writer in writers:
        writer.start()

    # The frozen peer read nothing after the upgrade: its connection ends and handle_ws tears down.
    wait_until(lambda: any(line.startswith(f"ws closed peer={frozen_peer} ") for line in lines),
               what="the frozen peer's socket to be torn down", timeout=30)
    quiet_peer = f"127.0.0.1:{quiet.getsockname()[1]}"
    wait_until(lambda: any(line.startswith(f"ws closed peer={quiet_peer} ") for line in lines),
               what="the quiet frozen peer's socket to be torn down", timeout=30)
    # ...and the connection was reset, not left to the kernel to flush the unread megabytes: a
    # client that wakes up sees the reset (and reconnects) instead of a stale backlog.
    frozen.settimeout(10)
    with pytest.raises(ConnectionResetError):
        while frozen.recv(1 << 20):
            pass

    # The healthy peer read the big reply at its own pace, then sat idle well past the guard.
    wait_until(lambda: reader.received >= BIG_REPLY_BYTES, what="the slow healthy peer to read its reply",
               timeout=60)
    time.sleep(STALL_ABORT_S * 2)  # health: allow HX013 -- idling past the guard is the behaviour under test
    healthy.sendall(_masked_text(json.dumps({"jsonrpc": "2.0", "id": 7, "method": "gateway.ping"})))
    wait_until(lambda: any('"id":7' in t.replace(" ", "") for t in reader.texts),
               what="the idle healthy peer's ping reply", timeout=10)
    assert not reader.eof
    assert not any(line.startswith(f"ws closed peer={healthy_peer} ") for line in lines)
    # A reader too slow to ever let the server hand the kernel more (it only drains the kernel's
    # queue, many guard windows long by now) is still reading, so it is still connected.
    assert crawler.received > 0 and not crawler.eof
    assert not any(line.startswith(f"ws closed peer=127.0.0.1:{crawling.getsockname()[1]} ") for line in lines)


@pytest.mark.platforms("linux")  # the guard reads the kernel send queue (SIOCOUTQ): Linux only
def test_a_frozen_lan_client_failed_by_the_keepalive_is_reset_not_left_in_fin_wait(monkeypatch):
    """A LAN bind pings, and the missed pongs close the connection gracefully long before the drain
    guard's own window: the transport's buffer is flushed, so asyncio closes the socket and the
    kernel keeps the unread backlog as a FIN-WAIT-1 orphan for as long as the client stays frozen
    (a reviewer probe measured 333,170 bytes still queued at 96 s). The guard keeps sampling that
    socket on its own clock, so the stall it then confirms resets it."""
    # Pongs fail at ~1.5 s, before the guard can confirm a stall (2 s window, first sample at 1 s).
    with _serving(monkeypatch, stall_abort_s=STALL_ABORT_S, ws_ping=(0.5, 0.5)) as (port, lines, clients):
        frozen = _upgrade(port)
        clients.append(frozen)
        client_port = frozen.getsockname()[1]
        frozen_t = wait_until(lambda: _transport_for(client_port), what="the frozen LAN peer's transport")
        _stream(frozen_t, QUIET_BYTES)  # fits the kernel: the transport's own buffer empties

        wait_until(lambda: any(line.startswith(f"ws closed peer=127.0.0.1:{client_port} ") for line in lines),
                   what="the keepalive to fail the frozen LAN peer", timeout=30)
        # The client never read: a graceful close would leave the backlog in the listener's
        # kernel socket. A reset drops that socket outright.
        wait_until(lambda: _server_side_backlog(port, client_port) is None,
                   what="the listener's kernel socket to be reset, not left holding the backlog", timeout=10)
        frozen.settimeout(10)
        with pytest.raises(ConnectionResetError):
            while frozen.recv(1 << 20):
                pass


def _close_right_after_the_first_sample(monkeypatch):
    """Close each connection gracefully (``transport.close()``: the path uvicorn's shutdown, close
    timer and app return take) on the loop right after the guard's first periodic sample, the
    moment a reading peer's ACK count cannot have moved yet."""
    samples: dict[int, int] = {}
    real = web_server_keepalive._drain_state

    def sampled(transport):
        state = real(transport)
        samples[id(transport)] = samples.get(id(transport), 0) + 1
        if samples[id(transport)] == 2:  # connection_made's probe, then the first periodic sample
            asyncio.get_running_loop().call_soon(transport.close)
        return state

    monkeypatch.setattr(web_server_keepalive, "_drain_state", sampled)


@pytest.mark.platforms("linux")  # the guard reads the kernel send queue (SIOCOUTQ): Linux only
def test_a_reading_peer_closed_mid_backlog_gets_every_byte_and_a_fin(monkeypatch):
    """A slow but healthy reader with output still queued, closed gracefully right after a sample:
    no stall was ever confirmed, so it reads every frame and then a FIN, never a reset."""
    with _serving(monkeypatch, stall_abort_s=STALL_ABORT_S) as (port, _lines, clients):
        _close_right_after_the_first_sample(monkeypatch)
        client = _upgrade(port)
        clients.append(client)
        transport = wait_until(lambda: _transport_for(client.getsockname()[1]), what="the reader's transport")
        reader = _Reader(client, chunk=CRAWL_CHUNK, pace_s=CRAWL_PACE_S)
        reader.start()
        frames = _stream(transport, QUIET_BYTES)
        wait_until(lambda: reader.eof, what="the reader to reach the end of the stream", timeout=30)
        assert not reader.reset, f"reset after {reader.received} bytes"
        assert reader.noise_frames == frames


@pytest.mark.platforms("linux")  # the guard reads the kernel send queue (SIOCOUTQ): Linux only
def test_a_reading_peer_failed_by_the_keepalive_with_nothing_queued_is_closed_not_reset(monkeypatch):
    """A LAN peer that reads everything but answers no pong, ACKing late (delayed ACKs): the
    keepalive's own 1011 close frame is unacknowledged for a moment when the transport closes. That
    is not a stall; the peer must get the close frame and a FIN, not a reset."""
    with _serving(monkeypatch, stall_abort_s=STALL_ABORT_S, ws_ping=(0.5, 0.5)) as (port, _lines, clients):
        client = _upgrade(port)
        clients.append(client)
        reader = _Reader(client, delayed_acks=True)
        reader.start()
        wait_until(lambda: reader.eof, what="the keepalive to close the non-ponging peer", timeout=30)
        assert not reader.reset
        assert reader.close_frames and reader.close_frames[0][:2] == (1011).to_bytes(2, "big")


def _server_side_inode(server_port: int, client_port: int) -> int:
    with open("/proc/net/tcp", encoding="ascii") as table:
        for row in table.readlines()[1:]:
            fields = row.split()
            if (int(fields[1].split(":")[1], 16) == server_port
                    and int(fields[2].split(":")[1], 16) == client_port):
                return int(fields[9])
    return 0


def _descriptors_on(inode: int) -> int:
    count = 0
    for fd in os.listdir("/proc/self/fd"):
        with contextlib.suppress(OSError):
            count += os.readlink(f"/proc/self/fd/{fd}") == f"socket:[{inode}]"
    return count


@pytest.mark.platforms("linux")  # the guard reads the kernel send queue (SIOCOUTQ): Linux only
def test_a_listener_shut_down_while_watching_a_closed_peer_releases_its_socket(monkeypatch):
    """The guard keeps its own descriptor for a closed connection that still owes bytes. A
    listener that shuts down before that watch ends must release it then, not leave it to the
    cyclic garbage collector (disabled here so a leak cannot be collected away)."""
    gc.disable()
    try:
        # The keepalive closes the frozen peer at ~1.5 s; the 60 s window keeps the watch pending.
        with _serving(monkeypatch, stall_abort_s=60.0, ws_ping=(0.5, 0.5)) as (port, lines, clients):
            frozen = _upgrade(port)
            clients.append(frozen)
            client_port = frozen.getsockname()[1]
            transport = wait_until(lambda: _transport_for(client_port), what="the frozen peer's transport")
            inode = wait_until(lambda: _server_side_inode(port, client_port), what="the listener's socket")
            _stream(transport, QUIET_BYTES)
            wait_until(lambda: any(line.startswith(f"ws closed peer=127.0.0.1:{client_port} ") for line in lines),
                       what="the keepalive to close the frozen peer", timeout=30)
            wait_until(lambda: _descriptors_on(inode) == 1,
                       what="only the guard's own descriptor to hold the closed connection", timeout=10)
        assert _descriptors_on(inode) == 0, "the guard's descriptor outlived the listener"
    finally:
        gc.enable()
