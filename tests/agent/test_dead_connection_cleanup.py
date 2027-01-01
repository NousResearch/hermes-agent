"""Regression tests for stale provider sockets in agent-owned client pools."""

import contextlib
import errno
import select
import socket
import struct
import sys
import time
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from agent.agent_runtime_helpers_dead_connections import (
    _socket_is_dead,
    cleanup_dead_connections,
)


class _ProbeSocket:
    def __init__(self, *, dead):
        self.dead = dead

    def setblocking(self, _enabled):
        pass

    def recv(self, _size, _flags):
        if self.dead:
            return b""
        raise BlockingIOError


def _client_with_socket(sock):
    stream = SimpleNamespace(_sock=sock)
    http11 = SimpleNamespace(_network_stream=stream)
    pool_entry = SimpleNamespace(_connection=http11)
    pool = SimpleNamespace(_connections=[pool_entry])
    transport = SimpleNamespace(_pool=pool)
    http_client = SimpleNamespace(_transport=transport)
    return SimpleNamespace(_client=http_client)


@contextlib.contextmanager
def _loopback_pair():
    """Yield a connected ``(client, peer)`` loopback TCP socket pair and close both."""
    server = socket.create_server(("127.0.0.1", 0))
    client = None
    peer = None
    try:
        port = server.getsockname()[1]
        client = socket.create_connection(("127.0.0.1", port), timeout=5.0)
        peer, _ = server.accept()
        yield client, peer
    finally:
        for sock in (client, peer, server):
            if sock is not None:
                with contextlib.suppress(OSError):
                    sock.close()


def test_cleanup_retires_dead_cached_request_client():
    """A half-closed request pool must not be hidden by a healthy primary."""
    primary = _client_with_socket(_ProbeSocket(dead=False))
    request = _client_with_socket(_ProbeSocket(dead=True))
    agent = SimpleNamespace(
        client=primary,
        _request_client_cache={"client": request},
        _replace_primary_openai_client=MagicMock(),
        _close_cached_request_openai_client=MagicMock(),
    )

    assert cleanup_dead_connections(agent) is True
    agent._replace_primary_openai_client.assert_not_called()
    agent._close_cached_request_openai_client.assert_called_once_with(
        reason="dead_connection_cleanup"
    )


def test_cleanup_rebuilds_dead_primary_client():
    """The existing primary-client recovery remains the cleanup path."""
    primary = _client_with_socket(_ProbeSocket(dead=True))
    request = _client_with_socket(_ProbeSocket(dead=False))
    agent = SimpleNamespace(
        client=primary,
        _request_client_cache={"client": request},
        _replace_primary_openai_client=MagicMock(),
        _close_cached_request_openai_client=MagicMock(),
    )

    assert cleanup_dead_connections(agent) is True
    agent._replace_primary_openai_client.assert_called_once_with(
        reason="dead_connection_cleanup"
    )
    agent._close_cached_request_openai_client.assert_not_called()


@pytest.mark.parametrize("msg_dontwait_present", [True, False])
def test_probe_preserves_timed_socket_timeout(monkeypatch, msg_dontwait_present):
    """Timed socket keeps exact timeout whether MSG_DONTWAIT is present or absent."""
    if msg_dontwait_present:
        if not hasattr(socket, "MSG_DONTWAIT"):
            monkeypatch.setattr(socket, "MSG_DONTWAIT", 0x40, raising=False)
    else:
        monkeypatch.delattr(socket, "MSG_DONTWAIT", raising=False)

    with _loopback_pair() as (client, _peer):
        client.settimeout(12.5)
        start = time.monotonic()
        assert _socket_is_dead(client) is False
        elapsed = time.monotonic() - start
        assert elapsed < 2.0, f"probe blocked on timed socket ({elapsed:.2f}s)"
        assert client.gettimeout() == 12.5
        assert client.getblocking() is True


@pytest.mark.parametrize(
    ("initial_timeout", "expected_blocking"),
    [
        (0.0, False),
        (None, True),
    ],
)
def test_probe_preserves_nonblocking_and_blocking_modes(
    initial_timeout, expected_blocking
):
    """Non-blocking (0.0) and blocking (None) sockets keep their original mode."""
    with _loopback_pair() as (client, _peer):
        client.settimeout(initial_timeout)
        assert _socket_is_dead(client) is False
        if initial_timeout is None:
            assert client.gettimeout() is None
        else:
            assert client.gettimeout() == initial_timeout
        assert client.getblocking() is expected_blocking


def test_probe_healthy_idle_socket_is_alive():
    """A connected idle TCP socket reports alive without blocking."""
    with _loopback_pair() as (client, _peer):
        client.settimeout(5.0)
        assert _socket_is_dead(client) is False
        assert client.gettimeout() == 5.0


def test_probe_peer_closed_socket_is_dead():
    """A peer-closed socket (CLOSE_WAIT / EOF) reports dead and keeps its timeout."""
    with _loopback_pair() as (client, peer):
        client.settimeout(12.5)
        peer.close()
        readable, _, _ = select.select([client], [], [], 2.0)
        assert readable == [client]

        assert _socket_is_dead(client) is True
        assert client.gettimeout() == 12.5


def test_probe_buffered_unread_data_is_alive_without_consuming():
    """Unread data reports alive and remains unread via MSG_PEEK."""
    payload = b"hello-peek"
    with _loopback_pair() as (client, peer):
        client.settimeout(12.5)
        peer.sendall(payload)
        readable, _, _ = select.select([client], [], [], 2.0)
        assert readable == [client]

        assert _socket_is_dead(client) is False
        assert client.gettimeout() == 12.5
        assert client.recv(len(payload)) == payload


def test_probe_reset_and_closed_sockets_are_dead():
    """Peer-reset and already-closed sockets report dead without raising."""
    with _loopback_pair() as (client, peer):
        client.settimeout(12.5)
        linger_fmt = "HH" if sys.platform == "win32" else "ii"
        peer.setsockopt(
            socket.SOL_SOCKET, socket.SO_LINGER, struct.pack(linger_fmt, 1, 0)
        )
        peer.close()
        readable, _, exceptional = select.select([client], [], [client], 2.0)
        assert readable or exceptional
        assert _socket_is_dead(client) is True
        assert client.gettimeout() == 12.5

    with _loopback_pair() as (client, _peer):
        client.settimeout(12.5)
        client.close()
        assert _socket_is_dead(client) is True


@pytest.mark.parametrize(
    "exc",
    [
        TimeoutError("timed out"),
        OSError(getattr(errno, "WSAEWOULDBLOCK", 10035), "would block"),
    ],
)
def test_probe_treats_timeout_and_wouldblock_oserror_as_alive(exc):
    """TimeoutError and WSAEWOULDBLOCK OSError mean no data ready, not dead."""

    class _WouldBlockSocket:
        def __init__(self):
            self.timeout = 12.5

        def gettimeout(self):
            return self.timeout

        def settimeout(self, value):
            self.timeout = value

        def recv(self, _size, _flags):
            raise exc

    sock = _WouldBlockSocket()
    assert _socket_is_dead(sock) is False
    assert sock.gettimeout() == 12.5


def test_cleanup_dead_connections_with_real_tcp_sockets(monkeypatch):
    """End-to-end sweep detects real CLOSE_WAIT without clobbering healthy timeout."""
    monkeypatch.delattr(socket, "MSG_DONTWAIT", raising=False)
    with (
        _loopback_pair() as (primary_client, _primary_peer),
        _loopback_pair() as (request_client, request_peer),
    ):
        primary_client.settimeout(12.5)
        request_client.settimeout(9.25)
        request_peer.close()
        readable, _, _ = select.select([request_client], [], [], 2.0)
        assert readable == [request_client]

        agent = SimpleNamespace(
            client=_client_with_socket(primary_client),
            _request_client_cache={"client": _client_with_socket(request_client)},
            _replace_primary_openai_client=MagicMock(),
            _close_cached_request_openai_client=MagicMock(),
        )

        assert cleanup_dead_connections(agent) is True
        agent._replace_primary_openai_client.assert_not_called()
        agent._close_cached_request_openai_client.assert_called_once_with(
            reason="dead_connection_cleanup"
        )
        assert primary_client.gettimeout() == 12.5
        assert request_client.gettimeout() == 9.25
