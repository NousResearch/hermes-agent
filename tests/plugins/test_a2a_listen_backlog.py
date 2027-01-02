"""The HTTP listener's accept backlog: the stdlib default of 5 drops SYNs under a burst of connections."""

from __future__ import annotations

import socket

import pytest

from plugins.platforms.a2a.adapter import A2ARequestHandler, _http_server_class


def _has_ipv6_loopback() -> bool:
    try:
        with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as s:
            s.bind(("::1", 0))
        return True
    except OSError:
        return False


def test_ipv4_server_listens_with_a_backlog_of_128():
    cls = _http_server_class("127.0.0.1")
    assert cls.request_queue_size == 128
    httpd = cls(("127.0.0.1", 0), A2ARequestHandler)
    try:
        assert httpd.request_queue_size == 128
    finally:
        httpd.server_close()


@pytest.mark.skipif(not _has_ipv6_loopback(), reason="no IPv6 loopback on this host")
def test_ipv6_server_listens_with_a_backlog_of_128():
    cls = _http_server_class("::1")
    assert cls.request_queue_size == 128
    httpd = cls(("::1", 0), A2ARequestHandler)
    try:
        assert httpd.request_queue_size == 128
    finally:
        httpd.server_close()


def test_listen_is_called_with_the_backlog(monkeypatch):
    seen = []
    real_listen = socket.socket.listen

    def spy(self, *args):
        seen.append(args)
        return real_listen(self, *args)

    monkeypatch.setattr(socket.socket, "listen", spy)
    httpd = _http_server_class("127.0.0.1")(("127.0.0.1", 0), A2ARequestHandler)
    httpd.server_close()
    assert seen == [(128,)]
