"""Provider logins (Codex browser, OpenRouter, PKCE plugins) share one loopback listener; an idle
browser preconnect accepted ahead of the redirect must not hold the authorization code."""
import socket
import threading
import time
from http.client import HTTPConnection

from hermes_cli.auth import AuthError
from hermes_cli.auth_device_flow import (
    _bind_loopback_callback_server, _make_loopback_callback_handler, _serve_loopback_callback)


def test_idle_preconnect_does_not_delay_the_provider_login_code():
    handler, result = _make_loopback_callback_handler("/callback", display_name="Probe")
    server = _bind_loopback_callback_server("127.0.0.1", 0, handler, err=AuthError, bind_failed_code="bind")
    port = server.server_address[1]
    out: dict = {}

    def run():
        out["result"] = _serve_loopback_callback(server, result, timeout_seconds=30, err=AuthError, timeout_code="t")
        out["returned_at"] = time.monotonic()

    waiter = threading.Thread(target=run, daemon=True)
    waiter.start()
    idle = socket.create_connection(("127.0.0.1", port), timeout=5)  # the browser's silent speculative socket
    try:
        # The accept queue is FIFO, so the serve loop takes the idle socket ahead of the redirect.
        sent_at = time.monotonic()
        conn = HTTPConnection("127.0.0.1", port, timeout=10)
        conn.request("GET", "/callback?code=abc&state=xyz")
        response = conn.getresponse()
        assert (response.status, b"authorization received" in response.read()) == (200, True)
        conn.close()
        waiter.join(timeout=8)
        assert not waiter.is_alive(), "listener still parked on the idle preconnect"
        assert out["result"]["code"] == "abc"
        assert out["returned_at"] - sent_at < 5
        # Closed with the listener: a next sign-in on the same fixed port (Codex :1455) would otherwise
        # get its redirect over this spare socket, answered by the old handler, and time out.
        idle.settimeout(3)
        assert idle.recv(1) == b"", "spare connection outlived the closed listener"
    finally:
        idle.close()


def test_slow_client_still_delivers_the_provider_login_code():
    """A request line sent after 2.5 s (an SSH-tunnelled callback) is served, not dropped."""
    handler, result = _make_loopback_callback_handler("/callback", display_name="Probe")
    server = _bind_loopback_callback_server("127.0.0.1", 0, handler, err=AuthError, bind_failed_code="bind")
    out: dict = {}
    waiter = threading.Thread(target=lambda: out.update(result=_serve_loopback_callback(
        server, result, timeout_seconds=30, err=AuthError, timeout_code="t")), daemon=True)
    waiter.start()
    try:
        with socket.create_connection(server.server_address, timeout=10) as sock:
            time.sleep(2.5)  # health: allow HX013 -- the late request line IS the behaviour under test
            sock.sendall(b"GET /callback?code=slow&state=s1 HTTP/1.0\r\nHost: localhost\r\n\r\n")
            reply = sock.recv(8192)
        assert reply.startswith(b"HTTP/1.0 200"), reply[:80]
    finally:
        waiter.join(timeout=10)
    assert not waiter.is_alive(), "listener never returned the code"
    assert (out["result"]["code"], out["result"]["state"]) == ("slow", "s1")
