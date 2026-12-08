"""Provider logins (Codex browser, OpenRouter, PKCE plugins) share one loopback listener; an idle
browser preconnect accepted ahead of the redirect must not hold the authorization code."""
import socket
import threading
import time
from http.client import HTTPConnection

from hermes_cli.auth import AuthError
from http.server import BaseHTTPRequestHandler

from hermes_cli.auth_device_flow import (
    LoopbackHTTPServer, _bind_loopback_callback_server, _make_loopback_callback_handler, _serve_loopback_callback)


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


def test_closing_the_listener_lets_a_response_in_flight_finish_whole():
    """Closing ends idle spare connections but must not cut a reply the handler is still writing:
    the browser's "authorization received" page is sent after the code was already published."""
    head, tail = b"<p>authorization ", b"received</p>"
    mid_write, resume = threading.Event(), threading.Event()

    class _SlowPage(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(head + tail)))
            self.end_headers()
            self.wfile.write(head)
            self.wfile.flush()
            mid_write.set()
            resume.wait(10)
            self.wfile.write(tail)

        def log_message(self, *_args):
            pass

    server = LoopbackHTTPServer(("127.0.0.1", 0), _SlowPage)
    serving = threading.Thread(target=server.handle_request, daemon=True)
    serving.start()
    conn = HTTPConnection("127.0.0.1", server.server_address[1], timeout=10)
    try:
        conn.request("GET", "/callback?code=abc&state=xyz")
        assert mid_write.wait(10), "handler never started writing"
        server.server_close()
        resume.set()
        response = conn.getresponse()
        assert (response.status, response.read()) == (200, head + tail)
    finally:
        resume.set()
        conn.close()
        serving.join(timeout=5)
