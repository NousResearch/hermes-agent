"""The https loopback listener of a PKCE sign-in, over a real TLS connection."""

import logging
import socket
import ssl
import stat
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from agent.memory_provider import spawn_context_thread
from agent.ssl_verify import _stdlib_ssl_context_class
from hermes_cli.auth_device_flow import LoopbackHTTPServer
from hermes_cli.auth_loopback_tls import serve_loopback_tls
from hermes_cli.auth_oauth_pkce_plugin import OAuthPKCEConfig, PKCELoopbackSession


def _get(port: int, target: str, context: ssl.SSLContext) -> bytes:
    with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
        with context.wrap_socket(raw, server_hostname="localhost") as tls:
            tls.sendall(f"GET {target} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n".encode())
            answer = b""
            while chunk := tls.recv(65536):
                answer += chunk
    return answer


def test_a_browsers_certificate_warning_leaves_no_traceback(capfd, caplog):
    config = OAuthPKCEConfig(client_id="c", authorize_url="https://idp.example.com/a", token_url="https://idp.example.com/t",
                             redirect_path="/cb", redirect_tls=True, timeout_seconds=20,
                             token_request=lambda fields: {"access_token": "at", "expires_in": 60})
    session = PKCELoopbackSession.start("tunes", config)
    port = urlsplit(session.redirect_uri).port
    state = parse_qs(urlsplit(session.auth_url).query)["state"][0]
    result = []
    waiter = spawn_context_thread(lambda: result.append(session.wait_for_callback()), name="wait")
    context = _stdlib_ssl_context_class()(ssl.PROTOCOL_TLS_CLIENT)
    with caplog.at_level(logging.DEBUG, logger="hermes_cli.auth_loopback_tls"):
        waiter.start()
        with pytest.raises(ssl.SSLCertVerificationError):
            _get(port, "/cb", context)
        context.check_hostname, context.verify_mode = False, ssl.CERT_NONE  # the user continues past it
        for _ in range(5):  # a connection the browser opens and drops without a request
            with socket.create_connection(("127.0.0.1", port), timeout=10) as raw:
                context.wrap_socket(raw, server_hostname="localhost").close()
        assert b" 200 " in _get(port, f"/cb?code=abc&state={state}", context).split(b"\r\n", 1)[0]
        waiter.join(20)
    assert result[0]["access_token"] == "at"
    assert "Traceback" not in capfd.readouterr().err
    [record] = [r for r in caplog.records if "TLS handshake" in r.getMessage()]
    assert record.levelno == logging.DEBUG and record.exc_info is None


@pytest.mark.platforms("posix")
def test_the_key_file_is_private_and_gone_afterwards(monkeypatch):
    seen = []
    load = ssl.SSLContext.load_cert_chain

    def record(self, path, *args):
        seen.append((path, stat.S_IMODE(path.stat().st_mode)))
        return load(self, path, *args)

    monkeypatch.setattr(ssl.SSLContext, "load_cert_chain", record)
    with HTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler) as server:
        serve_loopback_tls(server)
    [(path, mode)] = seen
    assert mode == 0o600 and not path.parent.exists()


def test_https_redirect_completes_beside_an_idle_connection():
    grants = []

    def exchange(fields):
        grants.append(fields)
        return {"access_token": "at", "refresh_token": "rt", "expires_in": 60}

    config = OAuthPKCEConfig(client_id="c", authorize_url="https://idp.example.com/a", token_url="https://idp.example.com/t",
                             redirect_host="localhost", redirect_path="/cb", redirect_tls=True, timeout_seconds=20,
                             token_request=exchange)
    session = PKCELoopbackSession.start("tunes", config)
    port = urlsplit(session.redirect_uri).port
    assert session.redirect_uri == f"https://localhost:{port}/cb"
    state = parse_qs(urlsplit(session.auth_url).query)["state"][0]
    result = []
    waiter = spawn_context_thread(lambda: result.append(session.wait_for_callback()), name="wait")
    waiter.start()
    # The listener's own certificate names localhost, so a client trusting it verifies the host.
    context = _stdlib_ssl_context_class()(ssl.PROTOCOL_TLS_CLIENT)
    with socket.create_connection(("127.0.0.1", port), timeout=10):  # a browser preconnect that sends nothing
        context.load_verify_locations(cadata=ssl.get_server_certificate(("127.0.0.1", port), timeout=10))
        answer = _get(port, f"/cb?code=abc&state={state}", context)
        waiter.join(20)
    assert answer.startswith(b"HTTP/1") and b" 200 " in answer.split(b"\r\n", 1)[0]
    assert result[0]["access_token"] == "at" and grants[0]["redirect_uri"] == session.redirect_uri


def _insecure_client() -> ssl.SSLContext:
    context = _stdlib_ssl_context_class()(ssl.PROTOCOL_TLS_CLIENT)
    context.check_hostname, context.verify_mode = False, ssl.CERT_NONE  # the user continues past the warning
    return context


def test_closing_the_listener_keeps_a_response_in_flight_encrypted():
    head, tail = b"<p>sign-in ", b"cancelled</p>"
    mid_write, resume = threading.Event(), threading.Event()

    class _SlowPage(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(head)
            mid_write.set()
            resume.wait(10)
            self.wfile.write(tail)

        def log_message(self, *_args):
            pass

    server = LoopbackHTTPServer(("127.0.0.1", 0), _SlowPage)
    serve_loopback_tls(server)
    serving = spawn_context_thread(server.handle_request, name="serve")
    serving.start()
    try:
        with socket.create_connection(server.server_address, timeout=10) as raw:
            with _insecure_client().wrap_socket(raw, server_hostname="localhost") as tls:
                tls.sendall(b"GET /cb?error=access_denied HTTP/1.1\r\nHost: localhost\r\n\r\n")
                assert mid_write.wait(10), "handler never started writing"
                server.server_close()
                resume.set()
                answer = b""
                while chunk := tls.recv(65536):  # plain text here is an SSLError
                    answer += chunk
        assert answer.endswith(b"\r\n\r\n" + head + tail)
    finally:
        resume.set()
        serving.join(5)


@pytest.mark.parametrize("handshake", [False, True])
def test_closing_the_listener_ends_an_idle_tls_connection(capfd, handshake):
    server = LoopbackHTTPServer(("127.0.0.1", 0), BaseHTTPRequestHandler)
    serve_loopback_tls(server)
    serving = spawn_context_thread(server.handle_request, name="serve")
    serving.start()
    with socket.create_connection(server.server_address, timeout=10) as raw:
        client = _insecure_client().wrap_socket(raw, server_hostname="localhost") if handshake else raw
        with client:
            serving.join(5)
            server.server_close()
            try:  # a timeout here is a spare connection that outlived the closed listener
                while client.recv(65536):
                    pass
            except (ssl.SSLError, ConnectionError) as ended:
                assert not isinstance(ended, TimeoutError)
    assert "Traceback" not in capfd.readouterr().err
