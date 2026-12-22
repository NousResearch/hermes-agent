"""The https loopback listener of a PKCE sign-in, over a real TLS connection."""

import logging
import os
import socket
import ssl
import stat
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

import pytest

from agent.memory_provider import spawn_context_thread
from agent.ssl_verify import _stdlib_ssl_context_class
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


@pytest.mark.skipif(os.name == "nt", reason="POSIX file modes")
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
