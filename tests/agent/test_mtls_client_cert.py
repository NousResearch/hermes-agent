"""mTLS (``agent.mtls``): every client stack presents the configured certificate.

A real TLS server that requires a client certificate (``CERT_REQUIRED`` against a
throwaway CA) is the oracle, so a pass means the handshake carried the certificate.
"""

from __future__ import annotations

import asyncio
import ipaddress
import json
import ssl
import threading
from datetime import datetime, timedelta, UTC
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import httpx
import pytest

from agent import ssl_verify
from agent.agent_runtime_helpers import create_openai_client
from agent.anthropic_adapter import build_anthropic_client
from agent.process_bootstrap import build_keepalive_http_client
from agent.secret_scope import reset_secret_scope, set_multiplex_active, set_secret_scope
from tools.mcp.handlers import _adopter_identity_digest
from tools.mcp.transport import _build_mcp_http_client


# ---------------------------------------------------------------------------
# A throwaway PKI and a TLS server that insists on a client certificate
# ---------------------------------------------------------------------------


def _pki(tmp_path):
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

    def _write(name, data: bytes) -> str:
        path = tmp_path / name
        path.write_bytes(data)
        return str(path)

    def _key():
        return ec.generate_private_key(ec.SECP256R1())

    def _pem_key(key, password: bytes | None = None):
        enc = (
            serialization.BestAvailableEncryption(password)
            if password
            else serialization.NoEncryption()
        )
        return key.private_bytes(
            serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, enc
        )

    def _ca(common_name: str):
        key = _key()
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
        now = datetime.now(UTC)
        cert = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(name)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .sign(key, hashes.SHA256())
        )
        return key, cert

    def _leaf(ca_key, ca_cert, common_name, usage, san_ip=False, password=None):
        key = _key()
        name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, common_name)])
        now = datetime.now(UTC)
        builder = (
            x509.CertificateBuilder()
            .subject_name(name)
            .issuer_name(ca_cert.subject)
            .public_key(key.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(minutes=5))
            .not_valid_after(now + timedelta(days=1))
            .add_extension(x509.ExtendedKeyUsage([usage]), critical=False)
        )
        if san_ip:
            builder = builder.add_extension(
                x509.SubjectAlternativeName([x509.IPAddress(ipaddress.ip_address("127.0.0.1"))]),
                critical=False,
            )
        cert = builder.sign(ca_key, hashes.SHA256())
        return key, cert

    ca_key, ca_cert = _ca("Hermes Test CA")
    ca_pem = _write("ca.pem", ca_cert.public_bytes(serialization.Encoding.PEM))

    server_key, server_cert = _leaf(
        ca_key, ca_cert, "localhost", ExtendedKeyUsageOID.SERVER_AUTH, san_ip=True
    )
    server_pem = _write("server.pem", server_cert.public_bytes(serialization.Encoding.PEM))
    server_key_pem = _write("server-key.pem", _pem_key(server_key))

    client_key, client_cert = _leaf(
        ca_key, ca_cert, "hermes-client", ExtendedKeyUsageOID.CLIENT_AUTH
    )
    client_pem = _write("client.pem", client_cert.public_bytes(serialization.Encoding.PEM))
    client_key_pem = _write("client-key.pem", _pem_key(client_key))
    encrypted = _write(
        "client-encrypted.pem",
        client_cert.public_bytes(serialization.Encoding.PEM) + _pem_key(client_key, b"s3cret"),
    )

    # A second, unrelated CA: signing nothing our server trusts.
    other_key, other_cert = _ca("Unrelated CA")
    other_ca_pem = _write("other-ca.pem", other_cert.public_bytes(serialization.Encoding.PEM))
    del other_key

    from cryptography.hazmat.primitives.serialization import BestAvailableEncryption, pkcs12

    p12 = _write(
        "client.p12",
        pkcs12.serialize_key_and_certificates(
            b"hermes-client",
            client_key,
            client_cert,
            None,
            BestAvailableEncryption(b"s3cret"),
        ),
    )

    return {
        "ca": ca_pem,
        "other_ca": other_ca_pem,
        "server_cert": server_pem,
        "server_key": server_key_pem,
        "client_cert": client_pem,
        "client_key": client_key_pem,
        "client_encrypted": encrypted,
        "p12": p12,
    }


class _MtlsHandler(BaseHTTPRequestHandler):
    def _reply(self, payload: dict) -> None:
        body = json.dumps(payload).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self._reply({"ok": True, "client_cert": self._client_cert_subject()})

    def do_POST(self):
        length = int(self.headers.get("content-length") or 0)
        if length:
            self.rfile.read(length)
        if self.path.rstrip("/").endswith("/v1/messages"):
            self._reply({
                "id": "msg_test",
                "type": "message",
                "role": "assistant",
                "model": "test-model",
                "content": [{"type": "text", "text": "ok"}],
                "stop_reason": "end_turn",
                "stop_sequence": None,
                "usage": {"input_tokens": 1, "output_tokens": 1},
            })
            return
        self._reply({
            "id": "chatcmpl-test",
            "object": "chat.completion",
            "created": 0,
            "model": "test-model",
            "choices": [
                {"index": 0, "message": {"role": "assistant", "content": "ok"},
                 "finish_reason": "stop"}
            ],
            "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
        })

    def _client_cert_subject(self):
        try:
            cert = self.connection.getpeercert()
        except Exception:
            return None
        for rdn in (cert or {}).get("subject", ()):
            for key, value in rdn:
                if key == "commonName":
                    return value
        return None

    def log_message(self, *args):  # keep pytest output clean
        return


@pytest.fixture
def pki(tmp_path):
    return _pki(tmp_path)


@pytest.fixture
def mtls_server(pki):
    """A TLS server on 127.0.0.1 that rejects connections without a client cert."""
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(pki["server_cert"], pki["server_key"])
    context.load_verify_locations(cafile=pki["ca"])
    context.verify_mode = ssl.CERT_REQUIRED

    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _MtlsHandler)
    httpd.socket = context.wrap_socket(httpd.socket, server_side=True)
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"https://127.0.0.1:{httpd.server_port}"
    finally:
        httpd.shutdown()
        httpd.server_close()
        thread.join(timeout=5)


@pytest.fixture
def configure(hermes_home, monkeypatch):
    """Write ``config.yaml`` with an ``agent.mtls`` block (and any other section)."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.setattr(ssl_verify, "_MTLS_WARNED", set(), raising=False)

    def _configure(mtls: dict, **sections) -> None:
        hermes_home.write_config({"agent": {"mtls": mtls}, **sections}, merge=False)

    return _configure


def _openai(url: str) -> str:
    agent = SimpleNamespace(
        provider="", model="test-model", base_url=url, verbose_logging=False, _client_kwargs={},
        _build_keepalive_http_client=lambda url, verify=None: build_keepalive_http_client(url, verify=verify),
        _client_log_context=lambda: "",
    )
    client = create_openai_client(agent, {"api_key": "k", "base_url": url}, reason="mtls-test", shared=False)
    with client:
        return client.chat.completions.create(
            model="test-model", messages=[{"role": "user", "content": "hi"}]).choices[0].message.content


def _anthropic(url: str) -> str:
    with build_anthropic_client("k", base_url=url, timeout=900) as client:
        assert client._client.timeout.read == 900  # the SDK adopts an injected client's timeout
        assert client._client.event_hooks["request"], "cross-origin redirects must still be refused"
        return client.messages.create(
            model="m", max_tokens=8, messages=[{"role": "user", "content": "hi"}]).content[0].text


def _mcp(url: str, ssl_verify=True, client_cert=None) -> str:
    async def _get():
        async with _build_mcp_http_client(
                httpx, url, headers=None, timeout=10, ssl_verify=ssl_verify, client_cert=client_cert) as client:
            return (await client.get(url)).json()["client_cert"]

    return asyncio.run(_get())


def test_every_client_stack_presents_the_global_certificate(mtls_server, configure, pki):
    """Without agent.mtls the same server refuses the connection (control)."""
    configure({"cert_file": pki["client_cert"], "key_file": pki["client_key"], "ca_cert": pki["ca"]})
    assert (_openai(mtls_server), _anthropic(mtls_server), _mcp(mtls_server)) == ("ok", "ok", "hermes-client")

    configure({"ca_cert": pki["ca"]})
    with pytest.raises((httpx.HTTPError, ssl.SSLError)):  # TLS 1.3 refuses after the handshake: either may surface
        _mcp(mtls_server)
    assert _mcp(mtls_server, client_cert=(pki["client_cert"], pki["client_key"])) == "hermes-client"


def test_unverified_endpoint_gets_no_global_certificate(configure, pki):
    configure({"cert_file": pki["client_cert"], "key_file": pki["client_key"], "ca_cert": pki["ca"]})
    assert ssl_verify.resolve_httpx_verify(ssl_verify=False) is False


def test_private_signer_adds_to_the_trusted_roots_and_an_endpoint_bundle_replaces_them(
        mtls_server, configure, pki, monkeypatch):
    identity = {"cert_file": pki["client_cert"], "key_file": pki["client_key"]}
    monkeypatch.setenv("SSL_CERT_FILE", pki["ca"])  # stands in for the machine's public roots
    configure({**identity, "ca_cert": pki["other_ca"]})
    assert (_openai(mtls_server), _anthropic(mtls_server), _mcp(mtls_server)) == ("ok", "ok", "hermes-client")

    with pytest.raises(httpx.HTTPError):
        _mcp(mtls_server, ssl_verify=pki["other_ca"])
    monkeypatch.delenv("SSL_CERT_FILE")
    configure({**identity, "ca_cert": pki["other_ca"]},
              custom_providers=[{"name": "corp", "base_url": mtls_server, "ssl_ca_cert": pki["ca"]}])
    assert _anthropic(mtls_server) == "ok"


def test_unusable_global_certificate_warns_once_and_connects_without_it(configure, pki, caplog, tmp_path, monkeypatch):
    garbage = tmp_path / "garbage.pem"
    garbage.write_text("not a certificate", encoding="utf-8")
    monkeypatch.setenv("HERMES_TEST_MTLS_PASSWORD", "not-the-password")
    for block in ({"cert_file": str(tmp_path / "absent.pem")}, {"cert_file": str(garbage)},
                  {"cert_file": pki["client_cert"], "key_file": pki["server_key"]},
                  {"cert_file": pki["client_encrypted"]},
                  {"cert_file": pki["p12"], "password_env": "HERMES_TEST_MTLS_PASSWORD"}):
        configure(block)
        caplog.clear()
        for _ in range(2):
            build_anthropic_client("k", base_url="https://api.example.com").close()
        warned = [r.getMessage() for r in caplog.records if "client certificate unusable" in r.getMessage()]
        assert len(warned) == 1, (block, warned)


@pytest.mark.parametrize("bundle", ["client_encrypted", "p12"])
def test_passphrase_comes_from_the_active_profile(mtls_server, configure, pki, bundle):
    configure({"cert_file": pki[bundle], "ca_cert": pki["ca"], "password_env": "HERMES_TEST_MTLS_PASSWORD"})
    set_multiplex_active(True)
    token = set_secret_scope({"HERMES_TEST_MTLS_PASSWORD": "s3cret"})
    try:
        assert (_anthropic(mtls_server), _mcp(mtls_server)) == ("ok", "hermes-client")
    finally:
        reset_secret_scope(token)
        set_multiplex_active(False)


def test_profiles_with_different_certificates_do_not_share_an_mcp_connection(configure, pki):
    server = {"url": "https://mcp.example.com/mcp"}
    digests = []
    for block in ({}, {"cert_file": pki["client_cert"], "key_file": pki["client_key"]}, {"cert_file": pki["p12"]}):
        configure(block)
        digests.append(_adopter_identity_digest("srv", server))
    assert None not in digests and len(set(digests)) == 3
