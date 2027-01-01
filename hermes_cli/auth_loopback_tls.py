"""A throwaway certificate for an OAuth callback listener on an ``https`` loopback redirect URI."""

import logging
import ssl
import tempfile
from datetime import UTC, datetime, timedelta
from http.server import HTTPServer
from ipaddress import ip_address
from pathlib import Path

logger = logging.getLogger(__name__)


def _self_signed() -> tuple[bytes, bytes]:
    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import ec
    from cryptography.x509.oid import NameOID

    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")])
    now = datetime.now(UTC)
    names = x509.SubjectAlternativeName([x509.DNSName("localhost"), x509.IPAddress(ip_address("127.0.0.1"))])
    certificate = (
        x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - timedelta(minutes=5)).not_valid_after(now + timedelta(days=1))
        .add_extension(names, critical=False)
        .sign(key, hashes.SHA256())
    )
    return certificate.public_bytes(serialization.Encoding.PEM), key.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())


def serve_loopback_tls(server: HTTPServer) -> None:
    """Make *server* speak TLS with a new self-signed certificate; the key never outlives this call on disk."""
    from agent.ssl_verify import _stdlib_ssl_context_class

    context = _stdlib_ssl_context_class()(ssl.PROTOCOL_TLS_SERVER)
    context.num_tickets = 0  # sent on the first read, they fail loudly when the browser has already left
    certificate, key = _self_signed()
    with tempfile.TemporaryDirectory(prefix="hermes-oauth-") as folder:  # mode 0700
        path = Path(folder) / "loopback.pem"
        path.touch(mode=0o600)
        path.write_bytes(key + certificate)
        context.load_cert_chain(path)
    handler = server.RequestHandlerClass

    class _HandshakeFirst(handler):  # ty: ignore[invalid-base] -- typeshed types the class as a callable
        """A browser refuses the certificate until the user continues past its warning, so a failed
        handshake is expected. Errors after it still reach the server's own error report."""

        def handle(self) -> None:
            try:
                self.connection.do_handshake()
            except (ssl.SSLError, ConnectionError, TimeoutError) as exc:
                logger.debug("Sign-in page connection ended during the TLS handshake: %s", exc)
                return
            super().handle()

    server.RequestHandlerClass = _HandshakeFirst
    # The handshake runs on the connection's own thread: one done while accepting would let an idle
    # browser preconnect block the redirect behind it.
    server.socket = context.wrap_socket(server.socket, server_side=True, do_handshake_on_connect=False)
