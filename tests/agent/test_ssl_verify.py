"""TLS trust contract: the OS certificate store, with explicit config on top.

These are behavior contracts, not snapshots — they assert WHERE trust comes
from and that explicit per-provider settings still beat it.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple

import pytest

from agent.ssl_verify import resolve_httpx_verify
from datetime import UTC


@pytest.fixture
def no_ca_env(monkeypatch):
    """An operator's SSL_CERT_FILE flips resolve_httpx_verify() from
    ``True`` to a shared platform context. Pin the env for this fallback
    assertion rather than inheriting a developer shell's values."""
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)


def test_insecure_provider_warning_omits_url_credentials(caplog):
    url = "https://user:password-marker@example.invalid/path-marker?key=query-marker"

    assert resolve_httpx_verify(ssl_verify=False, base_url=url) is False
    assert "TLS certificate verification DISABLED" in caplog.text
    assert "-marker" not in caplog.text
    assert "example.invalid" not in caplog.text


def test_missing_explicit_bundle_falls_back_to_the_platform_store(tmp_path, caplog, no_ca_env):
    missing = str(tmp_path / "nope.pem")

    assert resolve_httpx_verify(ca_bundle=missing) is True
    assert "does not exist" in caplog.text


def test_missing_bundle_under_a_cert_env_var_shares_the_platform_context(tmp_path, monkeypatch):
    """With SSL_CERT_FILE exported the platform context is handed over as one
    shared context (httpx would otherwise read the env var itself); a missing
    bundle must land on that same object, not a second pool. That context is
    the long-lived clients' platform_ssl_context(), which trusts the bundle ON
    TOP of the platform store (as httpx verify=True did), cached once."""
    import ssl

    import certifi

    from agent import ssl_verify

    monkeypatch.setattr(ssl_verify, "_CA_CONTEXTS", {})
    monkeypatch.setenv("SSL_CERT_FILE", certifi.where())
    platform = resolve_httpx_verify()
    assert platform is not True
    assert resolve_httpx_verify(ca_bundle=str(tmp_path / "nope.pem")) is platform

    assert platform is ssl_verify.platform_ssl_context()
    assert type(platform) is ssl.SSLContext  # truststore-injected: bundle + OS store
    assert platform is ssl_verify._CA_CONTEXTS[(str(Path(certifi.where()).resolve()), True)]


def _single_root_bundle(directory: Path, index: int = 0) -> tuple[Path, bytes]:
    """A bundle file holding ONE real root out of certifi's; returns ``(path, that root's DER)``."""
    import ssl

    import certifi

    end = "-----END CERTIFICATE-----"
    block = Path(certifi.where()).read_text(encoding="utf-8").split(end)[index]
    pem = block[block.index("-----BEGIN CERTIFICATE-----"):] + end + "\n"
    directory.mkdir(parents=True, exist_ok=True)
    bundle = directory / "ca-bundle.pem"
    bundle.write_text(pem, encoding="ascii")
    return bundle, ssl.PEM_cert_to_DER_cert(pem)


def _loaded_ca_certs(context: Any) -> list[bytes]:
    """The DER certificates loaded on ``context`` itself, beside the platform store.

    truststore's injected context keeps them on an inner context, which is the one its
    Windows and macOS verifiers read, and does not forward ``get_ca_certs``.
    """
    return getattr(context, "_ctx", context).get_ca_certs(binary_form=True)


def test_exported_bundle_is_loaded_on_the_context_provider_clients_get(tmp_path, monkeypatch):
    """With ``SSL_CERT_FILE`` naming an existing bundle, provider clients get
    ``platform_ssl_context()`` itself: the platform store with the bundle's certificates
    loaded on the context. The Windows and macOS verifiers trust what the OS store and the
    context hold and never read the variable, so a bundle left off the context is not
    trusted there at all."""
    import ssl

    from agent import ssl_verify

    bundle, root = _single_root_bundle(tmp_path)
    monkeypatch.setattr(ssl_verify, "_CA_CONTEXTS", {})
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", str(bundle))

    verify = resolve_httpx_verify()

    assert isinstance(verify, ssl.SSLContext)
    assert verify is ssl_verify.platform_ssl_context()
    assert root in _loaded_ca_certs(verify)
    assert verify.verify_mode == ssl.CERT_REQUIRED and verify.check_hostname
    assert resolve_httpx_verify() is verify  # one context, so one transport pool


@pytest.mark.parametrize("exported", ["missing-file", "cert-dir-alone", "missing-file-and-cert-dir"])
def test_cert_env_without_a_usable_bundle_keeps_the_plain_platform_context(exported, tmp_path, monkeypatch):
    """A stale ``SSL_CERT_FILE`` path, and ``SSL_CERT_DIR`` on its own, get the platform store
    as one shared context that never opens the named path, so an ambient variable cannot
    fail client construction."""
    import ssl

    from agent import ssl_verify

    monkeypatch.setattr(ssl_verify, "_CA_CONTEXTS", {})
    monkeypatch.delenv("SSL_CERT_FILE", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    if "missing-file" in exported:
        monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "rotated-away.pem"))
    if "cert-dir" in exported:
        monkeypatch.setenv("SSL_CERT_DIR", str(tmp_path))

    verify = resolve_httpx_verify()

    assert isinstance(verify, ssl.SSLContext)
    assert verify is ssl_verify._shared_context(None)
    assert verify is ssl_verify.platform_ssl_context()
    assert verify.verify_mode == ssl.CERT_REQUIRED and verify.check_hostname


def test_provider_settings_outrank_an_exported_bundle(tmp_path, monkeypatch):
    """An exported ``SSL_CERT_FILE`` leaves explicit per-provider config alone: a provider
    ``ssl_ca_cert`` still REPLACES trust (its own context, holding that bundle and nothing
    else), and ``ssl_verify: false`` still turns verification off."""
    from agent import ssl_verify

    exported, exported_root = _single_root_bundle(tmp_path / "exported", index=0)
    provider, provider_root = _single_root_bundle(tmp_path / "provider", index=1)
    assert exported_root != provider_root
    monkeypatch.setattr(ssl_verify, "_CA_CONTEXTS", {})
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    monkeypatch.setenv("SSL_CERT_FILE", str(exported))

    pinned = resolve_httpx_verify(ca_bundle=str(provider))

    assert pinned is not True and pinned is not ssl_verify.platform_ssl_context()
    assert not type(pinned).__module__.startswith("truststore")  # stdlib class: no OS-store fallback
    assert _loaded_ca_certs(pinned) == [provider_root]
    assert resolve_httpx_verify(ca_bundle=str(provider), ssl_verify=False) is False
    assert resolve_httpx_verify(ssl_verify="false") is False


@pytest.mark.parametrize("value", [False, "false", "0", "no", "off", "FALSE"])
def test_insecure_disables_verification(value):
    assert resolve_httpx_verify(ssl_verify=value) is False


def test_truststore_failure_degrades_to_openssl_defaults():
    import subprocess
    import sys

    child = subprocess.run([sys.executable, "-c", """
import builtins, ssl
original = ssl.SSLContext
real_import = builtins.__import__
def no_truststore(name, *args, **kwargs):
    if name == 'truststore':
        raise ImportError('unavailable fixture')
    return real_import(name, *args, **kwargs)
builtins.__import__ = no_truststore
from agent.ssl_verify import install_truststore, resolve_httpx_verify
assert install_truststore() is False
assert install_truststore() is False
assert ssl.SSLContext is original
import httpx
with httpx.Client(verify=resolve_httpx_verify()) as client:
    ctx = client._transport._pool._ssl_context
    assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname
"""], capture_output=True, text=True, timeout=30, check=False)
    assert child.returncode == 0, child.stderr
    assert "truststore unavailable" in child.stderr


@pytest.mark.parametrize("entry", ["launch", "worker", "desktop"])
@pytest.mark.parametrize("installed_first", [False, True])
@pytest.mark.parametrize("available", [False, True])
def test_entrypoints_share_truststore_state(entry, installed_first, available):
    """Execute startup through the first downstream boundary in a fresh process.

    Only CLI dispatch, worker FD handoff and desktop worker dispatch are stopped;
    the entrypoint, shared installer and SSL context construction stay real.
    """
    import subprocess
    import sys
    from pathlib import Path

    pytest.importorskip("truststore")
    repo = Path(__file__).resolve().parents[2]
    child = subprocess.run([sys.executable, "-c", """
import importlib, os, runpy, ssl, sys, types
from unittest.mock import patch
import truststore
from agent import ssl_verify as verify

entry, installed_first, available = sys.argv[1:]
installed_first, available = installed_first == 'True', available == 'True'
original_context = ssl.SSLContext
injections = []
real_inject = truststore.inject_into_ssl

def inject():
    injections.append(1)
    if not available:
        raise ImportError('startup unavailable fixture')
    real_inject()

class BoundaryReached(Exception):
    pass

boundaries = []
def boundary(*args, **kwargs):
    boundaries.append(1)
    assert verify._installed is available, (entry, verify._installed)
    assert len(injections) == 1, (entry, injections)
    assert ssl.SSLContext is (truststore.SSLContext if available else original_context)
    context_class = ssl.SSLContext
    real_load = context_class.load_default_certs
    loads = []
    def load(context, *a, **kw):
        loads.append(1)
        return real_load(context, *a, **kw)
    with patch.object(context_class, 'load_default_certs', load):
        context = verify._shared_context(None)
    assert len(loads) == (0 if available else 1), loads
    assert context.verify_mode == ssl.CERT_REQUIRED and context.check_hostname
    assert verify.install_truststore() is available
    assert len(injections) == 1
    raise BoundaryReached

with patch.object(truststore, 'inject_into_ssl', inject):
    # Importing these stdlib-only entry modules must not install platform trust.
    module_name = {'launch': 'pm.launch', 'worker': 'pm.worker',
                   'desktop': 'scripts.bundles.desktop_toolchain'}[entry]
    module = importlib.import_module(module_name)
    assert verify._installed is None and injections == []
    if installed_first:
        assert verify.install_truststore() is available
    try:
        if entry == 'launch':
            cli = types.ModuleType('pm.cli')
            cli.main = boundary
            runtime = types.ModuleType('pm.runtime')
            runtime.lease_current_runtime = lambda: None
            with patch.dict(sys.modules, {'pm.cli': cli, 'pm.runtime': runtime}):
                module.main()
        elif entry == 'worker':
            # Stop before stdout redirection or any native FD mutation.
            with patch.object(os, 'dup', boundary):
                module.main()
        else:
            sys.argv = [module.__file__, 'desktop-worker.py', '--worker']
            def dispatch(path, *, run_name):
                assert path == 'desktop-worker.py' and run_name == '__main__'
                assert sys.argv == ['desktop-worker.py', '--worker']
                boundary()
            run_entry = runpy.run_path
            with patch.object(runpy, 'run_path', dispatch):
                run_entry(module.__file__, run_name='__main__')
    except BoundaryReached:
        pass
    assert boundaries == [1], (entry, boundaries)
""", entry, str(installed_first), str(available)], cwd=repo,
        capture_output=True, text=True, timeout=30, check=False)
    assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.parametrize("entry", ["launch", "worker", "desktop"])
def test_isolated_entrypoints_install_truststore_before_dispatch(entry, tmp_path):
    """Startup-first: the helper stays unloaded until the isolated launcher resolves it.

    The child runs with ``-I`` from a directory outside the repository, so
    neither the cwd nor PYTHONPATH exposes ``agent``; only the entrypoint's
    own source-root insertion can make ``agent.ssl_verify`` importable. The
    dispatch boundary (CLI dispatch, worker FD handoff, desktop worker
    dispatch) checks the state the launcher left behind.
    """
    import subprocess
    import sys

    pytest.importorskip("truststore")
    repo = Path(__file__).resolve().parents[2]
    child = subprocess.run([sys.executable, "-I", "-c", """
import importlib.util, os, runpy, ssl, sys, types
from pathlib import Path
from unittest.mock import patch

entry, repo = sys.argv[1], Path(sys.argv[2])
# A developer venv's editable install hooks ``agent`` from the main checkout
# even under -I; the shipped launchers see no such finder, so drop it before
# the isolation premise is checked.
sys.meta_path[:] = [finder for finder in sys.meta_path
                    if 'editable' not in getattr(finder, '__module__', '').lower()]
sys.path[:] = [p for p in sys.path if os.path.isdir(p)]
assert importlib.util.find_spec('agent') is None
assert 'agent' not in sys.modules
assert ssl.SSLContext.__module__ == 'ssl'

class BoundaryReached(Exception):
    pass

def at_dispatch(label):
    # The launcher must have resolved and initialized the helper itself.
    from agent import ssl_verify as verify
    assert sys.modules['agent.ssl_verify'] is verify
    assert Path(verify.__file__).resolve().is_relative_to(repo), verify.__file__
    assert verify._installed is True, (label, verify._installed)
    assert ssl.SSLContext.__module__.startswith('truststore'), ssl.SSLContext.__module__
    raise BoundaryReached

try:
    if entry == 'launch':
        cli = types.ModuleType('pm.cli')
        cli.main = lambda: at_dispatch('cli')
        runtime = types.ModuleType('pm.runtime')
        runtime.lease_current_runtime = lambda: None
        sys.modules['pm.cli'] = cli
        sys.modules['pm.runtime'] = runtime
        runpy.run_path(str(repo / 'pm/launch.py'), run_name='__main__')
    elif entry == 'worker':
        # Stop before stdout redirection or any native FD mutation.
        with patch.object(os, 'dup', lambda fd: at_dispatch('worker')):
            runpy.run_path(str(repo / 'pm/worker.py'), run_name='__main__')
    else:
        toolchain = str(repo / 'scripts/bundles/desktop_toolchain.py')
        sys.argv = [toolchain, 'desktop-worker.py', '--worker']
        real_run_path = runpy.run_path
        def dispatch(path, *, run_name):
            assert path == 'desktop-worker.py' and run_name == '__main__'
            at_dispatch('desktop')
        runpy.run_path = dispatch
        real_run_path(toolchain, run_name='__main__')
except BoundaryReached:
    pass
else:
    raise AssertionError('dispatch boundary not reached')
""", entry, str(repo)], cwd=tmp_path,
        capture_output=True, text=True, timeout=30, check=False)
    assert child.returncode == 0, child.stdout + child.stderr


@contextmanager
def _private_https_server(tmp_path: Path) -> Iterator[tuple[Any, Path]]:
    """A TLS server no public certificate store has ever seen.

    Yields ``(server, ca)``: the running server, and the PEM of the CA that signed
    its certificate — the only bundle that can trust it.
    """
    from datetime import datetime, timedelta
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from ipaddress import ip_address
    import ssl
    import threading

    from cryptography import x509
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import rsa
    from cryptography.x509.oid import NameOID

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Private provider")])
    now = datetime.now(UTC)
    cert = (x509.CertificateBuilder().subject_name(subject).issuer_name(subject)
            .public_key(key.public_key()).serial_number(x509.random_serial_number())
            .not_valid_before(now - timedelta(days=1)).not_valid_after(now + timedelta(days=1))
            .add_extension(x509.BasicConstraints(ca=True, path_length=None), critical=True)
            .add_extension(x509.SubjectAlternativeName([x509.IPAddress(ip_address("127.0.0.1"))]), critical=False)
            # macOS Security.framework rejects a server cert without these ("not permitted
            # for this usage"); OpenSSL-backed platforms accept it either way.
            .add_extension(x509.KeyUsage(digital_signature=True, key_encipherment=True, key_cert_sign=True,
                                         content_commitment=False, data_encipherment=False, key_agreement=False,
                                         crl_sign=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.ExtendedKeyUsage([x509.oid.ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .sign(key, hashes.SHA256()))
    ca = tmp_path / "provider-ca.pem"
    private = tmp_path / "provider.key"
    ca.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    private.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                          serialization.NoEncryption()))

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"private provider")

        def log_message(self, format, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    # Earlier tests may have injected truststore; its wrapper is client-only.
    from agent.ssl_verify import _stdlib_ssl_context_class
    context = _stdlib_ssl_context_class()(ssl.PROTOCOL_TLS_SERVER)
    context.load_cert_chain(ca, private)
    server.socket = context.wrap_socket(server.socket, server_side=True)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server, ca
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _child_env(tmp_path: Path) -> dict[str, str]:
    """A subprocess environment with no inherited TLS overrides."""
    import os

    home = tmp_path / "home"
    home.mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(HOME=str(tmp_path), HERMES_HOME=str(home), NO_PROXY="127.0.0.1")
    for key in ("SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
        env.pop(key, None)
    return env


def test_explicit_provider_ca_replaces_platform_trust_on_real_https(tmp_path):
    """A private endpoint trusts only its provider CA, never a global fallback."""
    import subprocess
    import sys

    with _private_https_server(tmp_path) as (server, ca):
        script = """
import httpx, sys
from agent.ssl_verify import resolve_httpx_verify
url, ca = sys.argv[1:]
try:
    httpx.get(url, verify=resolve_httpx_verify(), timeout=5)
except httpx.ConnectError:
    pass
else:
    raise AssertionError('unconfigured platform store trusted private provider')
response = httpx.get(url, verify=resolve_httpx_verify(ca_bundle=ca), timeout=5)
assert response.content == b'private provider', response
"""
        child = subprocess.run(
            [sys.executable, "-c", script, f"https://127.0.0.1:{server.server_port}/", str(ca)],
            env=_child_env(tmp_path), capture_output=True, text=True, timeout=30, check=False,
        )
        assert child.returncode == 0, child.stdout + child.stderr


def test_exported_bundle_reaches_provider_clients_on_a_store_backed_platform(tmp_path):
    """An exported ``SSL_CERT_FILE`` bundle still reaches provider clients.

    On a store-backed platform (macOS Security.framework, Windows CryptoAPI)
    truststore verifies against the context's loaded anchors plus the OS store —
    it never consults OpenSSL's ``SSL_CERT_FILE`` path. Dropping the bundle when
    ``SSL_CERT_FILE`` is exported therefore breaks every model call behind a
    TLS-inspecting proxy on those platforms, which is what this models: the
    platform step is stubbed down to the store-backed shape, so the only way the
    private CA can be trusted is a context that carries it.
    """
    import subprocess
    import sys

    with _private_https_server(tmp_path) as (server, ca):
        env = _child_env(tmp_path)
        env["SSL_CERT_FILE"] = str(ca)
        script = """
import contextlib, sys
try:
    import truststore._api as truststore_api
except ImportError:
    sys.exit(77)  # no platform verifier: OpenSSL reads SSL_CERT_FILE itself
import httpx
from agent.ssl_verify import install_truststore, resolve_httpx_verify


@contextlib.contextmanager
def _store_backed(ctx):
    yield


truststore_api._configure_context = _store_backed
assert install_truststore() is True
response = httpx.get(sys.argv[1], verify=resolve_httpx_verify(), timeout=5)
assert response.content == b'private provider', response
"""
        child = subprocess.run(
            [sys.executable, "-c", script, f"https://127.0.0.1:{server.server_port}/"],
            env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        if child.returncode == 77:
            pytest.skip("truststore unavailable: the OpenSSL fallback reads SSL_CERT_FILE itself")
        assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.platforms("any")  # the Windows and macOS verifiers are the ones that never read the variable
def test_exported_bundle_is_trusted_by_provider_clients_on_real_https(tmp_path):
    """Over real TLS: a server whose chain ends in a CA that only ``SSL_CERT_FILE`` names (a
    TLS-inspecting proxy's CA that is not installed in the OS store) is reachable through the
    ``verify`` provider clients get.

    On Windows and macOS that takes the bundle loaded on the context: CryptoAPI and
    Security.framework verify against the OS store plus the context's own certificates. On
    Linux the request succeeds with or without it, because truststore's OpenSSL backend loads
    OpenSSL's default paths and OpenSSL reads ``SSL_CERT_FILE`` there itself; the test runs
    there too, to pin that the bundle stays trusted. A provider ``ssl_ca_cert`` still replaces
    that trust, exported bundle included.
    """
    import subprocess
    import sys

    with _private_https_server(tmp_path) as (server, ca):
        script = """
import certifi, httpx, sys
from agent.ssl_verify import resolve_httpx_verify
url = sys.argv[1]
response = httpx.get(url, verify=resolve_httpx_verify(), timeout=5)
assert response.content == b'private provider', response
try:
    httpx.get(url, verify=resolve_httpx_verify(ca_bundle=certifi.where()), timeout=5)
except httpx.ConnectError:
    pass
else:
    raise AssertionError('a provider ssl_ca_cert did not replace the exported bundle')
"""
        env = _child_env(tmp_path)
        env["SSL_CERT_FILE"] = str(ca)
        child = subprocess.run(
            [sys.executable, "-c", script, f"https://127.0.0.1:{server.server_port}/"],
            env=env, capture_output=True, text=True, timeout=30, check=False,
        )
        assert child.returncode == 0, child.stdout + child.stderr


def test_explicit_bundle_works_without_truststore():
    """A provider ``ssl_ca_cert`` on an interpreter without truststore
    (3.11–3.13 bridge installs) must still yield a verifying context built
    on that bundle, not an import error at client construction."""
    import subprocess
    import sys

    child = subprocess.run([sys.executable, "-c", """
import sys, ssl, certifi
sys.modules['truststore'] = None
from agent.ssl_verify import resolve_httpx_verify
ctx = resolve_httpx_verify(ca_bundle=certifi.where())
assert isinstance(ctx, ssl.SSLContext), ctx
assert ctx.verify_mode == ssl.CERT_REQUIRED and ctx.check_hostname
assert ctx.cert_store_stats()['x509_ca'] > 0
"""], capture_output=True, text=True, timeout=30, check=False)
    assert child.returncode == 0, child.stderr


# ---------------------------------------------------------------------------
# An install environment replaced under a live process: certifi's path dies
# ---------------------------------------------------------------------------


class _Rotation(NamedTuple):
    """One install-environment rotation, as the live process sees it."""

    module: Any
    """The certifi imported from the environment that was then deleted."""
    stale_package: Path
    """``env-a/certifi`` — gone from disk, still the path certifi reports."""
    live_package: Path | None
    """``env-b/certifi`` when a replacement was installed, else ``None``."""


def _stand_in_certifi_env(root: Path, name: str, bundle: bytes) -> Path:
    """A byte-for-byte copy of the INSTALLED certifi package.

    The stand-in has to be the real package, not a file that recomputes its own path
    on every call: certifi's ``where`` lives in ``certifi.core`` and caches the
    resolved path in a module global, and clearing that caching is exactly what a
    repair has to do. A single-file stand-in passes while the real package stays
    broken.
    """
    import shutil

    import certifi as installed

    package = root / name / "certifi"
    shutil.copytree(Path(installed.__file__).parent, package,
                    ignore=shutil.ignore_patterns("__pycache__"))
    (package / "cacert.pem").write_bytes(bundle)  # a real PEM: contexts must load it
    return package


def _client_ssl_context(client):
    """The context httpx built for this client's connection pool."""
    from typing import cast

    return cast(Any, client._transport)._pool._ssl_context


def _rotated_certifi(tmp_path: Path, monkeypatch, *, replacement: bool) -> _Rotation:
    """Delete the environment directory the imported certifi points into.

    The package manager's rotation without a package manager: certifi is imported
    from ``env-a``, then that directory is removed. ``replacement`` adds the
    identical package the manager would have installed as ``env-b``.
    """
    import importlib
    import shutil
    import sys

    import certifi as real_certifi
    import requests.utils

    bundle = Path(real_certifi.where()).read_bytes()  # a real PEM: contexts must load it
    stale = _stand_in_certifi_env(tmp_path, "env-a", bundle)
    live = None
    if replacement:
        live = _stand_in_certifi_env(tmp_path, "env-b", bundle)
        monkeypatch.syspath_prepend(str(live.parent))
    monkeypatch.syspath_prepend(str(stale.parent))
    for name in [n for n in sys.modules if n == "certifi" or n.startswith("certifi.")]:
        monkeypatch.delitem(sys.modules, name, raising=False)
    importlib.invalidate_caches()
    stand_in = importlib.import_module("certifi")
    monkeypatch.setitem(sys.modules, "certifi", stand_in)
    assert Path(stand_in.where()).parent == stale
    # requests froze its default bundle path from the same certifi at import.
    monkeypatch.setattr(requests.utils, "DEFAULT_CA_BUNDLE_PATH", stand_in.where())
    shutil.rmtree(stale)
    assert not Path(stand_in.where()).exists()
    return _Rotation(stand_in, stale, live)


def _ssl_verify_warnings(caplog) -> list:
    return [record for record in caplog.records if record.name == "agent.ssl_verify"]


def test_replaced_install_environment_re_resolves_certifi_in_place(tmp_path, monkeypatch, caplog, no_ca_env):
    """A process that outlives an environment rotation holds certifi's path into the
    deleted directory, and httpx builds every SSL context through it. The package is
    re-imported against the live ``sys.path``, so client construction succeeds again
    for this process and every other certifi consumer in it."""
    import logging
    import ssl
    import sys

    import httpx

    rotation = _rotated_certifi(tmp_path, monkeypatch, replacement=True)
    stale_core = sys.modules["certifi.core"]

    with caplog.at_level(logging.WARNING, logger="agent.ssl_verify"):
        verify = resolve_httpx_verify()

    assert verify is True  # httpx's own default, now backed by a bundle that exists
    with httpx.Client(verify=verify) as client:  # the construction that raised FileNotFoundError
        assert _client_ssl_context(client).verify_mode == ssl.CERT_REQUIRED
    # The repair reaches certifi itself, not just this call's return value: httpx
    # resolves verify=True through certifi.where() at every construction.
    assert rotation.live_package is not None
    live_bundle = Path(sys.modules["certifi"].where())
    assert sys.modules["certifi"] is not rotation.module
    assert sys.modules["certifi.core"] is not stale_core
    assert live_bundle.is_file() and live_bundle.parent.resolve() == rotation.live_package.resolve()
    live_core_file = Path(str(getattr(sys.modules["certifi.core"], "__file__", "")))
    assert live_core_file.parent.resolve() == rotation.live_package.resolve()
    logged = _ssl_verify_warnings(caplog)
    assert len(logged) == 1 and "re-resolved" in logged[0].getMessage()
    assert str(rotation.stale_package) in logged[0].getMessage()


def test_rotation_repair_and_warning_happen_once(tmp_path, monkeypatch, caplog, no_ca_env):
    """A gateway builds a TLS client per turn, per cron run and per model-metadata
    fetch: the repair re-executes third-party module code, so it — and the single
    warning an operator needs — must not repeat per client."""
    import logging

    from agent import ssl_verify

    _rotated_certifi(tmp_path, monkeypatch, replacement=True)
    reloads: list[int] = []
    real_reload = ssl_verify._reload_certifi_bundle

    def counting_reload():
        reloads.append(1)
        return real_reload()

    monkeypatch.setattr(ssl_verify, "_reload_certifi_bundle", counting_reload)

    with caplog.at_level(logging.WARNING, logger="agent.ssl_verify"):
        for _ in range(5):
            assert ssl_verify.resolve_httpx_verify() is True
            ssl_verify.requests_verify()

    assert len(reloads) == 1
    assert len(_ssl_verify_warnings(caplog)) == 1


def test_unrecoverable_bundle_hands_over_the_platform_context(tmp_path, monkeypatch, caplog, no_ca_env):
    """Nothing left to re-resolve: the platform store is handed over instead of
    raising, which is the difference between a degraded process and a fleet-wide
    TLS outage that only a restart clears."""
    import logging
    import ssl

    import httpx

    from agent import ssl_verify

    _rotated_certifi(tmp_path, monkeypatch, replacement=False)
    attempts: list[int] = []

    def unrecoverable() -> None:
        attempts.append(1)  # the answer this stand-in gives is None

    monkeypatch.setattr(ssl_verify, "_reload_certifi_bundle", unrecoverable)

    verify: Any = None
    with caplog.at_level(logging.WARNING, logger="agent.ssl_verify"):
        for _ in range(5):
            verify = resolve_httpx_verify()

    assert isinstance(verify, ssl.SSLContext)
    assert len(attempts) == 1  # a dead path is not re-probed per client
    logged = _ssl_verify_warnings(caplog)
    assert len(logged) == 1 and "could not be re-resolved" in logged[0].getMessage()
    with httpx.Client(verify=verify) as client:
        assert _client_ssl_context(client).verify_mode == ssl.CERT_REQUIRED


def test_requests_verify_hands_over_a_bundle_that_exists(tmp_path, monkeypatch, no_ca_env):
    """``requests`` freezes its default bundle path when it is imported, so no reload
    can reach it: its call sites ask for a live bundle instead."""
    from agent import ssl_verify

    rotation = _rotated_certifi(tmp_path, monkeypatch, replacement=True)

    verify = ssl_verify.requests_verify()

    assert rotation.live_package is not None
    assert Path(str(verify)).resolve() == (rotation.live_package / "cacert.pem").resolve()
    assert Path(str(verify)).is_file()


def test_requests_verify_never_hands_over_the_deleted_bundle(tmp_path, monkeypatch, no_ca_env):
    """With nothing re-resolvable the answer is OpenSSL's own bundle, or requests'
    own default — never the path the rotation deleted."""
    from agent import ssl_verify

    rotation = _rotated_certifi(tmp_path, monkeypatch, replacement=False)
    dead = rotation.module.where()
    monkeypatch.setattr(ssl_verify, "_reload_certifi_bundle", lambda: None)

    verify = ssl_verify.requests_verify()

    assert str(verify) != dead
    assert verify is True or Path(str(verify)).exists()


def test_rotated_process_keeps_trusting_the_bundle_it_was_configured_with(tmp_path):
    """End to end over real TLS: a process whose install environment was replaced
    still builds a client that trusts the CA it was configured with.

    The private server is trusted by the rotated bundle and by nothing else, so a
    process that fell back to the platform store — or that kept pointing into the
    deleted directory — cannot complete this request.
    """
    import subprocess
    import sys

    with _private_https_server(tmp_path) as (server, ca):
        bundle = ca.read_bytes()
        stale = _stand_in_certifi_env(tmp_path, "env-a", bundle)
        live = _stand_in_certifi_env(tmp_path, "env-b", bundle)
        script = """
import shutil, sys
from pathlib import Path
url, env_a, env_b = sys.argv[1:4]
sys.path.insert(0, env_a)
import certifi
assert Path(certifi.where()).parent.resolve() == Path(env_a, 'certifi').resolve(), certifi.where()
sys.path.insert(0, env_b)
sys.path.remove(env_a)
shutil.rmtree(env_a)
import httpx
from agent.ssl_verify import resolve_httpx_verify
response = httpx.get(url, verify=resolve_httpx_verify(), timeout=5)
assert response.content == b'private provider', response.content
live = Path(sys.modules['certifi'].where())
assert live.is_file() and live.parent.resolve() == Path(env_b, 'certifi').resolve(), live
"""
        child = subprocess.run(
            [sys.executable, "-c", script, f"https://127.0.0.1:{server.server_port}/",
             str(stale.parent), str(live.parent)],
            env=_child_env(tmp_path), capture_output=True, text=True, timeout=60, check=False,
        )
        assert child.returncode == 0, child.stdout + child.stderr


def test_requests_verify_keeps_requests_own_ca_overrides(monkeypatch, no_ca_env):
    """requests reads ``REQUESTS_CA_BUNDLE`` only for ``verify=True``; a healthy install
    or a configured override must keep it, or a proxy CA stops being trusted."""
    from agent import ssl_verify

    assert ssl_verify.requests_verify() is True
    monkeypatch.setenv("REQUESTS_CA_BUNDLE", "/corp/proxy-ca.pem")
    monkeypatch.setattr("requests.utils.DEFAULT_CA_BUNDLE_PATH", "/gone/cacert.pem")
    assert ssl_verify.requests_verify() is True



def test_requests_verify_hands_over_the_platform_store_without_openssl_files(tmp_path, monkeypatch, no_ca_env):
    """Windows: requests' frozen bundle is gone, certifi cannot be re-derived and OpenSSL has no
    cafile/capath. ``True`` would make requests raise on the dead path, so the OS store goes over
    as a PEM bundle that requests accepts."""
    import ssl
    from types import SimpleNamespace

    import requests

    from agent import ssl_verify

    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("REQUESTS_CA_BUNDLE", raising=False)
    monkeypatch.delenv("CURL_CA_BUNDLE", raising=False)
    monkeypatch.setattr(ssl_verify, "_PLATFORM_STORE_BUNDLE", None)
    monkeypatch.setattr(ssl_verify, "certifi_bundle_path", lambda: None)
    monkeypatch.setattr("requests.utils.DEFAULT_CA_BUNDLE_PATH", str(tmp_path / "gone" / "cacert.pem"))
    monkeypatch.setattr(ssl, "get_default_verify_paths", lambda: SimpleNamespace(cafile=None, capath=None))
    # Windows enumerates its system store into the context; a Linux CA directory loads lazily and
    # lists nothing. Stand in a store holding one real root so the test means the same everywhere.
    import certifi

    pem = Path(certifi.where()).read_text().split("-----END CERTIFICATE-----")[0] + "-----END CERTIFICATE-----\n"
    root_der = ssl.PEM_cert_to_DER_cert(pem[pem.index("-----BEGIN CERTIFICATE-----"):])

    class _WindowsLikeStore(ssl.SSLContext):
        def get_ca_certs(self, binary_form=False):
            return [root_der]

    monkeypatch.setattr(ssl_verify, "_stdlib_ssl_context_class", lambda: _WindowsLikeStore)

    verify = ssl_verify.requests_verify()
    assert isinstance(verify, str) and Path(verify).is_relative_to(tmp_path / "home")
    assert "BEGIN CERTIFICATE" in Path(verify).read_text()
    # requests takes the bundle: the request fails on the closed port, not on a missing CA file.
    with pytest.raises(requests.exceptions.ConnectionError):
        requests.get("https://127.0.0.1:9/", verify=verify, timeout=2)


def test_platform_store_bundle_survives_an_unwritable_home(tmp_path, monkeypatch):
    """A full or read-only HERMES_HOME leaves requests_verify on its ``True`` fallback
    instead of raising the disk error out of the requests call site."""
    from agent import ssl_verify

    import ssl

    class _StoreWithACert(ssl.SSLContext):
        # A Linux CA directory loads lazily and lists nothing; give the store one cert so the
        # write (and its failure) is what decides the result.
        def get_ca_certs(self, binary_form=False):
            return [b"0"]

    blocker = tmp_path / "home"
    blocker.write_text("not a directory")  # mkdir(cache) under a file raises OSError
    monkeypatch.setenv("HERMES_HOME", str(blocker))
    monkeypatch.setattr(ssl_verify, "_PLATFORM_STORE_BUNDLE", None)
    monkeypatch.setattr(ssl_verify, "_stdlib_ssl_context_class", lambda: _StoreWithACert)
    assert ssl_verify._platform_store_bundle() is None


def test_openssl_bundle_reload_is_memoized_per_context(tmp_path):
    """#139765: truststore's OpenSSL backend re-runs set_default_verify_paths()
    on the same inner context for every wrap_socket/wrap_bio, re-parsing the
    system CA bundle per connection — on the event loop for async clients.
    After install_truststore(), one context is configured once per bundle
    generation; a rotated bundle file reloads; contexts are not retained."""
    import importlib.util
    import os
    import subprocess
    import sys

    if importlib.util.find_spec("truststore") is None:
        pytest.skip("truststore not installed (3.11-3.13 bridge installs)")

    bundle = tmp_path / "ca-bundle.pem"
    bundle.write_bytes(b"# initial bundle\n")
    script = """
import contextlib, gc, ssl, sys, weakref

import truststore
from truststore import _api

calls = []

@contextlib.contextmanager
def openssl_configure(ctx):
    calls.append(ctx)
    yield

openssl_configure.__module__ = "truststore._openssl"
real_configure = _api._configure_context
_api._configure_context = openssl_configure

from agent.ssl_verify import install_truststore
assert install_truststore() is True
wrapped = _api._configure_context
assert wrapped is not openssl_configure and wrapped is not real_configure

def connect(context):
    context.wrap_bio(ssl.MemoryBIO(), ssl.MemoryBIO(), server_hostname="localhost")

pool_context = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
for _ in range(3):
    connect(pool_context)
assert len(calls) == 1, calls  # one bundle load per context, not per connection

with open(sys.argv[1], "ab") as fh:
    fh.write(b"# rotated bundle\\n")
connect(pool_context)
assert len(calls) == 2, calls  # a changed bundle file reloads

second = truststore.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
connect(second)
assert len(calls) == 3  # a fresh context still configures itself

inner = weakref.ref(calls[0])
del pool_context
calls.clear()
gc.collect()
assert inner() is None  # the memo never keeps a context alive
"""
    env = os.environ.copy()
    env.pop("SSL_CERT_DIR", None)
    env["SSL_CERT_FILE"] = str(bundle)
    child = subprocess.run(
        [sys.executable, "-c", script, str(bundle)],
        env=env, capture_output=True, text=True, timeout=60, check=False,
    )
    assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.platforms("macos", "windows")  # Linux runs the OpenSSL backend, memoized above
def test_platform_verifier_backends_are_left_alone():
    """macOS/Windows trust via the platform verifier has no per-connection
    bundle reload; install_truststore() must not touch those backends."""
    import importlib.util
    import subprocess
    import sys

    if importlib.util.find_spec("truststore") is None:
        pytest.skip("truststore not installed (3.11-3.13 bridge installs)")

    child = subprocess.run([sys.executable, "-c", """
from truststore import _api
original = _api._configure_context
from agent.ssl_verify import install_truststore
assert install_truststore() is True
assert _api._configure_context is original
assert getattr(_api._configure_context, "__module__", "") != "truststore._openssl"
"""], capture_output=True, text=True, timeout=30, check=False)
    assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.platforms("linux")  # the OpenSSL backend that reloads per connection
def test_memoized_context_still_verifies_and_picks_up_a_changed_bundle(tmp_path):
    """Real handshakes through ONE truststore context whose trust comes from the bundle OpenSSL's
    defaults name (``SSL_CERT_FILE``): a host signed by a CA outside the bundle is refused, a
    second connection still verifies, and a CA appended to the bundle afterwards is trusted on
    the same context, so the memo reloads a changed bundle instead of freezing the first load."""
    import importlib.util
    import subprocess
    import sys

    if importlib.util.find_spec("truststore") is None:
        pytest.skip("truststore not installed (3.11-3.13 bridge installs)")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with _private_https_server(tmp_path / "a") as (server_a, ca_a), \
            _private_https_server(tmp_path / "b") as (server_b, ca_b):
        bundle = tmp_path / "bundle.pem"
        bundle.write_bytes(ca_a.read_bytes())
        script = """
import socket, ssl, sys
from agent.ssl_verify import install_truststore
assert install_truststore() is True
port_a, port_b, bundle, ca_b = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
ctx = ssl.create_default_context()

def handshake(port):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
        with ctx.wrap_socket(raw, server_hostname="127.0.0.1"):
            return True

assert handshake(port_a) and handshake(port_a)
try:
    handshake(port_b)
except ssl.SSLCertVerificationError:
    pass
else:
    raise AssertionError("a CA outside the bundle was trusted")
with open(bundle, "ab") as fh, open(ca_b, "rb") as extra:
    fh.write(extra.read())
assert handshake(port_b), "the appended CA was not loaded"
"""
        env = _child_env(tmp_path)
        env["SSL_CERT_FILE"] = str(bundle)
        child = subprocess.run(
            [sys.executable, "-c", script, str(server_a.server_port), str(server_b.server_port),
             str(bundle), str(ca_b)],
            env=env, capture_output=True, text=True, timeout=60, check=False,
        )
        assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.platforms("linux")  # the OpenSSL backend's distro-candidate fallback
def test_memoized_context_picks_up_a_changed_distro_fallback_bundle(tmp_path):
    """With no usable OpenSSL default (``SSL_CERT_FILE`` missing, ``SSL_CERT_DIR`` empty) truststore
    loads the first existing distro candidate bundle. A CA appended to that bundle must be trusted
    on the same context: the memo has to notice the fallback file changing, not only the defaults."""
    import importlib.util
    import subprocess
    import sys

    if importlib.util.find_spec("truststore") is None:
        pytest.skip("truststore not installed (3.11-3.13 bridge installs)")
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    (tmp_path / "empty_dir").mkdir()
    with _private_https_server(tmp_path / "a") as (server_a, ca_a), \
            _private_https_server(tmp_path / "b") as (server_b, ca_b):
        bundle = tmp_path / "distro.pem"
        bundle.write_bytes(ca_a.read_bytes())
        script = """
import socket, ssl, sys
port_a, port_b, bundle, ca_b = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
import truststore._openssl
truststore._openssl._CA_FILE_CANDIDATES[:] = [bundle]  # stand-in for /etc/ssl/certs/...
from agent.ssl_verify import install_truststore
assert install_truststore() is True
defaults = ssl.get_default_verify_paths()
assert defaults.cafile is None, defaults  # the fallback path is the one in force
ctx = ssl.create_default_context()

def handshake(port):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
        with ctx.wrap_socket(raw, server_hostname="127.0.0.1"):
            return True

assert handshake(port_a) and handshake(port_a)
try:
    handshake(port_b)
except ssl.SSLCertVerificationError:
    pass
else:
    raise AssertionError("a CA outside the fallback bundle was trusted")
with open(bundle, "ab") as fh, open(ca_b, "rb") as extra:
    fh.write(extra.read())
assert handshake(port_b), "the CA appended to the fallback bundle was not loaded"
"""
        env = _child_env(tmp_path)
        env["SSL_CERT_FILE"] = str(tmp_path / "missing.pem")
        env["SSL_CERT_DIR"] = str(tmp_path / "empty_dir")
        child = subprocess.run(
            [sys.executable, "-c", script, str(server_a.server_port), str(server_b.server_port),
             str(bundle), str(ca_b)],
            env=env, capture_output=True, text=True, timeout=60, check=False,
        )
        assert child.returncode == 0, child.stdout + child.stderr


@pytest.mark.platforms("linux")
def test_memoized_context_reloads_same_size_bundle_with_preserved_mtime(tmp_path):
    """#139765: an in-place CA replacement can preserve size and mtime.

    An installer restoring timestamps may write a new trusted root without
    changing the four stat fields in the memo. A pooled context must still
    trust that root on its next connection, as truststore's original
    per-connection configure path did.
    """
    import subprocess
    import sys

    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    with _private_https_server(tmp_path / "a") as (server_a, ca_a), \
            _private_https_server(tmp_path / "b") as (server_b, ca_b):
        first_ca, second_ca = ca_a.read_bytes(), ca_b.read_bytes()
        bundle_size = max(len(first_ca), len(second_ca))
        bundle = tmp_path / "ca-bundle.pem"
        bundle.write_bytes(first_ca.ljust(bundle_size, bytes([10])))
        script = """
import os, socket, ssl, sys
from pathlib import Path
from agent.ssl_verify import install_truststore

port_a, port_b = int(sys.argv[1]), int(sys.argv[2])
bundle, next_ca = Path(sys.argv[3]), Path(sys.argv[4])
bundle_size = int(sys.argv[5])
assert install_truststore() is True
assert ssl.get_default_verify_paths().cafile == str(bundle)
ctx = ssl.create_default_context()

def handshake(port):
    with socket.create_connection(("127.0.0.1", port), timeout=5) as raw:
        with ctx.wrap_socket(raw, server_hostname="127.0.0.1"):
            pass

handshake(port_a)
try:
    handshake(port_b)
except ssl.SSLCertVerificationError:
    pass
else:
    raise AssertionError("the new CA was trusted before the bundle changed")

before = bundle.stat()
with bundle.open("r+b") as file:
    file.write(next_ca.read_bytes().ljust(bundle_size, bytes([10])))
    file.truncate()
os.utime(bundle, ns=(before.st_atime_ns, before.st_mtime_ns))
after = bundle.stat()
assert (before.st_mtime_ns, before.st_size, before.st_ino, before.st_dev) == (
    after.st_mtime_ns, after.st_size, after.st_ino, after.st_dev
)
assert before.st_ctime_ns != after.st_ctime_ns, "in-place rewrite did not advance ctime"
handshake(port_b)  # the same pooled context must load the newly trusted CA
"""
        env = _child_env(tmp_path)
        env["SSL_CERT_FILE"] = str(bundle)
        child = subprocess.run(
            [sys.executable, "-c", script, str(server_a.server_port), str(server_b.server_port),
             str(bundle), str(ca_b), str(bundle_size)],
            env=env, capture_output=True, text=True, timeout=60, check=False,
        )
        assert child.returncode == 0, child.stdout + child.stderr


def test_build_client_ssl_context_preserves_stdlib_context_after_truststore(tmp_path: Path) -> None:
    """Explicit-CA/mTLS contexts preserve stdlib contexts across truststore injection and fail closed on missing CA."""
    import certifi
    from agent import ssl_verify

    ssl_verify.install_truststore()
    explicit_ctx = ssl_verify.build_client_ssl_context(ssl_verify=certifi.where())
    assert isinstance(explicit_ctx, ssl_verify._stdlib_ssl_context_class())
    assert ssl_verify.build_client_ssl_context(ssl_verify=explicit_ctx) is explicit_ctx
    with pytest.raises(FileNotFoundError):
        ssl_verify.build_client_ssl_context(ssl_verify=str(tmp_path / "missing-ca.pem"))
