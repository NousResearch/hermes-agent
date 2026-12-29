"""TLS trust for Hermes. One authority, one trust source.

Trust comes from the platform verifier via ``truststore``: CryptoAPI on
Windows, Security.framework on macOS, and OpenSSL's own store (with a
distro candidate sweep) on Linux. That is the machine's real answer to
"is this chain valid", so a corporate MITM root installed by MDM, an
internal CA, and a locked-down NixOS box all work with no configuration.

``install_truststore()`` runs once at process start and patches
``ssl.SSLContext`` process-wide, so every stack that builds a default
context inherits it — httpx, requests/urllib3, aiohttp, AND the stdlib
``urllib.request`` call sites (the llama.cpp engine download among them)
that a certifi-only or requests-only approach never reached.

An exported ``SSL_CERT_FILE`` bundle is trusted ON TOP of the platform
store; only EXPLICIT PER-PROVIDER CONFIG replaces that trust:
``ssl_ca_cert`` (a self-signed or internal endpoint's bundle) and
``ssl_verify: false`` (local development). Those are deliberate
statements about one endpoint, not an ambient guess about the machine.
"""

from __future__ import annotations

import contextlib
import logging
import os
import ssl
import sys
import threading
import weakref
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

logger = logging.getLogger(__name__)

_installed: bool | None = None


def install_truststore() -> bool:
    """Point every default SSLContext at the OS trust store. Idempotent.

    Returns True when the platform verifier is in force. A False return
    means truststore could not load (an unsupported platform, or a
    stripped payload); TLS still works off OpenSSL's compiled-in paths,
    it just won't see certificates the OS trusts.

    Call before the first HTTPS client is constructed.
    """
    global _installed
    if _installed is not None:
        return _installed
    try:
        import truststore

        _inject_into_ssl(truststore)
        _memoize_openssl_bundle_reload()
        _installed = True
        logger.debug("TLS trust: platform store (truststore)")
    except Exception as exc:
        _installed = False
        logger.warning(
            "truststore unavailable (%s); falling back to OpenSSL's default "
            "trust paths. Certificates trusted only by the OS store — a "
            "corporate root, for instance — will not verify.",
            exc,
        )
    return _installed


# The HTTP clients ``truststore.inject_into_ssl()`` re-points, importing each to do it.
_INJECTED_CLIENTS = ("urllib3", "requests")


def _inject_into_ssl(truststore: Any) -> None:
    """``truststore.inject_into_ssl()``, its client half deferred to the first client import.

    The full injection imports urllib3 and requests (~60 ms) to rebind their copies of the class,
    which most CLI commands never load. Rebinding ``ssl.SSLContext`` is the injection's first step
    (truststore is pinned) and all a not-yet-imported client needs; the whole injection runs again
    as soon as one of them has loaded, so a process that uses either ends in the same state.
    """
    if any(name in sys.modules for name in _INJECTED_CLIENTS):
        truststore.inject_into_ssl()
        return
    ssl.SSLContext = truststore.SSLContext  # type: ignore[misc]
    sys.meta_path.insert(0, _InjectOnClientImport(truststore.inject_into_ssl))


def _initializing(name: str) -> bool:
    return bool(getattr(getattr(sys.modules.get(name), "__spec__", None), "_initializing", False))


class _InjectOnClientImport:
    """Meta-path hook: run ``inject`` once a client in ``_INJECTED_CLIENTS`` has executed.

    A client imported inside the other's import (requests loads urllib3) waits for the outer one,
    since ``inject`` imports both. The hook leaves ``sys.meta_path`` before injecting, and the module
    keeps its own loader.
    """

    def __init__(self, inject: Any) -> None:
        self._inject = inject

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        if name not in _INJECTED_CLIENTS:
            return None
        for finder in sys.meta_path:
            find = getattr(finder, "find_spec", None) if finder is not self else None
            spec = find(name, path, target) if find is not None else None
            if spec is not None:
                break
        else:
            return None
        if spec.loader is not None and hasattr(spec.loader, "exec_module"):
            spec.loader = _ExecThenInject(spec.loader, name, self)
        return spec

    def loaded(self, name: str) -> None:
        if any(_initializing(other) for other in _INJECTED_CLIENTS if other != name):
            return
        with contextlib.suppress(ValueError):
            sys.meta_path.remove(self)
        self._inject()


class _ExecThenInject:
    def __init__(self, loader: Any, name: str, hook: _InjectOnClientImport) -> None:
        self._loader, self._name, self._hook = loader, name, hook

    def create_module(self, spec: Any) -> Any:
        return self._loader.create_module(spec)

    def exec_module(self, module: Any) -> None:
        module.__loader__ = module.__spec__.loader = self._loader
        self._loader.exec_module(module)
        self._hook.loaded(self._name)


_openssl_bundle_state: weakref.WeakKeyDictionary[ssl.SSLContext, tuple] = weakref.WeakKeyDictionary()


def _stat_identity(path: Optional[str]) -> Optional[tuple]:
    if not path:
        return None
    try:
        st = os.stat(path)
    except OSError:
        return None
    return (st.st_mtime_ns, st.st_size, st.st_ino, st.st_dev, st.st_ctime_ns)


def _openssl_trust_signature(fallback_candidates: Iterable[str] = ()) -> tuple:
    """Identity of the CA sources truststore's OpenSSL backend would load.

    ``cafile``/``capath`` come from ``ssl.get_default_verify_paths()`` (env
    vars or OpenSSL's compiled-in paths); the stat tuple notices a bundle
    file being replaced behind our back. When those defaults are unusable,
    truststore loads the first existing distro candidate instead, so that
    file is part of the signature too (an unused candidate changing only
    costs one extra reload).
    """
    defaults = ssl.get_default_verify_paths()
    fallback = next((path for path in fallback_candidates if os.path.isfile(path)), None)
    return (
        defaults.cafile, defaults.capath, fallback,
        _stat_identity(defaults.cafile), _stat_identity(defaults.capath), _stat_identity(fallback),
    )


def _memoize_openssl_bundle_reload() -> None:
    """Stop truststore's OpenSSL backend re-parsing the system CA bundle per connection.

    On Linux, ``truststore._openssl._configure_context`` runs
    ``ctx.set_default_verify_paths()`` on the same inner context for every
    ``wrap_socket``/``wrap_bio``, so each new TLS connection (Telegram
    heartbeat probes, provider clients, webhooks) pays a full bundle re-read
    — on the event loop for async clients. Loading is additive and
    idempotent, so a context configured against an unchanged bundle needs
    nothing more; only a bundle file actually changing triggers a reload.
    The platform verifier backends (macOS, Windows) have no such reload and
    are left alone, as is any truststore layout we don't recognize.
    """
    try:
        from truststore import _api, _openssl

        original = _api._configure_context
        if getattr(original, "__module__", None) != "truststore._openssl":
            return

        @contextlib.contextmanager
        def _configure_context_once(ctx: ssl.SSLContext) -> Iterator[None]:
            signature = _openssl_trust_signature(getattr(_openssl, "_CA_FILE_CANDIDATES", ()))
            # Unlocked on purpose: a racing first load merely repeats an
            # additive load; a lock here would serialize connection setup.
            if _openssl_bundle_state.get(ctx) == signature:
                yield
                return
            with original(ctx):
                _openssl_bundle_state[ctx] = signature
                yield

        _api._configure_context = _configure_context_once
        logger.debug("TLS trust: OpenSSL bundle load memoized per context")
    except Exception:
        # Private-API drift: the reload cost returns, correctness never changes.
        logger.debug("truststore OpenSSL bundle memo not installed", exc_info=True)


def _coerce_insecure(ssl_verify: Any) -> bool:
    if ssl_verify is False:
        return True
    if isinstance(ssl_verify, str) and ssl_verify.strip().lower() in {"false", "0", "no", "off"}:
        return True
    return False


_CA_CONTEXTS: dict[tuple[str | None, bool], ssl.SSLContext] = {}
_CA_CONTEXTS_LOCK = threading.Lock()


def _stdlib_ssl_context_class() -> type[ssl.SSLContext]:
    """The un-injected stdlib ``ssl.SSLContext``.

    An explicit bundle must REPLACE OS trust, and truststore's context falls
    back to the OS verifier whenever the loaded bundle rejects a chain — so
    the bundle context has to be built from the stdlib class. Once injected
    (here, or by pm.launch/pm.worker before this module loads) the only
    handle on it is truststore's own saved reference; when nothing is
    injected — truststore absent or not installed — ``ssl.SSLContext`` is
    already the stdlib class and truststore must not be imported at all.
    """
    if ssl.SSLContext.__module__ == "ssl":
        return ssl.SSLContext
    from truststore._ssl_constants import _original_SSLContext

    return _original_SSLContext


def _build_fresh_context(ca_path: str | None, union: bool = False) -> ssl.SSLContext:
    """Create a fresh (uncached) TLS client context following the same trust rules as ``_shared_context``."""
    if ca_path is not None and not union:
        ctx = _stdlib_ssl_context_class()(ssl.PROTOCOL_TLS_CLIENT)
    else:
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        if not _installed:
            ctx.load_default_certs()
    if ca_path is not None:
        ctx.load_verify_locations(cafile=ca_path)
    return ctx


def _shared_context(ca_path: str | None, union: bool = False) -> ssl.SSLContext:
    """A stable context identity lets clients reuse the existing transport pool.

    ``union`` adds ``ca_path`` to the platform store (the ``SSL_CERT_FILE``
    contract) instead of replacing it (a provider ``ssl_ca_cert``).
    """
    with _CA_CONTEXTS_LOCK:
        ctx = _CA_CONTEXTS.get((ca_path, union))
        if ctx is None:
            ctx = _build_fresh_context(ca_path, union=union)
            _CA_CONTEXTS[(ca_path, union)] = ctx
        return ctx


def platform_ssl_context() -> ssl.SSLContext:
    """The process-wide client context (cheap after the first call).

    An existing ``SSL_CERT_FILE`` bundle is trusted ON TOP of the platform store,
    as it was for httpx ``verify=True``; a missing or stale path falls back to
    the platform store alone.
    """
    install_truststore()
    ca = os.environ.get("SSL_CERT_FILE", "").strip()
    if ca and Path(ca).is_file():
        return _shared_context(str(Path(ca).resolve()), union=True)
    return _shared_context(None)


_STALE_BUNDLE_OUTCOMES: dict[str, Optional[str]] = {}
_STALE_BUNDLE_LOCK = threading.Lock()


def certifi_bundle_path() -> Optional[str]:
    """certifi's CA bundle path, re-derived when a rotation invalidated it.

    ``certifi.where()`` resolves its path once, against the ``certifi`` package on the
    ``sys.path`` of the moment it was first called, and caches it in ``certifi.core``:
    a process that outlives an install-environment rotation — the package manager
    creates a new environment directory and deletes the old one — keeps pointing into
    the deleted directory for the rest of its life, and every TLS client it builds
    afterwards fails. Re-importing the package against the live ``sys.path`` repairs it
    process-wide; when even that finds nothing, the platform store is the answer and
    never an exception.

    The repair, and its warning, happen ONCE per dead path: a gateway builds clients
    per turn, per cron run and per model-metadata fetch, so an un-cached reload here
    would re-execute third-party module code and re-log on every client it builds.

    Returns a bundle path that exists on disk, else ``None``.
    """
    try:
        import certifi
    except ImportError:
        return None
    stale = certifi.where()
    if Path(stale).is_file():
        return stale
    return _recover_bundle_once(stale)


def _recover_bundle_once(stale: str) -> Optional[str]:
    """Re-derive ``stale`` at most once, and report it at most once.

    A cached outcome is reused while it still holds (a re-derived path that exists, or
    an unrecoverable one); a later rotation dead-path is a new key and is repaired on
    its own.
    """
    with _STALE_BUNDLE_LOCK:
        if stale in _STALE_BUNDLE_OUTCOMES:
            cached = _STALE_BUNDLE_OUTCOMES[stale]
            if cached is None or Path(cached).is_file():
                return cached
        recovered = _reload_certifi_bundle()
        _STALE_BUNDLE_OUTCOMES[stale] = recovered
    if recovered is not None:
        logger.warning(
            "TLS trust: certifi's CA bundle %s no longer exists — the install "
            "environment it belongs to was replaced under this process; re-resolved "
            "to %s. TLS clients built before this point used the dead path.",
            stale,
            recovered,
        )
        return recovered
    logger.warning(
        "TLS trust: certifi's CA bundle %s no longer exists and certifi could not be "
        "re-resolved; using the platform trust store for the rest of this process.",
        stale,
    )
    return None


def _reload_certifi_bundle() -> Optional[str]:
    """Re-import certifi from the live ``sys.path`` so its ``where()`` follows it.

    ``importlib.reload`` on its own does NOT re-derive the path with the real package:
    ``certifi.where`` is ``certifi.core.where`` re-exported by ``__init__``, and ``core``
    caches the resolved path in a module global, so re-executing ``__init__`` re-binds
    ``where`` from the still-loaded ``core`` — the replaced directory, cached a second
    time. Only dropping the package and its submodules from ``sys.modules`` makes both
    files re-execute against the live ``sys.path``. They are put back when the import
    fails, so the process is never left without the ``certifi`` it already had.

    ``None`` when certifi was never imported or its package is gone from every
    ``sys.path`` entry — the caller then falls back to the platform store.
    """
    import importlib
    import sys

    if "certifi" not in sys.modules:
        return None
    # The replaced directory is gone; a finder holding a cached listing of it would
    # still resolve the old package.
    importlib.invalidate_caches()
    dropped = {
        name: sys.modules.pop(name)
        for name in [n for n in sys.modules if n == "certifi" or n.startswith("certifi.")]
    }
    try:
        path = importlib.import_module("certifi").where()
    except Exception as exc:  # the import re-executes third-party module code
        sys.modules.update(dropped)
        logger.debug("certifi could not be re-resolved: %s", exc, exc_info=True)
        return None
    return path if path and Path(path).is_file() else None


def requests_verify() -> bool | str:
    """``verify`` for a ``requests`` call in this process.

    ``requests`` resolves ``verify=True`` through ``DEFAULT_CA_BUNDLE_PATH``, a string
    frozen when ``requests`` was imported — the one certifi consumer a module reload
    cannot reach, so a rotated environment leaves every ``requests`` call raising
    ``OSError: Could not find a suitable TLS CA certificate bundle``. The live bundle
    (certifi's, re-derived; else OpenSSL's own default) keeps those calls working;
    ``True`` only when nothing resolves, which is requests' own default. A healthy
    install keeps ``True`` too: requests reads ``REQUESTS_CA_BUNDLE``/``CURL_CA_BUNDLE``
    only for ``verify=True``, and an explicit path would silently bypass a user's
    proxy CA.
    """
    from requests.utils import DEFAULT_CA_BUNDLE_PATH

    if os.environ.get("REQUESTS_CA_BUNDLE") or os.environ.get("CURL_CA_BUNDLE"):
        return True
    if Path(DEFAULT_CA_BUNDLE_PATH).is_file():
        return True
    bundle = certifi_bundle_path()
    if bundle:
        return bundle
    defaults = ssl.get_default_verify_paths()
    for candidate in (defaults.cafile, defaults.capath):
        if candidate and Path(candidate).exists():
            return candidate
    # Windows keeps its roots in the system store with no OpenSSL file, and ``True``
    # would send requests back to the dead frozen path: hand it the store as a bundle.
    return _platform_store_bundle() or True


_PLATFORM_STORE_BUNDLE: Optional[str] = None


def _platform_store_bundle() -> Optional[str]:
    """The OS store's CA certificates written once to a PEM file under HERMES_HOME."""
    global _PLATFORM_STORE_BUNDLE
    if _PLATFORM_STORE_BUNDLE and Path(_PLATFORM_STORE_BUNDLE).is_file():
        return _PLATFORM_STORE_BUNDLE
    ctx = _stdlib_ssl_context_class()(ssl.PROTOCOL_TLS_CLIENT)
    ctx.load_default_certs()
    certs = ctx.get_ca_certs(binary_form=True)
    if not certs:
        return None
    from hermes_constants import get_hermes_home
    from utils import atomic_write_text

    path = get_hermes_home() / "cache" / "platform-ca-bundle.pem"
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, "".join(ssl.DER_cert_to_PEM_cert(der) for der in certs))
    except OSError as exc:  # a full or read-only home must not replace the TLS fallback with a disk error
        logger.debug("platform CA bundle not written: %s", exc, exc_info=True)
        return None
    _PLATFORM_STORE_BUNDLE = str(path)
    return _PLATFORM_STORE_BUNDLE


def _default_verify() -> bool | ssl.SSLContext:
    """``verify`` for the platform default path.

    httpx resolves ``verify=True`` through ``certifi.where()`` at client construction,
    which raises ``FileNotFoundError`` on a bundle path a rotation deleted. Hand the
    platform context over instead when no bundle can be found; a re-derivable bundle
    keeps ``True`` — the module reload already repaired certifi process-wide.
    """
    return True if certifi_bundle_path() else _shared_context(None)


def resolve_httpx_verify(
    *,
    ca_bundle: Optional[str] = None,
    ssl_verify: Any = None,
    base_url: str = "",
) -> bool | ssl.SSLContext:
    """Resolve ``verify`` for an HTTP client.

    1. ``ssl_verify: false`` — verification off (local development only)
    2. explicit ``ca_bundle`` (the provider's ``ssl_ca_cert``) — that
       bundle INSTEAD of the platform store, for an endpoint whose chain
       the machine has no reason to trust
    3. an exported ``SSL_CERT_FILE``/``SSL_CERT_DIR`` — the platform context,
       with an existing ``SSL_CERT_FILE`` bundle trusted on top of it
       (``platform_ssl_context()``)
    4. ``True`` — the platform store, via the process-wide install, or the
       platform context when the certifi bundle this process resolved at
       import no longer exists (a replaced install environment)

    ``base_url`` is accepted for compatibility but may contain credentials, so it is never logged.
    """
    install_truststore()

    if _coerce_insecure(ssl_verify):
        logger.warning(
            "TLS certificate verification DISABLED (ssl_verify: false) for a custom provider endpoint — "
            "this is intended for local development only and is unsafe on any "
            "network you do not fully control."
        )
        return False

    effective_ca = (ca_bundle or "").strip()
    if effective_ca:
        path = Path(effective_ca).expanduser()
        if path.is_file():
            return _shared_context(str(path.resolve()))
        logger.warning(
            "ssl_ca_cert path does not exist: %s — using the OS trust store instead",
            effective_ca,
        )
    # HTTPX reads CA env vars before the injected verifier gets control. Pass
    # the platform context directly so stale paths cannot break construction;
    # proxy environment handling remains enabled. The exported bundle rides that
    # context ON TOP of the platform store (platform_ssl_context()'s contract):
    # a store-backed verifier (macOS, Windows) only ever sees the anchors loaded
    # on the context, never OpenSSL's env paths.
    if os.environ.get("SSL_CERT_FILE") or os.environ.get("SSL_CERT_DIR"):
        return platform_ssl_context()
    return _default_verify()


def build_client_ssl_context(
    *,
    ssl_verify: Any = True,
    client_cert: Any = None,
    base_url: str = "",
) -> bool | ssl.SSLContext:
    """Build an httpx ``verify=`` value that supports optional mTLS ``client_cert``.

    When ``client_cert`` is omitted, delegates straight to ``resolve_httpx_verify`` so
    normal callers share cached contexts and platform trust rules. When ``client_cert``
    is provided, constructs a fresh uncached ``SSLContext`` (never mutating shared pool
    contexts) and loads the client certificate chain onto it.
    """
    if isinstance(ssl_verify, (ssl.SSLContext, _stdlib_ssl_context_class())):
        if client_cert is None:
            return ssl_verify
        raise ValueError("Cannot attach client_cert to an already-constructed SSLContext")

    ca_bundle = ssl_verify if isinstance(ssl_verify, str) and not _coerce_insecure(ssl_verify) else None
    if ca_bundle:
        ca_path = Path(ca_bundle).expanduser()
        if not ca_path.is_file():
            raise FileNotFoundError(f"ssl_verify CA bundle path does not exist: {ca_bundle}")
        ca_bundle = str(ca_path.resolve())

    if client_cert is None:
        return resolve_httpx_verify(
            ca_bundle=ca_bundle,
            ssl_verify=False if _coerce_insecure(ssl_verify) else None,
            base_url=base_url,
        )

    install_truststore()
    if _coerce_insecure(ssl_verify):
        logger.warning(
            "TLS certificate verification DISABLED (ssl_verify: false) for %s — "
            "this is intended for local development only and is unsafe on any "
            "network you do not fully control.",
            base_url or "a custom client endpoint",
        )
        ctx = _stdlib_ssl_context_class()(ssl.PROTOCOL_TLS_CLIENT)
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
    elif ca_bundle:
        ctx = _build_fresh_context(ca_bundle, union=False)
    else:
        ca_env = os.environ.get("SSL_CERT_FILE", "").strip()
        if ca_env and Path(ca_env).is_file():
            ctx = _build_fresh_context(str(Path(ca_env).resolve()), union=True)
        else:
            ctx = _build_fresh_context(None)

    if isinstance(client_cert, tuple):
        ctx.load_cert_chain(*client_cert)
    else:
        ctx.load_cert_chain(client_cert)
    return ctx
