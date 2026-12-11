"""Security policy for credential-bearing stdlib urllib requests."""

from __future__ import annotations

import copy
import logging
import ssl
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from typing import Any, ClassVar

from agent.proxy_bypass import is_loopback_host

logger = logging.getLogger(__name__)

# Headers safe to forward to a different origin. Everything else is dropped:
# custom provider headers routinely carry credentials under arbitrary names.
_CROSS_ORIGIN_SAFE_HEADERS = frozenset({"accept", "user-agent"})
_DEFAULT_PORTS = {"http": 80, "https": 443}


def url_origin(url: str) -> tuple[str, str, int | None]:
    """Return a normalized (scheme, hostname, effective port) origin."""
    parsed = urllib.parse.urlparse(url)
    scheme = (parsed.scheme or "").lower()
    # ``parsed.port`` raises ValueError on malformed ports — let that fail the
    # request closed instead of collapsing it to a default.
    port = parsed.port
    return scheme, (parsed.hostname or "").lower().rstrip("."), port if port is not None else _DEFAULT_PORTS.get(scheme)


def require_tls_or_loopback(url: str) -> str:
    """Return ``url`` if a credential may be sent to it, else raise ``ValueError``.

    ``https``/``wss`` go anywhere; plaintext ``http``/``ws`` only to a loopback host (a local
    connector in development or tests), so a bearer or a minted secret never crosses the
    network unencrypted. Same rule as the RoomLink and Bitwarden endpoint checks."""
    parsed = urllib.parse.urlsplit(url or "")
    scheme = parsed.scheme.lower()
    if scheme in ("https", "wss") or (scheme in ("http", "ws") and is_loopback_host(parsed.hostname)):
        return url
    raise ValueError(
        f"{scheme or '(no scheme)'}://{parsed.hostname or ''} must use https:// or wss:// "
        "(plaintext http:// and ws:// are accepted only for localhost)"
    )


def dials_loopback(url: str) -> bool:
    """True when ``url``'s host reaches loopback as urllib dials it: ``localhost`` (``localhost.``
    too) or an exact loopback IP literal. ``127.0.0.1.`` is not a literal: it goes to the resolver."""
    host = (urllib.parse.urlsplit(url).hostname or "").lower()
    return host in ("localhost", "localhost.") or is_loopback_host(host)


def _credential_scope(url: str) -> tuple[tuple[str, str, int | None], bool]:
    """The origin plus, for plaintext ``http://``, whether the hop goes direct or through the
    installed proxy: ``127.0.0.1`` and ``127.0.0.1.`` share an origin but only the first skips
    the proxy, so headers kept across that redirect would reach the proxy in clear text."""
    origin = url_origin(url)
    return origin, origin[0] == "http" and dials_loopback(url)


def _strip_headers(request, keep: frozenset[str]) -> None:
    """Drop every header on *request* whose lowercased name is not in *keep*."""
    for name, _value in list(request.header_items()):
        if name.lower() not in keep:
            request.remove_header(name)


class NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Refuse every redirect: urllib would repeat the request's headers, ``Authorization``
    included, to wherever the reply points. The 3xx reply surfaces as an ``HTTPError``.

    The ``http_error_3xx`` hooks raise before the base class parses ``Location``, so a malformed
    one cannot escape as a ``ValueError`` instead of the refusal."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None

    def _refuse(self, req, fp, code, msg, headers):
        raise urllib.error.HTTPError(req.full_url, code, msg, headers, fp)

    http_error_301 = http_error_302 = http_error_303 = http_error_307 = http_error_308 = _refuse


class SafeCredentialRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Preserve request headers only while redirects stay on one origin, reached the same way: a
    plaintext ``http://`` hop that skips the proxy (``dials_loopback``) and one that does not differ."""

    def __init__(
        self, original_url: str, *, cross_origin_safe_headers: Iterable[str] = _CROSS_ORIGIN_SAFE_HEADERS
    ) -> None:
        self._original_scope = _credential_scope(original_url)
        self._cross_origin_safe_headers = frozenset(str(name).lower() for name in cross_origin_safe_headers)

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        # Let urllib enforce status/method semantics first (notably 307/308).
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is None:
            return None

        # Allowlist rather than guessing credential header names: normalize_extra_headers
        # permits arbitrary secret-bearing names.
        if _credential_scope(urllib.parse.urljoin(req.full_url, newurl)) != self._original_scope:
            _strip_headers(redirected, self._cross_origin_safe_headers)
        return redirected


class _TlsOrLoopbackRedirectHandler(SafeCredentialRedirectHandler):
    """Refuse a redirect hop that fails ``require_tls_or_loopback`` or leaves ``https://``.

    Header stripping protects the request, not the reply: a caller that stores what the
    server answers (a minted relay secret) may only accept it from a hop it could have sent
    the request to."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        target = urllib.parse.urljoin(req.full_url, newurl)
        try:
            require_tls_or_loopback(target)
            scheme, host, _port = url_origin(target)
            if url_origin(req.full_url)[0] == "https" and scheme != "https":
                raise ValueError(f"{scheme}://{host} leaves https://")
        except ValueError as exc:
            fp.close()
            raise urllib.error.URLError(f"redirect refused: {exc}") from exc
        return super().redirect_request(req, fp, code, msg, headers, newurl)


class _CrossOriginRequestSanitizer(urllib.request.BaseHandler):
    """Strip headers after installed request processors have run."""

    # Request processors run in ascending order; infinity keeps this last so an
    # installed cookie/auth/instrumentation processor cannot re-add a secret after
    # the redirect handler sanitized the new Request (stable sort keeps this
    # appended handler after another infinity-ordered one).
    handler_order: ClassVar[Any] = float("inf")

    def __init__(self, original_url: str) -> None:
        self._original_scope = _credential_scope(original_url)

    def _sanitize(self, request: urllib.request.Request):
        if _credential_scope(request.full_url) != self._original_scope:
            _strip_headers(request, _CROSS_ORIGIN_SAFE_HEADERS)
        return request

    http_request = _sanitize
    https_request = _sanitize


def _resolved_https_context() -> ssl.SSLContext | None:
    """TLS context for Hermes-owned urllib openers.

    None means "use urllib's default", which — with the OS trust store
    installed process-wide — already verifies against the platform's
    certificates. There is nothing to resolve here any more.
    """
    from agent.ssl_verify import install_truststore

    install_truststore()
    return None


def _with_loopback_bypass(handler):
    cloned = copy.copy(handler)
    if isinstance(cloned, urllib.request.ProxyHandler) and hasattr(cloned, "http_open"):
        proxy_http_open = cloned.http_open

        def http_open(request):
            if dials_loopback(request.full_url):
                return None
            return proxy_http_open(request)

        cloned.http_open = http_open
    return cloned


def _secure_opener_from_installed_policy(original_url: str, *, ssl_context=None, redirect_handler=None):
    """Clone the installed opener's handlers, replacing redirect policy only.

    Each plaintext ``http://`` hop to a loopback host is opened without a proxy: its headers
    travel in clear text, so they go to the local server itself, never to a proxy on the way.
    Every other hop, including a redirect from loopback to a remote host, keeps the
    installed proxy policy.

    When ``ssl_context`` is provided, the cloned HTTPS handler is replaced with
    one bound to that context so per-provider TLS settings (``ssl_ca_cert`` /
    ``ssl_verify``) apply to this request. When it is None, Hermes-owned
    openers verify against the OS trust store; an application-installed
    opener's TLS policy is preserved unchanged.
    """
    installed = getattr(urllib.request, "_opener", None)
    if installed is None:
        context = _resolved_https_context()
        installed = urllib.request.build_opener(*([] if context is None else [urllib.request.HTTPSHandler(context=context)]))

    _https_handler_cls = getattr(urllib.request, "HTTPSHandler", None)
    replace_https = ssl_context is not None and _https_handler_cls is not None
    handlers = [
        _with_loopback_bypass(handler)
        for handler in getattr(installed, "handlers", ())
        if not isinstance(handler, urllib.request.HTTPRedirectHandler)
        and not (replace_https and isinstance(handler, _https_handler_cls))
    ]
    if not any(isinstance(handler, urllib.request.ProxyHandler) for handler in handlers):
        handlers.append(_with_loopback_bypass(urllib.request.ProxyHandler()))
    if replace_https:
        handlers.append(_https_handler_cls(context=ssl_context))
    handlers.append(redirect_handler or SafeCredentialRedirectHandler(original_url))
    handlers.append(_CrossOriginRequestSanitizer(original_url))
    secured = urllib.request.build_opener(*handlers)
    # OpenerDirector injects addheaders after request processors (bypassing the
    # sanitizer on redirects), so carry them on the initial request instead.
    secured._hermes_initial_addheaders = list(getattr(installed, "addheaders", ()))
    secured.addheaders = []
    return secured


def open_credentialed_url(
    request: urllib.request.Request,
    *,
    timeout: float,
    opener_factory: Callable[..., Any] | None = None,
    ssl_context=None,
    follow_redirects: bool = True,
):
    """Open a request without forwarding credentials across origins.

    The default preserves an application-installed opener's proxy, TLS,
    cookies, custom protocol handlers, and instrumentation while replacing its
    redirect handler. ``opener_factory`` is an explicit test seam; security is
    never disabled based on global ``urlopen`` identity.

    ``ssl_context`` (an ``ssl.SSLContext``) overrides the HTTPS handler's TLS
    policy for this request only. It is used to honor a custom provider's
    ``ssl_ca_cert`` / ``ssl_verify`` on the ``/models`` discovery path, which
    otherwise falls back to the process-wide platform trust store
    (``agent.ssl_verify.install_truststore``).

    ``follow_redirects=False`` refuses every redirect (the 3xx surfaces as ``HTTPError``) for a
    request whose credential must reach exactly the URL it was built for, same origin included.
    """
    if opener_factory is None:
        redirects = None if follow_redirects else NoRedirectHandler()
        return _open_with(
            _secure_opener_from_installed_policy(request.full_url, ssl_context=ssl_context, redirect_handler=redirects),
            request,
            timeout,
        )
    redirects = SafeCredentialRedirectHandler(request.full_url) if follow_redirects else NoRedirectHandler()
    return opener_factory(redirects).open(request, timeout=timeout)


def open_tls_or_loopback_url(request: urllib.request.Request, *, timeout: float):
    """``open_credentialed_url`` for a request whose reply is stored as a credential.

    The URL and every redirect hop must pass ``require_tls_or_loopback`` and a redirect never
    leaves ``https://``, so neither the request nor the reply crosses the network in clear
    text. A refusal raises ``urllib.error.URLError`` before anything is sent to that hop."""
    try:
        require_tls_or_loopback(request.full_url)
    except ValueError as exc:
        raise urllib.error.URLError(str(exc)) from exc
    redirects = _TlsOrLoopbackRedirectHandler(request.full_url)
    return _open_with(_secure_opener_from_installed_policy(request.full_url, redirect_handler=redirects), request, timeout)


def _open_with(opener, request: urllib.request.Request, timeout: float):
    """Open ``request`` with a cloned opener, carrying its ``addheaders`` on the first hop only."""
    for name, value in getattr(opener, "_hermes_initial_addheaders", ()):
        if not request.has_header(name):
            request.add_header(name, value)
    return opener.open(request, timeout=timeout)


__all__ = [
    "SafeCredentialRedirectHandler",
    "open_credentialed_url",
    "open_tls_or_loopback_url",
    "require_tls_or_loopback",
    "url_origin",
]
