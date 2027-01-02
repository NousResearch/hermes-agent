"""Auth-gate middleware for the dashboard.

Engaged when ``app.state.auth_required is True``; a no-op otherwise (loopback
mode is handled by the legacy ``_SESSION_TOKEN`` ``auth_middleware``). Allows
the auth-bootstrap routes and static assets through unauthenticated; for
everything else demands a bearer token or a valid session cookie and attaches
the verified :class:`Session` to ``request.state.session``. On the gateway's
Webapp a cookie session also needs its sign-in binding to the browser credential
(``hermes_cli.webapp_sign_in``), and both Webapp and standalone dashboard require
browser cookie writes, sign-out included, to come from their own origin. Elsewhere a
cookie write the browser marks as another page's (``Sec-Fetch-Site``) is refused. HTML routes are
redirected to ``/login``; ``/api/*`` routes get a 401 JSON envelope.
"""
from __future__ import annotations

import logging
from typing import Awaitable, Callable
from urllib.parse import quote

from fastapi import Request
from fastapi.responses import JSONResponse, RedirectResponse, Response
from starlette._utils import get_route_path
from starlette.concurrency import run_in_threadpool

from hermes_cli import webapp_sign_in
from hermes_cli.dashboard_auth import get_provider
from hermes_cli.dashboard_auth.audit import AuditEvent, audit_log
from hermes_cli.dashboard_auth.base import ProviderError
from hermes_cli.dashboard_auth.cookies import (
    clear_session_cookies, clear_sso_attempt_cookie, detect_https, read_session_cookies,
    read_session_provider, read_sso_attempt_cookie, set_session_cookies,
    set_session_provider_cookie, set_sso_attempt_cookie)
from hermes_cli.dashboard_auth.prefix import prefix_from_request
from hermes_cli.dashboard_auth.proxy_auth import proxy_auth_session
from hermes_cli.dashboard_auth.public_paths import PUBLIC_API_PATHS
from hermes_cli.dashboard_auth.refresh_singleflight import refresh_session_coalesced
from hermes_cli.dashboard_auth.registry import list_interactive_entries
from hermes_cli.dashboard_auth.request_utils import (
    access_token_max_age as _expires_in_seconds, client_ip as _client_ip,
    cookie_origin_is_allowed, extract_bearer as _extract_bearer, is_safe_next_path, keyed_identity,
    scan_session_providers, unreachable_response)
from hermes_cli.inline_http_middleware import serve_with_headers
from hermes_cli.web_server_surface import surface

_log = logging.getLogger(__name__)

# Bypass list: auth bootstrap routes and static asset mounts. An entry ending in ``/`` is a
# subtree (``/assets/`` matches ``/assets/foo.css`` but not ``/assetsleak``); every other entry is
# one page matched exactly, so ``/login`` does not also exempt ``/loginX`` or ``/login/x``.
_GATE_PUBLIC_PREFIXES: tuple[str, ...] = (
    "/auth/login", "/auth/callback", "/auth/native/authorize", "/auth/native/token",
    "/auth/native/refresh", "/auth/native/logout", "/auth/password-login", "/auth/logout", "/login",
    "/api/auth/providers", "/api/mcp/oauth/callback/",
    # A saved gateway's sign-in redirect: its one-use state is the credential (gateway_connections_oauth).
    "/webapp/gateway-connections/oauth/callback",
    "/assets/", "/dashboard-plugins/", "/favicon.ico", "/ds-assets/", "/fonts/", "/fonts-terminal/")

# Root files matched exactly. Browsers fetch the page icons without cookies (the Webapp's page icon and
# home-screen icon are ``/apple-touch-icon.png``), so behind the gate they hit the sign-in redirect
# and log an auto-SSO ``login_start`` with no sign-in behind it. The browser fetches the Webapp's
# notification worker again for each update check, which a notification click can start long after
# the sign-in expired; a redirect there fails the update and starts the same stray ``login_start``.
_GATE_PUBLIC_FILES: frozenset[str] = frozenset({"/apple-touch-icon.png", "/notification-worker.js"})


def _path_is_public(path: str) -> bool:
    """:data:`PUBLIC_API_PATHS` (shared with the legacy middleware) and :data:`_GATE_PUBLIC_FILES`
    matched exactly so ``/api/status`` never exposes ``/api/status/extension``;
    :data:`_GATE_PUBLIC_PREFIXES` prefix-matched for ``/``-terminated entries, exact otherwise."""
    return path in PUBLIC_API_PATHS or path in _GATE_PUBLIC_FILES or any(
        path.startswith(p) if p.endswith("/") else path == p for p in _GATE_PUBLIC_PREFIXES)


def _safe_next_target(request: Request) -> str:
    """URL-encoded ``next`` value for the login redirect, or ``""``. Only same-origin paths outside
    the auth flow and ``/api`` are kept (query preserved); dropped deep links fall back to the
    SPA's ``sessionStorage["hermes.lastLocation"]``.

    Behind a reverse proxy at a sub-path (``X-Forwarded-Prefix``, e.g. ``/hermes``), the prefix
    is prepended AFTER validation so the post-login redirect lands within the mount
    (``/hermes/sessions`` rather than bare ``/sessions``)."""
    path = request.url.path
    if not path or not is_safe_next_path(path):
        return ""
    prefix = prefix_from_request(request)
    if prefix:
        path = prefix + path
    query = request.url.query
    return quote(f"{path}?{query}" if query else path, safe="")


#: Name the public URL setting the listener actually reads.
_DASHBOARD_WRITE_DETAIL = (
    "Cookie-authenticated writes must come from the dashboard's own origin. "
    "Set dashboard.public_url or forward the external X-Forwarded-Host and X-Forwarded-Proto.")
_CROSS_ORIGIN_WRITE_DETAIL = ("Cookie-authenticated writes must come from the Webapp's own origin. "
                              "Behind a reverse proxy, set webapp.public_url to the URL the browser uses.")
_SAFE_METHODS = frozenset({"GET", "HEAD", "OPTIONS", "TRACE"})
#: The 403 detail for a cookie write the browser itself says another page made, on a surface
#: without an own-origin check.
_OTHER_PAGE_WRITE_DETAIL = "Cookie-authenticated writes must come from this dashboard's own page."
#: ``Sec-Fetch-Site`` verdicts naming a request another page made. ``same-site`` is a sibling
#: (another port or subdomain) that ``SameSite=Lax`` still sends the session cookies from.
_OTHER_PAGE_FETCH_SITES = frozenset({"same-site", "cross-site"})
#: GET routes that run git with revisions taken from the query string: a cookie request to them
#: that the browser says another page made is refused like a write.
_OTHER_PAGE_REFUSED_READS = frozenset({"/api/git/review/list", "/api/git/review/diff", "/api/git/review/rev-parse"})
#: The memory provider reads under this path follow the same rule.
_OTHER_PAGE_REFUSED_READ_PREFIX = "/api/memory/providers/"


def _own_origin_writes(request: Request) -> bool:
    from hermes_cli.web_server_surface import policy
    return policy(request.app.state).own_origin_cookie_writes


def _browser_says_other_page(request: Request) -> bool:
    """The browser's own ``Sec-Fetch-Site`` verdict names another page. Pages cannot set the
    header and the browser computes it against the URL it addressed, so it holds behind any proxy;
    a request without Fetch Metadata (a plain-HTTP origin, a non-browser client) is not judged."""
    return any(value.strip().lower() in _OTHER_PAGE_FETCH_SITES
               for value in request.headers.getlist("sec-fetch-site"))


def _unauth_response(request: Request, *, reason: str) -> Response:
    """API routes -> 401 JSON with ``login_url``; HTML routes -> 302 -> /login. fetch() follows a
    302 opaquely into the cross-origin OAuth dance, so API routes never get redirects; the SPA's
    401 handler navigates to ``login_url`` on ``unauthenticated`` / ``session_expired``."""
    next_param = _safe_next_target(request)
    prefix = prefix_from_request(request)
    login_url = f"{prefix}/login?next={next_param}" if next_param else f"{prefix}/login"
    if request.url.path.startswith("/api/"):
        expired = reason == "invalid_or_expired_session"
        # Same reason the client already receives. Never include the bearer.
        audit_log(AuditEvent.SESSION_REJECTED, reason=reason, path=request.url.path,
                  ip=_client_ip(request))
        return JSONResponse(
            {"error": "session_expired" if expired else "unauthenticated", "detail": "Unauthorized",
             "reason": reason, "login_url": login_url}, status_code=401)
    return RedirectResponse(url=login_url, status_code=302)


#: Suffixes of the subresources the SPA and the Webapp fetch beside the page (workers, manifests,
#: bundles, images, fonts). A browser without ``Sec-Fetch-*`` headers looks like a page load
#: otherwise, and an auto-SSO there cannot follow the cross-site IdP redirect.
_ASSET_SUFFIXES: tuple[str, ...] = (
    ".js", ".mjs", ".map", ".css", ".json", ".webmanifest", ".wasm", ".png", ".jpg", ".jpeg",
    ".gif", ".svg", ".ico", ".webp", ".avif", ".woff", ".woff2", ".ttf", ".otf")


def _is_document_navigation(request: Request) -> bool:
    """True when the browser is loading a page it can follow a redirect on: ``GET`` only (a
    ``HEAD`` probe arms nothing), a ``document`` ``Sec-Fetch-Dest`` and ``navigate``
    ``Sec-Fetch-Mode`` when the browser sends Fetch Metadata, an ``Accept`` admitting HTML, and —
    only when Fetch Metadata did not name a document itself — no static-asset suffix on the path.
    A service worker's update check, the manifest, or a bundle fetch can start on its own long
    after the sign-in expired; bouncing those to the IdP fails them and burns the loop guard the
    page load needs."""
    if request.method.upper() != "GET":
        return False
    dest = request.headers.get("sec-fetch-dest")
    if dest is not None and dest.strip().lower() != "document":
        return False
    mode = request.headers.get("sec-fetch-mode")
    if mode is not None and mode.strip().lower() != "navigate":
        return False
    accept = request.headers.get("accept", "").lower()
    if accept and not any(a in accept for a in ("text/html", "application/xhtml+xml", "*/*")):
        return False
    if dest == "document" and mode == "navigate":
        return True
    return not request.url.path.lower().rstrip("/").endswith(_ASSET_SUFFIXES)


def _auto_sso_response(request: Request) -> Response | None:
    """302 straight to ``/auth/login`` on an unauthenticated HTML load, or ``None``.

    Only for a document navigation (``_is_document_navigation``) outside ``/api/*`` when exactly
    one interactive OAuth-style provider is registered (a password provider must render the form)
    and the one-shot loop-guard cookie is absent — a present marker means the portal had no session
    last time: clear it and fall back to ``/login`` rather than ping-pong. Convenience, not a
    security check.
    """
    if request.url.path.startswith("/api/") or not _is_document_navigation(request):
        return None
    gateway = webapp_sign_in.cookie_gateway(request)
    if read_sso_attempt_cookie(request, gateway):
        resp = _unauth_response(request, reason="no_cookie")
        clear_sso_attempt_cookie(resp, prefix=prefix_from_request(request), gateway=gateway)
        return resp
    entries = list_interactive_entries()
    if len(entries) != 1 or getattr(entries[0].provider, "supports_password", False):
        return None
    name = entries[0].name  # the registry key /auth/login dispatches on
    prefix = prefix_from_request(request)
    next_param = _safe_next_target(request)
    auth_login = f"{prefix}/auth/login?provider={quote(name, safe='')}"
    if next_param:
        auth_login = f"{auth_login}&next={next_param}"
    resp = RedirectResponse(url=auth_login, status_code=302)
    set_sso_attempt_cookie(resp, use_https=detect_https(request), prefix=prefix, gateway=gateway)
    audit_log(AuditEvent.LOGIN_START, provider=name, reason="auto_sso",
              ip=_client_ip(request))
    return resp


def _verify_access_token(
    request: Request, *, access_token: str, provider_hint: str | None = None, audit: bool = True):
    """Run ``verify_session`` across the provider stack; Session or ``None``. ``audit=False`` is
    the native-app bearer path (no cookie, no server-side refresh — the desktop rotates via
    ``/auth/native/refresh``); 503-on-outage semantics come from :func:`scan_session_providers`."""
    def _audit_unreachable(name: str):
        if audit:
            audit_log(AuditEvent.SESSION_VERIFY_FAILURE, provider=name,
                      reason="provider_unreachable", ip=_client_ip(request))

    return scan_session_providers(
        provider_hint,
        lambda entry: keyed_identity(entry.provider.verify_session(access_token=access_token), entry.name),
        phase="verify" if audit else "bearer verify", log=_log, on_unreachable=_audit_unreachable)


def verify_bearer(request: Request, token: str):
    """The verified Session for access token *token* presented on its own (a bearer header, a
    socket's ``?token=``), or ``None``. A token that works alone on this listener
    (``webapp_sign_in.access_token_works_alone``) is verified across the provider stack; on the
    gateway's Webapp any other token works only as a pass its provider's IdP issued straight to a
    native app (``DashboardAuthProvider.issued_to_native_app``), verified by that same provider, so
    no provider vouches for a token another one accepts. One ``verify_session`` per provider tried;
    a ``ProviderError`` (``scan_session_providers``: raised only when no provider admits the token,
    naming the first unreachable one) means answer 503."""
    if webapp_sign_in.access_token_works_alone(request, token):
        return _verify_access_token(request, access_token=token, audit=False)

    def _native_app_session(entry):
        provider = entry.provider
        try:
            admitted = provider.issued_to_native_app(token=token)
        except Exception:  # health: allow BLE001 -- a broken hook answers no (a 401), not a 500 or 503
            _log.warning("dashboard auth provider %s failed its native-app check", entry.name, exc_info=True)
            return None
        return keyed_identity(provider.verify_session(access_token=token), entry.name) if admitted else None

    return scan_session_providers(None, _native_app_session, phase="native-app bearer verify", log=_log)


#: The header Hermes Desktop's "Session token" connection presents its token in, and the provider
#: that alone may verify it there: the deployment session token (``HERMES_DASHBOARD_SESSION_TOKEN``).
_SESSION_TOKEN_HEADER = "x-hermes-session-token"
_SESSION_TOKEN_PROVIDER = "session-token"


def _session_token_header_session(request: Request):
    """The Session for the deployment session token in ``X-Hermes-Session-Token``, or ``None``.

    The gate consults it only when no bearer was sent (a bearer wins). Only the registered
    session-token provider verifies the value (constant time), so no other provider's token opens
    anything through this header; on the gateway's Webapp it works only where that token would
    work alone as a bearer. ``None`` leaves the request to the cookie path exactly as before."""
    token = request.headers.get(_SESSION_TOKEN_HEADER, "")
    if not token:
        return None
    # By registry key, never by each provider's ``name``: the key is the name read once when the
    # provider was admitted.
    provider = get_provider(_SESSION_TOKEN_PROVIDER)
    if provider is not None and not getattr(provider, "supports_session", True):
        provider = None
    # Main's rule, never the native-app leg: only this provider verifies the header, so no other
    # provider's token (nor its IdP's outage) reaches anything through it.
    if provider is None or not webapp_sign_in.access_token_works_alone(request, token):
        return None
    return keyed_identity(provider.verify_session(access_token=token), _SESSION_TOKEN_PROVIDER)


def peek_session(request: Request):
    """The verified Session a request to a PUBLIC path carries, or ``None``, with the gate's own
    checks (Webapp sign-in binding, bearers only a native app was given) and none of its side
    effects: no refresh, no cookie writes, no audit records, no 401. A public route uses it to
    decide how much to show; an expired or unverifiable session reads as signed out."""
    bearer = _extract_bearer(request)
    if bearer:
        try:
            return verify_bearer(request, bearer)
        except ProviderError:
            return None
    gateway = webapp_sign_in.cookie_gateway(request)
    access_token, _rt = read_session_cookies(request, gateway)
    if not access_token and not _rt:
        return _session_token_header_session(request) or proxy_auth_session(request)
    if not access_token or (webapp_sign_in.applies(request) and not webapp_sign_in.check(request)):
        return None
    provider_hint = read_session_provider(request, gateway)
    try:
        return _verify_access_token(
            request, access_token=access_token, provider_hint=provider_hint, audit=False)
    except ProviderError:
        return None


async def _serve_refreshed(request: Request, call_next, new_session, provider: str) -> Response:
    """Serve the request under a just-rotated session and write the rotated cookies back. Writing
    the ROTATED RT is mandatory: Portal runs reuse detection, so replaying the stale RT would
    revoke the session."""
    request.state.session = new_session

    def write_rotated_cookies(response: Response) -> None:
        set_session_cookies(
            response, access_token=new_session.access_token, refresh_token=new_session.refresh_token,
            access_token_expires_in=_expires_in_seconds(new_session), use_https=detect_https(request),
            prefix=prefix_from_request(request), provider=provider,
            gateway=webapp_sign_in.cookie_gateway(request))
        webapp_sign_in.renew(response, request)
        audit_log(AuditEvent.REFRESH_SUCCESS, provider=provider, user_id=new_session.user_id,
                  ip=_client_ip(request))

    return await serve_with_headers(request, call_next, write_rotated_cookies)


def _session_expired_response(request: Request) -> Response:
    """Refresh failed (or no RT): structured 401/redirect and clear the dead cookies under the
    active prefix so the deletion Path matches the set Path."""
    audit_log(AuditEvent.SESSION_VERIFY_FAILURE, reason="no_provider_recognises",
              ip=_client_ip(request))
    response = _unauth_response(request, reason="invalid_or_expired_session")
    clear_session_cookies(response, prefix=prefix_from_request(request),
                          gateway=webapp_sign_in.cookie_gateway(request))
    return response


def _cookie_write_refusal(
        request: Request, *, own_origin: bool, other_page: bool, has_cookies: bool) -> Response | None:
    """The 403 for a cookie write from the wrong page, or ``None``. Other surfaces
    rely on the browser's Fetch Metadata verdict alone."""
    if not has_cookies:
        return None
    if request.method in _SAFE_METHODS:
        path = get_route_path(request.scope)  # what the router matches
        own_page_read = path in _OTHER_PAGE_REFUSED_READS or path.startswith(_OTHER_PAGE_REFUSED_READ_PREFIX)
        if own_page_read and _browser_says_other_page(request):
            return JSONResponse(status_code=403, content={"detail": _OTHER_PAGE_WRITE_DETAIL})
        return None
    if own_origin and not cookie_origin_is_allowed(request):
        detail = (_DASHBOARD_WRITE_DETAIL if surface(request.app.state) == "dashboard"
                  else _CROSS_ORIGIN_WRITE_DETAIL)
        return JSONResponse(status_code=403, content={"detail": detail})
    if other_page:
        return JSONResponse(status_code=403, content={"detail": _OTHER_PAGE_WRITE_DETAIL})
    return None


async def _serve_bearer(request: Request, call_next: Callable[[Request], Awaitable[Response]],
                        bearer: str, cookie_logout: bool) -> Response:
    if cookie_logout:
        return await call_next(request)
    try:
        bearer_session = verify_bearer(request, bearer)
    except ProviderError as e:
        return unreachable_response(str(e))
    if bearer_session is not None:
        request.state.session = bearer_session
        return await call_next(request)
    return _unauth_response(request, reason="invalid_or_expired_session")


async def gated_auth_middleware(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
    """Engaged only when ``app.state.auth_required is True``."""
    if not getattr(request.app.state, "auth_required", False):
        return await call_next(request)
    from hermes_cli.dashboard_auth.plugin_activation import has_plugin_activation_token
    if has_plugin_activation_token(request):
        return await call_next(request)
    # Already authenticated by the token-auth seam (service caller on a registered token
    # route): not a cookie session, must not bounce to /login.
    if (getattr(request.state, "token_authenticated", False)
            or getattr(request.state, "native_http_principal", None)):
        return await call_next(request)
    # Login/callback routes have their own credentials/state checks. Logout is public so an
    # expired session can leave; where cookie writes must come from the listener's own origin, or
    # the browser says another page sent it, it still consumes cookies, so it goes through that
    # check.
    own_origin = _own_origin_writes(request)
    other_page = not own_origin and _browser_says_other_page(request)
    cookie_logout = (own_origin or other_page) and request.url.path == "/auth/logout"
    if _path_is_public(request.url.path) and not cookie_logout:
        return await call_next(request)
    # RFC 8252 native-app bearer path: the same provider-minted access token the cookie flow
    # stores, verified with the same provider stack, no cookie read or set. A presented-but-
    # invalid bearer gets the structured 401 so the desktop refreshes/re-logs instead of
    # following a cookie redirect. On the gateway's Webapp only tokens no browser login there can
    # hold work here (``verify_bearer``: ones it gave a native app's sign-in, the deployment session
    # token, a Portal machine pass): a browser login's tokens work only as its cookies, which
    # sign-out ends.
    bearer = _extract_bearer(request)
    if bearer:
        return await _serve_bearer(request, call_next, bearer, cookie_logout)

    gateway = webapp_sign_in.cookie_gateway(request)
    at, _rt = read_session_cookies(request, gateway)
    provider_hint = read_session_provider(request, gateway)
    refusal = _cookie_write_refusal(
        request, own_origin=own_origin, other_page=other_page, has_cookies=bool(at or _rt))
    if refusal is not None:
        return refusal
    if cookie_logout:
        return await call_next(request)
    if not at and not _rt:
        # Hermes Desktop's "Session token" connection sends the deployment session token in its
        # own header, not as a bearer. It is tried only with no session cookie at all, so a cookie
        # session is served exactly as before; anything else gets main's no-cookie handling.
        header_session = _session_token_header_session(request)
        if header_session is not None:
            request.state.session = header_session
            return await call_next(request)
        proxy_session = proxy_auth_session(request)
        if proxy_session is not None:
            # Proxy-injected identity headers are ambient credentials like cookies:
            # enforce the same origin / Fetch-Metadata guard on writes.
            proxy_refusal = _cookie_write_refusal(
                request, own_origin=own_origin, other_page=other_page, has_cookies=True)
            if proxy_refusal is not None:
                return proxy_refusal
            request.state.session = proxy_session
            return await call_next(request)
        # No session at all: try the silent portal bounce before /login.
        auto = _auto_sso_response(request)
        return auto if auto is not None else _unauth_response(request, reason="no_cookie")
    if webapp_sign_in.applies(request) and not webapp_sign_in.check(request):
        # A login on the gateway's Webapp holds only while the browser credential it was bound to is
        # in use; signing out replaced it. The cookies stay and open nothing until it signs in again.
        return _unauth_response(request, reason="signed_out")
    # An absent AT with a present RT is the COMMON expiry case (the AT cookie's Max-Age tracks
    # the token TTL, so the browser evicts it first) — skip straight to refresh.
    session = None
    if at:
        try:
            session = _verify_access_token(request, access_token=at, provider_hint=provider_hint)
        except ProviderError as e:
            return unreachable_response(str(e))
    if session is None:
        # Rotate via the refresh token before forcing re-login; on success the request is
        # served transparently with the rotated cookies re-set.
        try:
            refreshed = await run_in_threadpool(
                _attempt_refresh, request, refresh_token=_rt, provider_hint=provider_hint)
        except ProviderError as e:
            # Uncertain (provider unreachable), not rejected: keep the cookies.
            return unreachable_response(str(e))
        if refreshed is None:
            return _session_expired_response(request)
        return await _serve_refreshed(request, call_next, *refreshed)

    request.state.session = session
    if provider_hint or not session.provider:
        return await call_next(request)
    return await serve_with_headers(request, call_next, lambda response: set_session_provider_cookie(
        response, provider=session.provider, use_https=detect_https(request),
        prefix=prefix_from_request(request), gateway=gateway))


def _attempt_refresh(request: Request, *, refresh_token, provider_hint: str | None = None):
    """Rotate an expired session via the refresh token; ``(Session, provider_name)`` or ``None``.
    Concurrent requests carrying the same stale RT are coalesced (``refresh_singleflight``): a
    burst of parallel fetches after AT expiry must not replay a rotated RT into the provider's
    reuse detection. ``RefreshExpiredError`` rejects that candidate only (Basic raises it for
    foreign opaque tokens too); if none succeeds and any raised ``ProviderError`` it is
    re-raised so the caller returns 503 without clearing cookies. Synchronous: the gate runs it
    in the threadpool so a slow IdP never blocks the event loop."""
    if not refresh_token:
        return None

    def _audit_failure(reason):
        return lambda name: audit_log(
            AuditEvent.REFRESH_FAILURE, provider=name, reason=reason, ip=_client_ip(request))

    return refresh_session_coalesced(
        refresh_token, provider_hint or "", phase="refresh", log=_log,
        on_rejected=_audit_failure("refresh_expired"),
        on_unreachable=_audit_failure("provider_unreachable"))
