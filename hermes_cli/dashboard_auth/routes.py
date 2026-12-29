"""HTTP routes for the dashboard-auth OAuth round trip.

Mounted at root (no prefix) by ``web_server.py``; ``gated_auth_middleware``
allowlists the public ones.

  GET  /login                  server-rendered login page
  GET  /auth/login?provider=N  302 to IDP, sets PKCE cookie (started on another host than
                                the public URL's: 302 to the same start there first)
  GET  /auth/native/authorize  RFC 8252 native-app (desktop) login start
  GET  /auth/callback          completes login, sets session cookies
  POST /auth/password-login    username/password login (JSON); with a second factor, starts the
                                passkey step instead (``webauthn_routes`` finishes it)
  POST /auth/logout            clears cookies, best-effort revoke
  POST /auth/native/token      loopback code -> bearer tokens
  POST /auth/native/refresh    desktop-held refresh token rotation
  GET  /api/auth/providers     list registered providers (login bootstrap)
  GET  /api/auth/me            Session as JSON (gated: verified session; loopback:
                                token-validated synthetic loopback identity)
  POST /api/auth/ws-ticket     single-use WS upgrade ticket (auth-required)
"""
from __future__ import annotations

import logging
import threading
import time
from collections import OrderedDict, deque
from typing import Any, Deque, Dict, Optional
from urllib.parse import quote, unquote, urlencode, urlparse, urlsplit, urlunparse

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from hermes_cli import webapp_sign_in
from hermes_cli.dashboard_auth import (
    completed_callbacks, get_provider, list_session_providers, native_flow, second_factor)
from hermes_cli.dashboard_auth import prefix as _prefix_mod
from hermes_cli.dashboard_auth.audit import AuditEvent, audit_log
from hermes_cli.dashboard_auth.base import (
    InvalidCodeError, InvalidCredentialsError, ProviderError, Session)
from hermes_cli.dashboard_auth.cookies import (
    clear_pkce_cookie, clear_session_cookies, clear_sso_attempt_cookie, detect_https,
    parse_pkce_payload, read_pkce_cookie, read_session_cookies, set_pkce_cookie,
    set_session_cookies, set_webauthn_challenge_cookie)
from hermes_cli.dashboard_auth.login_page import (
    render_login_html, render_native_provider_choice_html, render_native_sign_in_done_html,
    render_private_launch_html)
from hermes_cli.dashboard_auth.refresh_singleflight import forget as forget_refresh, refresh_session_coalesced
from hermes_cli.dashboard_auth.registry import ProviderEntry, list_interactive_entries, list_provider_entries
from hermes_cli.dashboard_auth.request_utils import (
    access_token_max_age, client_ip as _client_ip, is_safe_next_path, is_same_origin_path, keyed_identity)
from hermes_cli.dashboard_auth.webauthn_state import ChallengeError
from hermes_cli.web_server_surface import private_launch, surface

_log = logging.getLogger(__name__)

router = APIRouter()

_NO_STORE = {"Cache-Control": "no-store, no-cache, must-revalidate"}
_NATIVE_EXPIRED_DETAIL = "Native login expired or unknown; restart sign-in."
_PRIVATE_LAUNCH_LOGIN_DETAIL = (
    "This local loopback Webapp opens through a private launch link, not browser login cookies. "
    "Run `hermes webapp` on this computer to sign in."
)


def _has_active_native_broker(request: Request) -> bool:
    """True when *request* carries a live RFC 8252 native-app broker handle in its PKCE cookie."""
    pkce_raw = read_pkce_cookie(request, webapp_sign_in.cookie_gateway(request))
    broker_state = parse_pkce_payload(pkce_raw).get("broker", "") if pkce_raw else ""
    if not broker_state:
        return False
    try:
        native_flow.get_pending(broker_state)
    except native_flow.NativeFlowError:
        return False
    return True


def _refuse_private_launch_browser_login(request: Request, *, allow_native: bool = False) -> None:
    """Refuse browser cookie sign-in on a loopback Webapp: launch links are the only way in.

    Cookies on ``127.0.0.1`` are shared across ports (RFC 6265 §8.5), so a loopback Webapp never
    mints or accepts browser login cookies. RFC 8252 native-app flows never set session cookies
    and stay allowed when *allow_native* is set and a live broker handle is present.
    """
    if not private_launch(request.app.state):
        return
    if allow_native and _has_active_native_broker(request):
        return
    raise _http(403, _PRIVATE_LAUNCH_LOGIN_DETAIL)


def _http(status_code: int, detail: str) -> HTTPException:
    return HTTPException(status_code=status_code, detail=detail)


def _prefix(request: Request) -> str:
    """Normalised ``X-Forwarded-Prefix`` (cookie name/Path + redirect URLs)."""
    return _prefix_mod.prefix_from_request(request)


def _audit(request: Request, event: AuditEvent, **fields) -> None:
    audit_log(event, **fields, ip=_client_ip(request))


def _redirect_uri(request: Request) -> str:
    """Absolute ``/auth/callback`` URL handed to the IDP. An operator-declared public URL is the
    complete authority (``X-Forwarded-Prefix`` ignored so a baked-in prefix is not doubled);
    otherwise ``url_for`` (honours ``X-Forwarded-Host/Proto`` under uvicorn ``proxy_headers``)
    with the prefix prepended, which Starlette does not do."""
    public_url = _prefix_mod.resolve_public_url(request.app.state)
    if public_url:
        return f"{public_url}/auth/callback"
    base = str(request.url_for("auth_callback"))
    prefix = _prefix(request)
    if not prefix:
        return base
    parsed = urlparse(base)
    return urlunparse(parsed._replace(path=f"{prefix}{parsed.path}"))


#: Marks a sign-in start already sent to the public URL's host, so a proxy that hides the
#: browser's host (rewrites Host, sends no X-Forwarded-Host) costs one extra hop, never a loop.
_PUBLIC_HOST_HOP = "public_host_hop"


def _browser_hostname(request: Request) -> str:
    """The hostname the browser addressed: the first ``X-Forwarded-Host`` (a proxy that rewrites
    Host, like the agent router in front of Azure, keeps the browser's there), else ``Host``."""
    forwarded = request.headers.get("x-forwarded-host", "").split(",")[0].strip()
    try:
        return urlsplit(f"//{forwarded or request.headers.get('host', '')}").hostname or ""
    except ValueError:
        return ""


def _public_host_redirect(request: Request) -> RedirectResponse | None:
    """302 to this same sign-in start on the public URL's host, or ``None``.

    The PKCE cookie belongs to the host that set it and the IDP returns to
    ``{public_url}/auth/callback``, so a sign-in started on any other name for this listener (an
    alias the operator still routes here) would end in "Missing PKCE state cookie". Moving the
    start keeps the cookie and the callback on one host; the user lands signed in there."""
    public_url = _prefix_mod.resolve_public_url(request.app.state)
    if not public_url or request.query_params.get(_PUBLIC_HOST_HOP):
        return None
    if urlsplit(public_url).hostname == _browser_hostname(request):
        return None
    query = urlencode([*request.query_params.multi_items(), (_PUBLIC_HOST_HOP, "1")])
    return RedirectResponse(url=f"{public_url}{request.url.path}?{query}", status_code=302)


def _provider_pkce_segments(cookie_payload: dict[str, str]) -> dict[str, str]:
    """Parse a provider's flat ``state=…;verifier=…`` PKCE string into a dict — the ONE place
    the flat form is parsed; :func:`set_pkce_cookie` encodes the dict."""
    flat = cookie_payload.get("hermes_session_pkce", "")
    return dict(seg.split("=", 1) for seg in flat.split(";") if "=" in seg)


def _validate_post_login_target(raw: str) -> str:
    """``raw`` (URL-decoded) if it is a safe same-origin path, else ``""``. Re-validated
    at every hop because a ``next=`` value can re-enter via a crafted URL."""
    decoded = unquote(raw) if raw else ""
    return decoded if decoded and is_safe_next_path(decoded) else ""


def _set_pkce(resp, request: Request, payload: dict[str, str]) -> None:
    set_pkce_cookie(resp, payload=payload, use_https=detect_https(request), prefix=_prefix(request),
                    gateway=webapp_sign_in.cookie_gateway(request))


def _clear_pkce(resp, request: Request) -> None:
    clear_pkce_cookie(resp, use_https=detect_https(request), prefix=_prefix(request),
                      gateway=webapp_sign_in.cookie_gateway(request))


def _set_session(resp, request: Request, session: Session) -> None:
    if private_launch(request.app.state):
        raise _http(403, _PRIVATE_LAUNCH_LOGIN_DETAIL)
    set_session_cookies(
        resp, access_token=session.access_token, refresh_token=session.refresh_token,
        access_token_expires_in=access_token_max_age(session), use_https=detect_https(request),
        prefix=_prefix(request), provider=session.provider, gateway=webapp_sign_in.cookie_gateway(request))
    webapp_sign_in.bind(resp, request)


def _reads_login_from_body(request: Request, redirect_uri: str = "") -> bool:
    """Whether a v1.1.0 client, which looks for its login id only in the body, sent *request*. Its
    Desktop has no session token for these two routes and sends that null as the header's text; its
    gateway connections sign in through *redirect_uri*'s path and use httpx's default User-Agent, which
    a proxy may replace, so the login remembers the answer. This picks a response format and
    authenticates nothing. Frozen: never add a client (they read the header; the released mobile apps
    refuse the body copy), and drop it once v1.1.0 is unsupported."""
    return (request.headers.get("x-hermes-session-token") == "null"
            or request.headers.get("user-agent", "").startswith("python-httpx/")
            or urlsplit(redirect_uri).path == "/webapp/gateway-connections/oauth/callback")


def _native_tokens(session: Session, login: str | None, in_body: bool) -> JSONResponse:
    """The native token/refresh answer: tokens in the body (no cookie), the login they belong to in a
    header, because the released mobile apps refuse a body with a key they do not know (#174565)."""
    body = {
        "access_token": session.access_token, "refresh_token": session.refresh_token,
        "token_type": "Bearer", "expires_at": session.expires_at,
        "provider": session.provider, "user_id": session.user_id}
    if not login:
        return JSONResponse(body)
    if in_body:
        body["login_id"] = login
    return JSONResponse(body, headers={"X-Hermes-Login-Id": login})


def _finish_native_login(
    request: Request, *, broker_state: str, session: Session, provider: str) -> str:
    """Mint the one-time loopback code and return the desktop's ``redirect_uri?code=…&state=…``.
    No session cookies on the native path — the desktop redeems at ``/auth/native/token``."""
    try:
        pending = native_flow.get_pending(broker_state)
        gw_code = native_flow.complete_pending(broker_state, session=session)
    except native_flow.NativeFlowError:
        _audit(request, AuditEvent.NATIVE_TOKEN_FAILURE, provider=provider,
               reason="pending_not_found")
        raise _http(400, _NATIVE_EXPIRED_DETAIL)
    sep = "&" if "?" in pending.redirect_uri else "?"
    query = urlencode({'code': gw_code, 'state': pending.client_state})
    _audit(request, AuditEvent.NATIVE_CODE_ISSUED, provider=provider, user_id=session.user_id)
    return f"{pending.redirect_uri}{sep}{query}"


def _login_failure(request: Request, provider: str, reason: str, **extra) -> None:
    _audit(request, AuditEvent.LOGIN_FAILURE, provider=provider, reason=reason, **extra)


def _login_success(request: Request, session: Session, provider: str) -> None:
    _audit(request, AuditEvent.LOGIN_SUCCESS, provider=provider, user_id=session.user_id,
           email=session.email, org_id=session.org_id)


def _externalize_post_login_target(target: str, prefix: str) -> str:
    """Prepend *prefix* to *target* when behind a reverse proxy.

    When the dashboard is mounted at a sub-path (e.g. ``/hermes``) via
    ``X-Forwarded-Prefix``, a bare ``/`` landing must become ``/hermes/``
    so the browser stays inside the mount. Paths that already carry the
    prefix are returned unchanged; the native loopback redirect (an
    absolute ``http://127.0.0.1...`` URL) never matches and is untouched.
    """
    prefix = prefix.rstrip("/")
    if not target or not prefix:
        return target
    if target == prefix or target.startswith(f"{prefix}/"):
        return target
    # The browser consumes the composed string, so validate that, not just its validated parts.
    composed = f"{prefix}{target}"
    return composed if is_same_origin_path(composed) else target


def _complete_login(request: Request, provider: str, session: Session, *, broker_state: str,
                    next_raw: str) -> tuple:
    """Shared tail of the callback + password routes after credentials verified: audit success,
    then either the native loopback redirect (no cookies) or the landing path. Returns
    ``(target_url, native)``. Every session and native code is minted through here, so it also
    refuses a session of a provider that requires the second factor unless that provider still
    verifies it: one minted on the password alone never leaves this function."""
    p = get_provider(provider)
    if p is not None and second_factor.requires_second_factor(p) and p.verify_session(
            access_token=session.access_token) is None:
        _login_failure(request, provider, "second_factor_missing")
        raise _http(403, "This sign-in still needs its passkey step.")
    _login_success(request, session, provider)
    if broker_state:
        return _finish_native_login(
            request, broker_state=broker_state, session=session, provider=provider), True
    landing = _validate_post_login_target(next_raw) or "/"
    return _externalize_post_login_target(landing, _prefix(request)), False


# PKCE cookie fields Hermes owns: the callback dispatches on ``provider`` and trusts ``next`` and
# ``broker``. A provider's own segments never supply them, so a provider serialising its own name
# (which may differ from its registry key) cannot redirect the callback to another registration.
_HERMES_PKCE_FIELDS = frozenset({"provider", "next", "broker"})


def _start_upstream_login(request: Request, name: str, p, *, audit_failure: bool, extra_pkce: dict[str, str]):
    """Run ``start_login`` and 302 to the IDP with the PKCE cookie set. That cookie is the only
    server-controlled channel surviving the round trip (IDPs echo back only code+state), so it
    carries the provider's registry key *name* plus ``extra_pkce``, over whatever the provider's
    own payload says for those fields."""
    if name == "nous" and webapp_sign_in.applies(request):
        webapp_sign_in.warn_lost_lan_address(request)
    try:
        ls = p.start_login(redirect_uri=_redirect_uri(request))
    except ProviderError as e:
        if audit_failure:
            _login_failure(request, name, "provider_unreachable")
        raise _http(503, f"Provider unreachable: {e}")
    resp = RedirectResponse(url=ls.redirect_url, status_code=302)
    pkce = {key: value for key, value in _provider_pkce_segments(ls.cookie_payload).items()
            if key not in _HERMES_PKCE_FIELDS}
    pkce["provider"] = name
    pkce.update(extra_pkce)
    _set_pkce(resp, request, pkce)
    return resp


# --- Public: login page + provider list ------------------------------------

@router.get("/login", name="login_page")
async def login_page(request: Request) -> HTMLResponse:
    if private_launch(request.app.state) and not _has_active_native_broker(request):
        return HTMLResponse(render_private_launch_html(surface(request.app.state)), headers=_NO_STORE)
    # ``next=`` is set by the gate's redirect but /login is reachable directly.
    next_path = _validate_post_login_target(request.query_params.get("next", ""))
    return HTMLResponse(
        render_login_html(next_path=next_path, prefix=_prefix(request)), headers=_NO_STORE)


@router.get("/api/auth/providers", name="auth_providers")
async def api_auth_providers(request: Request = None) -> Any:  # type: ignore[assignment]  # None when awaited in-process
    # Only interactive providers are sign-in options; fail closed on zero
    # session providers. A deployment authenticated solely by a provisioned
    # credential (interactive_login False — the session-token provider) or a
    # loopback Webapp (private_launch — launch-link-only) answers an empty list:
    # there is no browser sign-in to offer, which is correct, not an outage.
    if request is not None and private_launch(request.app.state):
        return {"providers": []}
    if not list_session_providers():
        return JSONResponse({"detail": "no auth providers registered"}, status_code=503)
    # Named by registry key: a provider's ``name`` read now may differ from the one it registered under.
    return {"providers": [_advertised_provider(name, p) for name, p in list_interactive_entries()]}


def _advertised_provider(name: str, p) -> dict[str, Any]:
    """A sign-in option as clients see it. A password provider that also requires the passkey is
    not advertised as password-only, and names its second factor: native clients (Hermes Desktop)
    then sign in through the system browser, where the passkey prompt works, instead of their
    embedded window, where it does not."""
    entry: dict[str, Any] = {"name": name, "display_name": p.display_name,
                             "supports_password": bool(getattr(p, "supports_password", False))}
    if second_factor.requires_second_factor(p):
        entry.update(supports_password=False, second_factor="webauthn")
    return entry


# --- Public: OAuth round trip ----------------------------------------------

@router.get("/auth/login", name="auth_login")
async def auth_login(request: Request, provider: str, next: str = ""):
    _refuse_private_launch_browser_login(request)
    if (moved := _public_host_redirect(request)) is not None:
        return moved
    p = get_provider(provider)
    if p is None:
        raise _http(404, f"Unknown provider: {provider!r}")
    if not getattr(p, "supports_session", True):
        raise _http(404, f"Provider does not support interactive login: {provider!r}")
    if not getattr(p, "interactive_login", True):
        # Verifies credentials but has no sign-in flow (the session-token provider):
        # never 500 inside start_login — answer the same 404 an unknown provider gets.
        raise _http(404, f"Provider has no interactive login: {provider!r}")
    safe_next = _validate_post_login_target(next)
    if getattr(p, "supports_password", False):
        login_url = f"{_prefix(request)}/login"
        if safe_next:
            login_url = f"{login_url}?next={quote(safe_next, safe='')}"
        return RedirectResponse(url=login_url, status_code=302)
    resp = _start_upstream_login(
        request, provider, p, audit_failure=True, extra_pkce={"next": safe_next} if safe_next else {})
    _audit(request, AuditEvent.LOGIN_START, provider=provider)
    return resp


# --- Public: RFC 8252 native-app authorization (system browser + loopback + PKCE)

# RFC 8252 loopback IP literals -> their canonical URL authority spelling.
_LOOPBACK_NETLOC_HOSTS = {"127.0.0.1": "127.0.0.1", "::1": "[::1]"}


def _validate_loopback_redirect_uri(raw: str) -> str:
    """Return a canonical RFC 8252 loopback URI or reject it.

    Both the server parser and the system browser must see the same authority: URL userinfo,
    backslashes, fragments, controls, and non-canonical host/port spellings are rejected before
    the URI is persisted. ``localhost`` is rejected in favour of IP literals (RFC 8252 §8.3).
    """
    if not raw:
        raise _http(400, "redirect_uri required")
    if (
        not raw.isascii()
        or "\\" in raw
        or any(ord(ch) <= 0x20 or ord(ch) == 0x7F for ch in raw)
    ):
        raise _http(400, "native redirect_uri must use a canonical loopback URL")
    try:
        parsed = urlparse(raw)
        hostname = parsed.hostname
        port = parsed.port
    except ValueError:
        raise _http(400, "native redirect_uri must use a canonical loopback URL")
    if parsed.scheme != "http":
        raise _http(400, "native redirect_uri must be http:// on the loopback interface")
    if "#" in raw:
        raise _http(400, "native redirect_uri must not contain a fragment")
    if parsed.username is not None or parsed.password is not None:
        raise _http(400, "native redirect_uri must not contain userinfo")
    canonical_host = _LOOPBACK_NETLOC_HOSTS.get(hostname)
    if canonical_host is None:
        raise _http(400, "native redirect_uri host must be a loopback IP literal (127.0.0.1 / ::1)")
    canonical_netloc = canonical_host + (f":{port}" if port is not None else "")
    if parsed.netloc != canonical_netloc:
        raise _http(400, "native redirect_uri must use a canonical loopback authority")
    # scheme/netloc are already canonical and fragments rejected; only an empty path needs "/".
    return urlunparse(parsed._replace(path=parsed.path or "/"))


def _select_native_provider(provider: str) -> Optional[ProviderEntry]:
    """Resolve the provider for a native authorize request. An empty ``provider`` auto-selects
    the ONLY interactive session provider (password providers included — native sign-in brokers
    them via ``/login``); with several the caller renders a chooser instead of guessing."""
    if provider:
        found = get_provider(provider)
        return ProviderEntry(provider, found) if found is not None else None
    candidates = list_interactive_entries()
    return candidates[0] if len(candidates) == 1 else None


@router.get("/auth/native/authorize", name="auth_native_authorize")
async def auth_native_authorize(
    request: Request, provider: str = "", code_challenge: str = "",
    code_challenge_method: str = "", redirect_uri: str = "", state: str = ""):
    """Begin an RFC 8252 native-app login: stash a pending broker authorization keyed by an
    opaque ``broker_state`` riding in the gateway's own PKCE cookie (the desktop's
    challenge/state never touch it), then run the normal upstream round trip. Password providers
    go to the ``/login`` form instead."""
    if (moved := _public_host_redirect(request)) is not None:
        return moved
    if code_challenge_method.upper() != "S256":
        raise _http(400, "code_challenge_method must be S256")
    if not code_challenge:
        raise _http(400, "code_challenge required")
    redirect_uri = _validate_loopback_redirect_uri(redirect_uri)
    selected = _select_native_provider(provider)
    if selected is None and not provider:
        candidates = list_interactive_entries()
        if len(candidates) > 1:
            # Render the chooser BEFORE allocating broker state or setting a cookie: every link
            # re-enters this same validated route with an explicit provider.
            return HTMLResponse(
                render_native_provider_choice_html(
                    providers=candidates,
                    authorize_path=f"{_prefix(request)}/auth/native/authorize",
                    code_challenge=code_challenge,
                    code_challenge_method=code_challenge_method,
                    redirect_uri=redirect_uri, state=state,
                    prefix=_prefix(request)),
                headers=_NO_STORE)
    if selected is None:
        raise _http(404, f"Unknown provider: {provider!r}")
    name, p = selected
    if not getattr(p, "supports_session", True) or not getattr(p, "interactive_login", True):
        # Checked BEFORE register_pending: a provisioned-credential provider (session-token)
        # has only a start_login stub, so it must never reach the upstream round trip.
        raise _http(400, f"Provider does not support native login: {name!r}")
    try:
        broker_state = native_flow.register_pending(
            code_challenge=code_challenge, redirect_uri=redirect_uri, client_state=state,
            client_ip=_client_ip(request))
    except native_flow.NativeFlowError as e:
        raise _http(503, str(e))
    if getattr(p, "supports_password", False):
        _audit(request, AuditEvent.NATIVE_AUTHORIZE_START, provider=name)
        resp = RedirectResponse(url=f"{_prefix(request)}/login", status_code=302)
        _set_pkce(resp, request, {"provider": name, "broker": broker_state})
        return resp
    resp = _start_upstream_login(
        request, name, p, audit_failure=False, extra_pkce={"broker": broker_state})
    _audit(request, AuditEvent.NATIVE_AUTHORIZE_START, provider=name)
    return resp


def _repeated_callback(request: Request, state: str):
    """The answer to a callback whose sign-in already completed (``completed_callbacks``), or
    ``None``. Recognised by the server-minted *state* alone: the first callback's response
    deleted the PKCE cookie, so a browser honouring that sends none. Never redeems the
    provider's single-use code again and sets no session: a native sign-in's tab points back to
    the app, a browser's goes to the landing page the first callback chose. Checked before the
    loopback Webapp's refusal, whose native exemption needs the broker the first callback used up."""
    done = completed_callbacks.completed(state) if state else None
    if done is None:
        return None
    _log.info("dashboard-auth: repeated /auth/callback for a completed sign-in; not redeemed again")
    if done.native:
        resp = HTMLResponse(render_native_sign_in_done_html(), headers=_NO_STORE)
    else:
        resp = RedirectResponse(url=done.landing, status_code=302)
    # Clear only this sign-in's PKCE cookie: one holding another state is a newer sign-in in progress.
    pkce_raw = read_pkce_cookie(request, webapp_sign_in.cookie_gateway(request))
    if pkce_raw and parse_pkce_payload(pkce_raw).get("state", "") == state:
        _clear_pkce(resp, request)
    return resp


@router.get("/auth/callback", name="auth_callback")
async def auth_callback(
    request: Request, code: str = "", state: str = "", error: str = "",
    error_description: str = ""):
    if (repeat := _repeated_callback(request, state)) is not None:
        return repeat
    _refuse_private_launch_browser_login(request, allow_native=True)
    pkce_raw = read_pkce_cookie(request, webapp_sign_in.cookie_gateway(request))
    if not pkce_raw:
        _audit(request, AuditEvent.LOGIN_FAILURE, reason="missing_pkce_cookie")
        raise _http(400, "Missing PKCE state cookie")
    # ``next`` and ``broker`` come from the server-set cookie ONLY: the IDP
    # echoes back just code+state, so any such query param is attacker controlled.
    parts = parse_pkce_payload(pkce_raw)
    provider_name = parts.get("provider", "")
    p = get_provider(provider_name)
    if p is None:
        raise _http(400, f"Unknown provider in cookie: {provider_name!r}")
    if error:
        _login_failure(request, provider_name, "idp_error", error=error)
        raise _http(400, f"OAuth error from provider: {error} ({error_description})")
    if not state or state != parts.get("state", ""):
        _login_failure(request, provider_name, "state_mismatch")
        raise _http(400, "OAuth state mismatch (CSRF check failed)")
    try:
        session = keyed_identity(p.complete_login(
            code=code, state=state, code_verifier=parts.get("verifier", ""),
            redirect_uri=_redirect_uri(request)), provider_name)
    except InvalidCodeError as e:
        _login_failure(request, provider_name, "invalid_code")
        raise _http(400, f"Invalid code: {e}")
    except ProviderError as e:
        _login_failure(request, provider_name, "provider_unreachable")
        raise _http(503, f"Provider unreachable: {e}")
    target, native = _complete_login(
        request, provider_name, session, broker_state=parts.get("broker", ""),
        next_raw=parts.get("next", ""))
    resp = RedirectResponse(url=target, status_code=302)
    if not native:
        _set_session(resp, request, session)
    _clear_pkce(resp, request)
    # Clear the one-shot auto-SSO loop-guard so it never suppresses a future silent attempt.
    clear_sso_attempt_cookie(resp, prefix=_prefix(request), gateway=webapp_sign_in.cookie_gateway(request))
    completed_callbacks.record(state, completed_callbacks.CompletedSignIn(native=native, landing="" if native else target))
    return resp


# --- Public: password (non-redirect) login ---------------------------------
# Brute-force throttle: a process-local sliding window per client IP. Best-effort
# defence-in-depth on top of the provider's constant-time verify (resets on restart).
# Uses the ASGI peer; trusted proxy normalization must happen upstream.
_PW_RATE_MAX_ATTEMPTS = 10
_PW_RATE_WINDOW_SEC = 60.0
_PW_RATE_MAX_BUCKETS = 4096
_pw_attempts: OrderedDict[str, deque[float]] = OrderedDict()
_pw_attempts_lock = threading.Lock()


def _prune_password_rate_buckets_locked(cutoff: float) -> None:
    """Drop expired/empty password-login limiter buckets.

    Must be called with ``_pw_attempts_lock`` held.
    """
    for bucket_key in list(_pw_attempts.keys()):
        bucket = _pw_attempts[bucket_key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if not bucket:
            _pw_attempts.pop(bucket_key, None)


def _password_rate_limited(ip: str) -> bool:
    """True if ``ip`` exceeded the budget; records the attempt when allowed. An empty IP shares
    one bucket — fail-safe toward throttling."""
    now = time.monotonic()
    cutoff = now - _PW_RATE_WINDOW_SEC
    with _pw_attempts_lock:
        key = ip or "_unknown_"
        max_buckets = max(1, int(_PW_RATE_MAX_BUCKETS))
        if key not in _pw_attempts and len(_pw_attempts) >= max_buckets:
            _prune_password_rate_buckets_locked(cutoff)
        while key not in _pw_attempts and len(_pw_attempts) >= max_buckets:
            _pw_attempts.popitem(last=False)

        bucket = _pw_attempts.get(key)
        if bucket is None:
            bucket = deque()
            _pw_attempts[key] = bucket
        else:
            _pw_attempts.move_to_end(key)
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= _PW_RATE_MAX_ATTEMPTS:
            return True
        bucket.append(now)
        return False


def _reset_password_rate_limit() -> None:
    """Test-only: clear all rate-limit buckets."""
    with _pw_attempts_lock:
        _pw_attempts.clear()


# Shared login budget for every credential-ceremony POST (password-login and the
# webauthn ceremony routes ride the SAME per-IP bucket — design doc §6). Thin
# aliases keep the historical password names import-stable for existing tests.
_login_rate_limited = _password_rate_limited
_reset_login_rate_limit = _reset_password_rate_limit


class _PasswordLoginBody(BaseModel):
    # Providers use short stable IDs, not display names or URLs.
    provider: str = Field(max_length=128)
    username: str
    password: str
    next: str = ""


@router.post("/auth/password-login", name="auth_password_login")
async def auth_password_login(request: Request, body: _PasswordLoginBody):
    """Authenticate a username/password against a password provider.

    Returns ``{"ok": true, "next": <path>}`` (the form POSTs via fetch, which follows a 302
    opaquely) and sets the session cookies; with a native ``broker`` handle in the PKCE cookie,
    ``next`` is the desktop's loopback redirect and NO cookies are set. Failures are deliberately
    generic (no username/provider oracle): unknown/non-password provider 404, bad credentials
    401, store unreachable 503, rate limited 429.
    """
    _refuse_private_launch_browser_login(request, allow_native=True)
    if _password_rate_limited(_client_ip(request)):
        _login_failure(request, body.provider, "rate_limited")
        raise _http(429, "Too many login attempts. Try again shortly.")
    p = get_provider(body.provider)
    if p is None or not getattr(p, "supports_password", False):
        _login_failure(request, body.provider, "unknown_password_provider")
        raise _http(404, "Unknown provider")
    # The native broker handle also records WHICH provider the flow was started for. Enforce
    # equality BEFORE verifying credentials so a flow started for provider A cannot be completed
    # with provider B's credentials.
    pkce_raw = read_pkce_cookie(request, webapp_sign_in.cookie_gateway(request))
    pkce_parts = parse_pkce_payload(pkce_raw) if pkce_raw else {}
    broker_state = pkce_parts.get("broker", "")
    if broker_state and pkce_parts.get("provider", "") != body.provider:
        _audit(request, AuditEvent.NATIVE_TOKEN_FAILURE, provider=body.provider,
               reason="provider_mismatch")
        raise _http(400, "This native sign-in was started for a different provider; "
                         "use that provider's form or restart sign-in.")
    try:
        session = keyed_identity(
            p.complete_password_login(username=body.username, password=body.password), body.provider)
    except InvalidCredentialsError:
        _login_failure(request, body.provider, "invalid_credentials")
        raise _http(401, "Invalid credentials")
    except NotImplementedError:
        # supports_password True but method not implemented: a provider bug.
        raise _http(500, "Provider misconfigured")
    except ProviderError as e:
        _login_failure(request, body.provider, "provider_unreachable")
        raise _http(503, f"Provider unreachable: {e}")
    if second_factor.requires_second_factor(p):
        return _start_second_factor(
            request, body.provider, session, broker_state=broker_state, next_raw=body.next)
    target, native = _complete_login(
        request, body.provider, session, broker_state=broker_state, next_raw=body.next)
    resp = JSONResponse({"ok": True, "next": target})
    if native:
        _clear_pkce(resp, request)
    else:
        _set_session(resp, request, session)
    return resp


def _start_second_factor(request: Request, provider: str, session: Session, *, broker_state: str,
                         next_raw: str) -> JSONResponse:
    """Park a password sign-in that passed and answer with the passkey ceremony it still needs.

    The password's own session is dropped: ``/auth/webauthn/verify`` asks the provider for a new one
    once the passkey passes. Fails closed (503) when no second factor is registered, and refuses
    (403) an origin the passkeys are not bound to, rather than ever signing in on the password."""
    entry = second_factor.second_factor_entry()
    if entry is None:
        _login_failure(request, provider, "second_factor_unavailable")
        raise _http(503, "This Hermes requires a passkey after the password, but its passkey check "
                         "is not available. Check `hermes logs` and `hermes webapp passkey setup` "
                         "on the host.")
    if not entry.provider.webauthn_offered_for_request(request):
        _login_failure(request, provider, "second_factor_wrong_origin")
        raise _http(403, "Passkeys work only at this Hermes's configured address. Sign in there.")
    try:
        options, handle = entry.provider.webauthn_login_options(client_ip=_client_ip(request))
    except (ProviderError, ChallengeError) as exc:
        _login_failure(request, provider, "second_factor_unavailable")
        raise _http(503, str(exc))
    ttl = max(30, int(getattr(entry.provider, "challenge_ttl_seconds", 120)))
    first_factor = second_factor.FirstFactor(
        provider=provider, user_id=session.user_id, broker_state=broker_state, next=next_raw,
        expires_at=int(time.time()) + ttl)
    if not second_factor.park(handle, first_factor):
        raise _http(503, "Too many sign-ins in progress. Try again shortly.")
    _audit(request, AuditEvent.SECOND_FACTOR_START, provider=provider, user_id=session.user_id)
    resp = JSONResponse({"ok": True, "second_factor": "webauthn", "options": options}, headers=_NO_STORE)
    set_webauthn_challenge_cookie(
        resp, handle=handle, max_age=ttl, use_https=detect_https(request), prefix=_prefix(request),
        gateway=webapp_sign_in.cookie_gateway(request))
    return resp


@router.post("/auth/logout", name="auth_logout")
async def auth_logout(request: Request):
    at, rt = read_session_cookies(request, webapp_sign_in.cookie_gateway(request))
    # Best-effort revoke on every provider; failures logged, never raised. The access token too:
    # a long-TTL one outlives the refresh token and its cookie.
    for name, provider in list_provider_entries() if at or rt else ():
        try:
            if rt:
                provider.revoke_session(refresh_token=rt)
            if at:
                provider.revoke_access_session(access_token=at)
        except Exception as e:
            _log.warning("dashboard-auth: revoke on %r failed: %s", name, e)
    if rt:
        # After the revoke: a refresh that starts later is refused by the provider, an earlier one
        # in flight is barred from caching, and a cached rotation of this login is dropped.
        forget_refresh(rt)
    sess = getattr(request.state, "session", None)
    _audit(request, AuditEvent.LOGOUT, provider=(sess.provider if sess else "unknown"),
           user_id=(sess.user_id if sess else ""))
    prefix = _prefix(request)
    resp = RedirectResponse(url=f"{prefix}/login", status_code=302)
    clear_session_cookies(resp, prefix=prefix, gateway=webapp_sign_in.cookie_gateway(request))
    _clear_pkce(resp, request)
    return resp


# --- Auth-required: identity probe + WS ticket for the SPA -----------------

def _require_session(request: Request):
    sess = getattr(request.state, "session", None)
    if sess is None:
        raise _http(401, "Unauthorized")
    return sess


@router.get("/api/auth/me", name="auth_me")
async def api_auth_me(request: Request):
    """Return the verified session as JSON.

    Gated mode: the auth middleware attached a verified Session — return it.
    Loopback mode (``auth_required`` False): there is no OAuth Session, but the
    legacy ``_SESSION_TOKEN`` middleware has already validated the bearer
    token for non-public ``/api/`` routes. Report the loopback identity
    honestly instead of 401-ing (GH #66223). Belt-and-braces: re-verify the
    token so the handler stays safe even if this route were ever allowlisted.
    """
    sess = getattr(request.state, "session", None)
    if sess is None:
        if getattr(request.app.state, "auth_required", False):
            raise _http(401, "Unauthorized")
        from hermes_cli.web_server import _has_valid_session_token

        if not _has_valid_session_token(request):
            raise _http(401, "Unauthorized")
        return {
            "user_id": "local",
            "email": "",
            "display_name": "Local",
            "org_id": "",
            "provider": "loopback",
            "expires_at": 0,
        }
    return {
        "user_id": sess.user_id, "email": sess.email, "display_name": sess.display_name,
        "org_id": sess.org_id, "provider": sess.provider, "expires_at": sess.expires_at}


@router.post("/api/auth/ws-ticket", name="auth_ws_ticket")
async def api_auth_ws_ticket(request: Request):
    """Mint a 30s single-use ticket for a WS upgrade (browsers cannot set
    ``Authorization`` on the upgrade); one ticket per WS."""
    sess = _require_session(request)
    from hermes_cli.dashboard_auth.ws_tickets import TTL_SECONDS, mint_ticket
    # On the gateway's Webapp the ticket carries the login's sign-in binding, so the socket it opens
    # closes at sign-out (``hermes_cli.webapp_sign_in``).
    signed_in = webapp_sign_in.sign_in_of(request)
    ticket = mint_ticket(user_id=sess.user_id, provider=sess.provider, issuer=sess.issuer,
                         extra={"sign_in": signed_in} if signed_in else None)
    _audit(request, AuditEvent.WS_TICKET_MINTED, provider=sess.provider, user_id=sess.user_id)
    return {"ticket": ticket, "ttl_seconds": TTL_SECONDS}


# --- Public: RFC 8252 native-app token exchange + refresh ------------------

class _NativeTokenBody(BaseModel):
    code: str
    code_verifier: str


@router.post("/auth/native/token", name="auth_native_token")
async def auth_native_token(request: Request, body: _NativeTokenBody):
    """Exchange a loopback gateway code + PKCE verifier for bearer tokens. The code is consumed
    on every path (no verifier oracle, no replay); any failure is a generic 400. Tokens go in
    the JSON body; no cookie is set."""
    try:
        issued = native_flow.redeem_code(code=body.code, code_verifier=body.code_verifier)
    except native_flow.CodeInvalid:
        _audit(request, AuditEvent.NATIVE_TOKEN_FAILURE, reason="invalid_code_or_pkce")
        raise _http(400, "Invalid or expired authorization code.")
    session = issued.session
    login, in_body = webapp_sign_in.gave_native_app(
        request, session, reads_body=_reads_login_from_body(request, issued.redirect_uri))
    _audit(request, AuditEvent.NATIVE_TOKEN_SUCCESS, provider=session.provider,
           user_id=session.user_id)
    return _native_tokens(session, login, in_body)


class _NativeLogoutBody(BaseModel):
    login_id: str = ""
    token: str
    access_token: str = ""


@router.post("/auth/native/logout", name="auth_native_logout")
async def auth_native_logout(request: Request, body: _NativeLogoutBody):
    from hermes_cli import web_session_sockets as sockets

    # A running pre-update listener cannot account for its open native sockets.
    if not webapp_sign_in.applies(request) or not hasattr(sockets, "_admission_current"):
        return {"revoked": False}
    login, saved = webapp_sign_in.revoke_native(request, body.login_id, body.token, body.access_token)
    if login:
        sockets.close_all(login)
    return {"revoked": saved}


class _NativeRefreshBody(BaseModel):
    refresh_token: str
    provider: str = ""


@router.post("/auth/native/refresh", name="auth_native_refresh")
async def auth_native_refresh(request: Request, body: _NativeRefreshBody):
    """Rotate a desktop-held refresh token (mirrors the gate's ``_attempt_refresh``): every
    provider rejecting the RT -> 401 ``session_expired`` (desktop re-logs); none rotated and one
    unreachable -> 503. On the gateway's Webapp behind the gate it renews only refresh tokens
    this listener gave a native app's sign-in (``webapp_sign_in.token_works_alone``)."""
    if not body.refresh_token:
        raise _http(400, "refresh_token required")
    if not webapp_sign_in.token_works_alone(request, body.refresh_token):
        _audit(request, AuditEvent.REFRESH_FAILURE, reason="not_a_native_sign_in")
        return JSONResponse(
            {"error": "session_expired",
             "detail": "Refresh token expired or invalid; start a new sign-in."}, status_code=401)

    def _audit_unreachable(name: str) -> None:
        # Same audit record the cookie gate writes (``middleware._attempt_refresh``): without it
        # an IdP outage on this route reached only agent.log and the audit trail showed nothing.
        _audit(request, AuditEvent.REFRESH_FAILURE, provider=name, reason="provider_unreachable")

    try:
        # Off the event loop: the provider call is synchronous network I/O and a slow IdP
        # otherwise wedges every public endpoint (/api/status) behind it.
        refreshed = await run_in_threadpool(
            refresh_session_coalesced, body.refresh_token, body.provider,
            phase="native refresh", log=_log, on_unreachable=_audit_unreachable)
    except ProviderError as e:
        raise _http(503, f"Auth provider {str(e)!r} unreachable")
    if refreshed is not None:
        session = refreshed[0]
        login, in_body = webapp_sign_in.gave_native_app(
            request, session, renewal=body.refresh_token, reads_body=_reads_login_from_body(request))
        _audit(request, AuditEvent.REFRESH_SUCCESS, provider=session.provider,
               user_id=session.user_id)
        return _native_tokens(session, login, in_body)
    _audit(request, AuditEvent.REFRESH_FAILURE, reason="all_providers_rejected_rt")
    return JSONResponse(
        {"error": "session_expired",
         "detail": "Refresh token expired or invalid; start a new sign-in."}, status_code=401)
