"""Declarative OAuth 2.0 Authorization-Code + PKCE login for out-of-tree model-provider plugins.

A plugin declares endpoints and public-client metadata in :class:`OAuthPKCEConfig` and plugs the two
factories into the ``ProviderProfile`` hooks::

    cfg = OAuthPKCEConfig(client_id="…", authorize_url="https://…", token_url="https://…", scopes=("…",))
    ProviderProfile(name="example", auth_type="oauth_external",
                    auth_handler=pkce_auth_handler(cfg), refresh_credential=pkce_refresh_credential(cfg))

Hermes owns the security boundary: HTTPS-only endpoints (plain HTTP only for a loopback-literal host,
i.e. a local development IdP), token endpoint host checked against the same allowlist as the authorize
URL BEFORE any request, S256 PKCE, CSRF ``state`` compared in constant time, an RFC 8252 loopback
listener on the literal ``127.0.0.1`` (explicit port, ``0`` = OS-assigned), manual callback URL paste
fallback for remote/SSH hosts, clean ``error=access_denied`` cancellation without disturbing existing
accounts, a 10-minute default timeout, persistence as a ``PooledCredential`` and single-use refresh
tokens re-read from the store under the auth lock. No token, ``state`` or verifier is ever logged.

Lives in ``hermes_cli`` because everything it drives (loopback helpers, the auth store lock, the pool)
does; every core import is deferred into the callables so a plugin may import this module while
provider discovery is still running inside ``hermes_cli.auth``'s own import.
"""

from __future__ import annotations

import hmac
import logging
import os
import secrets
import select
import sys
import threading
import time
import uuid
import webbrowser
from dataclasses import dataclass, field, replace
from http.server import BaseHTTPRequestHandler
from typing import Any, Callable, Mapping, Optional
from urllib.parse import parse_qs, urlencode, urlparse, urlsplit

from hermes_cli.auth_constants import AuthError

logger = logging.getLogger(__name__)

POOL_SOURCE = "manual:loopback_pkce"  # ``manual:`` prefix = never pruned by load_pool() re-seeding
_LOOPBACK_LITERALS = frozenset({"127.0.0.1", "::1"})
REDIRECT_HOSTS = frozenset({"127.0.0.1", "localhost"})
DEFAULT_OAUTH_TIMEOUT_SECONDS = 600.0  # 10 minutes (allows time for account/plan checkout)


class OAuthLoginCancelled(AuthError):
    """Neutral retryable cancellation when the user declines OAuth consent (``error=access_denied``)."""


@dataclass(frozen=True)
class OAuthPKCEConfig:
    """Public-client OAuth metadata for one provider. No client secret — PKCE is the proof."""

    client_id: str
    authorize_url: str
    token_url: str
    scopes: tuple[str, ...] = ()
    redirect_port: int = 0  # 0 = OS-assigned; pin it when the IdP allowlists an exact redirect URI
    redirect_path: str = "/callback"
    audience: Optional[str] = None
    extra_authorize_params: Mapping[str, str] = field(default_factory=dict)
    extra_token_params: Mapping[str, str] = field(default_factory=dict)
    # Hosts the token endpoint may live on; default = the authorize URL's host (and its subdomains).
    allowed_hosts: tuple[str, ...] = ()
    timeout_seconds: float = DEFAULT_OAUTH_TIMEOUT_SECONDS
    label: str = ""
    # Confidential or DPoP-bound client behind a custom transport: called with the grant fields
    # (``grant_type``, ``code`` / ``refresh_token``, ``redirect_uri``, ``code_verifier``) INSTEAD of
    # POSTing ``token_url``; returns the token-endpoint JSON or raises ``AuthError``.
    token_request: Optional[Callable[[dict[str, str]], Mapping[str, Any]]] = None
    # Fields added later go last so positional construction of the earlier fields keeps its meaning.
    scope_separator: str = " "  # RFC 6749 says space; a few IdPs (Linear) require a comma-joined list
    # Host written into the redirect URI. The listener always binds 127.0.0.1; "localhost" is for IdPs
    # that refuse IP-address redirect URIs (QuickBooks).
    redirect_host: str = "127.0.0.1"
    # Generate a fresh 32-byte OIDC ``nonce`` for the authorize URL and pass it to ``token_request``.
    oidc_nonce: bool = False
    # Offer manual callback URL paste alongside the loopback listener on remote/headless sessions.
    allow_manual_callback_paste: bool = True
    # Pool-row ``extra`` keys holding the account subject that ``logout --sub`` matches (besides id/label).
    subject_extra_keys: tuple[str, ...] = ("sub",)
    expected_issuer: Optional[str] = None


def _err(provider: str, message: str, code: str) -> AuthError:
    return AuthError(f"{provider}: {message}", provider=provider, code=code)


def _host_allowed(host: str, allowlist: tuple[str, ...]) -> bool:
    return any(host == apex or host.endswith(f".{apex}") for apex in allowlist)


def _endpoint_host(provider: str, name: str, url: str) -> str:
    parsed = urlparse(str(url or "").strip())
    host = (parsed.hostname or "").lower()
    if not host:
        raise _err(provider, f"OAuth {name} has no host.", "oauth_endpoint_invalid")
    if parsed.scheme != "https" and not (parsed.scheme == "http" and host in _LOOPBACK_LITERALS):
        raise _err(provider, f"OAuth {name} must use HTTPS.", "oauth_endpoint_invalid")
    return host


def validate_config(provider: str, cfg: OAuthPKCEConfig) -> None:
    """Refuse a misdeclared config before any network request (login AND refresh call this)."""
    if cfg.token_request is not None:
        return  # custom token transport validates its own endpoints
    if not str(cfg.client_id or "").strip():
        raise _err(provider, "OAuth client_id is missing.", "oauth_client_id_missing")
    authorize_host = _endpoint_host(provider, "authorize_url", cfg.authorize_url)
    token_host = _endpoint_host(provider, "token_url", cfg.token_url)
    allowlist = tuple(h.lower() for h in cfg.allowed_hosts) or (authorize_host,)
    if not _host_allowed(token_host, allowlist):
        raise _err(provider, f"OAuth token_url host {token_host!r} is not on the allowlist "
                   f"{sorted(allowlist)}.", "oauth_token_host_rejected")
    if not 0 <= int(cfg.redirect_port) <= 65535:
        raise _err(provider, "OAuth redirect_port must be within 0..65535.", "oauth_redirect_invalid")
    if cfg.redirect_host not in REDIRECT_HOSTS:
        raise _err(provider, f"OAuth redirect_host must be one of {sorted(REDIRECT_HOSTS)}.", "oauth_redirect_invalid")


def _post_token(provider: str, cfg: OAuthPKCEConfig, data: dict[str, str], *, code: str) -> dict[str, Any]:
    """POST the token endpoint (or the plugin's custom transport) and return the rotated pool fields;
    the payload is never logged."""
    from hermes_cli.auth import _default_verify
    from hermes_cli.auth_constants import httpx

    if cfg.token_request is not None:
        return _token_fields(provider, cfg.token_request(dict(data)), data, code)
    body = {**cfg.extra_token_params, **data, "client_id": cfg.client_id}
    body.pop("nonce", None)  # OIDC nonce is never a standard /token form field
    if cfg.audience:
        body.setdefault("audience", cfg.audience)
    try:
        response = httpx.post(cfg.token_url, data=body, headers={"Accept": "application/json"},
                              timeout=30.0, verify=_default_verify())
    except Exception as exc:
        raise _err(provider, f"OAuth token request failed: {type(exc).__name__}", code) from exc
    if response.status_code >= 400:
        raise _token_http_error(provider, response, code)
    return _token_fields(provider, response.json(), data, code)


def _token_fields(provider: str, payload: Mapping[str, Any], data: dict[str, str], code: str) -> dict[str, Any]:
    """Pool fields from a token-endpoint payload; a response without ``refresh_token`` keeps the old one."""
    from hermes_cli.auth import _coerce_ttl_seconds, _utc_now_z

    access_token = str(payload.get("access_token") or "").strip()
    if not access_token:
        raise _err(provider, "OAuth token response carried no access_token.", code)
    ttl = _coerce_ttl_seconds(payload.get("expires_in", 0))
    return {
        "access_token": access_token,
        "refresh_token": str(payload.get("refresh_token") or data.get("refresh_token") or "").strip() or None,
        "expires_at_ms": int(time.time() * 1000) + ttl * 1000 if ttl else None,
        "last_refresh": _utc_now_z(),
    }


def _token_http_error(provider: str, response: Any, fallback_code: str) -> AuthError:
    """Map a failed token HTTP response. A grant-dead JSON ``error`` value becomes the
    error's ``code`` — the pool's plugin recovery treats those codes as terminal. The
    response body is not logged."""
    from hermes_cli.auth import _OAUTH_GRANT_DEAD_CODES

    error = ""
    try:
        payload = response.json()
        if isinstance(payload, dict):
            error = str(payload.get("error") or "").strip()
    except Exception:
        error = ""
    if error in _OAUTH_GRANT_DEAD_CODES:
        return _err(provider, f"OAuth token request failed with HTTP {response.status_code} ({error}).", error)
    return _err(provider, f"OAuth token request failed with HTTP {response.status_code}.", fallback_code)


def _pool_provider(args: Any) -> str:
    """Canonical profile name for the credential pool. ``args.provider`` may be an alias."""
    raw = str(getattr(args, "provider", "") or "").strip().lower()
    from providers import get_provider_profile
    profile = get_provider_profile(raw)
    return profile.name if profile is not None else raw


def _callback_params(query: str, *, issuer_bound: bool) -> dict[str, Any]:
    params = parse_qs(query, keep_blank_values=issuer_bound)
    if not issuer_bound:
        return {key: params.get(key, [None])[0] for key in ("code", "state", "error", "error_description")}
    return {key: values[0] if len(values) == 1 else None
            for key, values in params.items() if key in ("code", "state", "error", "iss")}


def parse_oauth_callback_url(
    raw: str,
    *,
    expected_state: Optional[str] = None,
    expected_issuer: Optional[str] = None,
    provider: str = "",
    label: str = "",
) -> Optional[dict[str, Any]]:
    """The one parser for a pasted callback (terminal paste, manual reader and ``submit_code``).

    Returns ``None`` for blank text or a bare authorization code (no URL scheme, no query), and the
    ``code``/``state``/``error``/``error_description`` dict for a callback. Raises :class:`ValueError`
    for URL-shaped text that carries neither ``code`` nor ``error``, so a URL is never sent to the token
    endpoint as a bare code. With *expected_state* the callback is also validated
    (:func:`_validate_callback_params`: state first, then ``error``, then ``code``).
    """
    cleaned = str(raw or "").strip().strip("\"'<>")
    if not cleaned:
        return None
    parsed = urlsplit(cleaned)
    callback = _callback_params(parsed.query, issuer_bound=expected_issuer is not None)
    if expected_issuer is not None:
        _validate_callback_params(
            provider or "oauth", callback, expected_state=expected_state or "",
            expected_issuer=expected_issuer, label=label,
        )
        return callback
    url_shaped = "://" in cleaned or cleaned.lower().startswith(("http:", "https:"))
    if not (callback["code"] or callback["error"]):
        if url_shaped or parsed.query:
            raise ValueError("Callback URL must include ?code=...&state=... (or an ?error=... from the provider).")
        return None
    if expected_state is not None:
        _validate_callback_params(provider or "oauth", callback, expected_state=expected_state, label=label)
    return callback


def _validate_callback_params(
    provider: str,
    callback: Mapping[str, Any],
    *,
    expected_state: str,
    expected_issuer: Optional[str] = None,
    label: str = "",
) -> str:
    """Verify ``state`` in constant time, handle ``error=access_denied``, and return ``code``."""
    returned_state = str(callback.get("state") or "")
    if not expected_state or not hmac.compare_digest(returned_state.encode("utf-8"), expected_state.encode("utf-8")):
        raise _err(provider, "callback state mismatch — the redirect did not come from this login. Aborting.",
                   "oauth_state_mismatch")
    if expected_issuer is not None and callback.get("iss") != expected_issuer:
        raise _err(provider, "callback issuer mismatch. Aborting.", "oauth_issuer_mismatch")
    error = str(callback.get("error") or "").strip()
    if error == "access_denied":
        display = label or provider
        raise OAuthLoginCancelled(
            f"{display} sign-in was canceled. Existing accounts were kept unchanged. "
            f"Run `hermes auth add {provider}` whenever you want to try again.",
            provider=provider,
            code="oauth_access_denied",
            relogin_required=False,
            retryable=True,
        )
    if error:
        detail = str(callback.get("error_description") or error) if expected_issuer is None else "issuer returned an error"
        raise _err(provider, f"authorization failed: {detail}", "oauth_authorization_denied")
    code = str(callback.get("code") or "").strip()
    if not code:
        raise _err(provider, "callback carried no authorization code.", "oauth_no_code")
    return code


def _make_pkce_callback_handler(
    expected_path: str, *, display_name: str, provider: str = "",
    expected_state: str = "", expected_issuer: Optional[str] = None,
) -> tuple[type[BaseHTTPRequestHandler], dict[str, Any]]:
    """Loopback callback handler with neutral copy when the user selects Cancel (``access_denied``)."""
    result: dict[str, Any] = {}
    result_lock = threading.Lock()

    class _PKCECallbackHandler(BaseHTTPRequestHandler):
        timeout = 60

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            if parsed.path != expected_path:
                self.send_response(404)
                self.end_headers()
                self.wfile.write(b"Not found.")
                return

            callback = _callback_params(parsed.query, issuer_bound=expected_issuer is not None)
            err_val, status = callback.get("error"), 200
            with result_lock:
                if expected_issuer is None:
                    result.update(callback)
                elif result:
                    err_val, status = "invalid_request", 400
                else:
                    try:
                        _validate_callback_params(provider, callback, expected_state=expected_state,
                                                  expected_issuer=expected_issuer, label=display_name)
                    except OAuthLoginCancelled:
                        result.update(callback)
                    except AuthError as exc:
                        err_val, status = "invalid_request", 400
                        if exc.code == "oauth_authorization_denied":
                            result.update(callback)
                    else:
                        result.update(callback)

            from hermes_cli.oauth_callback_page import render_provider_callback_page, send_callback_html

            send_callback_html(
                self,
                render_provider_callback_page(display_name, error=err_val),
                status=status,
            )

        def log_message(self, format: str, *args: Any) -> None:
            return

    return _PKCECallbackHandler, result


_IS_WINDOWS = os.name == "nt"


def _stdin_is_tty() -> bool:
    try:
        return bool(sys.stdin and sys.stdin.isatty() and sys.stdin.fileno() >= 0)
    except (AttributeError, OSError, ValueError):
        return False


def _stdin_supports_poll() -> bool:
    """True when a pasted callback URL can be read from this host's terminal without blocking."""
    if not _stdin_is_tty():
        return False
    if _IS_WINDOWS:
        try:
            import msvcrt
        except ImportError:
            return False
    return True


_PASTE_AGAIN = "Paste the full callback URL containing ?code=...&state=... (or wait for browser redirect):"


class _TerminalPaste:
    """Non-blocking reader for a callback URL pasted into the terminal.

    POSIX polls ``sys.stdin`` with ``select``; Windows consoles (where ``select`` rejects stdin)
    collect keystrokes through ``msvcrt.kbhit``/``getwch``. No thread is left blocked on stdin.
    """

    def __init__(self) -> None:
        self.active = True
        self._buffer: list[str] = []

    def _line_posix(self) -> Optional[str]:
        try:
            ready, _, _ = select.select([sys.stdin], [], [], 0.05)
        except (OSError, ValueError):
            self.active = False
            return None
        if not ready:
            return None
        line = sys.stdin.readline()
        if not line:
            self.active = False
            return None
        return line

    def _feed_console_keys(self, kbhit: Callable[[], bool], getwch: Callable[[], str]) -> Optional[str]:
        while kbhit():
            char = getwch()
            if char in ("\x00", "\xe0"):  # arrow/function key: discard its scan code
                getwch()
                continue
            if char in ("\r", "\n"):
                sys.stdout.write("\n")
                line, self._buffer = "".join(self._buffer), []
                return line
            if char == "\b":
                if self._buffer:
                    self._buffer.pop()
                    sys.stdout.write("\b \b")
                continue
            self._buffer.append(char)
            sys.stdout.write(char)
        return None

    def _line_windows(self) -> Optional[str]:
        import msvcrt

        line = self._feed_console_keys(msvcrt.kbhit, msvcrt.getwch)
        if line is not None:
            return line
        time.sleep(0.05)
        return None

    def poll(self) -> Optional[dict[str, Any]]:
        line = self._line_windows() if _IS_WINDOWS else self._line_posix()
        if line is None:
            return None
        try:
            parsed = parse_oauth_callback_url(line)
        except ValueError:
            parsed = None
        if parsed is None and line.strip():
            print(_PASTE_AGAIN)
        return parsed


def _start_manual_reader(
    reader: Callable[[], Optional[str]], lock: threading.Lock, out: dict[str, Any], stop: threading.Event,
) -> None:
    """Run a caller-supplied manual callback reader on a daemon thread until it yields a callback."""
    from agent.memory_provider import spawn_context_thread

    def _run_reader() -> None:
        while not stop.is_set():
            try:
                raw = reader()
            except KeyboardInterrupt:
                return
            except Exception:  # health: allow BLE001 -- user-supplied reader callback
                return
            if raw is None:
                return
            try:
                parsed = parse_oauth_callback_url(raw)
            except ValueError:
                continue
            if parsed is not None:
                with lock:
                    out.update(parsed)
                return

    spawn_context_thread(_run_reader, name="oauth-pkce-manual-paste", daemon=True).start()


def _print_manual_paste_hint(redirect_uri: str) -> None:
    print(
        "If you cannot forward the loopback port (for example on a remote VM or container),\n"
        "complete sign-in in your local browser; after the browser shows a connection-refused\n"
        f"page for {redirect_uri}?code=...&state=..., copy the full URL from the address bar\n"
        "and paste it here:\n"
    )


def _authorize_url(cfg: OAuthPKCEConfig, redirect_uri: str, state: str, challenge: str,
                   *, force_consent: bool) -> tuple[str, str]:
    """Build the authorize URL; returns ``(url, nonce)`` (nonce empty unless ``cfg.oidc_nonce``)."""
    nonce = ""
    params = {
        **cfg.extra_authorize_params,
        "client_id": cfg.client_id,
        "response_type": "code",
        "redirect_uri": redirect_uri,
        "state": state,
        "code_challenge": challenge,
        "code_challenge_method": "S256",
    }
    if force_consent:
        params["prompt"] = "consent"
    if cfg.oidc_nonce:
        nonce = str(cfg.extra_authorize_params.get("nonce") or "").strip() or secrets.token_urlsafe(32)
        params["nonce"] = nonce
    if cfg.scopes:
        params["scope"] = cfg.scope_separator.join(cfg.scopes)
    if cfg.audience:
        params["audience"] = cfg.audience
    return f"{cfg.authorize_url}{'&' if urlparse(cfg.authorize_url).query else '?'}{urlencode(params)}", nonce


class PKCELoopbackSession:
    """The single PKCE engine: loopback listener, verifier/state/nonce, authorize URL, callback wait
    (loopback redirect, caller reader, or terminal paste), code exchange, and cleanup.

    Shared by the CLI :func:`login` and the in-app :func:`start_pkce_session`; it never persists
    credentials — callers save the returned token fields. Satisfies ``providers.base.PKCESession``.
    """

    def __init__(
        self,
        *,
        provider: str,
        cfg: OAuthPKCEConfig,
        server: Any,
        result: dict[str, Any],
        auth_url: str,
        redirect_uri: str,
        verifier: str,
        state: str,
        nonce: str,
    ) -> None:
        self.provider = provider
        self.cfg = cfg
        self._server = server
        self._result = result
        self.auth_url = auth_url
        self.redirect_uri = redirect_uri
        self._verifier = verifier
        self._state = state
        self._nonce = nonce
        self.expires_in = int(cfg.timeout_seconds)
        self.poll_interval = 2
        self._lock = threading.Lock()
        self._serving = False
        self._closed = False
        self._exchanged = False

    @classmethod
    def start(cls, provider: str, cfg: OAuthPKCEConfig, *, force_consent: bool = False) -> PKCELoopbackSession:
        """Validate *cfg*, bind the loopback listener and build the authorize URL."""
        from hermes_cli.auth_device_flow import (
            _bind_loopback_callback_server,
            _pkce_code_challenge,
            _pkce_code_verifier,
        )

        validate_config(provider, cfg)
        path = cfg.redirect_path if cfg.redirect_path.startswith("/") else f"/{cfg.redirect_path}"
        state = secrets.token_urlsafe(32)
        handler_cls, result = _make_pkce_callback_handler(
            path, display_name=cfg.label or provider, provider=provider,
            expected_state=state, expected_issuer=cfg.expected_issuer,
        )
        server = _bind_loopback_callback_server(
            "127.0.0.1", int(cfg.redirect_port), handler_cls,
            err=lambda message, code: _err(provider, message, code), bind_failed_code="oauth_callback_bind_failed")
        redirect_uri = f"http://{cfg.redirect_host}:{server.server_address[1]}{path}"
        verifier = _pkce_code_verifier()
        auth_url, nonce = _authorize_url(
            cfg, redirect_uri, state, _pkce_code_challenge(verifier), force_consent=force_consent)
        return cls(provider=provider, cfg=cfg, server=server, result=result, auth_url=auth_url,
                   redirect_uri=redirect_uri, verifier=verifier, state=state, nonce=nonce)

    def _exchange_callback(self, callback: Mapping[str, Any]) -> dict[str, Any]:
        code = _validate_callback_params(
            self.provider,
            callback,
            expected_state=self._state,
            expected_issuer=self.cfg.expected_issuer,
            label=self.cfg.label or self.provider,
        )
        return self._exchange_code(code)

    def _exchange_code(self, code: str) -> dict[str, Any]:
        with self._lock:
            if self._exchanged:
                raise _err(self.provider, "Authorization code was already exchanged.", "oauth_already_exchanged")
            self._exchanged = True
        grant: dict[str, str] = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self.redirect_uri,
            "code_verifier": self._verifier,
        }
        if self.cfg.oidc_nonce and self._nonce and self.cfg.token_request is not None:
            grant["nonce"] = self._nonce
        return _post_token(self.provider, self.cfg, grant, code="oauth_token_exchange_failed")

    def _next_callback(self, manual: dict[str, Any], manual_lock: threading.Lock,
                       paste: Optional[_TerminalPaste]) -> Optional[dict[str, Any]]:
        if self._result and (self.cfg.expected_issuer is not None or self._result["code"] or self._result["error"]):
            return dict(self._result)
        with manual_lock:
            if manual:
                return dict(manual)
        if paste is not None and paste.active:
            return paste.poll()
        time.sleep(0.05)
        return None

    def wait_for_callback(
        self,
        *,
        cancelled: Optional[Callable[[], bool]] = None,
        manual_callback_reader: Optional[Callable[[], Optional[str]]] = None,
        allow_stdin_paste: bool = False,
    ) -> Optional[dict[str, Any]]:
        """Serve the loopback listener until a callback arrives, then exchange it for token fields.

        Returns ``None`` when the session was closed/exchanged elsewhere or *cancelled* became True;
        raises ``AuthError`` (``oauth_callback_timeout``) at the deadline. Always closes the listener.
        """
        from agent.memory_provider import spawn_context_thread

        with self._lock:
            if self._closed or self._exchanged:
                return None
            self._serving = True

        thread = spawn_context_thread(
            self._server.serve_forever, name="oauth-pkce-loopback", daemon=True, kwargs={"poll_interval": 0.05})
        thread.start()
        manual_lock, manual, reader_stop = threading.Lock(), {}, threading.Event()
        if manual_callback_reader is not None and self.cfg.expected_issuer is None:
            _start_manual_reader(manual_callback_reader, manual_lock, manual, reader_stop)
        paste = _TerminalPaste() if (self.cfg.expected_issuer is None
            and allow_stdin_paste and manual_callback_reader is None and _stdin_supports_poll()) else None
        deadline = time.monotonic() + max(0.05, float(self.cfg.timeout_seconds))
        try:
            while time.monotonic() < deadline:
                with self._lock:
                    if self._closed or self._exchanged:
                        return None
                if cancelled is not None and cancelled():
                    return None
                callback = self._next_callback(manual, manual_lock, paste)
                if callback is not None:
                    return self._exchange_callback(callback)
        finally:
            reader_stop.set()
            self.close()
            thread.join(timeout=1.0)
        raise _err(self.provider, "Authorization timed out waiting for the local callback.", "oauth_callback_timeout")

    def submit_code(self, raw_code_or_url: str) -> dict[str, Any]:
        """Exchange either a pasted loopback callback URL (``?code=...&state=...``) or a bare auth code."""
        cleaned = str(raw_code_or_url or "").strip().strip("\"'<>")
        if not cleaned:
            raise _err(self.provider, "Authorization code or callback URL is required.", "oauth_no_code")
        try:
            try:
                parsed = parse_oauth_callback_url(
                    cleaned, expected_state=self._state, expected_issuer=self.cfg.expected_issuer,
                    provider=self.provider, label=self.cfg.label or self.provider,
                )
            except ValueError as exc:
                raise _err(self.provider, str(exc), "oauth_invalid_callback_url") from exc
            return self._exchange_code(parsed["code"] if parsed is not None else cleaned)
        finally:
            self.close()

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            serving = self._serving
        if serving:
            try:
                self._server.shutdown()
            except (OSError, RuntimeError):
                logger.debug("Loopback PKCE server shutdown ignored error", exc_info=True)
        try:
            self._server.server_close()
        except (OSError, RuntimeError):
            logger.debug("Loopback PKCE server close ignored error", exc_info=True)


def start_pkce_session(provider: str, cfg: OAuthPKCEConfig, *, force_consent: bool = False) -> PKCELoopbackSession:
    """Bind the loopback callback server and construct the PKCE authorize URL for in-app/Desktop flows."""
    return PKCELoopbackSession.start(provider, cfg, force_consent=force_consent)


def login(
    provider: str,
    cfg: OAuthPKCEConfig,
    *,
    open_browser: bool = True,
    manual_callback_reader: Optional[Callable[[], Optional[str]]] = None,
    force_consent: bool = False,
) -> dict[str, Any]:
    """Run the browser Authorization-Code + PKCE flow; returns the pool fields for the new grant.

    CLI adapter over :class:`PKCELoopbackSession`: this function only prints, opens the browser and
    decides whether terminal paste is offered. ``force_consent`` adds ``prompt=consent``.
    """
    from hermes_cli.auth_device_flow import _can_open_graphical_browser, _is_remote_session, _print_loopback_ssh_hint

    session = PKCELoopbackSession.start(provider, cfg, force_consent=force_consent)
    display_name = cfg.label or provider
    remote_or_headless = _is_remote_session() or not open_browser or not _can_open_graphical_browser()
    # Only advertise pasting when something will actually read the paste on this host.
    paste_readable = manual_callback_reader is not None or (remote_or_headless and _stdin_supports_poll())
    allow_paste = bool(cfg.expected_issuer is None and cfg.allow_manual_callback_paste and paste_readable)

    print(f"\nOpen this URL to authorize Hermes with {display_name}:\n  {session.auth_url}\n")
    print(f"Waiting for callback on {session.redirect_uri} (timeout {int(cfg.timeout_seconds)}s, Ctrl+C to cancel)...")
    _print_loopback_ssh_hint(session.redirect_uri)
    if allow_paste:
        _print_manual_paste_hint(session.redirect_uri)
    if open_browser and _can_open_graphical_browser():
        try:
            webbrowser.open(session.auth_url)
        except Exception:
            print("Could not open the browser automatically; use the URL above.")
    try:
        tokens = session.wait_for_callback(
            manual_callback_reader=manual_callback_reader, allow_stdin_paste=allow_paste)
    except KeyboardInterrupt:
        session.close()
        print("\nLogin cancelled.")
        raise SystemExit(130)
    if tokens is None:  # only when closed elsewhere; the CLI path never cancels
        raise _err(provider, "Authorization was cancelled.", "oauth_login_cancelled")
    return tokens


def _is_usable(access_token: Any, expires_at_ms: Any, now_ms: int) -> bool:
    return bool(str(access_token or "").strip()) and (expires_at_ms is None or int(expires_at_ms) > now_ms)


def pkce_auth_handler(cfg: OAuthPKCEConfig) -> Callable[[str, Any], bool]:
    """``ProviderProfile.auth_handler`` owning add/status/logout; ``refresh`` is declined so the
    credential pool's generic refresh (which calls :func:`pkce_refresh_credential`) handles it."""

    def handler(action: str, args: Any) -> bool:
        from agent.credential_pool import AUTH_TYPE_OAUTH, PooledCredential, load_pool

        provider = _pool_provider(args)
        if action == "add":
            active_cfg = cfg
            timeout_arg = getattr(args, "timeout", None)
            if timeout_arg is not None and float(timeout_arg) > 0:
                active_cfg = replace(cfg, timeout_seconds=float(timeout_arg))
            try:
                tokens = login(
                    provider,
                    active_cfg,
                    open_browser=not getattr(args, "no_browser", False),
                    manual_callback_reader=getattr(args, "manual_callback_reader", None),
                    force_consent=bool(getattr(args, "force_consent", False)),
                )
            except OAuthLoginCancelled as exc:
                print(str(exc))
                return True
            entry = load_pool(provider).add_entry(PooledCredential(
                provider=provider, id=uuid.uuid4().hex[:6], label=active_cfg.label or provider,
                auth_type=AUTH_TYPE_OAUTH, priority=0, source=POOL_SOURCE, **tokens,
                extra={"oauth_pkce": {"client_id": active_cfg.client_id,
                                      "scope": active_cfg.scope_separator.join(active_cfg.scopes)}}))
            print(f"Signed in to {active_cfg.label or provider}; credential {entry.id} added to the pool.")
            return True
        if action == "status":
            entries = load_pool(provider).entries()
            now_ms = int(time.time() * 1000)
            if not entries:
                print(f"{provider}: logged out")
            elif any(_is_usable(e.access_token, e.expires_at_ms, now_ms) for e in entries):
                print(f"{provider}: logged in\n  auth_type: oauth (pkce)\n  credentials: {len(entries)}")
            else:
                print(f"{provider}: expired (needs refresh) — run `hermes auth refresh {provider}`")
            return True
        if action == "logout":
            target_sub = str(getattr(args, "sub", None) or "").strip()
            pool = load_pool(provider)
            entries = pool.entries()
            if target_sub:
                matching = [
                    idx
                    for idx, e in enumerate(entries, start=1)
                    if target_sub in {
                        str(e.id or "").strip(),
                        str(e.label or "").strip(),
                        *(str((e.extra or {}).get(key) or "").strip() for key in cfg.subject_extra_keys),
                    }
                ]
                if not matching:
                    raise _err(
                        provider,
                        f"no credential matching --sub {target_sub!r} found for {provider}; "
                        "existing credentials were kept.",
                        "oauth_logout_target_not_found",
                    )
                for idx in reversed(matching):
                    pool.remove_index(idx)
                print(f"Logged out of {provider} ({len(matching)} credential(s) removed)")
                return True
            count = len(entries)
            for index in range(count, 0, -1):
                pool.remove_index(index)
            print(f"Logged out of {provider} ({count} credential(s) removed)")
            return True
        return False

    return handler


def pkce_refresh_credential(cfg: OAuthPKCEConfig) -> Callable[[Any], Mapping[str, Any]]:
    """``ProviderProfile.refresh_credential``: rotate one pooled row via the refresh_token grant.

    Refresh tokens are single-use, so the store is re-read under the auth lock first: a peer that
    already rotated this row is adopted instead of spending its (now-revoked) refresh token again.
    """

    def refresh(entry: Any) -> Mapping[str, Any]:
        from hermes_cli.auth import _auth_store_lock, read_credential_pool

        provider = str(entry.provider)
        validate_config(provider, cfg)
        with _auth_store_lock():
            on_disk = next((row for row in read_credential_pool(provider)
                            if isinstance(row, dict) and row.get("id") == entry.id), None) or {}
            disk_refresh = str(on_disk.get("refresh_token") or "").strip()
            if disk_refresh and disk_refresh != (entry.refresh_token or "") and _is_usable(
                    on_disk.get("access_token"), on_disk.get("expires_at_ms"), int(time.time() * 1000)):
                logger.debug("%s entry %s: adopting a peer's rotation, refresh token not spent", provider, entry.id)
                return {k: on_disk.get(k) for k in ("access_token", "refresh_token", "expires_at_ms", "last_refresh")}
            refresh_token = disk_refresh or str(entry.refresh_token or "").strip()
            if not refresh_token:
                raise _err(provider, "no refresh_token on the pooled credential.", "oauth_refresh_no_token")
            data = {"grant_type": "refresh_token", "refresh_token": refresh_token}
            if cfg.scopes:
                data["scope"] = cfg.scope_separator.join(cfg.scopes)
            return _post_token(provider, cfg, data, code="oauth_refresh_failed")

    return refresh
