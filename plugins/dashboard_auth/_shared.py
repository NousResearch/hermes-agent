"""Helpers shared by the bundled dashboard-auth providers.

Each provider module keeps its own ``logger`` / ``LAST_SKIP_REASON`` (the gate reads
those by module) and its ``register(ctx)``; the config/env resolution, skip/register
bookkeeping, PKCE login start, token-endpoint exchange and JWT verification live here.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import logging
import math
import os
import secrets
import threading
import time
import urllib.parse
from typing import Any, Callable, Dict, Optional

import httpx

from hermes_cli.dashboard_auth import (
    DashboardAuthProvider, InvalidCodeError, LoginStart, ProviderError, RefreshExpiredError, Session,
    TokenPrincipal, classify_jwks_lookup_error)

_log = logging.getLogger(__name__)

# JWKS Cache-Control max-age (nous contract C7); self-hosted mirrors it.
JWKS_CACHE_SECONDS = 300
# How long a failed JWKS fetch is answered from memory before the next fetch (see make_jwks_client).
JWKS_FAILURE_BACKOFF_SECONDS = 30
TOKEN_ENDPOINT_TIMEOUT_SEC = 10.0
JSON_HEADERS = {"Accept": "application/json"}

# Clock-skew leeway (seconds) for JWT time-claim verification (RFC 7519 §4.1.4-4.1.6
# allow "some small leeway, usually no more than a few minutes"). Applied symmetrically
# to exp/nbf/iat by PyJWT; 60s absorbs the sub-second NTP jitter / unsynced-container
# drift seen in the field (#47815) without meaningfully extending token lifetime.
DEFAULT_TOKEN_LEEWAY_SECONDS = 60.0


# ---- Config / env resolution ----

def load_config_section(logger: logging.Logger, tag: str, *path: str) -> dict:
    """The ``config.yaml`` block at ``path`` as a dict, or ``{}`` — robust to load_config()
    raising (fresh install, malformed YAML), absent keys, or a non-dict value."""
    try:
        from hermes_cli.config import cfg_get, load_config

        cfg = load_config()
    except Exception as exc:
        logger.debug("%s: load_config() raised %s; falling back to env-only configuration", tag, exc)
        return {}
    section = cfg_get(cfg, *path, default=None)
    return section if isinstance(section, dict) else {}


def resolve_env_or_cfg(env_name: str, cfg_value: Any) -> str:
    """Env-wins-over-config; an empty env value is treated as unset so a
    provisioned-but-blank secret can't shadow a valid config.yaml entry."""
    return os.environ.get(env_name, "").strip() or str(cfg_value or "").strip()


# Process-scoped random fallback signing keys keyed by normalized Hermes home. Held here rather
# than inside a provider module because ``discover_plugins(force=True)`` evicts and re-executes
# ``hermes_plugins.<slug>`` on every forced re-discovery, which would wipe module-level globals.
_PROCESS_FALLBACK_SECRETS: dict[str, bytes] = {}
_PROCESS_FALLBACK_SECRETS_LOCK = threading.Lock()


def process_fallback_secret(home_key: str) -> bytes:
    """Return this process's random 32-byte fallback signing key for ``home_key``, creating it once."""
    with _PROCESS_FALLBACK_SECRETS_LOCK:
        secret = _PROCESS_FALLBACK_SECRETS.get(home_key)
        if secret is None:
            secret = _PROCESS_FALLBACK_SECRETS[home_key] = secrets.token_bytes(32)
        return secret


class _UnsavedRevocationStore:
    """Thread-safe per-home fallback for session revocations whose disk write failed."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._entries: dict[str, int] = {}

    def snapshot(self, now: int) -> dict[str, int]:
        with self._lock:
            self._entries = {sid: exp for sid, exp in self._entries.items() if exp > now}
            return dict(self._entries)

    def record(self, entries: dict[str, int], now: int) -> None:
        with self._lock:
            self._entries = {sid: exp for sid, exp in self._entries.items() if exp > now}
            for sid, exp in entries.items():
                if exp > now and exp > self._entries.get(sid, 0):
                    self._entries[sid] = exp

    def discard_persisted(self, written: dict[str, int]) -> None:
        with self._lock:
            for sid, written_exp in written.items():
                if self._entries.get(sid, 0) <= written_exp:
                    self._entries.pop(sid, None)


_PROCESS_UNSAVED_REVOCATIONS: dict[str, _UnsavedRevocationStore] = {}
_PROCESS_UNSAVED_REVOCATIONS_LOCK = threading.Lock()


def process_unsaved_revocations(home_key: str) -> _UnsavedRevocationStore:
    """Return this process's unsaved-revocation store for ``home_key``, creating it once."""
    with _PROCESS_UNSAVED_REVOCATIONS_LOCK:
        store = _PROCESS_UNSAVED_REVOCATIONS.get(home_key)
        if store is None:
            store = _PROCESS_UNSAVED_REVOCATIONS[home_key] = _UnsavedRevocationStore()
        return store


def parse_leeway(raw: Any) -> float:
    """Seconds of clock-skew tolerance for JWT time claims, fail-closed.

    Unset → :data:`DEFAULT_TOKEN_LEEWAY_SECONDS` (60s — the zero-leeway default
    made any issuer-ahead clock skew fail, #47815). An explicit value must be a
    finite, non-negative number: unparseable / negative / NaN / inf fall back to
    ``0.0`` so a typo can only ever *lose* tolerance, never widen the window.
    ``0`` is honoured (strict pre-fix behaviour for operators who want it).
    """
    if raw is None:
        return DEFAULT_TOKEN_LEEWAY_SECONDS
    text = str(raw).strip()
    if not text:
        return DEFAULT_TOKEN_LEEWAY_SECONDS
    try:
        value = float(text)
    except ValueError:
        return 0.0
    if not math.isfinite(value) or value < 0:
        return 0.0
    return value


# ---- register() bookkeeping ----

class SkipRegistration(Exception):
    """Raised by a provider's settings resolver to decline registration; ``reason`` is
    the operator-facing text stored in the module's ``LAST_SKIP_REASON``."""

    def __init__(self, reason: str, level: str = "debug") -> None:
        super().__init__(reason)
        self.reason, self.level = reason, level


def register_provider(
    ctx, logger: logging.Logger, tag: str, provider_cls: type, settings: Callable[[], dict],
) -> tuple[Optional[dict], str]:
    """Build ``provider_cls(**settings())`` and register it on ``ctx``.

    Returns ``(kwargs, "")`` on success, ``(None, skip_reason)`` when ``settings`` raised
    ``SkipRegistration`` (logged at its level) or construction raised ``ValueError`` /
    ``ProviderError`` (logged as a warning). Callers store the reason in ``LAST_SKIP_REASON``.
    ``(None, "")`` when ``ctx`` refused the provider (it logs why; e.g. a profile outside the launch
    scope): the caller must not go on to register process-global routes for it.
    """
    try:
        kwargs = settings()
        provider = provider_cls(**kwargs)
    except SkipRegistration as skip:
        getattr(logger, skip.level)("%s: %s", tag, skip.reason)
        return None, skip.reason
    except (ValueError, ProviderError) as exc:
        reason = f"{provider_cls.__name__} construction failed: {exc}"
        logger.warning("%s: %s", tag, reason)
        return None, reason
    if ctx.register_dashboard_auth_provider(provider) is None:
        return None, ""
    return kwargs, ""


# ---- OAuth / PKCE ----

def b64url_no_pad(raw: bytes) -> str:
    """Base64url-encode without ``=`` padding (RFC 7636 §4)."""
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def validate_redirect_uri(redirect_uri: str) -> None:
    """Fast-fail obviously-broken redirect_uris before bouncing to the IDP (whose allowlist
    is authoritative). Any ``http://`` host is allowed so dashboards behind TLS-terminating
    proxies / on LAN IPs aren't rejected."""
    parsed = urllib.parse.urlparse(redirect_uri)
    if parsed.scheme not in ("https", "http"):
        raise ProviderError(f"redirect_uri must be http(s), got {redirect_uri!r}")
    if not parsed.path or not parsed.path.endswith("/auth/callback"):
        raise ProviderError(f"redirect_uri path must end with '/auth/callback', got {redirect_uri!r}")


def pkce_login_start(authorize_url: str, *, client_id: str, scope: str, redirect_uri: str) -> LoginStart:
    """Build the authorization-code + PKCE (S256) redirect and cookie payload. Callers
    validate ``redirect_uri`` first. The auth-route layer expects
    ``cookie_payload["hermes_session_pkce"]`` as a flat ``state=…;verifier=…`` string
    (it prepends ``provider=``)."""
    code_verifier = b64url_no_pad(secrets.token_bytes(64))  # ~86 chars
    state = b64url_no_pad(secrets.token_bytes(32))
    params = {
        "response_type": "code", "client_id": client_id, "redirect_uri": redirect_uri, "scope": scope, "state": state,
        "code_challenge": b64url_no_pad(hashlib.sha256(code_verifier.encode("ascii")).digest()),
        "code_challenge_method": "S256"}
    return LoginStart(
        redirect_url=f"{authorize_url}?{urllib.parse.urlencode(params)}",
        cookie_payload={"hermes_session_pkce": f"state={state};verifier={code_verifier}"})


def parse_json_body(response: httpx.Response) -> dict[str, Any]:
    """JSON object body, or ``{}`` for non-JSON content-type / parse error / non-dict."""
    if not response.headers.get("content-type", "").startswith("application/json"):
        return {}
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def exchange_token(
    url: str, data: dict[str, str], *, headers: Optional[dict[str, str]] = None, bad_request_exc: type[Exception],
    idp: str, endpoint: str, token_key: str, missing_msg: str) -> tuple[str, dict[str, Any]]:
    """POST a token grant and return ``(token, payload)``.

    A 400 (OAuth-shaped error envelope) raises ``bad_request_exc`` — ``InvalidCodeError``
    for the auth-code path, ``RefreshExpiredError`` for refresh — so the middleware's
    distinct handling is preserved. Any other non-200, transport failure, missing
    ``token_key`` or non-bearer ``token_type`` raises ``ProviderError``. Redirects are
    deliberately NOT followed: the body carries an auth code / refresh token.
    """
    try:
        response = httpx.post(url, data=data, headers={**JSON_HEADERS, **(headers or {})}, timeout=TOKEN_ENDPOINT_TIMEOUT_SEC)
    except httpx.RequestError as exc:
        raise ProviderError(f"{endpoint} unreachable: {exc}") from exc
    if response.status_code == 400:
        error_code = parse_json_body(response).get("error", "invalid_request")
        raise bad_request_exc(f"{idp} rejected token request: {error_code}")
    if response.status_code != 200:
        raise ProviderError(f"{endpoint} returned {response.status_code}: {response.text[:200]!r}")
    payload = parse_json_body(response)
    token = payload.get(token_key)
    if not token or not isinstance(token, str):
        raise ProviderError(missing_msg)
    token_type = str(payload.get("token_type", "")).lower()
    if token_type and token_type != "bearer":
        raise ProviderError(f"unexpected token_type={token_type!r}")
    return token, payload


def refresh_token_from(payload: dict[str, Any], fallback: str = "") -> str:
    """The token response's refresh token, or ``fallback`` when absent/non-string
    (the session then behaves as access-token-only until expiry)."""
    rt = payload.get("refresh_token")
    return rt if isinstance(rt, str) and rt else fallback


def session_from_claims(
    provider: str, claims: dict[str, Any], *, access_token: str, refresh_token: str,
    label: str = "token", email: str = "", display_name: str = "", org_id: str = "") -> Session:
    """Map verified JWT claims onto a Session; ``sub`` is mandatory."""
    user_id = str(claims.get("sub", ""))
    if not user_id:
        raise ProviderError(f"{label} missing 'sub' (user_id) claim")
    return Session(
        user_id=user_id, email=email, display_name=display_name, org_id=org_id, provider=provider,
        expires_at=int(claims["exp"]), access_token=access_token, refresh_token=refresh_token,
        issuer=str(claims.get("iss") or ""))


# ---- JWT verification ----

def make_jwks_client(jwks_url: str) -> Any:
    """PyJWKClient with explicit Accept/User-Agent (some WAFs block the library default).
    Imported lazily so plugin discovery stays cheap.

    A failed key fetch is not retried for ``JWKS_FAILURE_BACKOFF_SECONDS``: verification fails
    fast with the same unreachable error (503) meanwhile. The library caches only a successful
    fetch, so a JWKS behind a blocking firewall was otherwise fetched again on every request
    (#160843), which keeps the block in place."""
    from jwt import PyJWKClient
    from jwt.exceptions import PyJWKClientConnectionError

    class _BackoffJWKClient(PyJWKClient):
        _retry_at = 0.0
        _failure = ""

        def fetch_data(self) -> Any:
            # Called under the client's own lock (``get_signing_key``), so no lock of our own.
            if time.monotonic() < self._retry_at:
                raise PyJWKClientConnectionError(
                    f"{self._failure} (retried at most every {JWKS_FAILURE_BACKOFF_SECONDS}s)")
            try:
                return super().fetch_data()
            except PyJWKClientConnectionError as exc:
                self._failure = str(exc)
                self._retry_at = time.monotonic() + JWKS_FAILURE_BACKOFF_SECONDS
                raise

    return _BackoffJWKClient(
        jwks_url, cache_keys=True, lifespan=JWKS_CACHE_SECONDS,
        headers={"Accept": "application/json", "User-Agent": "HermesAgent/1.0"})


def verify_jwt(
    token: str, jwks_client: Any, *, algorithms: list[str], audience: str, issuer: str, label: str,
    leeway: float = DEFAULT_TOKEN_LEEWAY_SECONDS,
) -> dict[str, Any]:
    """Verify ``token`` against ``jwks_client`` with pinned ``aud``/``iss``.

    ``leeway`` is seconds of clock-skew tolerance on the time claims (default
    60 — the previous zero-leeway made any issuer-ahead skew fail login, #47815).

    Only an unreachable (or malformed) JWKS is ``ProviderError`` (503). Every other failure (not a JWT,
    unknown kid, expired, not yet valid, bad signature, wrong aud/iss, missing claim) is
    ``InvalidCodeError``: the token is not ours (verify_session -> None -> 401 / next
    provider). Folding "not ours" into 503 produced #94558 (opaque bearers) and #47815
    (clock skew), and answered a Portal token minted for another client with "unreachable".
    A wrong aud/iss is logged with the token's and the configured values, because it is also
    what config drift (wrong client_id / portal URL) looks like.
    """
    import jwt  # lazy — keeps startup fast for the ungated path

    try:
        signing_key = jwks_client.get_signing_key_from_jwt(token)
    except Exception as exc:
        raise classify_jwks_lookup_error(exc) from exc
    try:
        return jwt.decode(
            token, signing_key.key, algorithms=algorithms, audience=audience, issuer=issuer, leeway=leeway,
            options={"require": ["exp", "iat", "aud", "iss", "sub"]})
    except (jwt.InvalidAudienceError, jwt.InvalidIssuerError) as exc:
        # Raised only after the signature verified, so only a real IdP-signed token gets here:
        # a foreign client's token, or config drift (wrong client_id / portal URL). Log it, since
        # the caller only sees a 401. The re-decode is for diagnostics only; values are capped.
        unverified = jwt.decode(token, options={"verify_signature": False, "verify_exp": False})
        message = (
            f"{label} verification failed: {exc} [token iss={str(unverified.get('iss'))[:128]!r} "
            f"aud={str(unverified.get('aud'))[:128]!r}; expected iss={issuer!r} aud={audience!r}]")
        _log.warning("dashboard-auth: %s", message)
        raise InvalidCodeError(message) from exc
    except jwt.InvalidTokenError as exc:
        # Expired, not yet valid, bad signature, wrong alg, malformed payload: not logged, since
        # the last two need no valid signature and a caller would control the line.
        raise InvalidCodeError(f"{label} verification failed: {exc}") from exc


# ---- Shared provider skeletons ----

class NonInteractiveMixin:
    """OAuth-redirect stubs for providers without a browser login flow (password / service
    credential). ``_NOT_INTERACTIVE`` is the operator-facing reason; ``_NO_START_LOGIN``
    optionally overrides the ``start_login`` message."""

    _NOT_INTERACTIVE: str = ""
    _NO_START_LOGIN: str = ""

    def start_login(self, *, redirect_uri: str) -> LoginStart:
        raise NotImplementedError(self._NO_START_LOGIN or self._NOT_INTERACTIVE)

    def complete_login(self, *, code: str, state: str, code_verifier: str, redirect_uri: str) -> Session:
        raise NotImplementedError(self._NOT_INTERACTIVE)


# ---- Shared-secret service credentials (drain control, kanban REST API) ----

# token_urlsafe(32) produces exactly 43 chars, so a correctly-provisioned
# secret clears the default bar exactly.
DEFAULT_MIN_SECRET_CHARS = 43
# Rejects degenerate values like "aaaa..." / "abab..." that are long but obviously structured.
_MIN_DISTINCT_CHARS = 16


def assess_secret_strength(secret: str, *, min_chars: int = DEFAULT_MIN_SECRET_CHARS) -> Optional[str]:
    """Human-readable rejection reason if ``secret`` fails the representation checks, else
    ``None``: length >= ``min_chars``, distinct chars >= ``_MIN_DISTINCT_CHARS``, and not a
    repetition of a shorter block.

    These only catch obviously degenerate values. Entropy is a property of how the secret
    was generated, not of one realized string, so passing here is not a strength proof —
    provisioning must use a CSPRNG (``secrets.token_urlsafe(32)``)."""
    if not secret:
        return "secret is empty"
    if len(secret) < min_chars:
        return (
            f"secret too short: {len(secret)} chars (need >= {min_chars}; generate it with "
            "`python -c \"import secrets; print(secrets.token_urlsafe(32))\"`)")
    distinct = len(set(secret))
    if distinct < _MIN_DISTINCT_CHARS:
        return f"secret has only {distinct} distinct characters (need >= {_MIN_DISTINCT_CHARS}); looks structured"
    if secret in (secret + secret)[1:-1]:
        return "secret is a repeated block; looks structured"
    return None


def shared_secret_settings(
    load_section: Callable[[], dict], *, env: str, default_scope: str, purpose: str,
) -> dict:
    """``SharedSecretProvider`` kwargs from ``env`` + the plugin's config section (``scope``,
    ``min_secret_chars``); raises ``SkipRegistration`` when the secret is unset or fails
    ``assess_secret_strength``, so a degenerate secret fails CLOSED at load."""
    secret = os.environ.get(env, "").strip()
    if not secret:
        raise SkipRegistration(
            f"{env} is not set. Set a CSPRNG-generated secret (e.g. `python -c \"import secrets; "
            f"print(secrets.token_urlsafe(32))\"`) to enable {purpose}; leave it unset to keep it disabled.")
    section = load_section()
    scope = str(section.get("scope", default_scope) or default_scope).strip() or default_scope
    try:
        min_chars = int(section.get("min_secret_chars", DEFAULT_MIN_SECRET_CHARS))
    except (TypeError, ValueError):
        min_chars = DEFAULT_MIN_SECRET_CHARS
    reason = assess_secret_strength(secret, min_chars=min_chars)
    if reason is not None:
        raise SkipRegistration(f"{env} rejected — {reason}. {purpose} stays disabled (fail-closed).", level="warning")
    return {"secret": secret, "scope": scope, "min_secret_chars": min_chars}


class SharedSecretProvider(NonInteractiveMixin, DashboardAuthProvider):
    """Non-interactive shared-bearer-secret service credential. Subclasses set ``name``,
    ``display_name``, ``_principal``, ``_default_scope`` and the ``_NOT_INTERACTIVE`` text."""

    supports_token = True
    supports_session = False
    _principal: str = ""
    _default_scope: str = ""

    def __init__(
        self, *, secret: str, scope: str = "", min_secret_chars: int = DEFAULT_MIN_SECRET_CHARS,
    ) -> None:
        # Construction enforces the same checks, so a caller bypassing register()
        # still can't build a provider around a degenerate secret.
        reason = assess_secret_strength(secret, min_chars=min_secret_chars)
        if reason is not None:
            raise ValueError(f"{self.name} secret rejected: {reason}")
        self._secret = secret
        self._scope = scope or self._default_scope

    def verify_token(self, *, token: str) -> Optional[TokenPrincipal]:
        """Constant-time compare; a scoped principal on match, else ``None`` so the generic
        seam falls through / fails closed."""
        if token and hmac.compare_digest(token.encode("utf-8"), self._secret.encode("utf-8")):
            return TokenPrincipal(principal=self._principal, provider=self.name, scopes=(self._scope,))
        return None

    def verify_session(self, *, access_token: str) -> Optional[Session]:
        # Never mints a Session, so never recognises a cookie. Return None (don't raise)
        # so it stacks harmlessly in the cookie-verify loop.
        return None

    def refresh_session(self, *, refresh_token: str) -> Session:
        raise NotImplementedError(self._NOT_INTERACTIVE)

    def revoke_session(self, *, refresh_token: str) -> None:
        return None


class JwtOAuthProvider(DashboardAuthProvider):
    """Authorization-code + PKCE provider whose session token is a JWT we verify ourselves
    (nous: Portal access token; self-hosted: OIDC ID token). Subclasses set ``_client_id`` and
    implement: ``_jwks_uri() -> str``; ``_claims_for(token) -> claims`` (raises
    ``InvalidCodeError`` for a token that is not ours, ``ProviderError`` for an outage or a
    provider-wide contract failure);
    ``_grant(data, *, bad_request_exc, headers=None, previous_refresh_token="") -> Session``;
    ``_refresh_request(refresh_token) -> (form_data, extra_headers)``;
    ``_session(token, refresh_token, claims) -> Session``."""

    _jwks_client: Any = None
    _client_id: str = ""

    @property
    def issuer_id(self) -> Optional[str]:
        """The OAuth client id: public (it rides in every authorize URL), and it is what the issuer's
        tokens carry as their audience, so a local supervisor can check which client is in effect."""
        return self._client_id or None

    def _get_jwks_client(self) -> Any:
        if self._jwks_client is None:
            self._jwks_client = make_jwks_client(self._jwks_uri())
        return self._jwks_client

    def complete_login(self, *, code: str, state: str, code_verifier: str, redirect_uri: str) -> Session:
        # ``state`` is verified by the auth-route layer before this call.
        return self._grant(
            {"grant_type": "authorization_code", "code": code, "redirect_uri": redirect_uri,
             "client_id": self._client_id, "code_verifier": code_verifier},
            bad_request_exc=InvalidCodeError)

    def refresh_session(self, *, refresh_token: str) -> Session:
        if not refresh_token:
            raise RefreshExpiredError("no refresh token present in session")
        data, headers = self._refresh_request(refresh_token)
        try:
            return self._grant(
                data, headers=headers, bad_request_exc=RefreshExpiredError, previous_refresh_token=refresh_token)
        except InvalidCodeError as exc:
            # The grant succeeded but the token it minted does not verify here (foreign aud,
            # unknown kid): this provider rejects the RT, so the refresh scan moves on instead
            # of raising.
            raise RefreshExpiredError(str(exc)) from exc

    def verify_session(self, *, access_token: str) -> Optional[Session]:
        # None on expiry/invalidity (middleware then tries refresh); a ProviderError
        # (JWKS unreachable) bubbles up so middleware emits 503.
        try:
            claims = self._claims_for(access_token)
        except InvalidCodeError:
            return None
        return self._session(access_token, "", claims)
