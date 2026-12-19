"""SelfHostedOIDCProvider — generic self-hosted OpenID Connect dashboard auth.

A plain OIDC Relying Party (Authentik, Keycloak, Zitadel, Authelia, Auth0, Okta, …): discovers
endpoints from ``{issuer}/.well-known/openid-configuration``, builds the PKCE (S256) authorize
URL, exchanges the code, and verifies the **ID token** (the access token is opaque per spec)
against the discovered ``jwks_uri`` with ``iss``/``aud`` pinned. Public and confidential
(``client_secret`` layered on top of PKCE, never replacing it) clients both work. Config:
``dashboard.oauth.self_hosted.{issuer,client_id,scopes,client_secret,id_token_leeway,allowed_emails}``
or ``HERMES_DASHBOARD_OIDC_*`` (leeway is config.yaml-only; default 60s of clock-skew tolerance
for the ID token's time claims, ``0`` restores strict verification). ``allowed_emails``
(``HERMES_DASHBOARD_OIDC_ALLOWED_EMAILS``, comma-separated) optionally admits only those
verified email addresses; empty/absent admits every account the IdP does.
"""

from __future__ import annotations

import base64
import logging
import os
import threading
import time
import urllib.parse
from typing import Any, Dict, Optional, Sequence

import httpx

from hermes_cli.dashboard_auth import InvalidCodeError, LoginStart, ProviderError, Session
from plugins.dashboard_auth._shared import (
    DEFAULT_TOKEN_LEEWAY_SECONDS,
    JSON_HEADERS,
    TOKEN_ENDPOINT_TIMEOUT_SEC as _TOKEN_ENDPOINT_TIMEOUT_SEC,
    JwtOAuthProvider,
    SkipRegistration,
    exchange_token,
    load_config_section,
    parse_json_body,
    parse_leeway,
    pkce_login_start,
    refresh_token_from,
    register_provider,
    resolve_env_or_cfg,
    session_from_claims,
    validate_redirect_uri,
    verify_jwt)

logger = logging.getLogger(__name__)
_TAG = "dashboard-auth-self-hosted"

# ``openid`` is mandatory (no ID token without it); profile/email populate display_name/email.
_DEFAULT_SCOPES = "openid profile email"

# RS256 is the OIDC default; ES256 is common on modern IDPs (Zitadel, newer Keycloak).
# HS256 is deliberately excluded: it implies a shared secret we don't hold in the
# public-client model and is a JWT algorithm-confusion footgun.
_ALLOWED_ID_TOKEN_ALGS = ("RS256", "ES256", "RS384", "RS512", "ES384", "ES512")

_DISCOVERY_TIMEOUT_SEC = 10.0
# Discovery is effectively static; a soft TTL lets a long-running dashboard
# pick up an IDP endpoint migration within the hour.
_DISCOVERY_CACHE_TTL_SEC = 3600

LAST_SKIP_REASON: str = ""


def _require_https_or_loopback(url: str, *, field: str) -> str:
    """Reject non-HTTPS endpoint URLs (loopback http allowed) so a misconfigured
    issuer can't ship auth codes / refresh tokens in cleartext."""
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https" or (parsed.scheme == "http" and (parsed.hostname or "") in ("localhost", "127.0.0.1", "::1")):
        return url
    raise ProviderError(f"OIDC {field} must be https:// (or http on localhost), got {url!r}")


def _google_offline_access_params(issuer: str) -> dict[str, str]:
    """Authorize params that make Google issue a refresh token (#117510): Google replaces
    the OIDC ``offline_access`` scope with ``access_type=offline``, and only re-issues a
    refresh token on EVERY sign-in when ``prompt=consent`` forces fresh consent. Non-Google
    issuers receive no extra authorize params and keep their authorize URL untouched;
    Hermes does not automatically add ``offline_access`` to ``scopes``, so operators whose
    IdP requires it for refresh tokens should include ``offline_access`` in
    ``dashboard.oauth.self_hosted.scopes`` / ``HERMES_DASHBOARD_OIDC_SCOPES``
    (mirrors ``tools/mcp/auth/coordinator.google_offline_access_params``)."""
    if urllib.parse.urlparse(issuer).netloc != "accounts.google.com":
        return {}
    return {"access_type": "offline", "prompt": "consent"}


def _normalize_email(email: str) -> str:
    """Canonical form for sign-in allowlist compares: case-insensitive, and for
    ``@gmail.com`` with dots stripped from the local part (Google canonicalises dot-less
    gmail, so ``a.l.i.c.e@gmail.com`` and ``alice@gmail.com`` are one account)."""
    addr = (email or "").strip().lower()
    local, sep, domain = addr.rpartition("@")
    if sep and domain == "gmail.com" and local:
        local = local.replace(".", "")
    return f"{local}@{domain}" if sep else addr


def _parse_allowed_emails(raw: Any) -> tuple[str, ...]:
    """Sign-in allowlist entries from one configuration surface: a YAML list
    (``dashboard.oauth.self_hosted.allowed_emails``) or a comma-separated string
    (``HERMES_DASHBOARD_OIDC_ALLOWED_EMAILS``). Blank entries are dropped; empty output
    means allow every account the IdP admits (the pre-allowlist behaviour)."""
    if raw is None:
        items: list[str] = []
    elif isinstance(raw, str):
        items = raw.split(",")
    elif isinstance(raw, (list, tuple, set)):
        items = [str(item) for item in raw]
    else:
        items = [str(raw)]
    return tuple(item.strip() for item in items if item.strip())

def _origin(url: str) -> tuple:
    """``(scheme, hostname, port)`` for an origin compare, with default ports
    normalised so ``https://h`` and ``https://h:443`` are the same origin."""
    parts = urllib.parse.urlparse(url)
    scheme = parts.scheme.lower()
    return (scheme, (parts.hostname or "").lower(),
            parts.port or {"https": 443, "http": 80}.get(scheme))


class SelfHostedOIDCProvider(JwtOAuthProvider):
    """Generic self-hosted OpenID Connect provider (authorization-code + PKCE)."""

    name = "self-hosted"
    display_name = "Self-Hosted OIDC"

    # Class-level default so partially-constructed instances (object.__new__ in
    # tests) still verify with the standard clock-skew leeway.
    _id_token_leeway: float = DEFAULT_TOKEN_LEEWAY_SECONDS
    # ...and admit every account when no allowlist was configured.
    _allowed_emails: frozenset[str] = frozenset()

    def __init__(
        self, *, issuer: str, client_id: str, scopes: str = _DEFAULT_SCOPES, client_secret: str = "",
        id_token_leeway: float = DEFAULT_TOKEN_LEEWAY_SECONDS,
        allowed_emails: str | Sequence[str] | None = None,
    ) -> None:
        if not issuer:
            raise ValueError("issuer is required")
        if not client_id:
            raise ValueError("client_id is required")
        # Trailing slash normalised for stable compares; ``iss`` is pinned against the
        # *discovered* issuer so a config/IDP slash mismatch is tolerated.
        self._issuer = issuer.rstrip("/")
        _require_https_or_loopback(self._issuer, field="issuer")
        self._client_id = client_id
        self._scopes = scopes.strip() or _DEFAULT_SCOPES
        # Clock-skew tolerance (seconds) for the ID token's exp/nbf/iat claims;
        # the default absorbs unsynced-IDP skew (#47815), 0 restores strict mode.
        self._id_token_leeway = parse_leeway(id_token_leeway)
        # Empty/whitespace secret ⇒ public client, so a provisioned-but-blank secret
        # can't flip us into a broken confidential mode.
        self._client_secret = (client_secret or "").strip()
        # Optional sign-in allowlist (normalized once; empty = admit every account the
        # IdP does). A non-empty list is enforced fail-closed on every Session mint.
        self._allowed_emails = frozenset(
            _normalize_email(entry) for entry in _parse_allowed_emails(allowed_emails))
        # Discovery + JWKS resolve lazily so registration never hits the network
        # (the IDP may be down at boot; fail per-request instead).
        self._discovery: dict[str, Any] | None = None
        self._discovery_fetched_at: float = 0.0
        self._discovery_lock = threading.Lock()
        self._jwks_client: Any = None

    def start_login(self, *, redirect_uri: str) -> LoginStart:
        # Validate the redirect before discovery so a bad redirect_uri surfaces even when the IDP is unreachable.
        validate_redirect_uri(redirect_uri)
        disco = self._get_discovery()
        return pkce_login_start(
            disco["authorization_endpoint"], client_id=self._client_id, scope=self._scopes, redirect_uri=redirect_uri,
            extra_params=_google_offline_access_params(self._issuer))

    def revoke_session(self, *, refresh_token: str) -> None:
        # Best-effort RFC 7009 revocation when the IDP advertises an endpoint.
        # Must never raise — logout is client-side cookie clearing regardless.
        if not refresh_token:
            return
        try:
            disco = self._get_discovery()
        except ProviderError:
            return
        endpoint = str(disco.get("revocation_endpoint") or "").strip()
        if not endpoint:
            return
        try:
            endpoint = _require_https_or_loopback(endpoint, field="revocation_endpoint")
        except (ProviderError, ValueError):
            return
        # Confidential clients must authenticate on revocation too (RFC 7009 §2.1).
        extra_data, extra_headers = self._token_endpoint_auth(disco)
        data = {"token": refresh_token, "token_type_hint": "refresh_token", "client_id": self._client_id, **extra_data}
        try:
            httpx.post(endpoint, data=data, headers={**JSON_HEADERS, **extra_headers}, timeout=_TOKEN_ENDPOINT_TIMEOUT_SEC)
        except Exception as exc:
            logger.debug("self-hosted OIDC: revoke failed (ignored): %s", exc)
        return

    # ---- JwtOAuthProvider hooks: token exchange ---------------------------

    def _token_endpoint_auth(self, disco: dict[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
        """``(extra_data, extra_headers)`` for token-endpoint client auth. Public client →
        ``({}, {})`` (PKCE alone). Confidential client → ``client_secret_post`` when the IDP
        advertises it *without* ``client_secret_basic``, else HTTP Basic (the OIDC default
        and the fallback when nothing is advertised). RFC 6749 §2.3.1."""
        if not self._client_secret:
            return {}, {}
        methods = disco.get("token_endpoint_auth_methods_supported") or []
        if "client_secret_post" in methods and "client_secret_basic" not in methods:
            return {"client_secret": self._client_secret}, {}
        # Both halves must be form-url-encoded *before* base64 (RFC 6749 §2.3.1) or a
        # secret containing ':' / reserved chars corrupts the header.
        userpass = f"{urllib.parse.quote(self._client_id, safe='')}:{urllib.parse.quote(self._client_secret, safe='')}"
        return {}, {"Authorization": f"Basic {base64.b64encode(userpass.encode('utf-8')).decode('ascii')}"}

    def _refresh_request(self, refresh_token: str) -> tuple[dict[str, str], Optional[dict[str, str]]]:
        # Re-request the same scopes so the rotated ID token keeps its identity claims
        # (some IDPs narrow scope on refresh otherwise).
        return (
            {"grant_type": "refresh_token", "client_id": self._client_id, "refresh_token": refresh_token,
             "scope": self._scopes},
            None)

    def _grant(
        self, data: dict[str, str], *, bad_request_exc: type[Exception], headers: Optional[dict[str, str]] = None,
        previous_refresh_token: str = "",
    ) -> Session:
        """POST the discovered token endpoint and turn the response into a Session.
        Confidential-client auth (body field or Basic header) is added for both grants —
        the IDP rejects an unauthenticated refresh with ``invalid_client``."""
        disco = self._get_discovery()
        extra_data, extra_headers = self._token_endpoint_auth(disco)
        id_token, payload = exchange_token(
            disco["token_endpoint"], {**data, **extra_data}, headers=extra_headers, bad_request_exc=bad_request_exc,
            idp="IDP", endpoint="OIDC token endpoint", token_key="id_token",
            missing_msg=(
                "OIDC token response missing id_token — ensure the 'openid' "
                "scope is configured and the client is allowed to receive an "
                "ID token."))
        claims = self._verify_id_token(id_token)
        # Prefer a freshly-issued RT, else keep the previous (some IDPs don't rotate).
        return self._session(id_token, refresh_token_from(payload, previous_refresh_token), claims)

    # ---- internals: discovery ---------------------------------------------

    def _fresh_discovery(self) -> dict[str, Any] | None:
        if self._discovery is not None and time.time() - self._discovery_fetched_at < _DISCOVERY_CACHE_TTL_SEC:
            return self._discovery
        return None

    def _get_discovery(self) -> dict[str, Any]:
        """Return the cached OIDC discovery document, fetching if stale (double-checked lock)."""
        disco = self._fresh_discovery()
        if disco is None:
            with self._discovery_lock:
                disco = self._fresh_discovery()
                if disco is None:
                    disco = self._discovery = self._fetch_discovery()
                    self._discovery_fetched_at = time.time()
                    self._jwks_client = None  # new issuer/keys → rebind the JWKS client to the fresh jwks_uri
        return disco

    def _fetch_discovery(self) -> dict[str, Any]:
        url = f"{self._issuer}/.well-known/openid-configuration"
        try:
            # follow_redirects=True: many IDPs answer discovery with a 3xx (Authentik
            # canonicalises .well-known; proxies upgrade http→https) and httpx defaults to
            # not following. The token/revocation POSTs deliberately do NOT follow
            # redirects (they carry an auth code / refresh token).
            response = httpx.get(url, headers=JSON_HEADERS, timeout=_DISCOVERY_TIMEOUT_SEC, follow_redirects=True)
        except httpx.RequestError as exc:
            raise ProviderError(f"OIDC discovery unreachable: {exc}") from exc
        if response.status_code != 200:
            raise ProviderError(f"OIDC discovery returned {response.status_code} for {url!r}")
        # Resolved-origin pin: the document only counts as the IDP's when the url that
        # actually served it shares the configured issuer's origin. The ``issuer`` field
        # inside the body is attacker-controlled content and cannot prove where the
        # document came from — a single cleartext or attacker-hosted redirect hop could
        # otherwise serve a forged document asserting the configured issuer with
        # attacker jwks_uri / token_endpoint.
        if _origin(str(response.url)) != _origin(self._issuer):
            raise ProviderError(
                f"OIDC discovery resolved to {response.url}, outside the configured "
                f"issuer's origin ({self._issuer!r})")
        payload = parse_json_body(response)
        if not payload:
            raise ProviderError("OIDC discovery returned a non-JSON body")

        def field(key: str) -> str:
            return str(payload.get(key, "") or "").strip()

        endpoints = {k: field(k) for k in ("authorization_endpoint", "token_endpoint", "jwks_uri")}
        if not all(endpoints.values()):
            raise ProviderError("OIDC discovery missing one of authorization_endpoint / token_endpoint / jwks_uri")
        # Issuer pin: a mismatch means the document came from the wrong place
        # (proxy/MITM/misconfig). Only a trailing-slash difference is tolerated.
        advertised_issuer = field("issuer")
        if advertised_issuer and advertised_issuer.rstrip("/") != self._issuer:
            raise ProviderError(
                f"OIDC discovery issuer mismatch: document advertises {advertised_issuer!r} "
                f"but configured issuer is {self._issuer!r}")
        for key, url in endpoints.items():
            _require_https_or_loopback(url, field=key)
        # Absent/garbage auth-methods → [] → OIDC default (basic) applies.
        auth_methods_raw = payload.get("token_endpoint_auth_methods_supported")
        return {
            "issuer": advertised_issuer or self._issuer,
            **endpoints,
            "revocation_endpoint": field("revocation_endpoint"),
            "token_endpoint_auth_methods_supported": (
                [str(m) for m in auth_methods_raw] if isinstance(auth_methods_raw, list) else [])}

    # ---- JwtOAuthProvider hooks: verification + mapping -------------------

    def _jwks_uri(self) -> str:
        return self._get_discovery()["jwks_uri"]

    def _verify_id_token(self, id_token: str) -> dict[str, Any]:
        issuer = self._get_discovery()["issuer"]
        return verify_jwt(
            id_token, self._get_jwks_client(), algorithms=list(_ALLOWED_ID_TOKEN_ALGS),
            audience=self._client_id, issuer=issuer, label="ID token", leeway=self._id_token_leeway)

    _claims_for = _verify_id_token

    def _session(self, id_token: str, refresh_token: str, claims: dict[str, Any]) -> Session:
        """Map verified OIDC claims onto a Session. The verified ID token is stored in
        ``Session.access_token`` so the per-request ``verify_session`` re-verifies a real
        JWT; the opaque OAuth access token is not kept — the dashboard only needs identity."""
        email = str(claims.get("email", "") or "")
        self._require_allowed_email(email)
        # Org/tenant is non-standard: accept common spellings, else join ``groups`` so
        # multi-tenant IDPs surface *something* (free-form string).
        org_id = claims.get("org_id") or claims.get("organization") or ""
        groups = claims.get("groups")
        if not org_id and isinstance(groups, list) and groups:
            org_id = ",".join(str(g) for g in groups)
        return session_from_claims(
            self.name, claims, access_token=id_token, refresh_token=refresh_token, label="ID token", email=email,
            display_name=str(claims.get("name") or claims.get("preferred_username") or claims.get("nickname") or email or ""),
            org_id=str(org_id or ""))

    def _require_allowed_email(self, email: str) -> None:
        """Fail CLOSED when a sign-in allowlist is configured and the verified ``email``
        claim is not on it: a Google consent app switched to 'In production' admits ANY
        Google account, and every account a sign-in admits acts as the agent's owner.
        Checked after ID-token verification, before the Session is minted — at every mint
        point (login, refresh, per-request verify). ``InvalidCodeError`` is the OAuth
        path's rejected-login error: ``auth_callback`` answers a clean 400 with a
        LOGIN_FAILURE audit (``InvalidCredentialsError`` is only handled by the password
        route and would surface as a 500 here); the refresh path maps it to
        ``RefreshExpiredError`` and ``verify_session`` to ``None``. The message never
        echoes the allowlist."""
        if not self._allowed_emails:
            return  # absent/empty: admit every account the IdP does (backward compatible)
        if _normalize_email(email) in self._allowed_emails:
            return
        raise InvalidCodeError("sign-in rejected: this account may not use this dashboard")


# ---- Plugin entry point ----

def _load_config_oauth_section() -> dict:
    return load_config_section(logger, _TAG, "dashboard", "oauth", "self_hosted")


def _settings() -> dict:
    """Resolve SelfHostedOIDCProvider kwargs; the skip reason names BOTH configuration surfaces."""
    oidc_cfg = _load_config_oauth_section()

    def setting(env_name: str, cfg_key: str) -> str:
        return resolve_env_or_cfg(env_name, oidc_cfg.get(cfg_key))

    issuer = setting("HERMES_DASHBOARD_OIDC_ISSUER", "issuer")
    client_id = setting("HERMES_DASHBOARD_OIDC_CLIENT_ID", "client_id")
    if not issuer or not client_id:
        raise SkipRegistration(
            "Self-hosted OIDC dashboard auth is not configured. Set both an issuer and "
            "a client_id — either as env vars (HERMES_DASHBOARD_OIDC_ISSUER + "
            "HERMES_DASHBOARD_OIDC_CLIENT_ID) or under "
            "dashboard.oauth.self_hosted.{issuer,client_id} in config.yaml. "
            f"(issuer set: {bool(issuer)}; client_id set: {bool(client_id)})")
    return {
        "issuer": issuer, "client_id": client_id,
        "scopes": setting("HERMES_DASHBOARD_OIDC_SCOPES", "scopes") or _DEFAULT_SCOPES,
        # Credential: canonical home is the env var / ~/.hermes/.env. Empty ⇒ public client.
        "client_secret": setting("HERMES_DASHBOARD_OIDC_CLIENT_SECRET", "client_secret"),
        # Clock-skew tolerance for ID-token exp/nbf/iat (config.yaml only; default 60s, 0 = strict).
        "id_token_leeway": parse_leeway(oidc_cfg.get("id_token_leeway")),
        # Sign-in allowlist: YAML list in config.yaml, comma-separated in the env var
        # (non-empty env wins, mirroring resolve_env_or_cfg's semantics — that helper is
        # string-only so the list is read here to keep its shape). Empty ⇒ allow-all.
        "allowed_emails": _parse_allowed_emails(
            # health: allow HX002 -- completes this provider's existing documented HERMES_DASHBOARD_OIDC_* env-override surface (issuer/client_id/scopes/client_secret); config.yaml stays canonical
            os.environ.get("HERMES_DASHBOARD_OIDC_ALLOWED_EMAILS", "").strip()
            or oidc_cfg.get("allowed_emails"))}


def register(ctx) -> None:
    """Register :class:`SelfHostedOIDCProvider` when issuer + client_id are set."""
    global LAST_SKIP_REASON
    LAST_SKIP_REASON = ""
    kw, LAST_SKIP_REASON = register_provider(ctx, logger, _TAG, SelfHostedOIDCProvider, _settings)
    if kw is not None:
        logger.info(
            "dashboard-auth-self-hosted: registered provider "
            "(issuer=%s, client_id=%s, scopes=%r, confidential=%s, id_token_leeway=%ss, allowed_emails=%d)",
            kw["issuer"], kw["client_id"], kw["scopes"], bool(kw["client_secret"]), kw["id_token_leeway"],
            len(kw["allowed_emails"]))  # never log the secret or the allowlist itself
