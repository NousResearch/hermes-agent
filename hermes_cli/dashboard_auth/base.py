"""Abstract base + dataclasses + exceptions for dashboard auth providers."""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Optional


@dataclass(frozen=True)
class Session:
    """A verified interactive identity (from ``complete_login`` / ``verify_session``). All fields
    mandatory; providers without orgs set ``org_id=""``. The tokens are opaque to Hermes."""
    user_id: str
    email: str
    display_name: str
    org_id: str
    provider: str
    expires_at: int  # unix seconds; the access_token's exp claim
    access_token: str
    refresh_token: str
    issuer: str = ""  # Verified issuer; empty for non-federated providers.


@dataclass(frozen=True)
class TokenPrincipal:
    """A verified non-interactive (service-to-service) caller — the token analog of
    :class:`Session`: one bearer token on one request, no login/cookie/refresh. ``principal`` is
    an opaque stable caller id; ``scopes`` empty means "unscoped" (a route MAY enforce one)."""
    principal: str
    provider: str
    scopes: tuple[str, ...] = ()


@dataclass(frozen=True)
class LoginStart:
    """First leg of the OAuth round trip: ``redirect_url`` is the IDP's authorize endpoint;
    ``cookie_payload`` maps cookie name -> serialised PKCE/CSRF state that the auth route sets
    (HttpOnly, Secure + ``SameSite=None`` over HTTPS, TTL <= 10 min; see ``set_pkce_cookie``)."""
    redirect_url: str
    cookie_payload: dict[str, str]


class ProviderError(Exception):
    """IDP unreachable / transient failure. Middleware -> HTTP 503."""


class InvalidCodeError(Exception):
    """A code, state or token failed validation (not an outage): the OAuth callback answers 400,
    ``verify_session`` returns ``None``."""


class InvalidCredentialsError(Exception):
    """Username/password rejected. The route answers a generic 401 (no username oracle)."""


class RefreshExpiredError(Exception):
    """This provider rejects the refresh token. Not proof of ownership in a multi-provider
    deployment: middleware tries the rest and forces re-login only after every reachable one
    rejects it."""


# PyJWKClient.get_signing_key's message when the (refetched) JWKS has no key for the token's kid.
_JWKS_KID_MISS = "Unable to find a signing key that matches"


def classify_jwks_lookup_error(exc: BaseException) -> Exception:
    """Map a ``PyJWKClient.get_signing_key_from_jwt`` failure to the protocol. Only a genuine
    transport failure (``PyJWKClientConnectionError``, or an unexpected JWKS shape) is a
    :class:`ProviderError` (503, never forces logout). A non-JWT bearer (``DecodeError``), a JWKS
    with no usable key or no key for this ``kid``, or any other invalid token is simply not
    verifiable by this provider -> :class:`InvalidCodeError` (``verify_session`` returns ``None``).
    Folding "cannot parse" into "cannot reach" once made every opaque bearer a fast 503.

    * ``jwt.DecodeError`` — the bearer is not a JWT at all (an opaque peer key, a legacy session token,
    garbage). #94558: hosted agents answered every non-JWT bearer with a fast 503 ``Auth provider 'nous'
    unreachable`` even though Portal was healthy, because "cannot parse" and "cannot reach" were folded into
    one branch. * ``jwt.PyJWKSetError`` — the JWKS was fetched fine but holds no usable keys. * A bare
    ``PyJWKClientError`` "Unable to find a signing key that matches" — the JWKS was fetched (and
    refetched) fine but has no key for this token's ``kid`` (rotated/foreign key). PyJWT raises it
    without a subclass, so the message prefix is the only discriminator.
    """
    try:
        import jwt
    except Exception:  # pragma: no cover - jwt is a hard dep of these providers
        return ProviderError(f"JWKS lookup failed: {exc!r}")
    # Order matters: DecodeError/PyJWKSetError before their PyJWKClientError/InvalidTokenError
    # parents.
    if isinstance(exc, jwt.PyJWKClientConnectionError):
        return ProviderError(f"JWKS lookup failed: {exc}")
    if isinstance(exc, (jwt.DecodeError, jwt.PyJWKSetError)) or (
            isinstance(exc, jwt.PyJWKClientError) and str(exc).startswith(_JWKS_KID_MISS)):
        return InvalidCodeError(f"token not verifiable by this provider: {exc}")
    if isinstance(exc, jwt.PyJWKClientError):
        return ProviderError(f"JWKS lookup failed: {exc}")
    if isinstance(exc, jwt.InvalidTokenError):
        return InvalidCodeError(f"token not verifiable by this provider: {exc}")
    return ProviderError(f"JWKS lookup failed: {exc!r}")


class DashboardAuthProvider(ABC):
    """Protocol every dashboard-auth provider plugin implements.

    Lifecycle: ``start_login`` (redirect URL + PKCE state) -> IDP -> ``complete_login`` (code +
    verifier -> Session) -> ``verify_session`` per request -> ``refresh_session`` near expiry ->
    ``revoke_session`` on logout (best-effort, must not raise). Failure semantics: ``start_login``
    / ``complete_login`` raise ``ProviderError`` when the IDP is unreachable, ``complete_login``
    ``InvalidCodeError`` on a bad code/state; ``verify_session`` returns ``None`` for
    expired/unknown tokens (middleware refreshes) and raises ``ProviderError`` when unreachable
    (503); ``refresh_session`` raises ``RefreshExpiredError`` when the token is invalid for that
    provider (a foreign opaque token looks expired, so middleware tries the rest) and
    ``ProviderError`` on network failure (503, cookies kept).

    Subclasses MUST set ``name`` (stable lowercase id) and ``display_name``. Capability flags:
    ``supports_password`` (credential form + ``complete_password_login``; OAuth methods may be
    ``NotImplementedError`` stubs), ``supports_token`` (``verify_token`` for the token-auth seam),
    ``supports_peer_pass`` (``verify_peer_pass`` for the ``/api/peer`` route),
    ``supports_session`` (False for token-only credentials such as drain, never offered a login),
    ``interactive_login`` (False for a provider that verifies credentials but has no browser
    sign-in flow — kept out of the login page, ``/api/auth/providers`` and the auto-SSO redirect
    even though its ``verify_session`` is real; a session provider presenting a provisioned
    shared token is the bundled consumer), ``refresh_reuse_detection`` (False when a used refresh
    token stays valid: a replay is then harmless, so ``refresh_singleflight`` caches no success for
    it and every replay reaches ``refresh_session`` and the provider's own revocation check),
    ``single_account`` (True only when the provider itself can never admit more than one account,
    e.g. one username/password; unset, the startup log, ``hermes doctor`` and Desktop's Web Access
    pane warn that everyone it admits acts as the owner — see ``dashboard_auth.single_owner``).
    """
    name: str = ""
    display_name: str = ""
    supports_password: bool = False
    supports_token: bool = False
    supports_peer_pass: bool = False
    supports_session: bool = True
    interactive_login: bool = True
    refresh_reuse_detection: bool = True
    single_account: bool = False

    # When True, this provider can authenticate a request from trusted request
    # context — e.g. headers an upstream reverse proxy sets after doing its own
    # authentication (``X-Remote-User``). The gate consults every
    # ``supports_request_auth`` provider (via ``verify_request_auth``) for a
    # protected request that has NO valid session cookie, giving the provider
    # the full :class:`Request` so it can inspect the peer address and headers.
    # This is the request-scoped analog of ``supports_token`` — the seam for an
    # "authenticated reverse proxy" (the X-Remote-User / REMOTE_USER pattern).
    #
    # SECURITY: a provider that vouches for a user from a client-supplied
    # header MUST independently establish that the request actually came from a
    # trusted proxy before honoring the header. That trust can come from a
    # peer-IP allowlist, a shared secret, or a signed assertion the proxy's
    # identity provider issued for this very request (Cloudflare Access
    # ``Cf-Access-Jwt-Assertion``, Google IAP ``x-goog-iap-jwt-assertion``,
    # AWS ALB ``x-amzn-oidc-data``, Pomerium ``X-Pomerium-Jwt-Assertion``),
    # verified against that issuer's keys. Otherwise any client that can reach
    # the dashboard port can forge an identity. For signed-assertion fronts a
    # loopback peer allowlist buys nothing (the proxy usually runs beside the
    # dashboard), so verify the signature instead of trusting the socket. The
    # bundled ``remote_user`` provider is the reference implementation of the
    # peer-allowlist/shared-secret discipline.
    supports_request_auth: bool = False

    @abstractmethod
    def start_login(self, *, redirect_uri: str) -> LoginStart: ...

    @abstractmethod
    def complete_login(
        self, *, code: str, state: str, code_verifier: str, redirect_uri: str) -> Session: ...

    @abstractmethod
    def verify_session(self, *, access_token: str) -> Optional[Session]: ...

    @abstractmethod
    def refresh_session(self, *, refresh_token: str) -> Session: ...

    @abstractmethod
    def revoke_session(self, *, refresh_token: str) -> None: ...

    def revoke_access_session(self, *, access_token: str) -> None:
        """Logout's revoke by the access token, for a provider whose access token can outlive the
        refresh token (and its cookie). Best-effort, must not raise; the default does nothing."""

    def issued_to_native_app(self, *, token: str) -> bool:
        """Whether access token *token* was issued straight to a native app by this provider's IdP
        rather than through a browser login, so the gateway's Webapp behind the gate lets it work on
        its own (a bearer, a socket's ``?token=``; ``dashboard_auth.middleware.verify_bearer``). An
        admission question only: this provider's own ``verify_session`` then verifies the token, and
        no other provider's may accept it. Answer False for any token a browser login on this
        listener can hold (its cookies would otherwise skip the Webapp's sign-out binding) and for
        anything unrecognised; read no network. A hook that raises answers False. The default answers
        False."""
        return False

    def complete_password_login(self, *, username: str, password: str) -> Session:
        """Verify a username/password pair and mint a :class:`Session` (only called when
        ``supports_password``). Raise ``InvalidCredentialsError`` on rejection (SHOULD be constant
        time for unknown users — no timing oracle) and ``ProviderError`` when the store is
        unreachable. The default raises so a mis-flagged provider fails loudly."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support password login "
            "(set supports_password = True and override complete_password_login)")

    def verify_token(self, *, token: str) -> Optional[TokenPrincipal]:
        """Verify a non-interactive bearer token; return its principal. Mirrors ``verify_session``:
        return ``None`` (never raise) for an unrecognised token so the seam falls through; raise
        ``ProviderError`` ONLY for a genuine backing-store outage. Shared secrets MUST be compared
        with ``hmac.compare_digest``. The default raises so a mis-flagged provider fails loudly."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support token auth "
            "(set supports_token = True and override verify_token)")

    def verify_peer_pass(self, *, token: str) -> Optional[TokenPrincipal]:
        """Verify a pass minted for this agent, for the ``/api/peer`` route; return its holder and
        every scope it carries (the route decides which permit what). Kept apart from
        ``verify_token`` so a pass never authorises another provider's token routes. Return
        ``None`` for a token that is not a pass for this agent; raise ``ProviderError`` only for an
        outage. The default raises so a mis-flagged provider fails loudly."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support peer passes "
            "(set supports_peer_pass = True and override verify_peer_pass)")
    def verify_request_auth(self, *, request) -> Optional[Session]:
        """Verify a trusted-request credential and return a Session.

        Request-scoped analog of ``verify_token`` / ``verify_session``. Only
        consulted when ``supports_request_auth`` is True. Called by the gate
        for a request to a protected route that carries NO valid session
        cookie and NO valid bearer token, in registration order, until one
        provider returns a non-None Session. Unlike the other verify methods,
        the provider receives the full :class:`Request`, because this
        capability exists to let a trusted upstream proxy vouch for the user
        via request context — an authenticated-proxy header, a preauth secret
        header, a client-cert identity, the peer address, etc.

        Contract (mirrors the ``verify_session`` stacking semantics):
          * Return a :class:`Session` if this provider recognises and accepts
            the request's credential.
          * Return ``None`` for a request it does NOT recognise — never raise,
            so the gate falls through to the cookie/session path or a 401. A
            missing/mismatched header or a peer that isn't a trusted proxy is
            "not recognised" -> ``None``.
          * Raise ``ProviderError`` ONLY for a genuine backing-store outage
            (the provider can neither confirm nor deny).

        Implementations MUST NOT honor a client-supplied identity unless they
        have independently established that the request came from a trusted
        proxy — a peer-IP allowlist, a shared secret, or a signed assertion
        from the proxy's identity provider that they verified themselves —
        because the header is forgeable by any client that can reach the port
        directly.

        The default raises ``NotImplementedError`` so a provider that sets
        ``supports_request_auth`` but forgets to implement this fails loudly
        rather than silently accepting every caller.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not support request auth "
            "(set supports_request_auth = True and override "
            "verify_request_auth)"
        )


def assert_protocol_compliance(cls: type) -> None:
    """Raise ``TypeError`` if ``cls`` doesn't fully implement the protocol (call it from every
    provider plugin's unit tests)."""
    for attr in ("name", "display_name"):
        if not getattr(cls, attr, ""):
            raise TypeError(f"{cls.__name__} missing or empty attribute: {attr!r}")
    for method in ("start_login", "complete_login", "verify_session", "refresh_session",
                   "revoke_session"):
        if not callable(getattr(cls, method, None)):
            raise TypeError(f"{cls.__name__} missing method: {method}")
    # A provider that opts into request auth must actually implement it —
    # otherwise a would-be trusted-proxy provider could set the flag and lean
    # on the base NotImplementedError, which would 500 at request time instead
    # of being a clean no-op. Compare the *resolved* method against the ABC's
    # default so an implementation inherited from a provider base counts.
    if (getattr(cls, "supports_request_auth", False)
            and cls.verify_request_auth is DashboardAuthProvider.verify_request_auth):
        raise TypeError(
            f"{cls.__name__} sets supports_request_auth=True but does not "
            "override verify_request_auth"
        )
    if getattr(cls, "__abstractmethods__", None):
        raise TypeError(
            f"{cls.__name__} has unimplemented abstract methods: {sorted(cls.__abstractmethods__)}")
