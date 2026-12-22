"""Generic managed-tool gateway helpers for Nous-hosted vendor passthroughs."""

from __future__ import annotations

import hashlib
import json
import logging
import os
from dataclasses import dataclass
from typing import Any, Callable, Optional

from hermes_cli.auth_constants import jwt_expiring
from hermes_cli.nous_billing import BillingLookupFailure, classify_billing_lookup_failure
from hermes_constants import get_hermes_home
from tools.tool_backend_helpers import managed_nous_tools_enabled

logger = logging.getLogger(__name__)

_DEFAULT_TOOL_GATEWAY_DOMAIN = "nousresearch.com"
_DEFAULT_TOOL_GATEWAY_SCHEME = "https"
_NOUS_ACCESS_TOKEN_REFRESH_SKEW_SECONDS = 120
# sha256 of every bearer a managed gateway answered 401 in this process; never the token itself.
_REFUSED_BEARERS: set[str] = set()


@dataclass(frozen=True)
class ManagedToolGatewayConfig:
    vendor: str
    gateway_origin: str
    nous_user_token: str
    managed_mode: bool


def _clean(value: object) -> Optional[str]:
    """*value* stripped when it is a non-blank string, else None."""
    return value.strip() if isinstance(value, str) and value.strip() else None


def auth_json_path():
    """Return the Hermes auth store path, respecting HERMES_HOME overrides."""
    return get_hermes_home() / "auth.json"


def _read_nous_provider_state() -> Optional[dict]:
    """The profile's Nous state, or None. A free-tier identity counts only while guests are allowed:
    with ``nous.guest: false`` it is invisible here, so no cached or refreshed token of it is ever
    attached to a request.

    Resolves through the same profile-then-global-root fallback every other credential reader
    uses: a profile created with ``share_auth`` has no ``auth.json`` of its own and signs in with
    the root identity. Reading only ``HERMES_HOME/auth.json`` made that profile look signed out to
    the connector gate alone, so ``manage_connections`` vanished from its tool list."""
    try:
        from hermes_cli.auth import get_provider_auth_state

        nous_provider = get_provider_auth_state("nous")
        if not isinstance(nous_provider, dict):
            return None
        from hermes_cli.anon_auth import guest_allowed, is_guest_state

        if is_guest_state(nous_provider) and not guest_allowed():
            return None
        return nous_provider
    except Exception:
        return None


def _read_user_token_override() -> Optional[str]:
    """Read the TOOL_GATEWAY_USER_TOKEN override through the secret scope. Scope verdict is authoritative
    when installed (a scoped miss must NOT borrow the process env under multiplex); ``os.environ`` only
    when unscoped. Any non-UnscopedSecretError failure propagates -- a failed scoped read must never
    silently borrow the ambient env."""
    from agent.secret_scope import UnscopedSecretError, get_secret

    try:
        explicit = get_secret("TOOL_GATEWAY_USER_TOKEN")
    except UnscopedSecretError:
        explicit = os.getenv("TOOL_GATEWAY_USER_TOKEN")
    return _clean(explicit)


def peek_nous_access_token() -> Optional[str]:
    """Cheap token probe: env override or cached auth-store token, no expiry check and no network —
    availability scans must stay off the synchronous OAuth refresh path (:func:`read_nous_access_token`)."""
    from hermes_cli.anon_auth import held_connectors_token

    return _read_user_token_override() or _clean(held_connectors_token(_read_nous_provider_state()))


def reject_nous_access_token(token: Optional[str]) -> None:
    """A managed gateway answered *token* 401: no reader hands it out again in this process."""
    if token := _clean(token):
        _REFUSED_BEARERS.add(hashlib.sha256(token.encode()).hexdigest())


def _live(token: Optional[str], skew_seconds: int = 0) -> Optional[str]:
    """*token* unless it is known dead: a JWT whose own ``exp`` falls within *skew_seconds*, or a
    bearer a gateway refused. An opaque token (a custom endpoint's override) has no exp to read."""
    if not token or hashlib.sha256(token.encode()).hexdigest() in _REFUSED_BEARERS or jwt_expiring(token, skew_seconds):
        return None
    return token


def read_nous_access_token() -> Optional[str]:
    """Read a Nous Subscriber OAuth access token from auth store or env override.

    A read: with no Nous identity there is no bearer and the answer is None. The free-tier identity
    is created by the boot bootstrap or the first hosted connector action, never on a token-read
    path (NS-845 Q1.2). A retired free-tier credential IS replaced here, once: that is the explicit
    dead-credential rule, shared with inference. Every answer passes :func:`_live`: a dead override
    reads as no token (it cannot be refreshed), and a failed refresh keeps only a token still live.
    """
    return read_nous_access_token_outcome()[0]


def read_nous_access_token_outcome() -> tuple[Optional[str], bool]:
    """:func:`read_nous_access_token` plus whether a missing token is only a refresh that may pass
    later (an outage, or a Portal answer that rejected nothing), so a caller can tell it from a
    missing or rejected sign-in from this same read."""
    if explicit := _read_user_token_override():
        return _live(explicit), False
    nous_provider = _read_nous_provider_state() or {}
    if not nous_provider:
        return None, False
    from hermes_cli.anon_auth import held_connectors_token  # health: allow PLC0415 -- moved from read_nous_access_token: auth state stays off this module's import path

    held = _clean(held_connectors_token(nous_provider, skew_seconds=_NOUS_ACCESS_TOKEN_REFRESH_SKEW_SECONDS))
    if fresh_token := _live(held, _NOUS_ACCESS_TOKEN_REFRESH_SKEW_SECONDS):
        return fresh_token, False
    retryable = False
    try:
        from hermes_cli.auth import resolve_nous_access_token  # health: allow PLC0415 -- moved from read_nous_access_token: auth state stays off this module's import path

        if refreshed_token := _live(_clean(resolve_nous_access_token(
                refresh_skew_seconds=_NOUS_ACCESS_TOKEN_REFRESH_SKEW_SECONDS, stale_access_token=held))):
            return refreshed_token, False
    except Exception as exc:  # any refresh failure: classified below, never raised to the token reader
        # Same dead-credential rule as inference (one place decides it: anon_auth): a retired free-tier
        # identity is replaced once, here, instead of handing back its stale token forever.
        from hermes_cli.anon_auth import AnonCredentialDead  # health: allow PLC0415 -- moved from read_nous_access_token: auth state stays off this module's import path

        if isinstance(exc, AnonCredentialDead):
            return _live(_replace_dead_guest_token(nous_provider, str(exc.code or "anon_credential_dead"))), False
        logger.debug("Nous access token refresh failed: %s", exc, exc_info=True)
        retryable = classify_billing_lookup_failure(exc) is BillingLookupFailure.RETRYABLE
    token = _live(_clean(held_connectors_token(nous_provider, skew_seconds=0, dead=lambda token: _live(token) is None)))
    return token, retryable and token is None


def _replace_dead_guest_token(dead_state: dict, code: str = "anon_credential_dead") -> Optional[str]:
    from hermes_cli.anon_auth import ANON_ACCOUNT_LOCKED, clear_dead_guest, ensure_portal_identity
    from hermes_cli.auth import resolve_nous_access_token

    clear_dead_guest(code, dead_token=dead_state.get("anon_token"))
    # Same rule as inference: a locked account is retired but never silently replaced.
    if code == ANON_ACCOUNT_LOCKED:
        return None
    try:
        if ensure_portal_identity(explicit=True) is None:
            return None
        return _clean(resolve_nous_access_token(refresh_skew_seconds=_NOUS_ACCESS_TOKEN_REFRESH_SKEW_SECONDS))
    except Exception as exc:
        logger.debug("Nous free tier replacement after a retired credential failed: %s", exc)
        return None


def get_tool_gateway_scheme() -> str:
    """Return configured shared gateway URL scheme."""
    scheme = os.getenv("TOOL_GATEWAY_SCHEME", "").strip().lower() or _DEFAULT_TOOL_GATEWAY_SCHEME
    if scheme not in {"http", "https"}:
        raise ValueError("TOOL_GATEWAY_SCHEME must be 'http' or 'https'")
    return scheme


def build_vendor_gateway_url(vendor: str) -> str:
    """Return the gateway origin for a specific vendor."""
    if explicit_vendor_url := os.getenv(f"{vendor.upper().replace('-', '_')}_GATEWAY_URL", "").strip().rstrip("/"):
        return explicit_vendor_url
    shared_domain = os.getenv("TOOL_GATEWAY_DOMAIN", "").strip().strip("/") or _DEFAULT_TOOL_GATEWAY_DOMAIN
    return f"{get_tool_gateway_scheme()}://{vendor}-gateway.{shared_domain}"


def build_vendor_passthrough_url(vendor: str) -> str:
    """The vendor's route on the tool gateway host itself (``tool-gateway.<domain>/api/passthrough/<vendor>``),
    for vendors the portal serves as a path rather than a ``<vendor>-gateway`` host. The same
    ``<VENDOR>_GATEWAY_URL`` override wins."""
    if explicit_vendor_url := os.getenv(f"{vendor.upper().replace('-', '_')}_GATEWAY_URL", "").strip().rstrip("/"):
        return explicit_vendor_url
    return f"{build_vendor_gateway_url('tool')}/api/passthrough/{vendor}"


def _vendor_gateway(vendor: str, gateway_builder, token_reader) -> Optional[ManagedToolGatewayConfig]:
    gateway_origin = (gateway_builder or build_vendor_gateway_url)(vendor)
    nous_user_token = (token_reader or read_nous_access_token)()
    if not gateway_origin or not nous_user_token:
        return None
    return ManagedToolGatewayConfig(vendor=vendor, gateway_origin=gateway_origin, nous_user_token=nous_user_token, managed_mode=True)


def resolve_managed_tool_gateway(
    vendor: str, gateway_builder: Optional[Callable[[str], str]] = None,
    token_reader: Optional[Callable[[], Optional[str]]] = None) -> Optional[ManagedToolGatewayConfig]:
    """Resolve shared managed-tool gateway config for a vendor (entitled accounts only)."""
    if not managed_nous_tools_enabled():
        return None
    return _vendor_gateway(vendor, gateway_builder, token_reader)


def resolve_free_search_gateway(token_reader: Optional[Callable[[], Optional[str]]] = None) -> Optional[ManagedToolGatewayConfig]:
    """Perplexity ``search_type: "fast"`` is served to every Nous identity with no funding check, the
    anonymous guest tier included, so it needs a token this profile may use (guest-disabled and refresh
    rules live in the reader), not paid entitlement or a registered account. Search only: every other
    vendor route goes through :func:`resolve_managed_tool_gateway`."""
    return _vendor_gateway("perplexity", None, token_reader)


def is_managed_tool_gateway_ready(
    vendor: str, gateway_builder: Optional[Callable[[str], str]] = None,
    token_reader: Optional[Callable[[], Optional[str]]] = None) -> bool:
    """True when a gateway URL and a likely-usable Nous token are present. Defaults to
    :func:`peek_nous_access_token` (no OAuth refresh); callers about to make a real request use
    :func:`resolve_managed_tool_gateway` instead."""
    return resolve_managed_tool_gateway(vendor, gateway_builder=gateway_builder, token_reader=token_reader or peek_nous_access_token) is not None


@dataclass(frozen=True)
class NousRouteReadiness:
    """Whether this profile's Nous login can use one managed route, read passively (never refreshes
    the login, never fetches): the one check every managed voice route shares (speech-to-text,
    GPT-Live), so the same login reads the same for each wherever the routes' coverage is the same
    (an expired login is judged against the route's own coverage too). A call resolves the login
    for real."""
    vendor: str
    # The account as this machine knows it (``local_nous_portal_account_info``); None = unknown.
    account: Optional[Any]
    # The route's URL with the peeked token; None without a token (or a URL).
    gateway: Optional[ManagedToolGatewayConfig]
    # An expired login the next real request refreshes: startable, not verified yet.
    refresh: bool

    @property
    def entitled(self) -> bool:
        return self.refresh or bool(self.account and self.account.logged_in
                                    and self.account.tool_gateway_entitled_for(self.vendor))

    @property
    def ready(self) -> bool:
        return self.gateway is not None and self.entitled


def nous_route_readiness(vendor: str, gateway_builder: Optional[Callable[[str], str]] = None) -> NousRouteReadiness:
    """:class:`NousRouteReadiness` for ``vendor``'s route. Raises ``ValueError`` for a bad
    ``TOOL_GATEWAY_SCHEME``."""
    from hermes_cli import nous_account  # health: allow PLC0415 -- the account module pulls in auth

    account = nous_account.local_nous_portal_account_info()
    refresh = account is None and nous_account.nous_login_refreshable(vendor)
    return NousRouteReadiness(vendor, account, _vendor_gateway(vendor, gateway_builder, peek_nous_access_token), refresh)
