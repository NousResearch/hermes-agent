"""Single owner for backend identity and failure-scoped skip decisions.

Every fallback / dedup / skip / quarantine decision asks: "is this candidate the same backend
as the one that failed, along the axis that failure invalidated?" Answering inline at each
call site kept reintroducing the same bugs (same-shim aliases treated as distinct, sibling
models skipped for one model's timeout, dedup ignoring ``base_url``). "provider" conflates
three axes — credential surface (401/402), endpoint (DNS/refused), model deployment
(timeout/overload/429). Build :class:`BackendIdentity` values, ask :func:`should_skip_candidate`.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any, Callable, Optional
from urllib.parse import urlencode

from hermes_cli.route_identity import normalize_route_base_url

logger = logging.getLogger(__name__)


class FailureScope(Enum):
    """Which identity axis a failure invalidates."""

    #: Timeout, overload/429, connection blip, model-incompatible, invalid response:
    #: evidence against ONE model deployment only.
    MODEL = "model"
    #: Auth 401 / payment 402: evidence against the shared credential.
    CREDENTIAL = "credential"
    #: DNS / connection-refused / unreachable host: evidence against the endpoint.
    ENDPOINT = "endpoint"


def _norm(value: Optional[str]) -> str:
    return (value or "").strip().lower()


# What Hermes and its docs send to a server that checks no key.
_KEYLESS = {"no-key-required", "no-key", "dummy-lm-api-key", "lm-studio", "ollama"}


def credential_fingerprint(api_key: Any) -> str:
    """Which account *api_key* is, as a short one-way hash (never the key); "" when unknown. A token source
    (``key_cmd``) is known by its stable ``cache_identity``, read without minting a token. A keyless
    server's placeholder names no account."""
    if callable(api_key):
        identity = getattr(api_key, "cache_identity", None)
        value = f"source\0{identity}" if isinstance(identity, str) and identity.strip() else ""
    else:
        from hermes_cli.auth import has_usable_secret
        value = api_key.strip() if has_usable_secret(api_key) else ""
        value = "" if value.lower() in _KEYLESS else value
    return hashlib.sha256(value.encode("utf-8", "surrogatepass")).hexdigest()[:16] if value else ""


def client_credential(client: Any) -> str:
    """Fingerprint of the credential *client* sends. The OpenAI SDK parks a token source in ``_api_key_provider``."""
    source = getattr(client, "__dict__", {}).get("_api_key_provider")
    return credential_fingerprint(source if callable(source) else getattr(client, "api_key", None))


def entry_credential(entry: Optional[dict[str, Any]], failed_provider: Optional[str] = None) -> str:
    """Fingerprint of the credential a fallback *entry* names: its own ``api_key`` / ``key_env``, else that of
    the named provider it points at. "" (unknown) for a built-in provider without its own key, and for the
    provider that just failed: its pool, not the entry, decides which of its keys is sent."""
    entry = entry or {}
    provider = _norm(entry.get("provider"))
    try:
        from hermes_cli.fallback_config import resolve_entry_api_key

        if explicit := resolve_entry_api_key(entry):
            return credential_fingerprint(explicit)
        if not provider or provider.removeprefix("custom:") == _norm(failed_provider).removeprefix("custom:"):
            return ""
        from agent.command_token_source import build_command_token_provider
        from hermes_cli.runtime_provider import _get_named_custom_provider

        named = _get_named_custom_provider(provider) or {}
        return credential_fingerprint(build_command_token_provider(named.get("key_cmd") or "") or resolve_entry_api_key(named))
    except Exception:
        logger.debug("Credential of fallback provider %s is unknown", provider, exc_info=True)
        return ""


def different_accounts(a: str, b: str) -> bool:
    """True only when both credential fingerprints are known and differ; an unknown one proves nothing."""
    return bool(a and b and a != b)


@dataclass(frozen=True)
class BackendIdentity:
    """Normalized identity of one (provider, model, endpoint) deployment, on one account when known.

    Empty fields mean "unknown" — an unknown axis can neither prove sameness nor difference
    on its own; the remaining axes decide."""

    provider: str = ""
    model: str = ""
    base_url: str = ""
    credential: str = ""  # ``credential_fingerprint``, never the key

    @classmethod
    def build(
        cls, provider: Optional[str] = None, model: Optional[str] = None,
        base_url: Optional[str] = None, credential: str = "",
    ) -> BackendIdentity:
        return cls(
            provider=_norm(provider), model=_norm(model),
            base_url=normalize_route_base_url(base_url), credential=credential,
        )


def _both_first_class(a: BackendIdentity, b: BackendIdentity) -> bool:
    """True when both providers are distinct registered first-class providers.

    Two different registry providers have distinct credential surfaces even when they share an
    inference host (xai-oauth vs xai). Custom/shim aliases are NOT in the registry, so two
    aliases pointing at one URL still count as the same backend."""
    if not a.provider or not b.provider or a.provider == b.provider:
        return False
    try:
        from hermes_cli.auth import PROVIDER_REGISTRY

        return a.provider in PROVIDER_REGISTRY and b.provider in PROVIDER_REGISTRY
    except Exception:
        return False


def same_credential_surface(a: BackendIdentity, b: BackendIdentity) -> bool:
    """Do two identities share the credential a 401/402 just invalidated?

    Conservative: an unprovable axis answers "different" (one wasted RTT) rather than "same"
    (stranded failover). Same label = same configured credential; custom entries can each carry
    their own api_key, so a shared URL alone is only a weak signal when a label is missing."""
    if different_accounts(a.credential, b.credential):
        return False
    if a.provider and b.provider:
        # Different labels = different credential config (first-class registry providers explicitly so —
        # #70893; custom entries can each carry their own api_key, so sameness is unprovable and we must not
        # skip).
        return a.provider == b.provider
    return bool(a.base_url and a.base_url == b.base_url)


def same_endpoint(a: BackendIdentity, b: BackendIdentity) -> bool:
    """Do two identities sit behind the endpoint that just went unreachable?
    An unknown base_url inherits the provider default, so a shared label implies the same endpoint."""
    if a.base_url and b.base_url:
        return a.base_url == b.base_url
    return bool(a.provider and a.provider == b.provider)


def same_deployment(a: BackendIdentity, b: BackendIdentity) -> bool:
    """Are these the exact same model deployment (the thing a timeout kills)?

    Provider+model must match; base_url distinguishes only when BOTH sides carry an explicit URL
    (same provider+model on two explicit URLs is a pool, not a dup). Different labels with the
    same URL + model are still one deployment (same-host shim aliases) — unless both labels are
    first-class registry providers. Two known, different accounts are two quotas, never one deployment."""
    if different_accounts(a.credential, b.credential):
        return False
    if not (a.provider and b.provider and a.provider == b.provider):
        return bool(
            a.base_url
            # Same-host different-label shims: same URL + same model IS the same deployment even when the
            # alias labels differ (#22548) — unless both labels are first-class registry providers (#70893).
            and a.base_url == b.base_url
            and a.model
            and a.model == b.model
            and not _both_first_class(a, b)
        )
    if not (a.model and b.model and a.model == b.model):
        return False
    return not (a.base_url and b.base_url and a.base_url != b.base_url)


_SCOPE_PREDICATES = {
    FailureScope.CREDENTIAL: same_credential_surface, FailureScope.ENDPOINT: same_endpoint,
    FailureScope.MODEL: same_deployment,
}


def should_skip_candidate(
    candidate: BackendIdentity, failed: BackendIdentity, scope: FailureScope = FailureScope.MODEL
) -> bool:
    """THE skip predicate: would trying ``candidate`` just repeat the failure?
    True when it is the same backend as ``failed`` along the axis ``scope`` invalidated.
    Every fallback/dedup/skip site must call this."""
    return _SCOPE_PREDICATES.get(scope, same_deployment)(candidate, failed)


def client_default_query(client: Any) -> dict[str, Any]:
    """Copy the SDK's deployment selectors for async requests and route comparisons. Never log them."""
    wire = getattr(client, "_real_client", client)
    query = getattr(wire, "default_query", None)
    return dict(query) if isinstance(query, Mapping) else {}


def client_route_url(client: Any, default: str = "") -> str:
    """Comparison only, never log: the SDK moves deployment selectors into request defaults."""
    url = str(getattr(client, "base_url", "") or default)
    query = client_default_query(client)
    if url and query and "?" not in url:
        return f"{url.rstrip('/')}?{urlencode(query, doseq=True)}"
    return url


def _fallback_lane(client: Any, model: Optional[str], label: str) -> tuple[str, Optional[str], str, str, str]:
    """One attempt within a walk: the same account can expose multiple wire APIs at one URL."""
    return (label, model, client_route_url(client), client_credential(client),
            getattr(client, "_hermes_aux_wire_api", "chat_completions"))


def _failed_backend_skip(
    failed_provider: str, failed_model: Optional[str], *, failed_base_url: str = "",
    failure_scope: Any = None, failed_credential: str = "",
) -> Callable[..., bool]:
    """Predicate ``skip(provider, model, base_url="", credential="")`` → True when a candidate must be skipped for
    the failed route. Scope: ``failed_model`` → model-scoped (only that deployment; timeout/connection/rate-limit);
    None → credential-wide (whole provider; auth/payment). Known, different accounts are never the same backend:
    the endpoint scope here is a 402 on a custom URL, which is about the account that sent it."""
    skip_model = (failed_model or "").strip().lower() or None
    failed_ident = BackendIdentity.build(
        provider=failed_provider, model=skip_model, base_url=failed_base_url)
    failure_scope = failure_scope or (FailureScope.MODEL if skip_model else FailureScope.CREDENTIAL)

    def _skip(provider: str, model: Optional[str], base_url: str = "", credential: str = "") -> bool:
        return not different_accounts(credential, failed_credential) and should_skip_candidate(
            BackendIdentity.build(provider=provider, model=model, base_url=base_url), failed_ident, failure_scope,
        )
    return _skip
