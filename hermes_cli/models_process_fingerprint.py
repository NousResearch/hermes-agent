"""Catalog-cache identity of an external-process provider (``hermes_cli.models._credential_fingerprint``)."""

from __future__ import annotations

import hashlib
import json
import os
from typing import Any


def process_catalog_identity(provider: str) -> tuple[Any | None, list[str]]:
    """``(profile, parts)`` for an external-process provider, else ``(None, [])``.

    Such a provider discovers models through the launched program, so the command / argv env
    overrides and the resolved binary identify the catalog the way an API key identifies an HTTP one.
    """
    from providers import get_provider_profile

    profile = get_provider_profile(provider)
    if profile is None or profile.auth_type != "external_process":
        return None, []
    parts = [f"{ev}={os.environ.get(ev, '')}"
             for ev in (*profile.process_command_env_vars, profile.process_args_env_var) if ev]
    from hermes_cli.auth_external_process import external_process_command_and_path
    _, binary = external_process_command_and_path(profile)
    parts.append(f"binary={os.path.realpath(binary) if binary else ''}")
    return profile, parts


# A pool row's *identity*: which credential serves the provider and which catalog it entitles.
# Deliberately excludes routine pool state (last_status, request_count, cooldowns, expiry...).
_POOL_ROW_IDENTITY_FIELDS = (
    "id", "label", "source", "auth_type", "base_url",
    "user_id", "org_id", "anon_token", "account_tier", "scope", "inference_base_url",
)
# Same idea for a provider's OAuth singleton state (``auth.json`` "providers" section).
_PROVIDER_IDENTITY_FIELDS = (
    "user_id", "org_id", "anon_token", "account_tier", "scope", "inference_base_url",
    "portal_base_url", "client_id", "auth_method",
)
# JWT claims that name the account a token belongs to; stable across token refreshes.
_PRINCIPAL_CLAIMS = (
    "sub", "email", "preferred_username", "user_id", "account_id", "org_id", "account_tier",
)


def _secret_digest(value: Any) -> str:
    """Double-blake2b 16-hex, non-reversible digest of one credential value."""
    text = "" if value is None else str(value)
    if not text:
        return ""
    inner = hashlib.blake2b(text.encode("utf-8", errors="surrogatepass"), digest_size=16).digest()
    return hashlib.blake2b(inner, digest_size=8).hexdigest()


def _principal_identity(secret: Any) -> str:
    """Non-secret identity of the account behind one credential value.

    A JWT's account claims survive routine token refreshes, so a refreshed token for the same
    account keeps the cached catalog while a re-login to another account invalidates it. A token
    that carries no readable claims (opaque API key / OAuth token) is identified by its digest.
    """
    text = str(secret or "").strip()
    if not text:
        return ""
    claims: Any = None
    try:
        from hermes_cli.auth import _decode_jwt_claims

        claims = _decode_jwt_claims(text)
    except ImportError:
        claims = None
    if isinstance(claims, dict):
        picked = {k: claims.get(k) for k in _PRINCIPAL_CLAIMS if claims.get(k) not in (None, "", [], {})}
        if picked:
            return _secret_digest(json.dumps(picked, sort_keys=True, default=str))
    return _secret_digest(text)


def _token_identities(tokens: dict[str, Any]) -> list[str]:
    """Principals for every credential token the row/state carries.

    The runtime serves a Nous ``agent_key`` ahead of ``access_token`` (see
    ``PooledCredential.runtime_api_key``), so hash *both*: a token that is present but not
    currently serving must not mask the one that is, or rotating it would leave the catalog stale.
    """
    ids = [_principal_identity(tokens.get(field)) for field in ("agent_key", "access_token")]
    return [ident for ident in ids if ident]


def _pool_row_identity(row: dict[str, Any]) -> str:
    parts = [str(row.get(k) or "") for k in _POOL_ROW_IDENTITY_FIELDS]
    # Borrowed (env/agent-CLI) rows are stored sanitized: they carry a ``secret_fingerprint``
    # instead of the secret itself. Owned rows carry the secret.
    parts.append(str(row.get("secret_fingerprint") or ""))
    parts.extend(_token_identities(row))
    return "/".join(parts)


def _provider_state_identity(state: dict[str, Any]) -> str:
    raw_tokens = state.get("tokens")
    tokens: dict[str, Any] = raw_tokens if isinstance(raw_tokens, dict) else state
    parts = [str(state.get(k) or "") for k in _PROVIDER_IDENTITY_FIELDS]
    parts.extend(_token_identities(tokens))
    return "/".join(parts)


def auth_store_identity() -> str:
    """Stable identity of the credentials that serve this profile right now.

    ``hermes_cli.models._credential_fingerprint`` used to hash the whole ``auth.json`` file, and
    the credential pool rewrites that file on every routine state change (request counts, quota
    marks, token renewals) - so each write invalidated every provider's cached model catalog and
    the /model picker fell back to a plugin's short static ``fallback_models`` list. Hash the
    credential identities instead: routine pool-state writes keep the fingerprint; a real
    credential switch still changes it.

    Reads through the same resolution the runtime uses: ``read_credential_pool()`` merges the
    profile pool with the global-root fallback per provider, and a provider's OAuth state falls
    back to the root store when the profile has none - so rotating a borrowed root credential
    invalidates a named profile's cached catalog too.
    """
    try:
        from hermes_cli.auth import _load_auth_store, _load_global_auth_store, read_credential_pool
    except ImportError:
        return "unavailable"

    # A store that cannot be read (EACCES/EIO, or a corrupt file that _load_auth_store
    # turns into an empty store itself) must not crash the fingerprint: fall back to
    # "no rows" rather than hashing something else.
    try:
        pool = read_credential_pool()
    except OSError:
        pool = {}
    try:
        profile_states = _load_auth_store().get("providers")
    except OSError:
        profile_states = {}
    try:
        root_states = _load_global_auth_store().get("providers")
    except OSError:
        root_states = {}

    # Profile state wins per provider; the root store fills the gaps (same as
    # ``_load_provider_state_with_source`` at runtime).
    states: dict[str, Any] = {}
    for source in (root_states, profile_states):
        if isinstance(source, dict):
            states.update(source)

    bits: list[str] = []
    if isinstance(pool, dict):
        for prov in sorted(pool):
            rows = pool.get(prov)
            sig = sorted(_pool_row_identity(row) for row in (rows or []) if isinstance(row, dict))
            bits.append(f"pool:{prov}:{','.join(sig)}")
    for name in sorted(states):
        state = states.get(name)
        if isinstance(state, dict):
            bits.append(f"oauth:{name}:{_provider_state_identity(state)}")
    # The runtime layers the NOUS_INFERENCE_BASE_URL escape hatch over the persisted
    # inference_base_url without persisting it (auth_nous._nous_inference_env_override), so
    # setting it changes the endpoint the catalog is fetched from.
    try:
        from hermes_cli.auth_nous import _nous_inference_env_override

        nous_override = _nous_inference_env_override() or ""
    except ImportError:
        nous_override = ""
    if nous_override:
        bits.append(f"nous-inference-env:{nous_override}")
    if not bits:
        return "empty"
    return hashlib.blake2b("|".join(bits).encode("utf-8", errors="replace"), digest_size=8).hexdigest()
