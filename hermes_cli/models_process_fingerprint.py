"""Catalog-cache identity of a provider's credentials (``hermes_cli.models._credential_fingerprint``)."""

from __future__ import annotations

import json
import os
from typing import Any

# Vendor CLI credential files a provider borrows; each keys only its own provider's catalog.
_VENDOR_CREDENTIAL_FILES = {
    "anthropic": ("~/.claude/.credentials.json",),
    "minimax-oauth": ("~/.minimax/credentials.json",),
}

# auth.json fields that change without the credential changing: token refreshes, pool status and
# usage bookkeeping. A raw ``access_token`` is identity only for an API-key entry (no refresh).
_VOLATILE_AUTH_FIELDS = frozenset({
    "updated_at", "request_count", "model_cooldowns",
    "last_status", "last_status_at", "last_error_code", "last_error_reason", "last_error_message",
    "last_error_reset_at", "status_cleared_at",
    "refresh_token", "expires_at", "expires_at_ms", "expires_in", "obtained_at", "last_refresh",
    "agent_key", "agent_key_expires_at", "agent_key_expires_in", "agent_key_id",
    "agent_key_obtained_at", "agent_key_reused", "scope", "inference_base_url", "id_token",
})


def vendor_credential_files(provider: str) -> tuple[str, ...]:
    """Built-in vendor CLI credential files *provider* itself reads, plus every plugin profile's
    declared ``catalog_credential_files`` (those re-key all cached catalogs)."""
    from providers import list_providers
    profile_files = (rel for profile in list_providers() for rel in profile.catalog_credential_files)
    return (*_VENDOR_CREDENTIAL_FILES.get(provider, ()), *profile_files)


def _stable_auth_row(row: Any) -> Any:
    if not isinstance(row, dict):
        return row
    keep_token = row.get("auth_type") == "api_key"
    return {k: v for k, v in row.items()
            if k not in _VOLATILE_AUTH_FIELDS and (k != "access_token" or keep_token)}


def auth_store_identity(provider: str, auth_path) -> str:
    """Stable identity of *provider*'s own rows in ``auth.json``: another provider's token refresh or
    a pool status write rewrites the file without changing this provider's credentials."""
    try:
        with open(auth_path, encoding="utf-8-sig") as fh:
            store = json.load(fh)
    except FileNotFoundError:
        return "missing"
    except (OSError, ValueError):
        return "unreadable"
    if not isinstance(store, dict):
        return "unreadable"
    providers = store.get("providers")
    pool = store.get("credential_pool")
    state = providers.get(provider) if isinstance(providers, dict) else None
    entries = pool.get(provider) if isinstance(pool, dict) else None
    identity = {
        "providers": _stable_auth_row(state),
        "credential_pool": [_stable_auth_row(e) for e in entries] if isinstance(entries, list) else entries,
    }
    return json.dumps(identity, sort_keys=True, default=str)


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
    from hermes_cli.auth_external_process import external_process_command, resolve_external_process_command
    binary = resolve_external_process_command(external_process_command(profile))
    parts.append(f"binary={os.path.realpath(binary) if binary else ''}")
    return profile, parts
