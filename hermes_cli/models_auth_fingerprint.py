"""Catalog-cache identity from ``auth.json`` (``hermes_cli.models._credential_fingerprint``).

Keys a provider's catalog cache on the serving credential its resolution chain would pick rather than
the whole ``auth.json`` file, so unrelated provider writes and routine pool bookkeeping do not drop
warm catalogs while account rotations still invalidate.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)

_PROVIDER_STATE_IDENTITY_KEYS = (
    "access_token",
    "api_key",
    "base_url",
    "resource_url",
    "inference_base_url",
    "account_id",
    "email",
    "scope",
    "agent_key",
)


def _entry_identity(entry: Any) -> dict[str, Any]:
    token = getattr(entry, "access_token", "") or getattr(entry, "runtime_api_key", "") or ""
    extra = getattr(entry, "extra", None)
    account_id = extra.get("account_id") if isinstance(extra, dict) else None
    return {
        "id": getattr(entry, "id", ""),
        "source": getattr(entry, "source", ""),
        "token": token,
        "base_url": getattr(entry, "base_url", None) or "",
        "inference_base_url": getattr(entry, "inference_base_url", None) or "",
        "account_id": account_id or "",
    }


def _serving_pool_identity(provider: str) -> Optional[dict[str, Any]]:
    """Identity of the credential ``CredentialPool.peek()`` (or non-dead fallback) would serve.

    Read-only: constructs ``CredentialPool`` directly from persisted rows without hydrating or
    writing back to ``auth.json``.
    """
    from agent.credential_pool.entries import STATUS_DEAD, PooledCredential
    from agent.credential_pool.pool import CredentialPool
    from hermes_cli.auth import read_credential_pool

    raw_entries = read_credential_pool(provider)
    entries = [
        PooledCredential.from_dict(provider, payload)
        for payload in raw_entries
        if isinstance(payload, dict)
    ]
    if not entries:
        return None
    pool = CredentialPool(provider, entries)
    entry = pool.peek()
    if entry is None:
        # All entries are temporarily unavailable (e.g., sole credential in 429 cooldown).
        # Match resolve_api_key_provider_credentials's fallback to the first non-auth-failed
        # entry that still carries a credential, while excluding 401/403/dead entries.
        entry = next(
            (
                candidate for candidate in entries
                if (candidate.access_token or getattr(candidate, "runtime_api_key", ""))
                and candidate.last_status != STATUS_DEAD
                and candidate.last_error_code not in (401, 403)
            ),
            None,
        )
    return _entry_identity(entry) if entry is not None else None


def _provider_state_identity(provider: str) -> Optional[dict[str, Any]]:
    from hermes_cli.auth import _load_auth_store, _load_provider_state

    state = _load_provider_state(_load_auth_store(), provider)
    if not isinstance(state, dict):
        return None
    return {
        key: state[key]
        for key in _PROVIDER_STATE_IDENTITY_KEYS
        if key in state and state[key] is not None
    }


def auth_store_catalog_identity(provider: str) -> str:
    """Stable serialized identity of *provider*'s serving credentials in ``auth.json``."""
    try:
        payload = {
            "state": _provider_state_identity(provider),
            "pool": _serving_pool_identity(provider),
        }
    except (OSError, ValueError, KeyError, TypeError) as exc:
        logger.debug("auth_store_catalog_identity failed for %s: %s", provider, exc)
        return "error"
    return json.dumps(payload, sort_keys=True, default=str)
