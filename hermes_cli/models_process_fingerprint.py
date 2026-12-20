"""Catalog-cache identity of an external-process provider (``hermes_cli.models._credential_fingerprint``)."""

from __future__ import annotations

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


def auth_store_identity(auth_path: Any) -> str:
    """Stable identity of the auth store: *which* credentials exist, not how they've been used.

    ``hermes_cli.models._credential_fingerprint`` used to hash the whole ``auth.json`` file, and
    the credential pool rewrites that file on every routine state change (request counts, quota
    marks, token renewals) - so each write invalidated every provider's cached model catalog and
    the /model picker fell back to a plugin's short static ``fallback_models`` list. Hash the
    credential identities instead (ids, labels, sources, auth types, endpoints, OAuth accounts):
    routine pool-state writes keep the fingerprint; a real credential switch still changes it.
    """
    import hashlib
    import json
    from pathlib import Path

    try:
        store = json.loads(Path(auth_path).read_text(encoding="utf-8-sig"))
    except FileNotFoundError:
        return "missing"
    except (OSError, ValueError):
        return "unreadable"

    bits: list[str] = []
    pool = store.get("credential_pool") if isinstance(store, dict) else None
    if isinstance(pool, dict):
        for prov in sorted(pool):
            rows = pool.get(prov)
            sig = sorted(
                "/".join(str(row.get(k) or "") for k in ("id", "label", "source", "auth_type", "base_url"))
                for row in (rows or [])
                if isinstance(row, dict)
            )
            bits.append(f"{prov}:{','.join(sig)}")
    provs = store.get("providers") if isinstance(store, dict) else None
    if isinstance(provs, dict):
        for name in sorted(provs):
            state = provs.get(name)
            ident = ""
            if isinstance(state, dict):
                ident = state.get("user_id") or state.get("org_id") or state.get("anon_token") or ""
            bits.append(f"oauth:{name}:{ident}")
    return hashlib.blake2b("|".join(bits).encode("utf-8", errors="replace"), digest_size=8).hexdigest()
