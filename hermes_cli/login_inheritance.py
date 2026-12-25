"""Whose login a named profile signs in with: its own, or the default profile's it reads through the
root fallback (``auth.read_credential_pool`` / ``auth._load_provider_state``)."""
from __future__ import annotations

from typing import Any


def store_holds_login(store: dict[str, Any], provider_id: str, *, pool: bool = True) -> bool:
    providers = store.get("providers")
    if isinstance(providers, dict) and isinstance(providers.get(provider_id), dict):
        return True
    rows = store.get("credential_pool")
    rows = rows.get(provider_id) if pool and isinstance(rows, dict) else None
    return isinstance(rows, list) and bool(rows)


def login_inherited_from_root(provider_id: str) -> bool:
    """True in a named profile whose ``auth.json`` holds nothing for *provider_id* while the default
    profile's does: the login it shows is root's, read through the root fallback
    (``read_credential_pool`` / ``_load_provider_state``). Root owns that login's lifecycle, so a
    disconnect here must neither delete it nor write a profile copy of root's rows (a copy shadows
    every later root change)."""
    from hermes_cli.auth import _global_auth_file_path, _load_auth_store, _load_global_auth_store, pool_is_per_profile

    if _global_auth_file_path() is None:
        return False

    return not store_holds_login(_load_auth_store(), provider_id) and store_holds_login(
        _load_global_auth_store(), provider_id, pool=not pool_is_per_profile(provider_id))


def reads_default_profile_login(provider_id: str) -> bool:
    """``login_inherited_from_root`` for a login the default profile really lends. A pool row that only
    names a source (``env:VAR``) carries no secret: this profile fills it from its own environment."""
    from agent.credential_persistence import is_borrowed_credential_source
    from hermes_cli.auth import read_credential_pool

    if not login_inherited_from_root(provider_id):
        return False
    rows = [row for row in read_credential_pool(provider_id) if isinstance(row, dict)]
    return not rows or any(not is_borrowed_credential_source(row.get("source"), provider_id) for row in rows)
