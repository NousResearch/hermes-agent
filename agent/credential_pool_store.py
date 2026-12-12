"""Persist credential-pool rows in the store that owns them."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Optional

from agent.credential_pool_selection import borrowed_pool_root
from hermes_cli import auth as auth_mod

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from agent.credential_pool import CredentialPool


def rows_for_provider(store: dict, provider: str) -> list:
    pools = store.get("credential_pool")
    rows = pools.get(provider) if isinstance(pools, dict) else None
    return rows if isinstance(rows, list) else []


def strict_pool_snapshot(provider: str) -> tuple[list, Path | None]:
    from agent.credential_pool import _guarded_global_root
    from agent.credential_pool_plugin import strict_refresh_enabled

    if not strict_refresh_enabled(provider):
        return auth_mod.read_credential_pool(provider), None
    local_rows = rows_for_provider(auth_mod._load_auth_store(), provider)
    if local_rows or (root := _guarded_global_root(auth_mod._global_auth_file_path())) is None:
        return local_rows, None
    return rows_for_provider(auth_mod._load_auth_store(root), provider), root


def persist_pool_snapshot(
    pool: CredentialPool, *, removed_ids: Optional[list[str]], status_cleared_ids: Optional[list[str]],
    preserve_disk_order: bool,
) -> Optional[list[dict[str, Any]]]:
    from agent.credential_pool_plugin import strict_refresh_enabled

    bases = pool._persisted_token_pairs
    if (root := pool._strict_borrowed_root) is not None:
        borrowed = pool._borrowed_root_ids
        return _update_root_pool_rows(
            pool.provider, [entry.to_dict() for entry in pool._entries if entry.id in borrowed], root,
            status_cleared_ids=status_cleared_ids, token_bases=bases, preserve_disk_order=preserve_disk_order,
        )
    payloads = [entry.to_dict() for entry in pool._entries]
    if strict_refresh_enabled(pool.provider):
        return auth_mod.write_credential_pool(pool.provider, payloads, removed_ids=removed_ids,
                                             status_cleared_ids=status_cleared_ids, token_bases=bases)
    return persist_pool_entries(
        pool.provider, payloads, removed_ids=removed_ids, status_cleared_ids=status_cleared_ids,
        token_bases=bases, preserve_disk_order=preserve_disk_order,
    )


def _update_root_pool_rows(
    provider: str, payloads: list[dict[str, Any]], global_path: Path,
    *, status_cleared_ids: Optional[Iterable[str]] = None,
    token_bases: Optional[dict[str, tuple[Any, Any]]] = None, preserve_disk_order: bool = False,
) -> list[dict[str, Any]]:
    """UPDATE-ONLY merge of *payloads* into the root store's rows for *provider*.

    A borrower may refresh the root's rows (rotation, cooldown state) but
    never add or delete them — the root owns their lifecycle. In particular a
    profile's singleton-prune (it has no ``.anthropic_oauth.json`` of its own)
    must not delete the root grant, so ``removed_ids`` is ignored by callers.
    """
    with auth_mod._auth_store_lock(target_path=global_path):
        store = auth_mod._load_auth_store(global_path)
        pool = store.get("credential_pool")
        if not isinstance(pool, dict):
            pool = {}
            store["credential_pool"] = pool
        existing = pool.get(provider)
        existing_list = existing if isinstance(existing, list) else []
        incoming_by_id = auth_mod._entry_ids(payloads)
        cleared = {cid for cid in (status_cleared_ids or ()) if cid}
        bases = token_bases or {}
        merged: list[dict[str, Any]] = []
        changed = False
        for disk_entry in existing_list:
            did = disk_entry.get("id") if isinstance(disk_entry, dict) else None
            incoming = incoming_by_id.get(did) if did else None
            if incoming is None:
                merged.append(disk_entry)
                continue
            updated = auth_mod._merge_pool_row_generation(
                incoming, disk_entry, provider, base_pair=bases.get(did), status_cleared=did in cleared)
            if preserve_disk_order and "priority" in disk_entry:  # a runtime write keeps the root's newer order
                updated = {**updated, "priority": disk_entry["priority"]}
            if updated != disk_entry:
                changed = True
            merged.append(updated)
        if changed:
            pool[provider] = merged
            auth_mod._save_auth_store(store, target_path=global_path)
        return merged


def persist_pool_entries(
    provider: str,
    payloads: list[dict[str, Any]],
    *,
    removed_ids: Optional[Iterable[str]] = None,
    status_cleared_ids: Optional[Iterable[str]] = None,
    token_bases: Optional[dict[str, tuple[Any, Any]]] = None, preserve_disk_order: bool = False,
) -> Optional[list[dict[str, Any]]]:
    """Persist a provider's pool rows to the store that OWNS them.

    A named profile that sees a single-use-refresh provider (see
    ``SINGLE_USE_REFRESH_POOL_PROVIDERS``) only through the global-root fallback must not
    materialize a local ``credential_pool.<provider>`` copy: that copy forks
    the single-use refresh token, the first profile to rotate commits the new
    pair only to its own file, and root plus every sibling die with
    ``invalid_grant`` (#100339). Such rows are written back to the root store
    (under the root lock); everything else goes to the active store.
    """
    global_path = borrowed_pool_root(provider)
    if global_path is not None:
        try:
            return _update_root_pool_rows(
                provider, payloads, global_path, status_cleared_ids=status_cleared_ids,
                token_bases=token_bases, preserve_disk_order=preserve_disk_order)
        except Exception as exc:
            # Fail closed on the FORK, not on the save: never fall back to writing a local copy (that IS the bug).
            # The in-memory pool still holds the rotated pair for this process.
            logger.warning(
                "%s pool: write-through of borrowed root grant failed (%s); "
                "not materializing a profile-local copy",
                provider, exc,
            )
        return None
    return auth_mod.write_credential_pool(  # owned rows: the caller takes the store's order under its lock before writing
        provider, payloads, removed_ids=removed_ids, status_cleared_ids=status_cleared_ids, token_bases=token_bases)


