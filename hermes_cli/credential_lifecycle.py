"""Unified provider-credential lifecycle across every store Hermes reads.

Deleting a key from ``.env`` alone leaves the stale ``credential_pool`` entry (and the
``provider_models_cache.json`` row) behind, so the provider keeps appearing in the model picker
even across restarts (the pool loader is additive-only). Every surface that saves or removes a
provider credential should route through :func:`save_provider_env_credential` /
:func:`remove_provider_env_credential` so all stores stay consistent.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List

__all__ = [
    "purge_env_credential_references",
    "remove_provider_env_credential",
    "save_provider_env_credential",
]


_NUMBERED_SIBLING = re.compile(r"^(?P<base>.+)_(?P<n>\d+)$")


def _providers_for_env_var(env_var: str, *, numbered: bool = False) -> list[str]:
    """Provider ids whose registered api_key_env_vars include ``env_var``.

    With ``numbered`` a rotation sibling (``VAR_2``, ``VAR_3``, ...) resolves to the providers
    that own ``VAR``, mirroring ``_env_key_var_candidates`` in ``agent/credential_pool.py``.
    """
    names = {env_var}
    sibling = _NUMBERED_SIBLING.match(env_var) if numbered else None
    if sibling and int(sibling["n"]) >= 2:
        names.add(sibling["base"])
    try:
        from hermes_cli.auth_plugin_providers import canonical_registry_rows
        rows = canonical_registry_rows()
    except Exception:
        return []
    hits: list[str] = []
    for pid, cfg in rows:
        try:
            if names.intersection(cfg.api_key_env_vars or ()):
                hits.append(pid)
        except Exception:
            continue
    return hits


def _for_each_provider(providers: list[str], import_path: str, *args: Any) -> None:
    """Best-effort ``module.fn(provider, *args)`` for every provider; failures never propagate."""
    try:
        import importlib

        module_name, fn_name = import_path.rsplit(".", 1)
        fn = getattr(importlib.import_module(module_name), fn_name)
        for provider in providers:
            fn(provider, *args)
    except Exception:
        pass


def _prune_env_pool_entries(env_var: str) -> list[str]:
    """Drop ``credential_pool`` entries seeded from ``env:<env_var>``; return providers pruned.

    Spans ALL providers (shared vars like GITHUB_TOKEN seed several). Entries with any other
    source (OAuth, device-code, manual, borrowed-CLI) are preserved verbatim.
    """
    from hermes_cli.auth import _auth_store_lock, _load_auth_store, _save_auth_store

    source = f"env:{env_var}"
    pruned: list[str] = []
    with _auth_store_lock():
        auth_store = _load_auth_store()
        pool = auth_store.get("credential_pool")
        if not isinstance(pool, dict):
            return pruned
        for provider in list(pool.keys()):
            entries = pool[provider]
            if not isinstance(entries, list):
                continue
            kept = [e for e in entries if not (isinstance(e, dict) and e.get("source") == source)]
            if len(kept) == len(entries):
                continue
            pruned.append(provider)
            if kept:
                pool[provider] = kept
            else:
                del pool[provider]
        if pruned:
            _save_auth_store(auth_store)
    return pruned


def _scrub_config_yaml_mirrors(old_value: str, new_value: str | None) -> list[str]:
    """Reconcile config.yaml api_key mirrors holding ``old_value``; return dotted paths touched.

    Value-matched on purpose: only an entry holding the SAME credential that just changed in
    ``.env`` is touched. ``new_value=None`` removes the field. Operates on the RAW user config
    so defaults are never baked into the user's file.
    """
    from hermes_cli.config_backend import config_exists
    if not old_value:
        return []
    from hermes_cli.config import atomic_config_replace, get_config_path, read_user_config_raw, user_config_edit

    config_path = get_config_path()
    if not config_exists(config_path):
        return []
    try:
        user_config = read_user_config_raw(config_path)
    except Exception:
        return []
    if not user_config or not _replace_api_key_mirrors(user_config, old_value, new_value):
        return []
    # Another process may be saving a different setting: redo the edit on a read made under the lock.
    with user_config_edit(config_path) as user_config:
        touched = _replace_api_key_mirrors(user_config, old_value, new_value)
        if touched:
            atomic_config_replace(config_path, user_config)
    return touched


def _replace_api_key_mirrors(user_config: dict, old_value: str, new_value: str | None) -> list[str]:
    """Edit ``user_config`` in place; return the dotted paths that held ``old_value``."""
    touched: list[str] = []

    def _fix(section: Any, key_path: str, fields: tuple[str, ...] = ("api_key", "api")) -> None:
        # "api" is the legacy alias for model.api_key in older configs. In the keyed ``providers``
        # schema ``api`` means the base_url, not a credential, so that section passes
        # ``fields=("api_key",)``.
        if not isinstance(section, dict):
            return
        for field in fields:
            current = section.get(field)
            if isinstance(current, str) and current == old_value:
                if new_value:
                    section[field] = new_value
                else:
                    section.pop(field, None)
                touched.append(f"{key_path}.{field}")

    def _items(value: Any, allow_list: bool):
        if isinstance(value, dict):
            return value.items()
        return enumerate(value) if allow_list and isinstance(value, list) else ()

    _fix(user_config.get("model"), "model")
    for task, slot_cfg in _items(user_config.get("auxiliary"), False):
        _fix(slot_cfg, f"auxiliary.{task}")
    for name, entry in _items(user_config.get("custom_providers"), True):
        _fix(entry, f"custom_providers.{name}")

    # ``providers.<id>.api_key`` (v12+) is where dashboard/desktop write custom-endpoint
    # credentials. It is a real inline secret with higher precedence than the env var, so a stale
    # copy shadows a rotation (persistent 401 with a key the UI no longer shows) and survives a
    # removal that promised to clear EVERY store.
    for provider_id, entry in _items(user_config.get("providers"), False):
        _fix(entry, f"providers.{provider_id}", fields=("api_key",))
    return touched


def purge_env_credential_references(
    env_var: str, *, clear_models_cache: bool = True) -> dict[str, Any]:
    """Remove non-.env references to an env-var credential.

    Prunes env-seeded pool entries and (optionally) the affected ``provider_models_cache.json`` rows
    so the model picker stops advertising a provider whose key is gone.

    See #59761.
    """
    pruned = _prune_env_pool_entries(env_var)
    providers = sorted(set(pruned) | set(_providers_for_env_var(env_var)))
    # Make the removal sticky the same way `hermes auth remove` does: a lingering shell export (or
    # another live process's os.environ) would otherwise re-seed the pool entry on the next
    # load_pool(). The save path lifts the suppression on an explicit re-add.
    _for_each_provider(providers, "hermes_cli.auth.suppress_credential_source", f"env:{env_var}")
    if clear_models_cache and providers:
        # Best-effort — a cache failure must not block the credential removal itself.
        _for_each_provider(providers, "hermes_cli.models.clear_provider_models_cache")
    return {"pool_pruned": pruned, "providers": providers}


def save_provider_env_credential(env_var: str, value: str) -> dict[str, Any]:
    """Save/update a credential in ``.env`` and reconcile every mirror.

    config.yaml mirrors of the PREVIOUS value are updated so a stale higher-precedence copy cannot
    shadow the rotation, and ``load_pool()`` runs now so the env-seeded ``credential_pool`` entry
    lands in ``auth.json`` (a ``.env``-only write left env-backed providers 401'ing).

    Suppressed ``env:<VAR>`` pool sources are re-enabled so a deliberate re-add through the UI behaves like
    ``hermes auth add``. See #62269.
    The save also forces an immediate ``load_pool()`` for every provider registered against this env var so
    the env-seeded ``credential_pool`` entry is materialized to ``auth.json`` right now — the live runtime
    reads from the pool, and before #96058 the Desktop "Save" action only touched ``.env`` while
    ``auth.json``'s mtime stayed unchanged, so an OpenCode Go (or any other env-backed provider) request
    kept 401'ing until the user ran ``hermes auth add <provider> --type api-key`` separately. This makes the
    Desktop save's effect on disk match what ``hermes auth add`` does.
    """
    from hermes_cli.config import load_env, require_env_writable, save_env_value

    # A blank save would clobber a working key and the mirror scrub below would copy the blank into
    # config.yaml; removal has its own path (remove_provider_env_credential / DELETE /api/env).
    if not value.strip():
        raise ValueError(f"Refusing to save an empty value for {env_var}; remove the key instead.")
    # A locked key must fail here: save_env_value's refusal returns like a success, and the mirror
    # scrub below would still move the new value into config.yaml.
    require_env_writable(env_var, "set")
    old_value = load_env().get(env_var)
    save_env_value(env_var, value)

    config_updates: list[str] = []
    if value and old_value and old_value != value:
        config_updates = _scrub_config_yaml_mirrors(old_value, value)

    # A prior removal may have suppressed this env source; a fresh save is an explicit re-add.
    providers = _providers_for_env_var(env_var, numbered=True)
    _for_each_provider(providers, "hermes_cli.auth.unsuppress_credential_source", f"env:{env_var}")

    # ``load_pool`` is idempotent and additive-only for env sources, so re-running is safe even when
    # the pool already had this entry. Best-effort: never masks the successful .env write above.
    _for_each_provider(providers, "agent.credential_pool.load_pool")

    return {"ok": True, "key": env_var, "config_updates": config_updates}


def remove_provider_env_credential(env_var: str, *, only_if_stored: bool = False) -> dict[str, Any]:
    """Remove a credential from EVERY store: ``.env`` (and process env), env-seeded
    ``credential_pool`` entries, model-cache rows, config.yaml mirrors of the same value.

    ``only_if_stored``: an ``.env`` that never held *env_var* keeps its process-only value, so a caller
    that answers "not found" has not evicted it on the way (#181656)."""
    from hermes_cli.config import _publish_env_value, load_env, remove_env_value, require_env_writable

    # Before the pool prune and mirror scrub: a refused remove must not strip the other stores.
    require_env_writable(env_var, "remove")
    old_value = load_env().get(env_var)
    removed_from_env = remove_env_value(env_var, only_if_stored=only_if_stored)
    refs = purge_env_credential_references(env_var)
    config_scrubbed = _scrub_config_yaml_mirrors(old_value, None) if old_value else []
    if only_if_stored and not removed_from_env and (refs["pool_pruned"] or config_scrubbed):
        # The line was already gone, but a pool entry or mirror proves this credential is still live: a
        # 200 delete clears it too, where a genuine "not found" keeps a process-only value (#181656).
        _publish_env_value(env_var, None)

    return {
        "ok": True,
        "key": env_var,
        "removed": removed_from_env,
        "pool_pruned": refs["pool_pruned"],
        "providers": refs["providers"],
        "config_scrubbed": config_scrubbed,
        "found": bool(removed_from_env or refs["pool_pruned"] or config_scrubbed)}
