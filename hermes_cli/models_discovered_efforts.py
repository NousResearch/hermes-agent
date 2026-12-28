"""Reasoning vocabularies advertised by a custom endpoint's existing model discovery."""

from __future__ import annotations

import logging
import time
from typing import Any

from agent.reasoning_effort import _normalize_declared_efforts
from hermes_cli.chat_catalog import note_catalog_item
from hermes_cli.route_identity import normalize_route_base_url


class DiscoveredModels(list[str]):
    """List-compatible discovery result with optional, normalized per-model metadata."""

    def __init__(self, models=(), efforts: dict[str, tuple[str, ...]] | None = None):
        super().__init__(models)
        self.reasoning_efforts = efforts or {}


def catalog_models(items: Any) -> DiscoveredModels:
    """Read the same chat IDs and an optional effort vocabulary from each server row."""
    ids = []
    efforts = {}
    for item in items if isinstance(items, list) else ():
        if not isinstance(item, dict) or note_catalog_item(item):
            continue
        model = item.get("id", "")
        ids.append(model)
        if not isinstance(model, str) or not model:
            continue
        meta = item.get("meta")
        levels = _normalize_declared_efforts(item.get("reasoning_efforts"))
        if not levels and isinstance(meta, dict):
            levels = _normalize_declared_efforts(meta.get("reasoning_efforts"))
            if (
                not levels
                and isinstance(llama_swap := meta.get("llamaswap"), dict)
                and isinstance(reasoning := llama_swap.get("reasoning"), dict)
            ):
                levels = _normalize_declared_efforts(reasoning.get("efforts"))
        if levels:
            efforts[model] = levels
    return DiscoveredModels(ids, efforts)


def catalog_cache_fields(models: list[str]) -> dict:
    if isinstance(models, DiscoveredModels) and models.reasoning_efforts:
        return {"reasoning_efforts": models.reasoning_efforts}
    return {}


def _route_cache_identity(provider: str, base_url: str, config: dict) -> tuple[str, str] | None:
    """Select the same credential-scoped cache row as discovery, without minting tokens."""
    from hermes_cli.config_providers import _entries_for_route, get_compatible_custom_providers
    from hermes_cli.model_switch import _scoped_key_env
    from hermes_cli.model_switch_providers import (
        _discover_flag, _display_prefix, _entry_api_mode, _entry_credentials, _extra_headers_from_config,
    )
    from hermes_cli.models import _custom_endpoint_fingerprint
    from hermes_cli.providers import custom_provider_aliases

    entries = list(_entries_for_route(base_url, get_compatible_custom_providers(config), config))
    if entries:
        if provider and provider != "custom":
            wanted = custom_provider_aliases(provider)
            entries = [entry for entry in entries if (
                custom_provider_aliases(entry.get("name", ""), entry.get("provider_key", ""))
                | custom_provider_aliases(_display_prefix(entry.get("name", "")))) & wanted]
        if not entries or not all(_discover_flag(entry) for entry in entries):
            return None
        identities = set()
        for entry in entries:
            key, key_env, _ = _entry_credentials(entry, "key_env", "api_key_env")
            fp = _custom_endpoint_fingerprint(key or _scoped_key_env(key_env), _entry_api_mode(entry),
                                              _extra_headers_from_config(entry))
            identities.add((normalize_route_base_url(str(entry["base_url"]).strip().rstrip("/")), fp))
        # A URL shared by different tenants is ambiguous without a named route.
        return next(iter(identities)) if len(identities) == 1 else None

    model_cfg = config.get("model")
    if (provider not in {"", "custom"} or not isinstance(model_cfg, dict)
            or model_cfg.get("provider") != "custom"
            or normalize_route_base_url(model_cfg.get("base_url")) != normalize_route_base_url(base_url)):
        return None
    from hermes_cli.auth_declared_providers import custom_catalog_probe_api_key

    key = custom_catalog_probe_api_key(model_cfg, base_url, minted=False)
    return normalize_route_base_url(base_url.strip().rstrip("/")), _custom_endpoint_fingerprint(key, None, None)


def discovered_route_efforts(provider: str, base_url: str, config: dict | None = None) -> dict[str, tuple[str, ...]]:
    """Cached levels for this discovered route. Reads only, including for a cold cache."""
    if not base_url:
        return {}
    from hermes_cli.config import load_config_readonly
    from hermes_cli.models import _PROVIDER_MODELS_STALE_SERVE_MAX, _cache_entry_valid, _load_provider_models_cache

    try:
        identity = _route_cache_identity(provider.strip().lower(), base_url,
                                         config if config is not None else load_config_readonly())
    except Exception:
        # A missing or unreadable profile must not break model selection or inference.
        logging.getLogger(__name__).debug("discovered reasoning route lookup failed", exc_info=True)
        return {}
    if identity is None:
        return {}
    url, fp = identity
    entry = _load_provider_models_cache().get(f"custom:{url}#{fp}")
    if not _cache_entry_valid(entry, fp) or time.time() - entry["at"] >= _PROVIDER_MODELS_STALE_SERVE_MAX:
        return {}
    efforts = entry.get("reasoning_efforts")
    if not isinstance(efforts, dict):
        return {}
    model_ids = {model for model in entry["models"] if isinstance(model, str)}
    return {model: levels for model, raw in efforts.items()
            if model in model_ids and (levels := _normalize_declared_efforts(raw))}
