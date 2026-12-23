"""Placement provider registry.

Populated by trusted in-process plugins via :meth:`PluginContext.register_placement_provider`.
Mirrors :mod:`agent.delegation_registry` using :class:`agent.provider_registry.ProviderRegistry`
for profile-scoped registration, snapshot/restore teardown, and generation counters, plus
each provider's ``rule_revision`` for tool-definition cache invalidation.

Unlike delegation, there is no bundled default placement provider: when nothing is registered
and ``placement.provider`` is unset, :func:`get_active_provider` returns ``None`` and
``delegate_task`` behaves identically to base.
"""

from __future__ import annotations

import hashlib
import json
import logging
import sys
from typing import Any, Mapping, Optional

from agent.placement_provider import PlacementError, PlacementProvider
from agent.provider_registry import ProviderRegistry, is_available_safe, lower_key

logger = logging.getLogger(__name__)

_DISABLED_NAMES = frozenset({"none", "off", "local", "disabled"})

_registry: ProviderRegistry[PlacementProvider] = ProviderRegistry(
    label="Placement",
    provider_cls=PlacementProvider,
    logger=logger,
    normalize=lower_key,
)
_registry.export(globals())


def load_placement_config() -> dict[str, Any]:
    """Read the ``placement`` section of the active profile's config.yaml (read-only)."""
    try:
        from hermes_cli.config import load_config_readonly

        cfg = load_config_readonly()
        section = cfg.get("placement") if isinstance(cfg, Mapping) else None
        return dict(section) if isinstance(section, Mapping) else {}
    except Exception:
        logger.debug("Could not read placement config section", exc_info=True)
        return {}


def configured_provider(config: Optional[Mapping[str, Any]] = None) -> str:
    """Normalized ``placement.provider`` from *config* (empty string when unset)."""
    section = config if isinstance(config, Mapping) else {}
    if "provider" not in section and isinstance(section.get("placement"), Mapping):
        section = section["placement"]
    raw = section.get("provider")
    return lower_key(raw) if isinstance(raw, str) and raw.strip() else ""


def selected_provider_name() -> str:
    """Key of the provider that places the active profile's tasks: the configured one, else the only one
    registered. Empty when placement is off or several compete. Does not ask whether it is available."""
    selected = configured_provider(load_placement_config())
    if selected:
        return "" if selected in _DISABLED_NAMES else selected
    providers = _registry.list_providers()
    return lower_key(providers[0].name) if len(providers) == 1 else ""


def has_registered_providers(*, scope: Optional[str] = None) -> bool:
    """Fast check whether any placement provider is registered in the global or active scope."""
    return bool(_registry.list_providers(scope=scope))


def is_placed_remote_task(task_id: Optional[str] = None) -> bool:
    """True when *task_id* or the active execution context runs on a placed remote target.

    Reads only modules already loaded: neither can hold a placement before it was imported.
    """
    placement = sys.modules.get("agent.subagents.placement")
    if placement is not None and placement.active_placed_task(task_id) is not None:
        return True
    file_state = sys.modules.get("tools.builtin.files.state")
    return file_state is not None and bool(file_state.current_target_id())


def _normalize_revision(rev: Any) -> int | str:
    if isinstance(rev, bool):
        return int(rev)
    if isinstance(rev, (int, str)):
        return rev
    return str(rev)


def provider_rule_revision(provider: PlacementProvider) -> int | str:
    """Read ``provider.rule_revision`` safely for cache-key and snapshot pinning."""
    try:
        rev = provider.rule_revision
    except Exception:
        logger.debug("placement provider %s.rule_revision raised", getattr(provider, "name", "?"), exc_info=True)
        return 0
    return _normalize_revision(rev)


def _provider_schema_revision(provider: PlacementProvider) -> Optional[int | str]:
    """Read optional ``provider.schema_revision`` safely, returning ``None`` when absent."""
    try:
        rev = getattr(provider, "schema_revision", None)
    except Exception:
        logger.debug("placement provider %s.schema_revision raised", getattr(provider, "name", "?"), exc_info=True)
        return "error"
    if rev is None or callable(rev):
        return None
    return _normalize_revision(rev)


def _provider_schema_fingerprint(provider: PlacementProvider, config: Mapping[str, Any]) -> str:
    """Deterministic SHA-256 fingerprint of ``provider.task_parameters(config)``."""
    if not _is_available(provider):
        return "unavailable"
    try:
        raw_params = provider.task_parameters(config)
        payload: Any = {str(k): v for k, v in raw_params.items()} if isinstance(raw_params, Mapping) else raw_params
        encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str).encode("utf-8")
    except Exception:
        logger.debug("placement provider %s.task_parameters() raised during cache key", getattr(provider, "name", "?"), exc_info=True)
        return "error"
    return hashlib.sha256(encoded).hexdigest()


def placement_cache_token(*, scope: Optional[str] = None) -> tuple[tuple, tuple[tuple[str, int | str, Optional[int | str], str], ...]]:
    """Cache fingerprint covering registry generation, rule/schema revisions, and task parameters."""
    generation = _registry.registry_generation(scope=scope)
    providers = _registry.list_providers(scope=scope)
    if not providers:
        return generation, ()
    cfg = load_placement_config()
    selected = configured_provider(cfg)
    if selected in _DISABLED_NAMES:
        return generation, ()
    entries = tuple(
        (lower_key(p.name), provider_rule_revision(p), _provider_schema_revision(p), _provider_schema_fingerprint(p, cfg))
        for p in providers
        if not selected or lower_key(p.name) == selected
    )
    return generation, entries


def _is_available(provider: Optional[PlacementProvider]) -> bool:
    return provider is not None and is_available_safe(
        provider, logger, "placement provider %s.is_available() raised %s"
    )


def get_active_provider(
    config: Optional[Mapping[str, Any]] = None,
    *,
    scope: Optional[str] = None,
) -> Optional[PlacementProvider]:
    """Return the active placement provider, or ``None`` when placement is unconfigured/inactive.

    - Explicit ``placement.provider`` of ``none``/``off``/``local``/``disabled`` returns ``None``.
    - Explicit ``placement.provider`` matching a missing or unavailable provider fails closed.
    - When unset: returns the sole registered available provider, ``None`` if none are registered,
      or raises :class:`PlacementError` when multiple providers are registered without selection.
    """
    selected = configured_provider(config)
    if selected in _DISABLED_NAMES:
        return None
    if selected:
        provider = _registry.get_provider(selected, scope=scope)
        if provider is None:
            raise PlacementError(
                f"Placement provider '{selected}' is not registered. Enable its plugin or "
                "update `placement.provider` in config.yaml.",
                code="PROVIDER_UNAVAILABLE",
                details={"provider": selected},
            )
        if not _is_available(provider):
            raise PlacementError(
                f"Placement provider '{selected}' reports unavailable. Fix its configuration or "
                "set `placement.provider: none` in config.yaml.",
                code="PROVIDER_UNAVAILABLE",
                details={"provider": selected},
            )
        return provider

    providers = _registry.list_providers(scope=scope)
    if not providers:
        return None
    if len(providers) == 1:
        only = providers[0]
        if _is_available(only):
            return only
        return None
    names = sorted(lower_key(p.name) for p in providers)
    raise PlacementError(
        f"Multiple placement providers are registered ({', '.join(names)}); set "
        "`placement.provider` in config.yaml to select one.",
        code="AMBIGUOUS_PROVIDER",
        details={"providers": names},
    )


def get_provider_for_pin(
    pinned_name: Optional[str],
    config: Optional[Mapping[str, Any]] = None,
    *,
    scope: Optional[str] = None,
) -> Optional[PlacementProvider]:
    """Resolve *pinned_name* strictly when a session pinned a provider, else :func:`get_active_provider`."""
    if pinned_name:
        return get_active_provider({**(dict(config) if isinstance(config, Mapping) else {}), "provider": pinned_name},
                                   scope=scope)
    return get_active_provider(config, scope=scope)


def _has_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def _named_device_providers(*, scope: Optional[str] = None) -> list[PlacementProvider]:
    providers = _registry.list_providers(scope=scope)
    if not providers:
        return []
    selected = configured_provider(load_placement_config())
    if selected in _DISABLED_NAMES:
        return []
    return [
        p for p in providers
        if (not selected or lower_key(p.name) == selected) and _is_available(p)
    ]


def _normalize_named_device(entry: Any) -> Optional[dict[str, Any]]:
    if not isinstance(entry, Mapping):
        return None
    mid = str(entry.get("id") or "").strip()
    if not mid or _has_control_chars(mid):
        return None
    return {
        "id": mid,
        "label": " ".join(str(entry.get("label") or mid).split()) or mid,
        "summary": " ".join(str(entry.get("summary") or "").split()),
        "allow_cua": bool(entry.get("allow_cua") or entry.get("computer_use")),
        "kind": str(entry.get("kind") or "worker").strip() or "worker",
    }


def list_registered_named_devices(*, scope: Optional[str] = None) -> tuple[dict[str, Any], ...]:
    """Return normalized named devices from active registered placement providers, sorted by id."""
    providers = _named_device_providers(scope=scope)
    if not providers:
        return ()
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    for provider in providers:
        try:
            entries = provider.list_named_devices()
        except Exception:
            logger.debug(
                "placement provider %s.list_named_devices() raised", getattr(provider, "name", "?"), exc_info=True
            )
            continue
        for entry in entries or ():
            item = _normalize_named_device(entry)
            if item is not None and item["id"] not in seen:
                seen.add(item["id"])
                rows.append(item)
    rows.sort(key=lambda item: item["id"])
    return tuple(rows)


def resolve_registered_named_device(device_id: str, *, scope: Optional[str] = None) -> Any | None:
    """Resolve *device_id* to a ``DeviceRoute`` from active registered placement providers."""
    cleaned = device_id.strip() if isinstance(device_id, str) else ""
    if not cleaned or _has_control_chars(cleaned):
        return None
    for provider in _named_device_providers(scope=scope):
        try:
            route = provider.resolve_named_device(cleaned)
        except Exception:
            logger.debug(
                "placement provider %s.resolve_named_device() raised", getattr(provider, "name", "?"), exc_info=True
            )
            continue
        if route is not None:
            return route
    return None


def named_devices_fingerprint(*, scope: Optional[str] = None) -> str:
    """Stable digest of registered named devices; ``""`` when none are registered."""
    devices = list_registered_named_devices(scope=scope)
    if not devices:
        return ""
    encoded = json.dumps(devices, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:16]
