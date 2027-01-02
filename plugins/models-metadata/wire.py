"""Register public provider-profile hooks so /model reads the 24h live catalog.

The models_metadata tool is pull-based; /model must not depend on the model remembering to call
it. ``install()`` (called from the plugin's ``register``) uses only Hermes' documented public
provider surface (``providers.register_provider``, ``providers.list_providers`` and the
``ProviderProfile`` hooks ``picker_catalog``, ``live_context_length``,
``get_model_context_length`` and ``model_capabilities``) — no core module is imported privately
and no core function is replaced in place.

Each api_key provider profile in the registry is re-registered as a subclass with:

- ``picker_catalog(force_refresh)``: chat-capable ids from the 24h ``/models`` cache, or None
  (the provider's existing catalog path) when no listing is reachable;
- ``live_context_length`` / ``get_model_context_length``: the listing item's context window when
  the provider's own hooks have no answer;
- ``model_capabilities``: a mapping whose ``get(requested_model)`` merges the listing item's
  declared flags (context_window, supports_reasoning, supports_tools, supports_vision) under the
  profile's own static declarations.

Nothing raises out of ``install()``; a profile that cannot be rebuilt keeps its original entry.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable

from . import catalog

_INSTALLED = False


def _capabilities_from_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Model-overrides-shaped capability dict from one listing item's own metadata."""
    if not isinstance(meta, dict) or not meta:
        return {}
    out: dict[str, Any] = {}
    for key in catalog._CONTEXT_KEYS:
        context = catalog._as_positive_int(meta.get(key))
        if context:
            out["context_window"] = context
            break
    flags = (
        ("supports_reasoning", ("supports_thinking", "supports_reasoning", "reasoning")),
        ("supports_tools", ("supports_tools", "supports_function_calling", "tool_call")),
        ("supports_vision", ("supports_vision", "attachment")),
    )
    for target, names in flags:
        for name in names:
            value = meta.get(name)
            if isinstance(value, bool):
                out[target] = value
                break
    model_type = str(meta.get("model_type") or meta.get("type") or "").strip().lower()
    if "vlm" in model_type and "supports_vision" not in out:
        out["supports_vision"] = True
    return out


class _LiveCapabilities(dict):
    """``ProviderProfile.model_capabilities`` view backed by the cached listing metadata.

    The profile's static declarations win; the cached listing fills any field it leaves out.
    """

    def __init__(self, provider: str, base_url: str, declared: dict[str, Any] | None):
        super().__init__(declared or {})
        self._provider = provider
        self._base_url = base_url

    def get(self, model: object, default: Any = None) -> Any:
        declared = dict.get(self, model)
        live = _capabilities_from_metadata(catalog.model_metadata(str(model or ""), self._provider, self._base_url))
        if isinstance(declared, dict) and declared:
            merged = dict(live)
            merged.update(declared)
        else:
            merged = live
        if merged:
            return merged
        return default if default is not None else {}


def _picker_catalog(provider: str, base_url: str) -> Callable[[bool], Any]:
    def picker_catalog(force_refresh: bool = False) -> list[str] | None:
        try:
            listing = catalog.live_catalog(provider, base_url, force=bool(force_refresh), include_items=True)
        except Exception:  # health: allow BLE001 -- a failed listing falls back to the provider's own catalog
            return None
        ids = catalog.selectable_models(listing)
        return ids or None

    return picker_catalog


def _wrap_profile(profile: Any) -> Any:
    """A subclass instance of *profile* whose public hooks consult the 24h catalog, or None."""
    cls = type(profile)
    if getattr(cls, "_models_metadata_wrapped", False):
        return None
    name = str(getattr(profile, "name", "") or "")
    base_url = str(getattr(profile, "base_url", "") or "")
    if not name or not base_url or str(getattr(profile, "auth_type", "") or "") != "api_key":
        return None

    class LiveProfile(cls):  # type: ignore[valid-type,misc]
        _models_metadata_wrapped = True

        def live_context_length(self, model: str, *, api_key: str = "", base_url: str = "") -> int | None:
            value = None
            try:
                value = super().live_context_length(model, api_key=api_key, base_url=base_url)
            except Exception:  # health: allow BLE001 -- the provider's own hook is optional
                value = None
            if value:
                return value
            return catalog.model_context_window(model, self.name, base_url or self.base_url)

        def get_model_context_length(self, model: str) -> int | None:
            value = None
            try:
                value = super().get_model_context_length(model)
            except Exception:  # health: allow BLE001 -- the provider's own hook is optional
                value = None
            if value:
                return value
            return catalog.model_context_window(model, self.name, self.base_url)

    try:
        fields = {field.name: getattr(profile, field.name) for field in dataclasses.fields(profile) if field.init}
        declared = getattr(profile, "model_capabilities", None)
        fields["picker_catalog"] = _picker_catalog(name, base_url)
        fields["model_capabilities"] = _LiveCapabilities(name, base_url, declared if isinstance(declared, dict) else {})
        return LiveProfile(**fields)
    except Exception:  # health: allow BLE001 -- an unbuildable profile keeps its original entry
        return None


def install() -> bool:
    """Re-register the registry's api_key provider profiles with the catalog hooks. Never raises."""
    global _INSTALLED
    if _INSTALLED:
        return True
    _INSTALLED = True
    try:
        from providers import list_providers, register_provider
    except Exception:  # health: allow BLE001 -- Hermes core absent; nothing to wire
        return False
    changed = False
    try:
        profiles = list(list_providers())
    except Exception:  # health: allow BLE001 -- the provider registry is unavailable
        return False
    for profile in profiles:
        wrapped = _wrap_profile(profile)
        if wrapped is None:
            continue
        try:
            register_provider(wrapped)
            changed = True
        except Exception:  # health: allow BLE001 -- one refused registration leaves its profile as-is
            continue
    return changed
