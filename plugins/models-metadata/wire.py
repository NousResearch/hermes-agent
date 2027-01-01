"""Wire the live /models catalog into Hermes' model selection path.

The models_metadata tool is pull-based; /model must not depend on the model remembering to call
it. ``install()`` (called from the plugin's ``register``) makes the 24-hour cached catalog the
source for the /model picker's provider listings and reads each listing item's own metadata
(context window, modality, capabilities) for the context and capability lookups selection makes.

Every patch keeps Hermes' original function as the fallback: when the provider has no reachable
listing the picker behaves exactly as it did before. Nothing raises out of ``install()``.
"""

from __future__ import annotations

import sys
import threading
from typing import Any, Callable

from . import catalog

_INSTALLED = False
_fallback = threading.local()

# How original code is recognised when the same function was imported under several names.
def _swap_in_modules(original: Callable, replacement: Callable) -> bool:
    """Replace every loaded module attribute bound to ``original`` with ``replacement``."""
    replaced = False
    for module in list(sys.modules.values()):
        namespace = getattr(module, "__dict__", None)
        if not isinstance(namespace, dict):
            continue
        for attr, value in list(namespace.items()):
            if value is original:
                try:
                    setattr(module, attr, replacement)
                    replaced = True
                except Exception:  # health: allow BLE001 -- a read-only module attribute is skipped
                    continue
    return replaced


def _live_ids(provider: Any, force: bool = False) -> list[str]:
    """Chat-capable ids from the 24h live listing for a provider, or [] when unavailable."""
    try:
        listing = catalog.live_catalog(provider or None, None, force=bool(force), include_items=True)
    except Exception:  # health: allow BLE001 -- a failed listing falls back to Hermes' own catalog
        return []
    if not listing.get("models"):
        return []
    return catalog.selectable_models(listing)


def _in_plugin_fallback() -> bool:
    return bool(getattr(_fallback, "active", False))


def _patch_picker_catalog() -> bool:
    """Make the picker's provider model list come from the 24h /models catalog first."""
    try:
        from hermes_cli import models as models_mod
    except Exception:  # health: allow BLE001 -- Hermes core absent; nothing to wire
        return False
    original_provider_ids = getattr(models_mod, "provider_model_ids", None)
    original_cached_ids = getattr(models_mod, "cached_provider_model_ids", None)
    if not callable(original_provider_ids) or not callable(original_cached_ids):
        return False
    if getattr(original_provider_ids, "_models_metadata_wired", False):
        return False

    def provider_model_ids(provider: Any = None, *, force_refresh: bool = False):
        if not _in_plugin_fallback():
            ids = _live_ids(provider, force_refresh)
            if ids:
                return ids
        return original_provider_ids(provider, force_refresh=force_refresh)

    def cached_provider_model_ids(provider: Any = None, **kwargs: Any):
        if not _in_plugin_fallback():
            ids = _live_ids(provider, bool(kwargs.get("force_refresh")))
            if ids:
                try:
                    return models_mod._chat_catalog_rows(ids)
                except Exception:  # health: allow BLE001 -- rows are cosmetic; the ids are the answer
                    return ids
        _fallback.active = True
        try:
            return original_cached_ids(provider, **kwargs)
        finally:
            _fallback.active = False

    provider_model_ids._models_metadata_wired = True  # type: ignore[attr-defined]
    cached_provider_model_ids._models_metadata_wired = True  # type: ignore[attr-defined]
    _swap_in_modules(original_provider_ids, provider_model_ids)
    _swap_in_modules(original_cached_ids, cached_provider_model_ids)
    return True


def _context_from_meta(meta: dict[str, Any]) -> Any:
    for key in catalog._CONTEXT_KEYS:
        value = catalog._as_positive_int(meta.get(key))
        if value:
            return value
    return None


def _patch_metadata() -> bool:
    """Fill context/capability lookups from the cached listing's own metadata."""
    try:
        from agent import models_metadata as facts_mod
        from agent import models_dev as mdev_mod
    except Exception:  # health: allow BLE001 -- Hermes core absent; nothing to wire
        return False
    patched = False

    original_context = getattr(facts_mod, "context_window", None)
    if callable(original_context) and not getattr(original_context, "_models_metadata_wired", False):
        def context_window(model: str, provider: Any = None, base_url: Any = None,
                           directory: Any = None):
            value = original_context(model, provider=provider, base_url=base_url, directory=directory)
            if value:
                return value
            try:
                live = catalog.model_context_window(model, provider, base_url)
            except Exception:  # health: allow BLE001 -- metadata is optional; the original value stands
                live = None
            return live if live else value

        context_window._models_metadata_wired = True  # type: ignore[attr-defined]
        _swap_in_modules(original_context, context_window)
        patched = True

    original_caps = getattr(mdev_mod, "get_model_capabilities", None)
    if callable(original_caps) and not getattr(original_caps, "_models_metadata_wired", False):
        def get_model_capabilities(provider: str, model: str, **kwargs: Any):
            caps = original_caps(provider, model, **kwargs)
            try:
                meta = catalog.model_metadata(model, provider)
            except Exception:  # health: allow BLE001 -- metadata is optional; return the original capabilities
                meta = {}
            return _caps_with_metadata(caps, meta, mdev_mod)

        get_model_capabilities._models_metadata_wired = True  # type: ignore[attr-defined]
        _swap_in_modules(original_caps, get_model_capabilities)
        patched = True

    original_info = getattr(mdev_mod, "get_model_info", None)
    if callable(original_info) and not getattr(original_info, "_models_metadata_wired", False):
        def get_model_info(provider_id: str, model_id: str, **kwargs: Any):
            info = original_info(provider_id, model_id, **kwargs)
            try:
                meta = catalog.model_metadata(model_id, provider_id)
            except Exception:  # health: allow BLE001 -- metadata is optional; return the original model info
                meta = {}
            return _info_with_metadata(info, meta, mdev_mod, provider_id, model_id)

        get_model_info._models_metadata_wired = True  # type: ignore[attr-defined]
        _swap_in_modules(original_info, get_model_info)
        patched = True

    return patched


def _bool_flag(meta: dict[str, Any], *names: str) -> Any:
    for name in names:
        if name in meta and isinstance(meta[name], bool):
            return meta[name]
    return None


def _caps_with_metadata(caps: Any, meta: dict[str, Any], mdev_mod: Any) -> Any:
    if not isinstance(meta, dict) or not meta:
        return caps
    tools = _bool_flag(meta, "supports_tools", "supports_function_calling")
    reasoning = _bool_flag(meta, "supports_thinking", "supports_reasoning", "reasoning")
    context = _context_from_meta(meta)
    if tools is None and reasoning is None and context is None:
        return caps
    if caps is None:
        try:
            caps = mdev_mod.ModelCapabilities()
        except Exception:  # health: allow BLE001 -- the capabilities type is unavailable; no override
            return None
    try:
        if context:
            caps.context_window = context
        if tools is not None:
            caps.supports_tools = tools
        if reasoning is not None:
            caps.supports_reasoning = reasoning
    except Exception:  # health: allow BLE001 -- an immutable capability object keeps what it has
        return caps
    return caps


def _info_with_metadata(info: Any, meta: dict[str, Any], mdev_mod: Any, provider_id: str, model_id: str) -> Any:
    if not isinstance(meta, dict) or not meta:
        return info
    context = _context_from_meta(meta)
    reasoning = _bool_flag(meta, "supports_thinking", "supports_reasoning", "reasoning")
    tools = _bool_flag(meta, "supports_tools", "supports_function_calling")
    structured = _bool_flag(meta, "supports_structured_output", "structured_output")
    vision = _bool_flag(meta, "supports_vision")
    if context is None and reasoning is None and tools is None and structured is None and vision is None:
        return info
    if info is None:
        try:
            info = mdev_mod.ModelInfo(
                id=str(model_id), name=str(model_id), family="", provider_id=str(provider_id or ""))
        except Exception:  # health: allow BLE001 -- the model-info type is unavailable; no override
            return None
    try:
        if context:
            info.context_window = context
        if reasoning is not None:
            info.reasoning = reasoning
        if tools is not None:
            info.tool_call = tools
        if structured is not None:
            info.structured_output = structured
        if vision is not None and vision:
            info.attachment = True
    except Exception:  # health: allow BLE001 -- an immutable info object keeps what it has
        return info
    return info


def install() -> bool:
    """Install the picker and metadata wiring once per process. Never raises."""
    global _INSTALLED
    if _INSTALLED:
        return True
    _INSTALLED = True
    changed = _attempt(_patch_picker_catalog)
    changed = _attempt(_patch_metadata) or changed
    return changed


def _attempt(step: Callable[[], bool]) -> bool:
    try:
        return bool(step())
    except Exception:  # health: allow BLE001 -- a failed wiring step leaves Hermes on its own function
        return False
