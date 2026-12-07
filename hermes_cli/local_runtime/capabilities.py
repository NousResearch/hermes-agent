"""Capability answers for models served by the managed runtime.

Capability lookups (vision, and whatever comes next) consult cloud-shaped catalogs that have never
heard of a local GGUF, so a vision-capable local model reads as text-only and images detour to an
auxiliary cloud model — the wrong behavior twice over for a local-first user (broken feature, and a
screenshot silently leaving the machine).
"""

from __future__ import annotations

from contextlib import suppress
import logging

logger = logging.getLogger(__name__)

from agent.local_engine_registry import BUILTIN, get_engine, split_model_id
from hermes_cli.local_runtime.endpoint import LLAMACPP_ALIASES as _LLAMACPP_ALIASES

# Image formats the managed server's decoder actually handles. llama.cpp decodes with stb_image:
# PNG/JPEG/GIF/BMP yes, WebP NO — and a WebP part fails SILENTLY (no HTTP error, no log line; the
# model just never sees an image and confabulates). Anything outside this set must be transcoded
# before the request. Measured live: the same red square answered 'Red' as PNG, 'Unseen' as WebP.
ACCEPTED_IMAGE_MIMES = frozenset({"image/png", "image/jpeg"})


def is_managed_provider(provider: str, base_url: str = "") -> bool:
    """True when this provider/base_url pair points at the managed server. ``custom`` only counts
    when the base_url IS the managed endpoint — never claim someone else's custom server."""
    p = (provider or "").strip().lower()
    if p in _LLAMACPP_ALIASES:
        return True
    if p != "custom" or not base_url:
        return False
    with suppress(Exception):
        from hermes_cli.local_runtime.growth import is_managed_endpoint

        return is_managed_endpoint(base_url)
    return False


def is_plugin_engine_model(model_id: str) -> bool:
    """True when ``model_id`` names a model of a registered plugin engine (``<engine>:<model>``). Its
    route is provider ``custom`` at the engine's own URL, so the managed-endpoint test can't see it."""
    return bool(model_id) and split_model_id(model_id)[0] != BUILTIN


def _managed_entry(provider: str, base_url: str, model_id: str):
    """The catalog entry of a model this route serves from the managed server, else None."""
    from hermes_cli.local_runtime.catalog import entry_for_model

    entry = entry_for_model(model_id) if model_id else None
    return entry if entry is not None and is_managed_provider(provider, base_url) else None


def managed_reasoning_efforts(provider: str, base_url: str, model_id: str) -> tuple[str, ...] | None:
    """Reasoning-effort levels the chat template of this managed model accepts. None when the
    catalog lists none for the model (its template takes any level, or the model is not from the
    catalog) and when the route is someone else's server."""
    entry = _managed_entry(provider, base_url, model_id)
    return entry.reasoning_efforts if entry is not None and entry.reasoning_efforts else None


def managed_reasoning_effort_overrides(provider: str, base_url: str, model_id: str) -> dict[str, str] | None:
    """The level this managed model is sent for a level its chat template lacks, where its catalog
    entry names one. None otherwise: the nearest weaker accepted level stands in."""
    entry = _managed_entry(provider, base_url, model_id)
    return entry.reasoning_effort_overrides if entry is not None and entry.reasoning_effort_overrides else None


def _props_modalities(model_id: str) -> bool | None:
    """Ask the running server whether this loaded child sees images. None when the server is down,
    the model isn't loaded, or the build doesn't report modalities."""
    with suppress(Exception):
        from hermes_cli.local_runtime.endpoint import child_query, managed_get_json, managed_root

        ep = managed_root()
        if ep is None:
            return None
        modalities = managed_get_json(*ep, f"/props?{child_query(model_id)}", timeout_s=3).get("modalities")
        if isinstance(modalities, dict) and "vision" in modalities:
            return bool(modalities["vision"])
    return None


def managed_model_supports_vision(model_id: str) -> bool | None:
    """Ground-truth vision capability for a staged model, or None when the model isn't ours /
    nothing is known (caller keeps falling through)."""
    if not model_id:
        return None

    engine_name, raw_id = split_model_id(model_id)
    if engine_name != BUILTIN:
        # Another local engine's model: that engine is the authority; the llama.cpp probes don't apply.
        engine = get_engine(engine_name)
        if engine is None:
            return None
        try:
            from agent.local_engine_call import QUICK_CALL_TIMEOUT_S, call_engine

            caps = call_engine(engine, f"capabilities {raw_id}", lambda: engine.capabilities(raw_id), QUICK_CALL_TIMEOUT_S)
            vision = caps.get("vision")  # absent ({} included) = unknown: defaults apply
            return None if vision is None else bool(vision)
        except Exception:  # health: allow BLE001 -- a plugin engine's capability probe failing reads as "unknown", never breaks image routing
            logger.warning("local engine %s capabilities failed", engine_name, exc_info=True)
            return None

    with suppress(Exception):
        from hermes_cli.local_runtime.bootstrap import assets_dir, staged_model_ids
        from hermes_cli.local_runtime.catalog import entry_for_model

        # Only answer for models actually staged with us.
        if model_id not in staged_model_ids():
            return None
        live = _props_modalities(model_id)
        if live is not None:
            return live
        # Staged but not loaded (or an older server build): the catalog knows whether this model
        # ships a vision projector. Capability requires the projector to actually be on disk — a
        # model downloaded before its mmproj (partial delete, old layout) genuinely cannot see.
        entry = entry_for_model(model_id)
        if entry is None:
            return None
        return (entry.mmproj is not None
                and (assets_dir() / entry.mmproj.local_name).exists())
    return None
