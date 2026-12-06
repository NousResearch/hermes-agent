"""Managed llama.cpp endpoint for auxiliary and fallback client resolution.

A bare ``llamacpp`` / ``llama.cpp`` / ``llama-cpp`` alias (no base_url, no configured provider of
that name) means "the local server Hermes manages for this profile" — exactly what the main ladder
resolves in ``hermes_cli.runtime_provider_custom._resolve_llamacpp_runtime``. With no server
running the answer is "unavailable", never the generic custom/API-key discovery: that handed the
local model slug to whatever cloud provider held a key (#119227) or to the primary's own endpoint.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

from hermes_cli.local_runtime.endpoint import LLAMACPP_ALIASES

logger = logging.getLogger(__name__)


def bare_llamacpp_endpoint(provider: Optional[str], base_url: Optional[str],
                           api_key: Any, model: Optional[str] = None) -> Optional[tuple[str, Any]]:
    """``(base_url, api_key)`` of the profile's local server for a bare alias.

    ``base_url`` is ``""`` when nothing is serving. ``None`` when the request is not a bare alias:
    an explicit base_url or a configured provider entry under the alias name resolves as before.
    Read on every call so a restarted server's new port/key is picked up. A ``model`` (default: the
    configured main model) of a plugin engine (``<engine>:<model>``) is served by that engine.
    """
    alias = (provider or "").strip().lower()
    if alias not in LLAMACPP_ALIASES or base_url:
        return None
    from hermes_cli.config import load_config
    from hermes_cli.local_runtime.endpoint import resolve_llamacpp_endpoint
    from hermes_cli.runtime_provider import _get_named_custom_provider
    if _get_named_custom_provider(alias):
        return None
    engine = _engine_endpoint(alias, api_key, model)
    if engine is not None:
        return engine
    endpoint = resolve_llamacpp_endpoint(config=load_config()) or {}
    return (str(endpoint.get("base_url") or "").strip(),
            api_key or endpoint.get("api_key") or "no-key-required")


def _engine_endpoint(alias: str, api_key: Any, model: Optional[str]) -> Optional[tuple[str, Any]]:
    """The endpoint the main resolver gives a plugin engine's model (the engine readies it), ``("", key)``
    when that engine can't serve it now, ``None`` for a llama.cpp model."""
    from agent.local_engine_registry import BUILTIN, split_model_id
    from hermes_cli import runtime_provider as rp
    from hermes_cli.runtime_provider_custom import (
        LocalRuntimeUnavailableError, _resolve_llamacpp_runtime, _unregistered_engine_prefix,
    )

    target = rp._effective_model(rp._get_model_config(), model)
    if split_model_id(target)[0] == BUILTIN and _unregistered_engine_prefix(target) is None:
        return None
    try:
        runtime = _resolve_llamacpp_runtime(alias, api_key, target_model=target)
    except LocalRuntimeUnavailableError as exc:
        logger.warning("auxiliary %s model %s is unavailable: %s", alias, target, exc)
        return "", api_key
    return runtime["base_url"], runtime["api_key"]
