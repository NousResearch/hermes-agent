"""Config- and engine-declared context windows (sibling of ``model_metadata``).

Both read local state only (config, a plugin engine's own listing) and never touch the network, so
``get_model_context_length`` tries them before any cache or probe.
"""

from __future__ import annotations

import contextlib
import logging
from typing import Optional

from agent.local_engine_registry import BUILTIN as _BUILTIN_ENGINE, get_engine, split_model_id

logger = logging.getLogger(__name__)


def _engine_declared_context_length(model: str) -> Optional[int]:
    """Window a plugin local engine declares for ``<engine>:<model>``; None for llama.cpp, unknown
    engines, or when the engine cannot say (the caller then behaves as before)."""
    engine_name, model_id = split_model_id(model)
    engine = get_engine(engine_name) if engine_name != _BUILTIN_ENGINE else None
    if engine is None:
        return None
    try:
        from agent.local_engine_call import QUICK_CALL_TIMEOUT_S, call_engine

        models = call_engine(engine, "list_models", engine.list_models, QUICK_CALL_TIMEOUT_S)
        declared = next((m.context_length for m in models if m.id == model_id), None)
    except Exception:  # plugin code: a broken engine must not break context resolution
        logger.debug("local engine %r list_models failed during context lookup", engine_name, exc_info=True)
        return None
    return declared if type(declared) is int and declared > 0 else None


def config_or_engine_context_length(model: str, base_url: str, provider: str, custom_providers: list | None) -> Optional[int]:
    """Steps 0b-0d: config-only overrides, then the window a plugin engine declares. 0b: EXPLICIT
    model_overrides only — fill-gap _default entries apply inside lookup_models_dev_context once the
    catalog has missed, so a _default can never preempt custom_providers or live probes. 0c:
    custom_providers. 0d: engine-declared windows beat every cache and probe and are deliberately not
    persisted: the engine is the live source of truth."""
    # This is the supported self-unblock path for models with wrong context in models.dev (#84482) and for
    # custom/local models (#8731).
    if provider and model:
        with contextlib.suppress(Exception):  # fall through to other resolution paths
            from agent.models_dev import _override_context_window
            mo_ctx = _override_context_window(provider, model)
            if mo_ctx is not None and mo_ctx > 0:
                return mo_ctx
    # 0c. custom_providers per-model override — check before any probe. This closes the gap where /model
    # switch and display paths used to fall back to 128K despite the user having a per-model context_length
    # set. See #15779.
    # Not gated on custom_providers: callers that never load the route list pass None and the
    # helper self-resolves it from config (#69807).
    if base_url and model:
        with contextlib.suppress(Exception):  # fall through to probing
            from hermes_cli.config import get_custom_provider_context_length
            cp_ctx = get_custom_provider_context_length(model=model, base_url=base_url, custom_providers=custom_providers)
            if cp_ctx:
                return cp_ctx
    return _engine_declared_context_length(model)
