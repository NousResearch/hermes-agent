"""The output reservation the built-in compressor subtracts from the window, for the route an agent runs on.

The compaction trigger is ``threshold x (window - reserved output)``, so the reservation must be the output
cap the wire sends on the CURRENT route. ``route_output_reservation`` is the one decision of that cap; the
agent build and every in-place route change (``/model``, fallback, primary restore) read it, the latter
through ``refresh_compressor_output_reservation`` right before ``update_model()``, which keeps a reservation
it is not given. Standard library only at module level; everything else is read at call time.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any


def route_output_reservation(agent: Any) -> int | None:
    """``agent.max_tokens``; else the provider's implicit output reservation; else, on the chat-completions
    wire, the profile's ``get_max_tokens`` cap (the transport sends it when ``max_tokens`` is unset); else
    native Gemini's 65,535 (reserving 0 let the provider 400 before compaction fired); else none."""
    if agent.max_tokens is not None:
        return agent.max_tokens
    with suppress(Exception):
        from providers import get_provider_profile

        profile = get_provider_profile(agent.provider or "")
        if profile is not None:
            reserved = profile.implicit_max_output_tokens(model=agent.model, base_url=str(agent.base_url or ""))
            if reserved is not None:
                return reserved
            if agent.api_mode == "chat_completions" and (cap := profile.get_max_tokens(agent.model)):
                return cap
    from agent.gemini_model_family import GEMINI_DEFAULT_MAX_OUTPUT_TOKENS
    from agent.gemini_urls import is_native_gemini_base_url

    return GEMINI_DEFAULT_MAX_OUTPUT_TOKENS if is_native_gemini_base_url(agent.base_url) else None


def refresh_compressor_output_reservation(agent: Any) -> None:
    """Point the built-in compressor's reservation at the route *agent* now runs on (called right before a
    route change's ``update_model()``, so the previous route's cap does not outlive it, #126458). A plugin
    engine owns its own policy and is left alone."""
    from agent.compaction.context_compressor import ContextCompressor

    compressor = agent.context_compressor
    if isinstance(compressor, ContextCompressor):
        compressor.set_output_reservation(route_output_reservation(agent))
