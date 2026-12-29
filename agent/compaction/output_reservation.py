"""The output reservation the built-in compressor subtracts from the window, for the route an agent runs on.

The compaction trigger is ``threshold x (window - reserved output)``, so the reservation must be the output
cap the next request on the CURRENT route really carries, adapter defaults included. ``route_output_reservation``
is the one decision of that cap, built from the request builders' own steps; the agent build and every in-place
route change (``/model``, fallback, primary restore) read it, the latter through
``refresh_compressor_output_reservation`` right before ``update_model()``, which keeps a reservation it is not
given. Standard library only at module level; everything else is read at call time.
"""

from __future__ import annotations

from contextlib import suppress
from typing import Any


def route_output_reservation(agent: Any) -> int | None:
    """The output cap the next request on *agent*'s route sends; None = no cap, nothing reserved.

    A MoA preset is judged at its aggregator's route (the call that answers). On the chat-completions wire
    the request's cap is the transport's own pick (``max_tokens``, else the profile cap), after
    ``request_overrides`` and ``unsupported_params``; every other wire sends ``max_tokens`` as given. The
    destination adapter's default then fills an absent cap (``destination_output_cap``)."""
    provider, model = agent.provider or "", agent.model or ""
    if provider.strip().lower() == "moa":
        return _moa_aggregator_reservation(model, agent.max_tokens)
    sent = agent.max_tokens
    if agent.api_mode == "chat_completions":
        with suppress(Exception):
            sent = _chat_completions_sent_cap(agent)
    return destination_output_cap(provider, model, str(agent.base_url or ""), agent.api_mode or "", sent)


def destination_output_cap(provider: str, model: str, base_url: str, api_mode: str, sent: int | None) -> int | None:
    """The output cap that reaches the provider for a request carrying *sent* (None = no cap in it): the
    profile's implicit reservation; the Anthropic Messages adapter's model ceiling; Bedrock Converse's Claude
    ceiling; native Gemini's 65,535 default (Gemini reads an omitted cap as a low internal default)."""
    if sent is None:
        with suppress(Exception):
            from providers import get_provider_profile

            profile = get_provider_profile(provider)
            implicit = profile.implicit_max_output_tokens(model=model, base_url=base_url) if profile else None
            if implicit is not None:
                return implicit
    if api_mode == "anthropic_messages":
        from agent.anthropic_adapter import _resolve_anthropic_messages_max_tokens

        return _resolve_anthropic_messages_max_tokens(sent, model)
    if api_mode == "bedrock_converse" and sent is None:
        with suppress(Exception):
            from agent.bedrock_adapter import claude_output_ceiling

            return claude_output_ceiling(model)
    from agent.gemini_urls import is_native_gemini_base_url

    if is_native_gemini_base_url(base_url):
        from agent.gemini_model_family import effective_gemini_max_output_tokens

        return effective_gemini_max_output_tokens(sent, None)
    return sent


def _chat_completions_sent_cap(agent: Any) -> int | None:
    """The cap ``_build_chat_completions_kwargs`` puts on the request: the same profile, compat and overrides
    it reads, through the transport's ``sent_output_cap`` (one-shot truncation-retry caps excluded)."""
    from agent.fast_mode import effective_request_overrides
    from agent.request_compat import request_compat_inputs, resolve_request_compat
    from agent.transports.chat_completions import sent_output_cap
    from providers import get_provider_profile

    profile = get_provider_profile(agent.provider)
    compat = resolve_request_compat(**request_compat_inputs(agent, profile=profile))
    params = {"max_tokens": agent.max_tokens, "max_tokens_param_fn": agent._max_tokens_param,
              "request_overrides": effective_request_overrides(agent)}
    return sent_output_cap(agent.model, params, compat, profile.get_max_tokens(agent.model) if profile else None)


def _moa_aggregator_reservation(preset: str, max_tokens: int | None) -> int | None:
    """The aggregator call (``call_llm`` with the agent's ``max_tokens``, no profile cap) at its real route."""
    with suppress(Exception):
        from agent.moa_loop import aggregator_runtime

        rt = aggregator_runtime(preset)
        return destination_output_cap(str(rt.get("provider") or ""), str(rt.get("model") or ""),
                                      str(rt.get("base_url") or ""), str(rt.get("api_mode") or ""), max_tokens)
    return None


def refresh_compressor_output_reservation(agent: Any) -> None:
    """Point the built-in compressor's reservation at the route *agent* now runs on (called right before a
    route change's ``update_model()``, so the previous route's cap does not outlive it, #126458). A plugin
    engine owns its own policy and is left alone."""
    from agent.compaction.context_compressor import ContextCompressor

    compressor = agent.context_compressor
    if isinstance(compressor, ContextCompressor):
        compressor.set_output_reservation(route_output_reservation(agent))
