"""The output reservation the built-in compressor subtracts from the window, for the route an agent runs on.

The compaction trigger is ``threshold x (window - reserved output)``, so the reservation must be the output
cap the next request on the CURRENT route really carries, adapter defaults included. ``route_output_reservation``
is the one decision of that cap, built from the request builders' own steps; the agent build and every in-place
route change (``/model``, fallback, primary restore) read it, the latter through
``refresh_compressor_output_reservation`` right before ``update_model()``, which keeps a reservation it is not
given. ``switched_route_output_reservation`` answers the same question for the route a ``/model`` switch would
install, so the switch warning previews the trigger the switch really leaves. Standard library only at module
level; everything else is read at call time.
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


def switched_route_output_reservation(agent: Any, *, model: str, provider: str, base_url: str = "",
                                      api_mode: str = "") -> int | None:
    """``route_output_reservation`` for the route ``switch_model`` would put *agent* on, without switching:
    what ``/model``'s compaction warning must preview. The view carries the switch's own normalised
    ``(api_mode, base_url)`` and keeps every other field (``max_tokens``, ``request_overrides``) as the
    switch leaves it when it refreshes the reservation. *agent* is never written: the view is a shallow copy
    whose provider-hook failure set is its own, so a failing hook on the incoming route stays out of it."""
    import copy

    from agent.agent_runtime_helpers import resolve_switch_destination

    old_norm, new_norm = (agent.provider or "").strip().lower(), (provider or "").strip().lower()
    api_mode, base_url, _ = resolve_switch_destination(agent, model, provider, base_url, api_mode, {}, old_norm, new_norm)
    if not base_url and old_norm != new_norm:
        raise ValueError(f"no base_url resolved for provider {provider!r}")  # switch_model refuses this target too
    view = copy.copy(agent)
    view._provider_hook_failures = set(vars(agent).get("_provider_hook_failures") or ())
    view.model, view.provider, view.api_mode = model, provider, api_mode
    if base_url:
        view.base_url = base_url
    return route_output_reservation(view)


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
    from agent.reasoning_carriers import resolve_agent_provider_profile
    from agent.request_compat import request_compat_inputs, resolve_request_compat
    from agent.transports.chat_completions import sent_output_cap

    # Same route-aware profile the dispatch path resolves, so a named-custom
    # route's dedicated profile (not the generic billing class) sizes the cap.
    profile = resolve_agent_provider_profile(agent)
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
