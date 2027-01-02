"""Warn when an in-session model switch will trigger preflight compression on the next turn."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, List, Optional

from agent.model_metadata import MINIMUM_CONTEXT_LENGTH
from hermes_cli.model_switch import ModelSwitchResult, resolve_display_context_length
from hermes_cli.runtime_provider_missing_key import switch_probe_key

if TYPE_CHECKING:
    from agent.compaction.context_compressor import ContextCompressor

logger = logging.getLogger(__name__)


def _append_warning(result: ModelSwitchResult, text: str) -> None:
    if result.warning_message:
        result.warning_message = f"{result.warning_message} | {text}"
    else:
        result.warning_message = text


def _threshold_tokens(
    compressor: Any, model: str, context_length: int, provider: str = "", *,
    incoming_reservation: Callable[[], int | None],
) -> int:
    """The trigger the engine WILL use after the switch, as the hypothetical route plan for the new window.

    The built-in compressor previews its own trigger (cap, model_thresholds and small-window floor
    included) against ``incoming_reservation()``, the output cap the INCOMING route's requests carry (a
    switch replaces the reservation before it re-derives the trigger), so the warning quotes the number it
    installs. Any other engine (a plugin, the CLI's gateway view) keeps its own ratio, floored at the minimum
    context, and never asks for a reservation: it has no output budget here to read or fall back to. Either
    way the plan resolver caps the trigger to the new window."""
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.host_views import engine_threshold_percent
    from agent.compaction.route_plan import hypothetical_route_plan

    percent = engine_threshold_percent(compressor) or 0.5
    reservation = None
    if isinstance(compressor, ContextCompressor):
        reservation = incoming_reservation()
        previewed = int(compressor.preview_threshold_tokens(model, context_length, provider, reservation))
    else:
        previewed = max(int(context_length * percent), MINIMUM_CONTEXT_LENGTH)
    return hypothetical_route_plan(context_window=context_length, threshold_percent=percent,
                                   threshold_tokens=previewed, output_reservation=reservation).threshold_tokens


def _incoming_output_reservation(agent: Any, result: ModelSwitchResult, compressor: ContextCompressor) -> int | None:
    """The output cap the switched-to route reserves, decided by ``switched_route_output_reservation`` (the
    owner ``switch_model`` itself refreshes the reservation through). A host object that cannot describe
    its route keeps the built-in compressor's current reservation: the best estimate a warning has left."""
    from agent.compaction.output_reservation import switched_route_output_reservation

    try:
        return switched_route_output_reservation(
            agent, model=result.new_model, provider=result.target_provider, base_url=result.base_url or "",
            api_mode=result.api_mode or "")
    except Exception:
        logger.debug("switch preview: incoming output reservation unavailable; keeping the current one", exc_info=True)
        return compressor.max_tokens


def _estimate_tokens(agent: Any, messages: Optional[list[dict]]) -> Optional[int]:
    from agent.compaction.host_views import agent_engine
    from agent.compaction.route_plan import engine_policy
    from agent.compaction.ui.display import context_snapshot

    cc = agent_engine(agent)
    if cc is None:
        return None

    if messages is not None:
        policy = engine_policy(cc)
        protect = policy.protect_first_n + policy.protect_last_n + 1
        if len(messages) <= protect:
            return None
        try:
            from agent.model_metadata import estimate_request_tokens_rough

            system_prompt = getattr(agent, "_cached_system_prompt", None) or ""
            tools = getattr(agent, "tools", None)
            return int(
                estimate_request_tokens_rough(
                    messages, system_prompt=system_prompt, tools=tools or None))
        except Exception:
            pass

    # session_prompt_tokens is a lifetime sum, not occupancy (#126343): never a fallback here. The snapshot
    # carries no figure right after a compaction, when the last reading priced the pre-compaction prompt.
    snapshot = context_snapshot(agent, compressor=cc)
    last = snapshot.prompt_tokens if snapshot is not None else 0
    return last if last > 0 else None


def merge_preflight_compression_warning(
    result: ModelSwitchResult,
    *,
    agent: Any = None,
    messages: Optional[list[dict]] = None,
    custom_providers: list | None = None,
    config_context_length: int | None = None,
    configured_model: str | None = None,
    configured_provider: str | None = None,
    configured_base_url: str | None = None) -> None:
    """If the next user message will likely preflight-compress, append a warning."""
    from agent.compaction.context_compressor import ContextCompressor
    from agent.compaction.host_views import agent_engine, compaction_config_of
    from agent.compaction.ui.display import context_snapshot

    if not result.success or agent is None:
        return
    if not compaction_config_of(agent).compression_enabled:
        return

    cc = agent_engine(agent)
    if cc is None:
        return

    # Fall back to the agent's custom providers: without them the shrink warning used the
    # hardcoded catalog (e.g. "qwen" → 131072) even when the provider declared 1M.
    if custom_providers is None:
        custom_providers = getattr(agent, "_custom_providers", None)

    def _or_agent(value, attr):
        return value if value is not None else getattr(agent, attr, None)

    current = context_snapshot(agent, compressor=cc)
    old_ctx = current.context_window if current is not None else 0
    new_ctx = resolve_display_context_length(
        result.new_model,
        result.target_provider,
        base_url=result.base_url or getattr(agent, "base_url", "") or "",
        api_key=switch_probe_key(result, getattr(agent, "api_key", ""), getattr(agent, "base_url", "")),
        model_info=result.model_info,
        custom_providers=custom_providers,
        config_context_length=config_context_length,
        configured_model=_or_agent(configured_model, "model"),
        configured_provider=_or_agent(configured_provider, "provider"),
        configured_base_url=_or_agent(configured_base_url, "base_url"))
    if not new_ctx:
        return

    estimate = _estimate_tokens(agent, messages)
    if estimate is None:
        return

    new_threshold = _threshold_tokens(cc, result.new_model, new_ctx, result.target_provider,
                                      incoming_reservation=lambda: _incoming_output_reservation(agent, result, cc))
    if estimate < new_threshold:
        return

    # The built-in compressor stops compacting after two ineffective passes: no preflight compression follows.
    if isinstance(cc, ContextCompressor) and cc._ineffective_compression_count >= 2:
        return

    parts: list[str] = []
    if old_ctx and new_ctx < old_ctx:
        parts.append(f"Context window shrinks ({old_ctx:,} → {new_ctx:,}). ")
    parts.append(
        f"Session is ~{estimate:,} tokens; "
        f"{result.new_model} allows {new_ctx:,} "
        f"(auto-compress at ~{new_threshold:,}). "
        f"Your next message will run preflight compression before the model replies.")
    _append_warning(result, "".join(parts))


def enrich_model_switch_warnings_for_gateway(
    result: ModelSwitchResult,
    runner: Any,
    *,
    session_key: str,
    source: Any,
    custom_providers: list | None = None,
    load_gateway_config: Callable[[], dict] | None = None) -> None:
    """Gateway helper: cached agent + the session's stored transcript."""
    lock = getattr(runner, "_agent_cache_lock", None)
    cache = getattr(runner, "_agent_cache", None)
    agent = None
    if lock is not None and cache is not None:
        with lock:
            entry = cache.get(session_key)
            if entry and entry[0] is not None:
                agent = entry[0]
    if agent is None:
        return

    configured: dict = dict.fromkeys(
        ("config_context_length", "configured_model", "configured_provider", "configured_base_url"))
    if load_gateway_config is not None:
        try:
            cfg = load_gateway_config()
            model_cfg = cfg.get("model", {}) if isinstance(cfg, dict) else {}
            if isinstance(model_cfg, dict) and model_cfg.get("context_length") is not None:
                configured.update(
                    config_context_length=int(model_cfg["context_length"]),
                    configured_model=model_cfg.get("default") or model_cfg.get("model"),
                    configured_provider=model_cfg.get("provider"),
                    configured_base_url=model_cfg.get("base_url"))
        except Exception:
            pass

    messages = None
    db = getattr(runner, "_session_db", None)
    store = getattr(runner, "session_store", None)
    if db is not None and store is not None:
        try:
            entry = store.get_or_create_session(source)
            messages = [m.as_openai_message() for m in db.messages.read_conversation(entry.session_id)]
        except Exception:
            pass

    merge_preflight_compression_warning(
        result, agent=agent, messages=messages, custom_providers=custom_providers, **configured)
