"""Per-iteration API request assembly for the conversation turn loop: build ``api_messages``
from the transcript, inject prefills, run the context-engine selection
hook and the send-time sanitizers, canonicalize for bit-perfect cache prefixes, build the
request-local prompt-cache plan LAST (after every transcript mutation), prepare the
persistent-MoA request, then measure request pressure. Nothing here imports
``agent.conversation_loop`` at module level (cycle) — loop-internal helpers resolve lazily
so ``patch("agent.conversation_loop.X")`` sites keep intercepting.
"""

from __future__ import annotations

from dataclasses import dataclass, fields
import logging
from typing import Any, Callable, Optional

from agent.memory_context import TurnRecall

from agent.anthropic_thinking_replay import apply_rejected_thinking_suppression
from agent.codex_headers import replays_arguments_as_written
from agent.compaction.media import apply_cached_image_shrinks, evict_stale_outbound_tool_images
from agent.delegation_context import is_delegated_child_context
from agent.image_eviction_policy import outbound_retired_image_ids
from agent.image_replay import shorten_attachment_notes
from agent.message_sanitization import _sanitize_messages_surrogates
from agent.message_metadata import RECALL_SPANS
from agent.compaction.context_accounting import anchored_context_tokens
from agent.prompt_caching import build_prompt_cache_plan, effective_cache_ttl
from agent.turn_context import build_api_messages
from agent.turn_empty_response import add_empty_response_retry_hint
from agent.turn_surface_tools import request_tools

logger = logging.getLogger("agent.conversation_loop")


@dataclass
class AssembledRequest:
    """Always ``action == "fallthrough"``; the fields are the iteration locals the assembly
    produces (``api_messages``/``tools_for_api`` are the decorated request copies — the
    canonical ``messages``/``agent.tools`` stay undecorated)."""

    action: str
    api_messages: Any
    tools_for_api: Any
    _moa_prepared_request: Any
    pending_moa_prepared_request: Any
    approx_tokens: Any
    request_pressure_tokens: Any
    total_chars: Any


def _prepare_moa_request(agent: Any, api_messages: Any, pending_moa_prepared_request: Any) -> tuple:
    """Persistent-MoA request: rebase the pending prepared request onto the new messages
    when the client supports it, else prepare a fresh one. Returns
    ``(prepared_request, api_messages, pending_moa_prepared_request)``."""
    _moa_completions = getattr(getattr(agent.client, "chat", None), "completions", None)
    prepared: Any = None
    if pending_moa_prepared_request is not None:
        _rebase = getattr(_moa_completions, "rebase_prepared_request", None)
        if callable(_rebase):
            prepared = _rebase(pending_moa_prepared_request, api_messages)
        pending_moa_prepared_request = None
    if prepared is None:
        _prepare = getattr(_moa_completions, "prepare", None)
        if callable(_prepare):
            prepared = _prepare(api_messages)
    if prepared is not None:
        api_messages = prepared["messages"]
    return prepared, api_messages, pending_moa_prepared_request



def plan_request_cache(agent: Any, api_messages: Any, tools: Any) -> Any:
    """The request-local cache sections (``PromptCachePlan``) for *agent*'s destination."""
    from agent.prompt_caching import envelope_tool_part_cache_markers_supported

    static_system_prefix = getattr(agent, "_cached_system_prompt_static", None)
    return build_prompt_cache_plan(
        api_messages,
        tools,
        # Clamp per-destination: a configured 1h regresses to 5m on
        # Qwen/Alibaba routes, whose context cache is 5m-only.
        cache_ttl=effective_cache_ttl(
            agent._cache_ttl, provider=agent.provider, model=agent.model,
            base_url=getattr(agent, "base_url", "") or "", auto=getattr(agent, "_cache_ttl_auto", False),
        ),
        native_anthropic=agent._use_native_cache_layout,
        static_system_prefix=static_system_prefix if isinstance(static_system_prefix, str) else None,
        session_system_prompt=agent._cached_system_prompt,
        direct_native_tool_cache=agent._direct_native_anthropic_tool_cache_capability(),
        # LiteLLM-style envelope routes forward part-level markers into
        # tool_result.content[] → non-retryable 400.
        tool_part_markers=envelope_tool_part_cache_markers_supported(
            getattr(agent, "provider", ""), getattr(agent, "base_url", "")
        ),
    )

@dataclass(frozen=True, slots=True)
class WireProjectionPolicy:
    """The route facts :func:`project_wire_messages`' closing passes read, derived ONCE per
    projection instead of re-read from the live agent by each pass. Every field is a real
    ``bool`` (``1``/``0``/``None`` are rejected), so a policy can never be truthy junk.

    ``cross_protocol``: off the Codex Responses wire, so Codex replay state and the Codex-only
    continuation nudge are dropped. ``as_written``: tool-call arguments go back byte for byte
    (official Codex route). ``mark_delegated_brief``: a delegated child on the Responses wire
    marks its real brief apart from user-role prefills. The last three are fixed ``True``/``False``
    in production and exist so each closing pass is an explicit, testable fact."""

    cross_protocol: bool
    as_written: bool
    mark_delegated_brief: bool
    keep_tool_images: bool = False
    strip_whitespace: bool = True
    shorten_attachment_notes: bool = True

    def __post_init__(self) -> None:
        for field in fields(self):
            value = getattr(self, field.name)
            if type(value) is not bool:
                raise TypeError(f"WireProjectionPolicy.{field.name} must be a bool, got {type(value).__name__}")
        # Both are Responses-wire facts: replaying Codex bytes onto another protocol is incoherent.
        if self.cross_protocol and (self.as_written or self.mark_delegated_brief):
            raise ValueError("as_written / mark_delegated_brief require the Codex Responses wire (cross_protocol=False)")

    @classmethod
    def for_agent(cls, agent: Any) -> WireProjectionPolicy:
        """The production policy for *agent*'s active route (no user-facing modes)."""
        responses_wire = agent.api_mode == "codex_responses"
        return cls(
            cross_protocol=not responses_wire,
            as_written=replays_arguments_as_written(agent),
            mark_delegated_brief=responses_wire and is_delegated_child_context(),
        )


def project_wire_messages(
    agent: Any, messages: Any, *, current_turn_user_idx: Any, ext_prefetch_cache: Any,
    plugin_user_context: Any, active_system_prompt: Any, recall_state: Optional[TurnRecall] = None,
    select: Optional[Callable[[list], list]] = None, policy: Optional[WireProjectionPolicy] = None,
) -> tuple[list, str]:
    """The one wire projection of history for a request: :func:`build_api_messages`, the
    prefills, an optional request-only ``select`` hook, then the closing send-time passes.
    The loop (``select`` = context-engine selection) and the iteration-limit summary both
    build here, so the summary's prefix is the loop's byte for byte (a diverging early row
    defeats prefix caching and replayed signed thinking). Returns ``(rows, effective_system)``.
    ``policy`` (default :meth:`WireProjectionPolicy.for_agent`, derived once here) is the only
    source of the closing passes' route flags.
    ORDER IS LOAD-BEARING: the closing passes run after the last replacement hook."""
    from agent.conversation_loop import _CODEX_INCOMPLETE_NUDGE, _canonicalize_api_tool_calls, _clone_message_for_send

    if policy is None:
        policy = WireProjectionPolicy.for_agent(agent)
    elif not isinstance(policy, WireProjectionPolicy):
        raise TypeError(f"policy must be a WireProjectionPolicy, got {type(policy).__name__}")

    api_messages, effective_system = build_api_messages(
        agent, messages, current_turn_user_idx=current_turn_user_idx,
        ext_prefetch_cache=ext_prefetch_cache, plugin_user_context=plugin_user_context,
        active_system_prompt=active_system_prompt, recall_state=recall_state,
    )

    # Ephemeral prefill messages go right after the system prompt, API-call-time only.
    if agent.prefill_messages:
        # Responses replay must distinguish the real brief from user-role examples.
        if policy.mark_delegated_brief:
            for row in api_messages:
                if row.get("role") == "user":
                    row["_delegated_brief"] = True
                    break
        sys_offset = 1 if (api_messages and api_messages[0].get("role") == "system") else 0
        for idx, pfm in enumerate(agent.prefill_messages):
            # Structural clone: the in-place sanitizers below must not write
            # through into agent.prefill_messages' nested containers.
            api_messages.insert(sys_offset + idx, _clone_message_for_send(pfm))
            api_messages[sys_offset + idx].pop(RECALL_SPANS, None)  # request-only marks come from this request, never config

    if select is not None:
        api_messages = select(api_messages)

    # Opt-in attribution prefix (agent/attribution_render.py): the request copy is stripped
    # of persistence-only fields, so render the stored display_metadata as a compact
    # per-row prefix here. Request-only; stored content stays clean. Fails open.
    try:
        from hermes_cli.config import load_config as _load_attribution_cfg
        from agent.attribution_render import apply_attribution_prefixes, attribution_settings

        _attribution_on, _attribution_fields = attribution_settings(_load_attribution_cfg())
        if _attribution_on:
            _attribution_prefixed = apply_attribution_prefixes(
                api_messages, messages, fields=_attribution_fields
            )
            if _attribution_prefixed:
                api_messages = _attribution_prefixed
    except Exception:
        logger.debug("attribution prefix render skipped", exc_info=True)

    # A selection hook may replace the request with a fresh clone of canonical history.
    # Re-apply durable rejection suppression and cached image shrinks after that final replacement hook.
    apply_rejected_thinking_suppression(agent, api_messages)
    apply_cached_image_shrinks(agent, api_messages)

    # Runs unconditionally (not gated on context_compressor) so orphaned tool
    # results from session loading, manual edits or compaction are always caught.
    api_messages = agent._sanitize_api_messages(api_messages)
    # Send-path vision eviction (#89296): compression only strips stale screenshots
    # when prune fires, and the Anthropic adapter's keep-window never sees
    # OpenAI-style tool-result image_url parts. The per-call clone is rewritten in
    # place; persisted history is untouched.
    if not policy.keep_tool_images:
        evict_stale_outbound_tool_images(api_messages, outbound_retired_image_ids(agent))

    # One-time repeated-heal notice goes out via the status/warning callback, NEVER
    # appended to messages: the cached prompt prefix stays byte-identical.
    try:
        from agent.agent_runtime_helpers import consume_pending_sanitizer_heal_notice

        _heal_notice = consume_pending_sanitizer_heal_notice()
        if _heal_notice:
            agent._emit_warning(_heal_notice)
    except Exception:
        logger.debug("sanitizer heal notice delivery failed", exc_info=True)

    # Pair each turn's own hints and media before merging destroys its part boundaries.
    if policy.shorten_attachment_notes:
        shorten_attachment_notes(api_messages)

    # Drop thinking-only assistant turns + merge adjacent users, API copy only:
    # Anthropic-style backends 400 on a trailing `thinking` block; history keeps it.
    # Off the Codex wire (e.g. after a reasoning-only stall fell over to a Chat Completions
    # provider, #67321) the synthetic continuation nudge is Codex-only control text: drop it
    # alongside the opaque replay state.
    api_messages = agent._drop_thinking_only_and_merge_users(
        api_messages, drop_codex_reasoning_items=policy.cross_protocol,
        drop_nudge_marker=_CODEX_INCOMPLETE_NUDGE if policy.cross_protocol else None,
    )

    # Normalize whitespace and tool-call JSON for bit-perfect prefixes across turns
    # (KV-cache reuse on local servers, better cloud cache hits); API copy only.
    if policy.strip_whitespace:
        for am in api_messages:
            if isinstance(am.get("content"), str):
                am["content"] = am["content"].strip()
    _canonicalize_api_tool_calls(api_messages, as_written=policy.as_written)

    # Strip lone surrogates (U+D800-U+DFFF) that some Ollama-served models emit;
    # they crash json.dumps() inside the OpenAI SDK and trigger the 3-retry cycle.
    _sanitize_messages_surrogates(api_messages)
    return api_messages, effective_system


def assemble_api_request(
    agent: Any, *, messages: Any, current_turn_user_idx: Any, _ext_prefetch_cache: Any,
    _plugin_user_context: Any, active_system_prompt: Any,
    pending_moa_prepared_request: Any, request_logger: Any, _turn_recall: Optional[TurnRecall] = None,
) -> AssembledRequest:
    """Assemble the request in the original order. ORDER IS LOAD-BEARING: cache breakpoints
    are injected only after whitespace normalization, the orphan sweep, thinking-only drop /
    user merge and surrogate stripping, so the same row's bytes never vary across turns."""
    from agent.conversation_loop import (
        _apply_context_engine_selection, _midturn_request_pressure_tokens, _pressure_with_real_floor,
    )
    from agent.model_metadata import (
        estimate_messages_tokens_rough,
        estimate_native_anthropic_messages_tokens_rough,
        estimate_tokens_rough,
    )

    # Per-turn context selection hook: an engine may select/replace context for THIS
    # call only — request-only, fail-open, and independent of should_compress().
    _sel_incoming = (
        messages[current_turn_user_idx] if 0 <= current_turn_user_idx < len(messages) else None
    )
    api_messages, effective_system = project_wire_messages(
        agent, messages, current_turn_user_idx=current_turn_user_idx,
        ext_prefetch_cache=_ext_prefetch_cache, plugin_user_context=_plugin_user_context,
        active_system_prompt=active_system_prompt, recall_state=_turn_recall,
        select=lambda rows: _apply_context_engine_selection(agent, rows, messages, _sel_incoming, logger=request_logger),
    )

    _empty_retry_suffix = add_empty_response_retry_hint(agent, api_messages)

    # No send-time pad loop here: ``repair_empty_non_final_messages`` (inside
    # ``_sanitize_api_messages``) is the single owner of empty-turn repair.

    # Build the request-local cache sections LAST, after every transcript mutation;
    # the canonical tool registry stays undecorated. Marked ``content`` becomes text
    # blocks the whitespace pass skips, so the same row's bytes vary across turns.
    tools_for_api = request_tools(agent, agent.tools)
    if agent._use_prompt_caching and agent.provider != "moa":
        _initial_cache_plan = plan_request_cache(agent, api_messages, tools_for_api)
        api_messages = _initial_cache_plan.messages
        tools_for_api = _initial_cache_plan.tools

    # Prepare the persistent-MoA request before measuring compression pressure: the
    # ephemeral advisor output is absent from ``messages``; ``create()`` reuses the
    # prepared request instead of running the advisors again.
    _moa_prepared_request = None
    if agent.provider == "moa":
        # Advisors fan out inside prepare: the request-only replay price leaves the copies first.
        from agent.message_metadata import drop_request_reasoning_tokens

        drop_request_reasoning_tokens(api_messages)
        _moa_prepared_request, api_messages, pending_moa_prepared_request = _prepare_moa_request(
            agent, api_messages, pending_moa_prepared_request
        )

    # One image-stripped estimate feeds both figures; tools counted separately (50+
    # tools ≈ 20-30K tokens); total_chars is a rough proxy for logs/hooks only.
    # Charge stale thinking only when the active route replays it.
    from agent.turn_context import _agent_stale_thinking_on_wire

    if _agent_stale_thinking_on_wire(agent):
        if getattr(agent, "api_mode", "") == "anthropic_messages":
            from agent.anthropic_thinking_policy import native_anthropic_preserves_prior_thinking

            if native_anthropic_preserves_prior_thinking(
                getattr(agent, "base_url", ""), getattr(agent, "model", "")
            ):
                approx_tokens = estimate_native_anthropic_messages_tokens_rough(api_messages)
            else:
                approx_tokens = estimate_messages_tokens_rough(api_messages)
        else:
            approx_tokens = estimate_messages_tokens_rough(api_messages)
    else:
        approx_tokens = estimate_messages_tokens_rough(api_messages, charge_stale_thinking=False)
    # Route-aware: native Responses compaction prunes the wire payload, so the raw
    # history figure overstates it and fires needless local compression.
    # Route-aware pressure: when the upcoming request is eligible for native Responses compaction the
    # transport will checkpoint-prune the payload before sending — the generic durable-history figure
    # overstates the wire by orders of magnitude on a compacted session and fires a 600s local compression
    # the main request never needed (#96995, mirroring the turn-prologue preflight #96644/#96155).
    request_pressure_tokens = _midturn_request_pressure_tokens(
        agent, api_messages, effective_system or "", approx_tokens
    )
    # Usage-anchored override: real prompt_tokens (incl. system + tool schemas) +
    # delta estimate replaces the whole-history heuristic when the anchor is fresh.
    _anchored_pressure = anchored_context_tokens(messages, getattr(agent, "_usage_anchor", None))
    agent._request_pressure_anchored = _anchored_pressure is not None
    if _anchored_pressure is not None:
        request_pressure_tokens = _anchored_pressure + estimate_tokens_rough(_empty_retry_suffix)
    else:
        # Rough fallback only: floor at the provider's last REAL prompt size (an anchored
        # figure is provider-exact and is never floored — on MoA turns that would re-add
        # the fan-out tokens the anchor excludes).
        request_pressure_tokens = _pressure_with_real_floor(
            agent.context_compressor, request_pressure_tokens
        )
    # Measured: the request-only replay price must not reach a provider.
    from agent.message_metadata import drop_request_reasoning_tokens

    drop_request_reasoning_tokens(api_messages)
    return AssembledRequest(
        "fallthrough", api_messages, tools_for_api, _moa_prepared_request,
        pending_moa_prepared_request, approx_tokens, request_pressure_tokens, approx_tokens * 4,
    )
