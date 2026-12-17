"""Per-response usage accounting for the conversation turn loop.

After every successful model API call, ``record_response_usage`` folds ``response.usage``
into: the context compressor (``update_from_response`` + the compression-budget rearm
latch), the usage anchor for display/compression math, per-session token/cost counters,
the state.db token-delta queue, and the observability log line. MoA sessions additionally
fold advisor fan-out usage into the reported counts and price the aggregator at its REAL
model/provider. Logger name stays ``agent.conversation_loop`` for caplog parity.
"""

from __future__ import annotations

import functools
import logging
import threading
from contextlib import suppress
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Protocol, runtime_checkable

from agent.image_token_cost import calibrate_from_usage
from agent.stream_diag import api_timing_field
from agent.usage_anchor import capture_usage_anchor, set_usage_anchor
from agent.usage_pricing import estimate_usage_cost, normalize_usage, with_served_service_tier
from agent.where_ran import advisor_sources, note_model_call, receipt_session_id, served_aggregator_route, take_dispatch_route

logger = logging.getLogger("agent.conversation_loop")


def add_session_usage(agent: Any, usage: Any, *, prompt_tokens: int, completion_tokens: int,
                      total_tokens: int) -> None:
    """Fold one reply's tokens into the agent's running session totals (the caller holds
    ``session_totals_lock``): a conversation response and a cache keep-alive alike."""
    agent.session_prompt_tokens += prompt_tokens
    agent.session_completion_tokens += completion_tokens
    agent.session_total_tokens += total_tokens
    agent.session_input_tokens += usage.input_tokens
    agent.session_output_tokens += usage.output_tokens
    agent.session_cache_read_tokens += usage.cache_read_tokens
    agent.session_cache_write_tokens += usage.cache_write_tokens
    agent.session_reasoning_tokens += usage.reasoning_tokens


def agent_session_source(agent: Any) -> str:
    """The surface the agent's own row create would stamp (``_ensure_db_session``), so an
    accounting guard that wins the row-creation race never mints an anonymous session."""
    from agent.session_source import session_source_for
    return session_source_for(getattr(agent, "platform", None))


def cache_clock_column(event: Any) -> dict[str, str]:
    """``prompt_cache_clock`` kwarg for the token batch: only when this response moved the clock."""
    if event is None:
        return {}
    from agent.prompt_cache_clock import event_to_json
    return {"prompt_cache_clock": event_to_json(event)}


def queue_usage(agent: Any, session_id: Any = None, source: Optional[str] = None, **counts: Any) -> None:
    """Enqueue one API call's accounting (``queue_token_counts`` keywords) on the agent's store: through its
    storage interface handle when it has one, else on its own store (a worker's ``RuntimeSessionStore``).
    *session_id* / *source* default to the agent's current session and surface (a cache keep-alive passes
    the ones it captured when it was scheduled)."""
    from agent.agent_init_session import agent_interface
    session_id = agent.session_id if session_id is None else session_id
    source = agent_session_source(agent) if source is None else source
    store = agent_interface(agent)
    if store is None:
        agent._session_db.queue_token_counts(session_id, source=source, **counts)
        return
    from persistence.conversation.usage import BillingRoute, TokenCounts, UsageDelta
    tokens = TokenCounts(**{key: counts.pop(key, 0) for key in (
        "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "reasoning_tokens")})
    route = {key: counts.pop(key, None) for key in ("model", "billing_provider", "billing_base_url", "billing_mode")}
    delta = UsageDelta(tokens=tokens, route=BillingRoute(**route) if route["model"] else None, source=source, **counts)
    store.usage.queue_usage(session_id, delta)


@dataclass
class ResponseUsageOutcome:
    """``compression_attempts`` is the (possibly rearmed-to-zero) budget counter;
    ``rearmed`` tells the loop to also clear its preflight-block latch."""

    compression_attempts: int
    rearmed: bool = False


def note_response_reasoning_tokens(agent: Any, response: Any) -> None:
    """Record *response*'s own reported reasoning count; ``_build_assistant_message`` stamps it on
    every row the response becomes (the replay price of its encrypted reasoning, replayed_reasoning.py).
    Set once per response, before any row is built, so a row never carries an earlier response's count.
    ``response.usage`` is the aggregator's own usage: MoA advisors' thinking never replays."""
    usage = getattr(response, "usage", None)
    agent._last_response_reasoning_tokens = (
        normalize_usage(usage, provider=agent.provider, api_mode=agent.api_mode).reasoning_tokens if usage else 0
    )


def _loop_mod():
    """Lazy ``agent.conversation_loop`` import (avoids an import cycle)."""
    import agent.conversation_loop as _cl

    return _cl


@runtime_checkable
class _ReferenceUsageSource(Protocol):
    def drain_reference_usage(self, late_settler: Any = None) -> dict[Any, tuple[Any, Any]]: ...


def _usage_client(agent: Any) -> Any:
    return getattr(agent, "client", None)


def _usage_task(agent: Any) -> str:
    return getattr(agent, "_turn_route_task", "") or ""


def _fold_moa_usage(agent, canonical_usage):
    """MoA: fold advisor fan-out usage into REPORTED token counts (only aggregator usage is
    returned, so advisor spend would be invisible) and flush the full-turn trace when
    ``moa.save_traces`` is on. Returns ``(client, canonical_usage, advisor_cost)``."""
    _moa_ref_cost = None
    _moa_client = _usage_client(agent)
    if _moa_client is not None and hasattr(_moa_client, "consume_reference_usage"):
        try:
            _ref_usage, _moa_ref_cost = _moa_client.consume_reference_usage()
            if _ref_usage is not None:
                canonical_usage = canonical_usage + _ref_usage
        except Exception as _moa_acct_exc:  # pragma: no cover - defensive
            logger.debug("MoA reference usage accounting failed: %s", _moa_acct_exc)
    if _moa_client is not None and hasattr(_moa_client, "consume_and_save_trace"):
        try:
            # Streaming path: pass the streamed acting text so the trace is self-contained.
            _agg_streamed_text = getattr(agent, "_current_streamed_assistant_text", "") or ""
            _moa_client.consume_and_save_trace(
                agent.session_id, aggregator_output_fallback=_agg_streamed_text or None
            )
        except Exception as _moa_trace_exc:  # pragma: no cover - defensive
            logger.debug("MoA trace flush failed: %s", _moa_trace_exc)
    return _moa_client, canonical_usage, _moa_ref_cost


class _AdvisorLifetime:
    """Shared by all facades of one agent, including those retired by a route change."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        # Callbacks need the charge lock while a drain waits on the facade. Never share these locks.
        self.drain_lock = threading.Lock()
        self.totals_lock = threading.Lock()
        self.closed = False

    def charge(self, agent: Any, route: tuple, pending: dict) -> None:
        with self.lock:
            if self.closed:
                _drop_late_reference_spend(pending)
            else:
                charge_moa_reference_spend(agent, pending, route=route)


_lifetime_init = threading.Lock()


def _advisor_lifetime(agent: Any) -> _AdvisorLifetime:
    with _lifetime_init:
        try:
            lifetime = agent._advisor_lifetime
        except AttributeError:
            lifetime = None
        if not isinstance(lifetime, _AdvisorLifetime):
            lifetime = agent._advisor_lifetime = _AdvisorLifetime()
        return lifetime


def settle_moa_reference_spend(agent: Any, *, closing: bool = False) -> None:
    """Turn exit: charge MoA advisor spend no acting-model response carried (the aggregator failed,
    was interrupted, or returned no usage) to the session each fan-out ran for, and hand the facade
    a settler for advisors still billing: one finishing after this exit, with no later turn on this
    agent, is charged when it lands instead of waiting for a turn that may never come. *closing*
    (agent close, before its store is released): later deposits are dropped, never written to a
    released store. Idempotent: the facade pops what it hands out, so a second call finds nothing."""
    if not closing and not advisor_sources(agent) and not isinstance(_usage_client(agent), _ReferenceUsageSource):
        return
    lifetime = _advisor_lifetime(agent)
    # Cover detachment as well as the pop: close cannot see a retired source once a turn took it.
    with lifetime.drain_lock:
        if not lifetime.closed:
            _drain_advisor_sources(agent, closing, lifetime)


def _drain_advisor_sources(agent: Any, closing: bool, lifetime: _AdvisorLifetime) -> None:
    sources = advisor_sources(agent, take=True)
    client = _usage_client(agent)
    if isinstance(client, _ReferenceUsageSource) and id(client) not in sources:
        sources[id(client)] = (client, (agent.provider, agent.base_url, agent.model, _usage_task(agent)))
    try:
        for source, route in sources.values():
            if isinstance(source, _ReferenceUsageSource):
                _settle_advisor_source(agent, source, route, closing, lifetime)
    finally:
        if closing:
            # Never hold this lock while draining: a facade may wait for a callback.
            # Synchronize only with actual charges, not outstanding model requests.
            with lifetime.lock:
                lifetime.closed = True


def _settle_advisor_source(agent: Any, client: _ReferenceUsageSource, route: tuple, closing: bool,
                           lifetime: _AdvisorLifetime) -> None:
    late_settler = _drop_late_reference_spend if closing else functools.partial(
        lifetime.charge, agent, route)
    try:
        pending = client.drain_reference_usage(late_settler)
    except Exception as exc:  # pragma: no cover - accounting never breaks a turn exit
        logger.debug("MoA pending advisor spend drain failed: %s", exc, exc_info=True)
        return
    lifetime.charge(agent, route, pending)


def _drop_late_reference_spend(pending: dict[Any, tuple[Any, Any]]) -> None:
    logger.debug("MoA: advisor spend landed after its agent closed; not charged: %s", list(pending))


def charge_moa_reference_spend(agent: Any, pending: dict[Any, tuple[Any, Any]], *, route: Any = None) -> None:
    """Charge ``{session_id: (usage, cost)}`` advisor spend: the agent's current session in memory
    and in state.db, an earlier session (a deposit landing after ``/new``) only in state.db. A
    usage-only delta: ``api_call_count=0`` and no receipt entry, since each advisor's call is
    already on its own receipt line. No model call; the flush is bounded."""
    from agent.prompt_cache_lifecycle import session_totals_lock

    provider, base_url, model, task = route or (agent.provider, agent.base_url, agent.model, _usage_task(agent))
    queued = False
    for session_id, (usage, cost) in (pending if isinstance(pending, dict) else {}).items():
        if not usage.total_tokens and cost is None:
            continue
        with session_totals_lock(agent):
            if session_id == agent.session_id:
                add_session_usage(agent, usage, prompt_tokens=usage.prompt_tokens,
                                  completion_tokens=usage.output_tokens, total_tokens=usage.total_tokens)
                if cost is not None:
                    agent.session_estimated_cost_usd += float(cost)
        if session_id is None or not agent._session_db:
            continue
        try:
            if session_id == agent.session_id and not agent._session_db_created:
                agent._ensure_db_session()
            queue_usage(
                agent, session_id=session_id,
                input_tokens=usage.input_tokens, output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens, cache_write_tokens=usage.cache_write_tokens,
                reasoning_tokens=usage.reasoning_tokens, estimated_cost_usd=cost,
                billing_provider=provider, billing_base_url=base_url, model=model,
                api_call_count=0, task=task,
            )
            queued = True
        except Exception as exc:  # silent loss here undercounts analytics
            logger.debug("MoA pending advisor spend persistence failed (session=%s): %s", session_id, exc, exc_info=True)
    if queued:
        from agent.agent_init_session import agent_interface
        with suppress(Exception):
            if (store := agent_interface(agent)) is not None:
                store.usage.flush_usage()
            else:
                agent._session_db.flush_token_counts()


def _with_declared_write_tier(usage: Any, event: Any) -> Any:
    """A route that honours the tier it was sent but reports no split (OpenRouter Claude) bills its
    writes at the requested tier: name it so pricing charges a 1h write at the 1h rate."""
    if event is None:
        return usage
    from agent.prompt_cache_clock import declared_write_tier
    return with_write_tier(usage, declared_write_tier(event))


def with_write_tier(usage: Any, tier: str | None) -> Any:
    """*usage* with its unsplit cache writes named as *tier* when that is ``1h`` (priced at the 1h rate)."""
    if usage.cache_write_by_ttl or not usage.cache_write_tokens or tier != "1h":
        return usage
    from dataclasses import replace
    return replace(usage, cache_write_by_ttl=(("1h", usage.cache_write_tokens),))


def _aggregator_pricing_route(agent: Any, moa_client: Any) -> tuple[Any, Any, Any]:
    """``(model, provider, base_url)`` to price this response at. MoA's agent.model/provider are the virtual
    preset/"moa" with no pricing entry: price at the route the aggregator request was really SERVED on (a
    fallback's, e.g. paid OpenRouter behind a subscription Codex slot), resolved for THIS dispatch only;
    the configured slot when none was. Read before ``take_dispatch_route`` consumes the dispatch."""
    served = served_aggregator_route(agent)
    if served and served.get("model"):
        return (served["model"], served.get("provider") or agent.provider,
                served.get("base_url") or agent.base_url)
    slot = getattr(moa_client, "last_aggregator_slot", None) if moa_client is not None else None
    if slot and slot.get("model"):
        return slot["model"], slot.get("provider") or agent.provider, slot.get("base_url") or agent.base_url
    return agent.model, agent.provider, agent.base_url


def record_response_usage(
    agent: Any, response: Any, *, messages: list[dict[str, Any]], api_call_count: int,
    api_duration: float, compression_attempts: int, max_compression_attempts: int,
) -> ResponseUsageOutcome:
    """Fold ``response.usage`` into compressor, anchors, session counters, state.db
    and the API-call log line (see module docstring). No-usage responses only
    consume a pending compaction verdict. Returns the loop-visible outcome."""
    rearmed = False
    compressor = agent.context_compressor
    # Count every completed provider attempt, including providers that omit usage.
    # Token/cost accounting below stays gated on real usage, but the request itself
    # must remain observable.
    agent.session_api_calls += 1
    if not (hasattr(response, 'usage') and response.usage):
        if getattr(compressor, "awaiting_real_usage_after_compression", False):
            # No usage -> cannot adjudicate the prior compaction; consume the
            # pending verdict so later readings aren't charged to it and
            # preflight deferral isn't latched indefinitely.
            compressor.update_from_response({})
        _note_usage_less = getattr(compressor, "note_usage_less_response", None)
        if callable(_note_usage_less):
            _note_usage_less()
        logger.info(
            "API call #%d: model=%s provider=%s in=? out=? total=? latency=%.1fs usage=unavailable%s",
            agent.session_api_calls, agent.model, agent.provider or "unknown", api_duration,
            api_timing_field(agent),
        )
        _sent_model, _sent_base_url = take_dispatch_route(agent)
        note_model_call(receipt_session_id(agent), kind="planner", model=_sent_model,
                        base_url=_sent_base_url, ok=True)
        return ResponseUsageOutcome(compression_attempts=compression_attempts, rearmed=rearmed)

    canonical_usage = with_served_service_tier(
        normalize_usage(response.usage, provider=agent.provider, api_mode=agent.api_mode), response)
    # Aggregator-only usage kept for pricing: advisor tokens are priced at each advisor's
    # OWN model rate and added as dollars below.
    aggregator_usage = canonical_usage
    _moa_client, canonical_usage, _moa_ref_cost = _fold_moa_usage(agent, canonical_usage)
    prompt_tokens = canonical_usage.prompt_tokens
    completion_tokens = canonical_usage.output_tokens
    total_tokens = canonical_usage.total_tokens
    # Gemini long decode sums every hop's re-sent prefix into prompt_tokens (billing, session totals);
    # the context actually in the window is the first hop's prompt: compaction and the meter read that.
    _initial_prompt = getattr(response.usage, "initial_prompt_tokens", None)
    context_prompt_tokens = _initial_prompt if isinstance(_initial_prompt, int) and _initial_prompt > 0 else None
    # The canonical buckets follow the same split, so engines reading them never see cache_read > prompt.
    _initial_cached = getattr(response.usage, "initial_cached_tokens", 0) if context_prompt_tokens else None
    context_cache_read = _initial_cached if isinstance(_initial_cached, int) else None
    # Canonical token + cache buckets for context engines; legacy keys stay for back-compat.
    usage_dict = {
        "prompt_tokens": context_prompt_tokens or prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": (context_prompt_tokens + completion_tokens) if context_prompt_tokens else total_tokens,
        "input_tokens": (context_prompt_tokens - context_cache_read) if context_cache_read is not None and context_prompt_tokens is not None else canonical_usage.input_tokens,
        "output_tokens": canonical_usage.output_tokens,
        "cache_read_tokens": canonical_usage.cache_read_tokens if context_cache_read is None else context_cache_read,
        "cache_write_tokens": canonical_usage.cache_write_tokens,
        "reasoning_tokens": canonical_usage.reasoning_tokens,
    }
    # Capture the boundary latch before update_from_response() consumes it: only the real
    # prompt count right after a compaction rearms the budget.
    _completed_compaction_pending = bool(
        getattr(compressor, "_verify_compaction_cleared_threshold", False)
    )
    compressor.update_from_response(usage_dict)
    # Usage-anchored accounting: snapshot exact provider usage against the durable
    # transcript (main-loop ONLY; MoA uses pre-fold aggregator usage). The display meter
    # anchors on the turn's FIRST response: later same-turn responses inflate
    # prompt_tokens with replayed thinking. Display-only; compression math uses real usage.
    # The provider just priced this request exactly: if the delta since the previous anchor
    # introduced images, the residual is their real per-image cost (learned before re-anchoring).
    calibrate_from_usage(agent, messages, context_prompt_tokens or aggregator_usage.prompt_tokens)
    _new_anchor = capture_usage_anchor(
        context_prompt_tokens or aggregator_usage.prompt_tokens, aggregator_usage.output_tokens, messages
    )
    if _new_anchor is not None:
        set_usage_anchor(agent, _new_anchor, turn_base=api_call_count == 1)
    _compression_threshold = int(getattr(compressor, "threshold_tokens", 0) or 0)
    if _loop_mod()._should_rearm_compression_budget(
        compression_attempts, completed_compaction_pending=_completed_compaction_pending,
        prompt_tokens=usage_dict["prompt_tokens"], threshold_tokens=_compression_threshold,
    ):
        logger.info(
            "Compression budget rearmed after provider-confirmed "
            "recovery: prompt=%s < threshold=%s (attempts were %s/%s)",
            f"{usage_dict['prompt_tokens']:,}",
            f"{_compression_threshold:,}",
            compression_attempts,
            max_compression_attempts,
        )
        compression_attempts = 0
        # Confirmed recovery also clears the loop's stale insufficient-progress verdict
        # (``_preflight_compression_blocked``), else a later pressure spike grows unchecked.
        rearmed = True

    # Stash canonical usage for on_turn_complete(); keep the latest call's.
    agent._last_turn_usage = dict(usage_dict)
    # The parent's CURRENT prompt size for headroom math (delegate summary budgets): the
    # aggregator's own prompt, never the MoA-folded total (advisor prompts are not in this context).
    agent._last_prompt_size_tokens = int(context_prompt_tokens or aggregator_usage.prompt_tokens or 0)

    # Persist only provider-confirmed context lengths, not probe tiers.
    if getattr(compressor, "_context_probed", False):
        ctx = compressor.context_length
        if getattr(compressor, "_context_probe_persistable", False):
            from agent.model_metadata import save_provider_context_length

            save_provider_context_length(agent.model, agent.base_url, ctx, agent.provider)
            agent._safe_print(f"{agent.log_prefix}💾 Cached context length: {ctx:,} tokens for {agent.model}")
        compressor._context_probed = False
        compressor._context_probe_persistable = False

    from agent.prompt_cache_lifecycle import session_totals_lock

    with session_totals_lock(agent):  # a keep-alive reply landing now adds to these too
        add_session_usage(agent, canonical_usage, prompt_tokens=prompt_tokens,
                          completion_tokens=completion_tokens, total_tokens=total_tokens)
    # Rolling history for status-bar averages (last 10).
    with suppress(Exception):
        hist = getattr(agent, "_api_latency_history", None)
        if hist is not None:
            hist.append(float(api_duration))
        ohist = getattr(agent, "_api_output_history", None)
        if ohist is not None:
            ohist.append(int(canonical_usage.output_tokens or 0))

    _cache_pct = ""
    if canonical_usage.cache_read_tokens and prompt_tokens:
        _cache_pct = f" cache={canonical_usage.cache_read_tokens}/{prompt_tokens} ({100*canonical_usage.cache_read_tokens/prompt_tokens:.0f}%)"
    # write= is the money (cache writes cost 50x a read); id= is what a provider needs to look the
    # request up; upstream= is who actually served it when the route reports that (OpenRouter's
    # `provider`). Diagnosing the 1,393-agent run's cache misses took a DB join and a live probe
    # because none of the three were on this line.
    if canonical_usage.cache_write_tokens:
        _cache_pct += f" write={canonical_usage.cache_write_tokens}"
    _rid = getattr(response, "id", None)
    _ident = f" id={_rid}" if isinstance(_rid, str) and _rid else ""
    _upstream = getattr(response, "provider", None)
    if isinstance(_upstream, str) and _upstream:
        _ident += f" upstream={_upstream}"
    logger.info(
        "API call #%d: model=%s provider=%s in=%d out=%d total=%d latency=%.1fs%s%s%s",
        agent.session_api_calls, agent.model, agent.provider or "unknown",
        prompt_tokens, completion_tokens, total_tokens,
        api_duration, _cache_pct, _ident, api_timing_field(agent),
    )
    # nous.anthropic_wire=auto: the session's wire is decided once, from this first response.
    if agent.session_api_calls == 1 and (agent.provider or "") == "nous":
        with suppress(Exception):
            from agent.nous_wire import maybe_switch_wire_after_first_response
            maybe_switch_wire_after_first_response(agent, response, agent.session_api_calls)

    _agg_cost_model, _agg_cost_provider, _agg_cost_base_url = _aggregator_pricing_route(agent, _moa_client)
    # The receipt names the endpoint the request went to (the MoA aggregator slot's), never a route switched to since.
    _sent_model, _sent_base_url = take_dispatch_route(agent)
    from agent.prompt_cache_clock import record_cache_response, response_upstream
    from agent.prompt_cache_lifecycle.warmer import fold_reply
    # Under the warmer's lock: a keep-alive of this request renews its attempt before, or folds after.
    _cache_event = fold_reply(agent, lambda: record_cache_response(
        agent, aggregator_usage, model=agent.model, provider=agent.provider, base_url=agent.base_url,
        api_mode=agent.api_mode, upstream=response_upstream(response)))
    cost_result = estimate_usage_cost(
        _agg_cost_model, _with_declared_write_tier(aggregator_usage, _cache_event), provider=_agg_cost_provider,
        base_url=_agg_cost_base_url, api_key=getattr(agent, "api_key", ""),
    )
    # Cost delta = aggregator + MoA advisor cost (already priced per-advisor at each
    # advisor's own model rate), so state.db's estimated_cost_usd matches the folded
    # token counts.
    # Only the acting model’s estimate belongs on its receipt line. Session totals include advisors.
    acting_cost = float(cost_result.amount_usd) if cost_result.amount_usd is not None else None
    _cost_delta = acting_cost
    if _moa_ref_cost is not None:
        try:
            _moa_cost = float(_moa_ref_cost)
        except (TypeError, ValueError):  # pragma: no cover - defensive
            _moa_cost = None
        if _moa_cost is not None:
            _cost_delta = (_cost_delta or 0.0) + _moa_cost
    if _cost_delta is not None:
        with session_totals_lock(agent):
            agent.session_estimated_cost_usd += _cost_delta
    agent.session_cost_status = cost_result.status
    agent.session_cost_source = cost_result.source
    note_model_call(receipt_session_id(agent), kind="planner", model=str(_sent_model or ""),
                    base_url=str(_sent_base_url or ""), ok=True, cost_usd=acting_cost,
                    cost_status=cost_result.status)

    # Persist per-call token deltas for any session_id so non-CLI runs can't lose
    # accounting; gateway/session-store writes use absolute totals and safely overwrite
    # these deltas. Enqueued, not written (a cold state.db UPDATE here stalled the tool
    # loop); drained at finalize via _persist_session.
    if agent._session_db and agent.session_id:
        try:
            # Ensure the row exists: under concurrent SQLite load the initial
            # _ensure_db_session() may fail, and UPDATE on a missing row affects 0 rows.
            if not agent._session_db_created:
                agent._ensure_db_session()
            queue_usage(
                agent,
                input_tokens=canonical_usage.input_tokens,
                output_tokens=canonical_usage.output_tokens,
                cache_read_tokens=canonical_usage.cache_read_tokens,
                cache_write_tokens=canonical_usage.cache_write_tokens,
                reasoning_tokens=canonical_usage.reasoning_tokens,
                estimated_cost_usd=_cost_delta,
                cost_status=cost_result.status,
                cost_source=cost_result.source,
                billing_provider=agent.provider,
                billing_base_url=agent.base_url,
                billing_mode="subscription_included"
                if cost_result.status == "included" else None,
                model=agent.model,
                api_call_count=1,
                task=_usage_task(agent),
                **cache_clock_column(_cache_event),
            )
        except Exception as e:  # silent loss here undercounts analytics
            logger.debug(
                "Token persistence failed (session=%s, tokens=%d): %s",
                agent.session_id, total_tokens, e,
            )

    if agent.verbose_logging:
        logging.debug(f"Token usage: prompt={usage_dict['prompt_tokens']:,}, completion={usage_dict['completion_tokens']:,}, total={usage_dict['total_tokens']:,}")

    # Report cache stats for any provider that returns ``prompt_tokens_details.cached_tokens``,
    # not only when we inject cache_control markers.
    cached = canonical_usage.cache_read_tokens
    written = canonical_usage.cache_write_tokens
    prompt = usage_dict["prompt_tokens"]
    if (cached or written) and not agent.quiet_mode:
        hit_pct = (cached / prompt * 100) if prompt > 0 else 0
        agent._vprint(
            f"{agent.log_prefix}   💾 Cache: "
            f"{cached:,}/{prompt:,} tokens "
            f"({hit_pct:.0f}% hit, {written:,} written)"
        )
    return ResponseUsageOutcome(compression_attempts=compression_attempts, rearmed=rearmed)
