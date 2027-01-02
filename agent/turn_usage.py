"""Per-response usage accounting for the conversation turn loop.

After every successful model API call, ``record_response_usage`` folds ``response.usage``
into: the context compressor (``update_from_response`` + the compression-budget rearm
latch), the usage anchor for display/compression math, per-session token/cost counters,
the state.db token-delta queue, and the observability log line. MoA sessions additionally
fold advisor fan-out usage into the reported counts and price the aggregator at its REAL
model/provider. Logger name stays ``agent.conversation_loop`` for caplog parity.
"""

from __future__ import annotations

import logging
from contextlib import suppress
from contextvars import ContextVar
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

from agent.context_engine.contract import ContextEngine
from agent.codex_persistent_turn import reading_recorded
from agent.compaction.context_accounting import calibrate_from_usage, capture_usage_anchor, set_usage_anchor
from agent.moa_accounting import has_moa_accounting, has_token_usage, positive_finite_usd
from agent.stream_diag import api_timing_field
from agent.usage_pricing import (
    CanonicalUsage, CostResult, estimate_usage_cost, has_chat_usage_counts, normalize_usage, with_served_service_tier,
)
from hermes_cli.config_backend import ConfigBackendUnavailable
from hermes_constants import PARTIAL_STREAM_STUB_ID

logger = logging.getLogger("agent.conversation_loop")
_USAGE_ALREADY_SETTLED_SENTINEL = object()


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


def _reported_usage(response: Any) -> Any:
    """Usage is optional on provider responses, including auxiliary summaries."""
    return response.get("usage") if isinstance(response, dict) else getattr(response, "usage", None)


def note_response_reasoning_tokens(agent: Any, response: Any) -> None:
    """Record *response*'s own reported reasoning count; ``_build_assistant_message`` stamps it on
    every row the response becomes (the replay price of its encrypted reasoning, replayed_reasoning.py).
    Set once per response, before any row is built, so a row never carries an earlier response's count.
    ``response.usage`` is the aggregator's own usage: MoA advisors' thinking never replays."""
    usage = _reported_usage(response)
    agent._last_response_reasoning_tokens = (
        normalize_usage(usage, provider=agent.provider, api_mode=agent.api_mode).reasoning_tokens if usage else 0
    )


def _loop_mod():
    """Lazy ``agent.conversation_loop`` import (avoids an import cycle)."""
    import agent.conversation_loop as _cl

    return _cl


def _agent_client(agent: Any) -> Any:
    return getattr(agent, "client", None)


def _pop_moa_reference_usage(moa_client: Any, *, retire: bool = False) -> tuple[Any, Optional[float]]:
    """Pop pending MoA advisor fan-out ``(CanonicalUsage, finite_positive_cost_or_None)`` once."""
    if not has_moa_accounting(moa_client):
        return None, None
    from agent.moa_loop import MoAClient

    kw = {"retire": retire} if isinstance(moa_client, MoAClient) else {}
    try:
        result = moa_client.consume_reference_usage(**kw)
        if isinstance(result, tuple) and len(result) == 2:
            return result[0], positive_finite_usd(result[1])
    except Exception as _moa_acct_exc:  # pragma: no cover - defensive
        logger.debug("MoA reference usage accounting failed: %s", _moa_acct_exc, exc_info=True)
    return None, None


def _is_current_origin(
    agent: Any, session_id: Any, reset_epoch: Any, task: Optional[str] = None,
    *, current_session_id: Any = None, current_task: Optional[str] = None,
) -> bool:
    """True when an advisor spend entry's captured origin matches the agent's live session/epoch/task.
    Caller must hold ``session_totals_lock(agent)`` when using this to gate live counter writes."""
    live_sid = agent.session_id if current_session_id is None else current_session_id
    live_epoch = vars(agent).get("_session_reset_epoch", 0)
    if session_id is not None and session_id != live_sid:
        return False
    if reset_epoch is not None and reset_epoch != live_epoch:
        return False
    if task is not None and current_task is not None and task != current_task:
        return False
    return True


def _pop_moa_for_response(agent: Any, moa_client: Any) -> tuple[list[Any], Any, Optional[float]]:
    """Pop MoA advisor spend + flush MoA trace for ``record_response_usage`` WITHOUT prematurely
    folding ownership-bearing entries before the ``session_totals_lock`` commit boundary.
    ``moa_client`` is None for a held stream receipt, which owns no advisor spend.
    Returns ``(pending_entries, duck_usage, duck_cost)``."""
    entries: list[Any] = []
    duck_usage: Any = None
    duck_cost: Optional[float] = None
    if has_moa_accounting(moa_client):
        from agent.moa_loop import MoAClient

        if isinstance(moa_client, MoAClient):
            entries = moa_client.consume_reference_entries()
        else:
            duck_usage, duck_cost = _pop_moa_reference_usage(moa_client)
    if moa_client is not None and hasattr(moa_client, "consume_and_save_trace"):
        try:
            # Streaming path: pass the streamed acting text so the trace is self-contained.
            _agg_streamed_text = getattr(agent, "_current_streamed_assistant_text", "") or ""
            moa_client.consume_and_save_trace(
                agent.session_id, aggregator_output_fallback=_agg_streamed_text or None
            )
        except Exception as _moa_trace_exc:  # pragma: no cover - defensive
            logger.debug("MoA trace flush failed: %s", _moa_trace_exc, exc_info=True)
    return entries, duck_usage, duck_cost


def _commit_response_totals(
    agent: Any, canonical_usage: CanonicalUsage, cost_result: CostResult,
    moa_client: Any, moa_entries: list[Any], duck_cost: Optional[float],
    receipt_task: Optional[str] = None,
) -> tuple[CanonicalUsage, Optional[float], Any, str]:
    """Validate MoA advisor entry ownership AND commit tokens + cost together under ONE
    ``session_totals_lock`` section. Settles any stale-session / different-task entries against
    their own captured origin outside the lock. Returns ``(usage, cost_delta, session_id, task)``."""
    from agent.prompt_cache_lifecycle import session_totals_lock

    cost_delta = float(cost_result.amount_usd) if cost_result.amount_usd is not None else None
    if duck_cost is not None:
        cost_delta = (cost_delta or 0.0) + duck_cost
    mismatched: list[Any] = []
    with session_totals_lock(agent):
        commit_session_id = vars(agent).get("session_id")
        commit_task = _response_route_task(agent) if receipt_task is None else receipt_task
        for entry in moa_entries:
            if _is_current_origin(
                agent, entry.session_id, entry.reset_epoch, entry.task,
                current_session_id=commit_session_id, current_task=commit_task,
            ):
                canonical_usage = canonical_usage + entry.usage
                if entry.cost_usd is not None:
                    cost_delta = (cost_delta or 0.0) + entry.cost_usd
            else:
                mismatched.append(entry)
        add_session_usage(
            agent, canonical_usage,
            prompt_tokens=canonical_usage.prompt_tokens,
            completion_tokens=canonical_usage.output_tokens,
            total_tokens=canonical_usage.total_tokens,
        )
        if cost_delta is not None:
            agent.session_estimated_cost_usd += cost_delta
        agent.session_cost_status = cost_result.status
        agent.session_cost_source = cost_result.source

    if mismatched:
        moa_preset = moa_client.preset_name or agent.model
        for entry in mismatched:
            book_moa_advisor_usage(
                agent, entry.usage, entry.cost_usd, model=moa_preset,
                session_id=entry.session_id, task=entry.task, reset_epoch=entry.reset_epoch,
            )
    return canonical_usage, cost_delta, commit_session_id, commit_task


def _with_declared_write_tier(usage: Any, event: Any, declared_tier: str | None = None) -> Any:
    """A route that honours the tier it was sent but reports no split (OpenRouter Claude) bills its
    writes at the requested tier: name it so pricing charges a 1h write at the 1h rate."""
    if declared_tier is not None:
        return with_write_tier(usage, declared_tier)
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


def _response_route_task(agent: Any) -> str:
    """Voice turns set a route task even when the provider omits usage."""
    return getattr(agent, "_turn_route_task", "") or ""


def book_moa_advisor_usage(
    agent: Any, ref_usage: Any, ref_cost: Any, *, model: Optional[str] = None,
    session_id: Any = None, task: Optional[str] = None, reset_epoch: Any = None,
) -> bool:
    """Book MoA advisor fan-out spend directly into the session ledger (tokens, cost, state.db)
    without touching context authority. Never raises into cleanup/interrupt control flow.
    Validates ``session_id`` and ``reset_epoch`` inside ``session_totals_lock`` so a late callback
    after a session switch/reset persists to the originating session without polluting the new one."""
    try:
        has_tokens = isinstance(ref_usage, CanonicalUsage) and has_token_usage(ref_usage)
    except Exception as exc:
        logger.debug("MoA pending usage inspection failed: %s", exc, exc_info=True)
        has_tokens = False
    cost_delta = positive_finite_usd(ref_cost)
    if not has_tokens and cost_delta is None:
        return False
    usage = ref_usage if has_tokens else CanonicalUsage()
    cost_status = "estimated" if cost_delta is not None else "unknown"
    cost_source = "moa_reference" if cost_delta is not None else "none"
    from agent.prompt_cache_lifecycle import session_totals_lock

    booked = False
    same_session = False
    current_session_id = None
    try:
        with session_totals_lock(agent):
            current_session_id = vars(agent).get("session_id")
            same_session = _is_current_origin(
                agent, session_id, reset_epoch, current_session_id=current_session_id,
            )
            if same_session:
                if has_tokens:
                    add_session_usage(
                        agent, usage,
                        prompt_tokens=usage.prompt_tokens,
                        completion_tokens=usage.output_tokens,
                        total_tokens=usage.total_tokens,
                    )
                if cost_delta is not None:
                    agent.session_estimated_cost_usd += cost_delta
                    agent.session_cost_status = cost_status
                    agent.session_cost_source = cost_source
                booked = True
    except Exception as exc:
        logger.debug("MoA pending session total update failed: %s", exc, exc_info=True)
    try:
        target_session_id = session_id if session_id is not None else current_session_id
        if agent._session_db and target_session_id:
            if same_session and not agent._session_db_created:
                agent._ensure_db_session()
            queue_usage(
                agent,
                session_id=target_session_id,
                input_tokens=usage.input_tokens,
                output_tokens=usage.output_tokens,
                cache_read_tokens=usage.cache_read_tokens,
                cache_write_tokens=usage.cache_write_tokens,
                reasoning_tokens=usage.reasoning_tokens,
                estimated_cost_usd=cost_delta,
                cost_status=cost_status,
                cost_source=cost_source,
                billing_provider="moa",
                billing_base_url="moa://local",
                model=model or agent.model,
                api_call_count=0,
                task=_response_route_task(agent) if task is None else task,
            )
            booked = True
    except Exception as exc:  # silent loss here undercounts analytics
        logger.debug("MoA pending token persistence failed: %s", exc, exc_info=True)
    return booked


def flush_pending_moa_usage(
    agent: Any, *, moa_client: Any = None, model: Optional[str] = None,
    retire: bool = False, interrupt: bool = False, session_id: Any = None,
) -> bool:
    """Drain any unconsumed MoA advisor fan-out spend into the session ledger without touching
    context authority. When ``retire=True``, retires the facade; when ``interrupt=True``, bumps
    its interrupt generation so in-flight fan-outs settle directly. Idempotent."""
    client = _agent_client(agent) if moa_client is None else moa_client
    if not has_moa_accounting(client):
        return False
    from agent.moa_loop import MoAClient

    if isinstance(client, MoAClient):
        entries = client.consume_reference_entries(retire=retire, interrupt=interrupt)
        if not entries:
            return False
        preset = client.preset_name or model
        booked_any = False
        for entry in entries:
            if book_moa_advisor_usage(
                agent, entry.usage, entry.cost_usd, model=preset,
                session_id=entry.session_id if entry.session_id is not None else session_id,
                task=entry.task, reset_epoch=entry.reset_epoch,
            ):
                booked_any = True
        return booked_any
    ref_usage, ref_cost = _pop_moa_reference_usage(client, retire=retire)
    if ref_usage is None and ref_cost is None:
        return False
    return book_moa_advisor_usage(agent, ref_usage, ref_cost, model=model, session_id=session_id)


def feed_compressor_usage(compressor: Any, usage: dict[str, Any]) -> None:
    """Hand an accepted response's usage to the context engine and consume the pending compaction verdict.
    The host arms ``awaiting_real_usage_after_compression`` on any engine, so the host consumes it: a plugin
    engine only tracks tokens (``ContextEngine`` contract) and never clears it itself."""
    compressor.update_from_response(usage)
    compressor.awaiting_real_usage_after_compression = False


def discard_pending_compaction_verdict(compressor: Any) -> None:
    """The compacted thread or session was replaced (retired Codex thread, prompt/provider change, session
    reset): drop the pending compaction verdict with it, on every ``ContextEngine``."""
    if isinstance(compressor, ContextEngine):
        compressor.discard_pending_compaction_verdict()


def unlatch_compressor_on_usage_less_response(compressor: Any, *, accepted: bool = True) -> None:
    """A response without ``usage`` cannot adjudicate a pending compaction verdict; unlatch
    preflight deferral and notify the compressor (accepted output only)."""
    if not accepted or compressor is None:
        return
    if getattr(compressor, "awaiting_real_usage_after_compression", False):
        # No usage -> cannot adjudicate the prior compaction; consume the
        # pending verdict so later readings aren't charged to it and
        # preflight deferral isn't latched indefinitely. Zeros, not {}: the
        # contract promises engines prompt/completion/total_tokens.
        feed_compressor_usage(compressor, {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0})
    _note_usage_less = getattr(compressor, "note_usage_less_response", None)
    if callable(_note_usage_less):
        _note_usage_less()


def _observe_usage_less_cache_miss(agent: Any, response: Any, receipt_route: tuple[str, str, str, str] | None) -> None:
    """A live reply without usage still answered its request: its cache reading is "unreported", never the
    previous reply's verdict. Held/discarded receipts leave the miss ledger alone, as they do the cache clock."""
    if receipt_route is not None:
        return
    from agent.prompt_cache_clock import response_upstream
    from agent.prompt_cache_lifecycle.miss import observe_response as observe_cache_miss_response
    observe_cache_miss_response(agent, None, upstream=response_upstream(response))


def _note_answered_request(agent: Any) -> None:
    """An accepted reply, with usage or without: ends any run of overflow deferrals."""
    from agent.compaction.turn.preflight_flow import note_overflow_progress

    note_overflow_progress(agent)


def _record_usage_less_response(agent: Any, compressor: Any, api_duration: float, *, accepted: bool) -> None:
    """A response without ``usage``: consume a pending compaction verdict (accepted output only), log
    the call and count it in state.db like the in-memory counter."""
    unlatch_compressor_on_usage_less_response(compressor, accepted=accepted)
    if accepted:
        _note_answered_request(agent)
    logger.info(
        "API call #%d: model=%s provider=%s in=? out=? total=? latency=%.1fs usage=unavailable%s",
        agent.session_api_calls, agent.model, agent.provider or "unknown", api_duration,
        api_timing_field(agent),
    )
    # The call still happened (and may be billed): state.db counts it like the in-memory counter.
    if agent._session_db and agent.session_id:
        try:
            if not agent._session_db_created:
                agent._ensure_db_session()
            queue_usage(agent, billing_provider=agent.provider, billing_base_url=agent.base_url,
                        model=agent.model, api_call_count=1,
                        task=_response_route_task(agent))
        except Exception as e:  # silent loss here undercounts analytics
            logger.debug("Token persistence failed (session=%s): %s", agent.session_id, e, exc_info=True)
    # MoA: advisor fan-out spend must not leak into a later call when the aggregator omitted usage.
    flush_pending_moa_usage(agent)


def usage_cost_or_unknown(model: str, usage: Any, **route: Any) -> CostResult:
    """Pricing is optional: a failed lookup books the call at unknown cost, never drops it."""
    try:
        return estimate_usage_cost(model, usage, **route)
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- pricing is optional (the outage is a SystemExit)
        logger.warning("Cost estimation failed for %s; recording unknown cost", model, exc_info=True)
        return CostResult(amount_usd=None, status="unknown", source="none", label="n/a")


def _response_usage_already_settled(response: Any, receipt_route: tuple[str, str, str, str] | None) -> bool:
    """True only for internally stamped partial-stream stubs already settled under their dispatch route."""
    if receipt_route is not None:
        return False
    try:
        return (
            response.id == PARTIAL_STREAM_STUB_ID
            and response._usage_already_settled is _USAGE_ALREADY_SETTLED_SENTINEL
        )
    except AttributeError:
        return False


def _record_cache_event_for_response(
    agent: Any, response: Any, aggregator_usage: Any,
    receipt_route: tuple[str, str, str, str] | None,
    model: str, provider: str, base_url: str, api_mode: str,
) -> Any:
    """Fold live responses into the agent's prompt-cache clock and miss ledger; held/discarded receipts
    never mutate live cache-clock or miss state (which may belong to a newly switched route or MoA client)."""
    if receipt_route is not None:
        return None
    from agent.prompt_cache_clock import record_cache_response, response_upstream
    from agent.prompt_cache_lifecycle.miss import observe_response as observe_cache_miss_response
    from agent.prompt_cache_lifecycle.warmer import fold_reply
    event = fold_reply(agent, lambda: record_cache_response(
        agent, aggregator_usage, model=model, provider=provider, base_url=base_url,
        api_mode=api_mode, upstream=response_upstream(response)))
    observe_cache_miss_response(agent, aggregator_usage, upstream=response_upstream(response))
    return event


def _pricing_api_key(agent: Any, receipt_route: tuple[str, str, str, str] | None) -> str:
    """Held/discarded receipts carry an immutable dispatch route and never read live agent.api_key."""
    return "" if receipt_route is not None else getattr(agent, "api_key", "")


def _resolve_aggregator_pricing_route(
    agent: Any, moa_client: Any, model: str, provider: str, base_url: str,
) -> tuple[str, str, str]:
    """MoA virtual preset/'moa' has no pricing entry; price at the real aggregator slot."""
    agg_slot = getattr(moa_client, "last_aggregator_slot", None) if moa_client is not None else None
    if agg_slot and agg_slot.get("model"):
        return (
            agg_slot["model"],
            agg_slot.get("provider") or agent.provider,
            agg_slot.get("base_url") or agent.base_url,
        )
    return model, provider, base_url


# Stream workers inherit the turn context. Delegates can inherit it too, so
# require the actual owner before attributing a call, delta or usage report.
job_capture: ContextVar[tuple[object, Any] | None] = ContextVar("job_capture", default=None)


def job_progress_for(agent):
    bound = job_capture.get()
    return bound[1] if bound is not None and bound[0] is agent else None


def start_job_call(agent) -> None:
    if (progress := job_progress_for(agent)) is not None:
        progress.start_call()


def publish_job_usage(agent, usage, *, final: bool = False) -> None:
    """Give a budgeted job raw provider *usage* as soon as it is known; not ``final`` while it can still grow."""
    if usage and (progress := job_progress_for(agent)) is not None:
        progress.usage(normalize_usage(usage, provider=agent.provider, api_mode=agent.api_mode), final=final)


def publish_anthropic_event_usage(agent, seen: dict, event_type: str | None, event) -> None:
    """Fold a ``message_start``/``message_delta`` report into *seen*: the delta's unset fields are null and must
    not erase the start's input counts."""
    if job_progress_for(agent) is None or event_type not in {"message_start", "message_delta"}:
        return
    from agent.relay_llm import _jsonable_dict
    payload = _jsonable_dict(event)
    if event_type == "message_start":
        payload = payload.get("message") or {}
    usage = payload.get("usage") if isinstance(payload, dict) else None
    if not isinstance(usage, dict):
        return
    seen.update({key: value for key, value in usage.items() if value is not None})
    publish_job_usage(agent, seen)


def call_job_summary(compressor, call, kwargs):
    """Count only the bound agent's compression, including a call still in flight at the deadline."""
    from agent.compaction.host_views import agent_engine

    bound = job_capture.get()
    if bound is None or agent_engine(bound[0]) is not compressor:
        return call(**kwargs)
    progress = bound[1]
    progress.start_auxiliary()
    response = call(**kwargs)
    raw = _reported_usage(response)
    if raw:
        route = kwargs.get("route_info") or {}
        progress.record_reported(normalize_usage(raw, provider=route.get("provider") or compressor.provider,
                                                 api_mode=route.get("api_mode") or compressor.api_mode))
    return response


def stream_chunk_usage(agent, usage):
    """Both text and final, choice-free frames can carry cumulative usage; an empty frame reports nothing."""
    if has_chat_usage_counts(usage):
        publish_job_usage(agent, usage)
    return usage


def _record_job_usage(agent, usage):
    if (progress := job_progress_for(agent)) is not None:
        progress.usage(usage)


def record_response_usage(
    agent: Any, response: Any, *, messages: list[dict[str, Any]], api_call_count: int,
    api_duration: float, compression_attempts: int, max_compression_attempts: int,
    accepted: bool = True, receipt_route: tuple[str, str, str, str] | None = None,
    receipt_task: str | None = None, receipt_write_tier: str | None = None,
) -> ResponseUsageOutcome:
    """Fold ``response.usage`` into compressor, anchors, session counters, state.db
    and the API-call log line (see module docstring). Responses without usage still count as calls
    but contribute no token or cost estimates. Returns the loop-visible outcome.

    ``accepted=False`` (a refused or length-stopped response, whose output is dropped or
    reworked) books only the ledger (counters, cost, cache clock, state.db, log line): its
    output never joins the transcript as priced, so it must not become the context anchor
    or touch the compressor."""
    rearmed = False
    if _response_usage_already_settled(response, receipt_route):
        return ResponseUsageOutcome(compression_attempts=compression_attempts, rearmed=rearmed)
    compressor = agent.context_compressor
    # Count every completed provider attempt, including providers that omit usage.
    # Token/cost accounting below stays gated on real usage, but the request itself
    # must remain observable.
    agent.session_api_calls += 1
    agent._current_response_anchor = None
    if not (hasattr(response, 'usage') and response.usage):
        _observe_usage_less_cache_miss(agent, response, receipt_route)
        _record_usage_less_response(agent, compressor, api_duration, accepted=accepted)
        return ResponseUsageOutcome(compression_attempts=compression_attempts, rearmed=rearmed)

    # Preserve the dispatch identity across a concurrent /model, including during pricing.
    model, provider, base_url, api_mode = receipt_route or (agent.model, agent.provider, agent.base_url, agent.api_mode)
    canonical_usage = with_served_service_tier(
        normalize_usage(response.usage, provider=provider, api_mode=api_mode), response)
    # Aggregator-only usage kept for context authority and pricing; defer destructive MoA
    # consumption until right before ``_commit_response_totals`` so an exception in context
    # engine, calibration, cache accounting or pricing cannot lose unconsumed advisor spend.
    aggregator_usage = canonical_usage
    # A held stream receipt is booked off the dispatch route: MoA advisor spend is not its to fold.
    _moa_client = _agent_client(agent) if receipt_route is None else None
    # Gemini long decode sums every hop's re-sent prefix into prompt_tokens (billing, session totals);
    # the context actually in the window is the first hop's prompt: compaction and the meter read that.
    _initial_prompt = getattr(response.usage, "initial_prompt_tokens", None)
    context_prompt_tokens = _initial_prompt if isinstance(_initial_prompt, int) and _initial_prompt > 0 else None
    # The canonical buckets follow the same split, so engines reading them never see cache_read > prompt.
    _initial_cached = getattr(response.usage, "initial_cached_tokens", 0) if context_prompt_tokens else None
    context_cache_read = _initial_cached if isinstance(_initial_cached, int) else None
    # Context authority (compressor, budget rearm, _last_turn_usage) tracks only what is in this
    # conversation's context window (the aggregator's own usage for MoA, never advisor fan-out prompts).
    # Canonical token + cache buckets for context engines; legacy keys stay for back-compat.
    usage_dict = {
        "prompt_tokens": context_prompt_tokens or aggregator_usage.prompt_tokens,
        "completion_tokens": aggregator_usage.output_tokens,
        "total_tokens": (context_prompt_tokens + aggregator_usage.output_tokens) if context_prompt_tokens else aggregator_usage.total_tokens,
        "input_tokens": (context_prompt_tokens - context_cache_read) if context_cache_read is not None and context_prompt_tokens is not None else aggregator_usage.input_tokens,
        "output_tokens": aggregator_usage.output_tokens,
        "cache_read_tokens": aggregator_usage.cache_read_tokens if context_cache_read is None else context_cache_read,
        "cache_write_tokens": aggregator_usage.cache_write_tokens,
        "reasoning_tokens": aggregator_usage.reasoning_tokens,
    }
    # Context authority (compressor, image calibration, anchor, budget rearm) only from a response
    # whose output the transcript keeps; a dropped/reworked reply would price tokens it no longer holds.
    if accepted:
        # Capture the boundary latch before update_from_response() consumes it: only the real
        # prompt count right after a compaction rearms the budget.
        _completed_compaction_pending = bool(
            getattr(compressor, "_verify_compaction_cleared_threshold", False)
        )
        feed_compressor_usage(compressor, usage_dict)
        # Usage-anchored accounting: snapshot exact provider usage against the durable
        # transcript (main-loop ONLY; MoA uses pre-fold aggregator usage). The display meter
        # anchors on the turn's FIRST response: later same-turn responses inflate
        # prompt_tokens with replayed thinking. Display-only; compression math uses real usage.
        # The provider just priced this request exactly: if the delta since the previous anchor
        # introduced images, the residual is their real per-image cost (learned before re-anchoring).
        calibrate_from_usage(agent, messages, context_prompt_tokens or aggregator_usage.prompt_tokens)
        _new_anchor = capture_usage_anchor(
            context_prompt_tokens or aggregator_usage.prompt_tokens, aggregator_usage.output_tokens, messages,
            previous=agent._usage_anchor,
        )
        if _new_anchor is not None:
            set_usage_anchor(agent, _new_anchor, turn_base=api_call_count == 1)
            agent._current_response_anchor = _new_anchor
            reading_recorded(agent)  # this reading includes the Codex Persistent updates its request carried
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
        _note_answered_request(agent)
        # The parent's CURRENT prompt size for headroom math (delegate summary budgets): the
        # aggregator's own prompt, never the MoA-folded total (advisor prompts are not in this context).
        agent._last_prompt_size_tokens = int(context_prompt_tokens or aggregator_usage.prompt_tokens or 0)

        # Persist only provider-confirmed context lengths, not probe tiers.
        if getattr(compressor, "_context_probed", False):
            ctx = compressor.context_length
            if getattr(compressor, "_context_probe_persistable", False):
                from agent.compaction.host_views import agent_api_mode
                from agent.compaction.protocols import live_main_credential
                from agent.model_metadata import save_provider_context_length

                save_provider_context_length(agent.model, agent.base_url, ctx, agent.provider,
                                             api_key=live_main_credential(agent, agent_api_mode(agent)))
                agent._safe_print(f"{agent.log_prefix}💾 Cached context length: {ctx:,} tokens for {agent.model}")
            compressor._context_probed = False
            compressor._context_probe_persistable = False

    _agg_cost_model, _agg_cost_provider, _agg_cost_base_url = _resolve_aggregator_pricing_route(
        agent, _moa_client, model, provider, base_url,
    )
    _cache_event = _record_cache_event_for_response(
        agent, response, aggregator_usage, receipt_route, model, provider, base_url, api_mode,
    )
    cost_result = usage_cost_or_unknown(
        _agg_cost_model, _with_declared_write_tier(aggregator_usage, _cache_event, receipt_write_tier),
        provider=_agg_cost_provider,
        base_url=_agg_cost_base_url, api_key=_pricing_api_key(agent, receipt_route),
    )
    _moa_entries, _duck_usage, _duck_cost = _pop_moa_for_response(agent, _moa_client)
    if _duck_usage is not None:
        canonical_usage = canonical_usage + _duck_usage
    canonical_usage, _cost_delta, _commit_session_id, _commit_task = _commit_response_totals(
        agent, canonical_usage, cost_result, _moa_client, _moa_entries, _duck_cost, receipt_task,
    )
    _record_job_usage(agent, aggregator_usage)  # each advisor reported its own usage as it finished
    prompt_tokens = canonical_usage.prompt_tokens
    completion_tokens = canonical_usage.output_tokens
    total_tokens = canonical_usage.total_tokens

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
        agent.session_api_calls, model, provider or "unknown",
        prompt_tokens, completion_tokens, total_tokens,
        api_duration, _cache_pct, _ident, api_timing_field(agent),
    )
    # nous.anthropic_wire=auto: the session's wire is decided once, from a live first response (never historical receipts).
    if receipt_route is None and agent.session_api_calls == 1 and (agent.provider or "") == "nous":
        with suppress(Exception):
            from agent.nous_wire import maybe_switch_wire_after_first_response
            maybe_switch_wire_after_first_response(agent, response, agent.session_api_calls)
    # Local Ollama: the model is loaded now, so /api/ps can say whether /v1 honoured the num_ctx we sent.
    with suppress(Exception):
        from agent.ollama_served_context import check_served_context
        check_served_context(agent, replied=True)

    # Persist per-call token deltas for any session_id so non-CLI runs can't lose
    # accounting; gateway/session-store writes use absolute totals and safely overwrite
    # these deltas. Enqueued, not written (a cold state.db UPDATE here stalled the tool
    # loop); drained at finalize via _persist_session.
    if agent._session_db and _commit_session_id:
        try:
            # Ensure the row exists: under concurrent SQLite load the initial
            # _ensure_db_session() may fail, and UPDATE on a missing row affects 0 rows.
            if not agent._session_db_created:
                agent._ensure_db_session()
            queue_usage(
                agent,
                session_id=_commit_session_id,
                input_tokens=canonical_usage.input_tokens,
                output_tokens=canonical_usage.output_tokens,
                cache_read_tokens=canonical_usage.cache_read_tokens,
                cache_write_tokens=canonical_usage.cache_write_tokens,
                reasoning_tokens=canonical_usage.reasoning_tokens,
                estimated_cost_usd=_cost_delta,
                cost_status=cost_result.status,
                cost_source=cost_result.source,
                billing_provider=provider,
                billing_base_url=base_url,
                billing_mode="subscription_included"
                if cost_result.status == "included" else None,
                model=model,
                api_call_count=1,
                task=_commit_task,
                **cache_clock_column(_cache_event),
            )
        except Exception as e:  # silent loss here undercounts analytics
            logger.debug(
                "Token persistence failed (session=%s, tokens=%d): %s",
                _commit_session_id, total_tokens, e,
            )

    if agent.verbose_logging:
        logging.debug(f"Token usage: prompt={usage_dict['prompt_tokens']:,}, completion={usage_dict['completion_tokens']:,}, total={usage_dict['total_tokens']:,}")

    # Report cache stats for any provider that returns ``prompt_tokens_details.cached_tokens``,
    # not only when we inject cache_control markers.
    cached = usage_dict["cache_read_tokens"]
    written = usage_dict["cache_write_tokens"]
    prompt = usage_dict["prompt_tokens"]
    if (cached or written) and not agent.quiet_mode:
        hit_pct = (cached / prompt * 100) if prompt > 0 else 0
        agent._vprint(
            f"{agent.log_prefix}   💾 Cache: "
            f"{cached:,}/{prompt:,} tokens "
            f"({hit_pct:.0f}% hit, {written:,} written)"
        )
    return ResponseUsageOutcome(compression_attempts=compression_attempts, rearmed=rearmed)
