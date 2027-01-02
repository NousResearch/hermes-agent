"""The provider call for the conversation turn's retry loop: ``nous_rate_limit_guard`` (skip
the attempt while another session's Nous Portal rate limit is active), ``perform_api_call``
(streaming decision, MoA prepared-request handshake, LLM execution middleware wrapper, the
redirect ``_model_request_active`` bracket and the response-vs-redirect crossing check) and
``handle_api_interrupt`` (``InterruptedError`` mid-call). Nothing here imports
``agent.conversation_loop`` at module level (cycle).
"""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
import logging
import time
from typing import Any, Dict, Optional

from agent.error_classifier import FailoverReason
from agent.interrupt_control import note_model_dispatch
from agent.agent_runtime_helpers_placeholders import hidden_interrupt_placeholder_row
from agent.message_metadata import append_message
from agent.post_fallback_transition import FallbackResume, activate_fallback_transition
from agent.repetition_guard import REPETITION_LOOP_INTERRUPTED, is_runaway_repetition
from agent.stream_diag import bind_turn_trace
from agent.stream_single_writer import carry_shown_text
from agent.turn_failure_copy import site_copy, stamp_failure
from agent.turn_usage import flush_pending_moa_usage, record_response_usage

logger = logging.getLogger("agent.conversation_loop")


def stop_thinking_spinner(agent: Any, thinking_spinner: Any) -> None:
    """Stop the spinner silently and clear the thinking callback; returns ``None`` so
    callers can rebind ``thinking_spinner = stop_thinking_spinner(agent, thinking_spinner)``."""
    if thinking_spinner:
        thinking_spinner.stop("")
    if agent.thinking_callback:
        agent.thinking_callback("")


@dataclass
class ApiCallVerdict:
    """``action``: ``"fallthrough"`` (``response`` is ready for verification) or ``"break"``
    (a redirect crossed the response — rebuild armed on ``_retry`` or ``interrupted``)."""

    action: str
    response: Any
    thinking_spinner: Any
    interrupted: Any


def _should_stream(agent: Any) -> bool:
    """Prefer streaming for liveness even without display consumers. Process providers
    must opt in; ACP transports and explicit session/provider disables stay non-streaming."""
    if getattr(agent, "_disable_streaming", False):
        return False
    _base = str(agent.base_url or "").lower()
    if _base.startswith(("acp://", "acp+tcp://")):
        return False
    from providers import get_provider_profile
    from hermes_cli.runtime_provider_backends import _is_external_process_provider

    profile = get_provider_profile(agent.provider)
    streaming = getattr(profile, "supports_streaming", None)
    if streaming is False:
        return False
    if _is_external_process_provider(agent.provider) and streaming is not True:
        return False
    if not agent._has_stream_consumers():
        if agent.provider == "moa":
            return False
        from unittest.mock import Mock
        if isinstance(getattr(agent, "client", None), Mock):
            return False
    return True


def _observe_sent_request(agent: Any, api_kwargs: Any, *, untouched: bool) -> None:
    """The local miss explanation observes the request as it goes to the wire, after execution middleware and
    transport preflight. ``untouched``: nothing could have changed the built request on the way, so the digests
    telemetry took of it at build time are reused (the prompt is hashed once)."""
    from agent.prompt_cache_lifecycle.miss import observe_request as observe_cache_miss_request

    observe_cache_miss_request(agent, api_kwargs, untouched=untouched)


def perform_api_call(
    agent: Any, *, api_kwargs: Any, _original_api_kwargs: Any, _llm_middleware_trace: Any,
    _moa_prepared_request: Any, _retry: Any, thinking_spinner: Any, retry_count: Any,
    api_call_count: Any, api_request_id: Any, effective_task_id: Any, turn_id: Any,
    interrupted: Any,
) -> ApiCallVerdict:
    """Issue the request (see ``_should_stream`` for the streaming decision)."""
    response = None

    def _verdict(action: str) -> ApiCallVerdict:
        return ApiCallVerdict(
            action=action, response=response, thinking_spinner=thinking_spinner,
            interrupted=interrupted,
        )

    # Read here: the wires stamp their first output (``note_first_output``) on worker threads.
    agent._api_turn_trace = bind_turn_trace(agent)  # None for a child conversation

    def _stop_spinner():
        nonlocal thinking_spinner
        thinking_spinner = stop_thinking_spinner(agent, thinking_spinner)

    _use_streaming = _should_stream(agent)

    def _perform_api_call(next_api_kwargs):
        from hermes_cli.middleware import llm_execution_middleware_active

        untouched = agent.api_mode != "codex_responses" and not llm_execution_middleware_active()
        if agent.api_mode == "codex_responses":
            from agent.codex_responses_adapter import drops_replay_item_ids

            next_api_kwargs = agent._get_transport().preflight_kwargs(
                next_api_kwargs, allow_stream=False, drop_replay_item_ids=drops_replay_item_ids(agent.base_url),
                sanitize_harmony_tokens=agent._is_codex_backend(),
            )
        _observe_sent_request(agent, next_api_kwargs, untouched=untouched)
        if _use_streaming:
            return agent._interruptible_streaming_api_call(
                next_api_kwargs, on_first_delta=_stop_spinner
            )
        from agent import relay_llm

        return relay_llm.execute(
            next_api_kwargs,
            agent._interruptible_api_call,
            session_id=str(agent.session_id or ""),
            name=str(agent.provider or "provider"),
            model_name=str(agent.model or ""),
            metadata={
                "api_mode": agent.api_mode,
                "api_request_id": api_request_id,
                "call_role": relay_llm.model_call_role(agent),
                "retry_count": retry_count,
            },
            defer_logical_completion=True,
        )

    from hermes_cli.middleware import (
        LLM_EXECUTION_MIDDLEWARE, provider_identity, run_llm_execution_middleware,
    )

    provider_id, provider_id_source = "", ""
    try:
        from hermes_cli.plugins import has_middleware

        if has_middleware(LLM_EXECUTION_MIDDLEWARE):
            provider_id, provider_id_source = provider_identity(
                agent.provider, base_url=agent.base_url, model=agent.model,
                requested=getattr(agent, "requested_provider", ""))
    except Exception:
        logger.warning("LLM execution middleware provider identity failed; continuing without it",
                       exc_info=True)

    # The ``_model_request_active`` bracket is taken under the redirect lock when one exists,
    # so redirect() can't observe a half-toggled flag.
    _model_request_active = getattr(agent, "_model_request_active", None)
    _redirect_lock = getattr(agent, "_pending_redirect_lock", None)
    _bracket = nullcontext() if _redirect_lock is None else _redirect_lock
    with _bracket:
        if _model_request_active is not None:
            _model_request_active.set()
        # Past here the request may reach the provider: no steer row it carries can be handed back.
        note_model_dispatch(agent)
    _call_start = time.monotonic()
    try:
        response = run_llm_execution_middleware(
            api_kwargs, _perform_api_call, original_request=_original_api_kwargs,
            task_id=effective_task_id, turn_id=turn_id, api_request_id=api_request_id,
            session_id=agent.session_id or "", platform=agent.platform or "", model=agent.model,
            provider=agent.provider, base_url=agent.base_url, api_mode=agent.api_mode,
            provider_id=provider_id, provider_id_source=provider_id_source,
            api_call_count=api_call_count, middleware_trace=list(_llm_middleware_trace),
        )
    finally:
        with _bracket:
            if _model_request_active is not None:
                _model_request_active.clear()
            _redirect_crossed_response = (
                bool(agent._pending_redirect) if _redirect_lock is not None
                else agent._has_pending_redirect()
            )
    if _redirect_crossed_response:
        # Response and redirect can cross threads: stop the spinner first, then book the
        # completed attempt in the session ledger (without mutating context) before
        # discarding it; billing failures must never drop the pending redirect.
        thinking_spinner = stop_thinking_spinner(agent, thinking_spinner)
        if response is not None:
            from agent.interrupt_control import note_model_response
            note_model_response(agent)
            try:
                record_response_usage(
                    agent, response, messages=[], api_call_count=api_call_count,
                    api_duration=time.monotonic() - _call_start,
                    compression_attempts=0, max_compression_attempts=0, accepted=False,
                )
            except Exception:
                logger.debug("Redirected response usage accounting failed", exc_info=True)
        if agent.clear_interrupt(preserve_redirect=True):
            _retry.restart_with_redirected_messages = True
        else:
            interrupted = True
        return _verdict("break")
    return _verdict("fallthrough")


@dataclass
class ApiInterruptVerdict:
    """Always ``action == "break"`` (leave the retry loop): either a redirect restart was
    armed on ``_retry`` or the turn is ``interrupted`` with ``final_response`` set."""

    action: str
    thinking_spinner: Any
    interrupted: Any
    final_response: Any


def handle_api_interrupt(
    agent: Any, *, _retry: Any, thinking_spinner: Any, messages: Any, conversation_history: Any,
    api_start_time: Any, interrupted: Any, final_response: Any,
) -> ApiInterruptVerdict:
    """``InterruptedError`` during the provider call: a pending redirect keeps its correction
    queued for the outer-loop rebuild; otherwise keep any streamed partial text so the next
    turn has a record of the half-finished reply."""
    from agent.conversation_loop import INTERRUPT_WAITING_FOR_MODEL_PREFIX

    thinking_spinner = stop_thinking_spinner(agent, thinking_spinner)
    carry_shown_text(agent, restore=True)
    flush_pending_moa_usage(agent, interrupt=True)
    # redirect() cancelled only this request: keep the correction queued, clear the
    # cancellation bit, let the outer loop rebuild. Never materialize incomplete
    # signed/encrypted reasoning items.
    if agent._has_pending_redirect() and agent.clear_interrupt(preserve_redirect=True):
        _retry.restart_with_redirected_messages = True
        return ApiInterruptVerdict("break", thinking_spinner, interrupted, final_response)
    api_elapsed = time.time() - api_start_time
    agent._vprint(f"{agent.log_prefix}⚡ Interrupted during API call.", force=True)
    interrupted = True
    # A Stop during the empty-response nudge request leaves the synthetic assistant+nudge
    # pair after an executed tool result; strip it so the row appended below follows the tool
    # row (the finalizer then closes the tail with this exit's own reason).
    agent._drop_trailing_empty_response_scaffolding(messages)
    _partial = agent._strip_think_blocks(
        getattr(agent, "_current_streamed_assistant_text", "") or ""
    ).strip()
    if _partial and is_runaway_repetition(_partial):
        # The interrupted row is replayed next turn; looped bytes there re-seed the loop
        # (#112764). Same hidden shape as the redirect placeholder: nothing visible in the
        # transcript, a neutral api_content so the pre-call sanitizer does not re-heal it.
        append_message(messages, {**hidden_interrupt_placeholder_row(), "finish_reason": "interrupted"})
        final_response = REPETITION_LOOP_INTERRUPTED
    elif _partial:
        append_message(messages, {
            "role": "assistant", "content": _partial, "finish_reason": "interrupted",
            "display_metadata": {"interrupted": True},
        })
        final_response = _partial
        # The endpoint answered and the transcript keeps the reply: the Codex Persistent updates it carried stay
        # (a discarded reply, above or on a redirect, leaves them to be taken back on a refusal).
        from agent.codex_persistent_turn import request_accepted
        request_accepted(agent)
    else:
        final_response = f"{INTERRUPT_WAITING_FOR_MODEL_PREFIX}{api_elapsed:.1f}s elapsed)."
    agent._persist_session(messages, conversation_history)
    return ApiInterruptVerdict("break", thinking_spinner, interrupted, final_response)


@dataclass
class NousRateGuardVerdict:
    """``action``: ``"fallthrough"`` (no active limit — make the call), ``"break"``
    (fallback armed on ``_retry``) or ``"return"`` (``result``: no fallback available)."""

    action: str
    retry_count: Any
    compression_attempts: Any
    result: Optional[dict[str, Any]] = None


def nous_rate_limit_guard(
    agent: Any, *, _retry: Any, messages: Any, conversation_history: Any,
    retry_count: Any, compression_attempts: Any, api_call_count: Any,
) -> NousRateGuardVerdict:
    """Skip the call if another session recorded a Nous Portal rate limit: every attempt (incl.
    SDK retries) counts against RPH. Never lets the guard itself break the agent loop."""
    def _verdict(action: str, result: Optional[dict[str, Any]] = None) -> NousRateGuardVerdict:
        return NousRateGuardVerdict(
            action=action, retry_count=retry_count, compression_attempts=compression_attempts, result=result,
        )

    if agent.provider == "nous":
        # A gateway ``x-nous-model-switch`` recorded on the previous response moves this session
        # (and the config default, when it still names the free tier's model) before the next call.
        try:
            from hermes_cli.anon_auth import apply_model_switch
            apply_model_switch(agent)
        except Exception:
            pass
        try:
            from agent.nous_rate_guard import (
                active_nous_cooldown, format_remaining as _fmt_nous_remaining, on_chatgpt_plan
            )
            from hermes_cli import anon_auth
            _anonymous = anon_auth.is_anonymous_agent(agent)
            cooldown = active_nous_cooldown(anonymous=_anonymous)
            if cooldown is not None and not on_chatgpt_plan(agent.api_key, agent.model):
                _nous_remaining = cooldown.reset_at - time.time()
                reset = _fmt_nous_remaining(_nous_remaining)
                if _anonymous and cooldown.trial_used:  # never refills: the sign-in card, no Retry
                    _nous_msg = anon_auth.welcome_refusal_copy({"reason": "free_trial_used"}, in_chat=True)
                    _free_tier = {"kind": "refused", "message": anon_auth.FREE_TRIAL_USED_COPY}
                elif _anonymous:
                    _nous_msg = anon_auth.free_tier_rate_limit_chat()
                    _free_tier = {"kind": "rate_limited", "message": anon_auth.FREE_TIER_RATE_LIMIT_CARD}
                else:
                    _nous_msg = f"Your Nous account has hit its rate limit; it resets in {reset}."
                agent._buffer_vprint(f"⏳ {_nous_msg} Trying fallback...")
                agent._buffer_diagnostic_status(f"⏳ {_nous_msg}")
                if (_switched := activate_fallback_transition(
                        agent, FallbackResume.RESTART_ATTEMPT, retry=_retry)) is not None:
                    logger.warning("%sNous rate limit recorded (resets in %s) — switched to fallback", agent.log_prefix, reset)
                    retry_count, compression_attempts = _switched.restart_counters
                    return _verdict("break")
                # No fallback — surface the buffered rate-limit context that led here.
                from agent.interrupt_control import take_back_undispatched_steers
                take_back_undispatched_steers(agent, messages)
                agent._flush_status_buffer()
                agent._persist_session(messages, conversation_history)
                # The free tier's sentence already says what to do (wait, or sign in); the
                # fallback-provider advice is for an install that runs its own providers.
                return _verdict("return", stamp_failure({
                    "final_response": (f"⏳ {_nous_msg}" if _anonymous
                                       else f"⏳ {_nous_msg}\n\n{site_copy('nous_rate_limit')}"),
                    "messages": messages,
                    "api_calls": api_call_count,
                    "completed": False,
                    "failed": True,
                    "error": _nous_msg,
                    # The free tier's card body and its sign-in door (agent/error_surface.py).
                    **({"free_tier": _free_tier} if _anonymous else cooldown.free_plan_fields(agent)),
                }, FailoverReason.rate_limit.value, True))
        except Exception:
            pass  # Never let rate guard break the agent loop
    return _verdict("fallthrough")
