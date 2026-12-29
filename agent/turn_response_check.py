"""Post-call response verification for the conversation turn's retry loop: stop the thinking
spinner, validate the response shape (retry / eager fallback / terminal invalid-response
result), derive ``finish_reason`` per api_mode, route content-policy refusals and
``length`` truncation, fold usage into the compressor, and mark the logical relay call
complete. Nothing here imports ``agent.conversation_loop`` at module level (cycle) —
loop-internal helpers resolve lazily so ``patch("agent.conversation_loop.X")`` keeps intercepting.
"""

from __future__ import annotations

from dataclasses import dataclass
import logging
import time
from typing import Any, Dict, Optional

from agent.codex_persistent_turn import (
    PERSISTENT_REJECTED, refused_persistent_response, refused_persistent_result, refused_response_status,
    request_accepted,
)
from agent.credential_auth_recovery import end_auth_episodes
from agent.error_classifier import FailoverReason
from agent.prompt_cache_lifecycle import start_prompt_cache_warming
from agent.provider_outage_budget import note_model_response
from agent.repetition_guard import PROVIDER_REPETITION_FINISH_REASONS
from agent.transports.chat_completions import is_metered_empty_completion
from agent.turn_api_call import stop_thinking_spinner
from agent.turn_failure_copy import invalid_response_failure_reason, provider_label_for, site_copy, stamp_failure
from agent.turn_retry_state import RouteAttemptTally
from agent.turn_truncation import handle_content_policy_refusal, recover_from_truncation
from agent.turn_usage import record_response_usage

logger = logging.getLogger("agent.conversation_loop")


@dataclass
class ResponseCheckVerdict:
    """``action``: ``"break"`` (leave the retry loop — success, or a fallback/refusal restart
    armed on ``_retry``), ``"continue"`` (retry the API call) or ``"return"`` (``result`` is
    the turn's result dict). The other fields are the retry-loop locals rebound."""

    action: str
    thinking_spinner: Any
    messages: Any
    active_system_prompt: Any
    finish_reason: Any
    retry_count: Any
    compression_attempts: Any
    length_continue_retries: Any
    truncated_response_parts: Any
    truncated_tool_call_retries: Any
    _preflight_compression_blocked: Any
    _last_preflight_pressure: Any
    api_duration: Any
    result: Optional[dict[str, Any]] = None


def _codex_finish_reason(response: Any) -> str:
    """Responses API max-output exhaustion is a normal Codex incomplete turn: route it to
    the Codex continuation path (``"incomplete"``), not the length rollback."""
    status = getattr(response, "status", None)
    if isinstance(status, str):
        status = status.strip().lower()
    incomplete_details = getattr(response, "incomplete_details", None)
    if isinstance(incomplete_details, dict):
        incomplete_reason = incomplete_details.get("reason")
    else:
        incomplete_reason = getattr(incomplete_details, "reason", None)
    if incomplete_reason is not None:
        incomplete_reason = str(incomplete_reason).strip().lower()
    if status == "incomplete" and incomplete_reason in {"max_output_tokens", "length"}:
        return "incomplete"
    if status == "incomplete" and incomplete_reason == "content_filter":
        return "content_filter"
    return "stop"


def _has_meaningful_value(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (dict, list, tuple, set)):
        return bool(value)
    return True


def _has_meaningful_provider_data(provider_data: Any) -> bool:
    if not provider_data:
        return False
    if not isinstance(provider_data, dict):
        return True
    return any(_has_meaningful_value(value) for value in provider_data.values())


def _derive_finish_reason(agent: Any, response: Any, messages: Any) -> tuple[str, bool]:
    """``(finish_reason, blank_stop)``. ``blank_stop``: a Chat ``stop`` with no tool call, no
    reasoning and only empty or whitespace text. Leave reasoning markup and rich content
    to final response assembly, outside the transport retry handler."""
    if agent.api_mode == "codex_responses":
        finish_reason = _codex_finish_reason(response)
        # A function_call cut off by max_output_tokens is not a text turn to continue: the
        # Codex incomplete path would replay the partial and re-hit the same cap. Route it
        # to the length path so the same call is retried with a boosted budget (#91770).
        if finish_reason == "incomplete" and agent._get_transport().normalize_response(response).tool_calls:
            return "length", False
        return finish_reason, False
    transport = agent._get_transport()
    if agent.api_mode == "anthropic_messages":
        return transport.response_finish_reason(response), False
    normalized = transport.normalize_response(response)  # Bedrock already normalized at dispatch
    finish_reason = normalized.finish_reason
    if finish_reason in PROVIDER_REPETITION_FINISH_REASONS:
        # The provider cut a repetition loop: hand it to the length path's runaway stop, which
        # ends the turn before any continuation or tool call from the looped reply runs.
        response._runaway_repetition = True
        return "length", False
    if agent.api_mode != "bedrock_converse" and agent._should_treat_stop_as_truncated(
        finish_reason, normalized, messages
    ):
        agent._vprint(
            f"{agent.log_prefix}⚠️  Treating suspicious Ollama/GLM stop response as truncated",
            force=True, diagnostic=True,
        )
        response._stop_read_as_length = True  # its continuation does not resume at the cut
        return "length", False
    blank_stop = (
        finish_reason == "stop" and agent.api_mode == "chat_completions"
        and not (
            normalized.tool_calls
            or _has_meaningful_value(normalized.reasoning)
            or _has_meaningful_provider_data(normalized.provider_data)
        )
        and (normalized.content is None or (isinstance(normalized.content, str) and not normalized.content.strip()))
    )
    return finish_reason, blank_stop


def _book_ledger_only(agent: Any, response: Any, *, messages: Any, api_call_count: Any,
                      api_duration: Any, compression_attempts: Any,
                      max_compression_attempts: Any) -> None:
    """Book a discarded response in the ledger, never as context; safe to call for any response."""
    from agent.turn_repetition_recovery import _mark_recovery_usage_booked

    record_response_usage(
        agent, response, messages=messages, api_call_count=api_call_count,
        api_duration=api_duration, compression_attempts=compression_attempts,
        max_compression_attempts=max_compression_attempts, accepted=False,
    )
    _mark_recovery_usage_booked(response)


def _check_recovery_finish_reason(agent: Any, response: Any, *, finish_reason: Any, ledger_only: bool,
                                  messages: Any, api_call_count: Any, api_duration: Any,
                                  compression_attempts: Any, max_compression_attempts: Any) -> None:
    """A repetition-recovery reply is answer-only: refuse any non-stop finish, booking it once."""
    if finish_reason == "stop":
        return
    from agent.turn_repetition_recovery import RepetitionRetryBlocked, _mark_recovery_usage_booked

    if ledger_only:
        _mark_recovery_usage_booked(response)
    else:
        _book_ledger_only(agent, response, messages=messages, api_call_count=api_call_count,
                          api_duration=api_duration, compression_attempts=compression_attempts,
                          max_compression_attempts=max_compression_attempts)
    raise RepetitionRetryBlocked("The recovery did not produce a complete answer.")


def _reject_recovery_response(agent: Any, response: Any, *, messages: Any, api_call_count: Any,
                              api_duration: Any, compression_attempts: Any,
                              max_compression_attempts: Any, detail: str) -> None:
    """Book a received recovery response once (ledger only) and raise the typed rejection."""
    from agent.turn_repetition_recovery import RepetitionRetryBlocked

    _book_ledger_only(agent, response, messages=messages, api_call_count=api_call_count,
                      api_duration=api_duration, compression_attempts=compression_attempts,
                      max_compression_attempts=max_compression_attempts)
    raise RepetitionRetryBlocked(detail)


def check_api_response(
    agent: Any, *, response: Any, _retry: Any, thinking_spinner: Any, messages: Any,
    api_messages: Any, api_kwargs: Any, active_system_prompt: Any, conversation_history: Any,
    finish_reason: Any, retry_count: Any, max_retries: Any, compression_attempts: Any,
    max_compression_attempts: Any, length_continue_retries: Any, truncated_response_parts: Any,
    truncated_tool_call_retries: Any, current_turn_user_idx: Any, api_call_count: Any,
    api_request_id: Any, api_start_time: Any, effective_task_id: Any, turn_id: Any,
    _preflight_compression_blocked: Any, _last_preflight_pressure: Any,
    route_attempts: Optional[RouteAttemptTally] = None, repetition_retry=None,
) -> ResponseCheckVerdict:
    """Verify ``response`` in the original order. The retry buffer is NOT cleared on success
    (bytes back != usable content); ``_preflight_compression_blocked``/``_last_preflight_pressure``
    reset only when the usage fold re-arms the compression budget."""
    from agent.turn_recovery import validate_response_shape

    def _verdict(action: str, result: Optional[dict[str, Any]] = None) -> ResponseCheckVerdict:
        return ResponseCheckVerdict(
            action=action, thinking_spinner=thinking_spinner, messages=messages,
            active_system_prompt=active_system_prompt, finish_reason=finish_reason,
            retry_count=retry_count, compression_attempts=compression_attempts,
            length_continue_retries=length_continue_retries,
            truncated_response_parts=truncated_response_parts,
            truncated_tool_call_retries=truncated_tool_call_retries,
            _preflight_compression_blocked=_preflight_compression_blocked,
            _last_preflight_pressure=_last_preflight_pressure, api_duration=api_duration,
            result=result,
        )

    api_duration = time.time() - api_start_time

    # Silent stop: the response box / tool messages that follow are more informative.
    thinking_spinner = stop_thinking_spinner(agent, thinking_spinner)

    if not agent.quiet_mode:
        agent._vprint(f"{agent.log_prefix}⏱️  API call completed in {api_duration:.2f}s")

    if agent.verbose_logging:
        resp_model = getattr(response, 'model', 'N/A') if response else 'N/A'
        logging.debug(f"API Response received - Model: {resp_model}, Usage: {response.usage if hasattr(response, 'usage') else 'N/A'}")

    # A Persistent request refused in a ``response.failed`` body ends the turn as the HTTP refusal does.
    if (_refused := refused_persistent_response(agent, response, api_kwargs)) is not None:
        logger.warning("%sPersistent reasoning refused by the endpoint; turned off: %s", agent.log_prefix, _refused[1])
        agent._invoke_api_request_error_hook(
            task_id=effective_task_id, turn_id=turn_id, api_request_id=api_request_id,
            api_call_count=api_call_count, api_start_time=api_start_time, api_kwargs=api_kwargs,
            error_type="InvalidAPIResponse", error_message=_refused[1],
            status_code=refused_response_status(response),
            retry_count=retry_count, max_retries=max_retries, retryable=False, reason=PERSISTENT_REJECTED,
        )
        agent._flush_status_buffer()
        agent._persist_session(messages, conversation_history)
        return _verdict("return", refused_persistent_result(_refused, messages, api_call_count))
    response_invalid, error_details = validate_response_shape(agent, response)
    if response_invalid:
        if repetition_retry is not None:
            _reject_recovery_response(
                agent, response, messages=messages, api_call_count=api_call_count,
                api_duration=api_duration, compression_attempts=compression_attempts,
                max_compression_attempts=max_compression_attempts,
                detail="The recovery did not return a valid provider response.")
        # Charge the original route before retry/fallback, without pricing discarded context.
        if agent.api_mode == "chat_completions" and is_metered_empty_completion(response):
            record_response_usage(
                agent, response, messages=messages, api_call_count=api_call_count,
                api_duration=api_duration, compression_attempts=compression_attempts,
                max_compression_attempts=max_compression_attempts, accepted=False,
            )
        _iv = retry_invalid_response(
            agent, response=response, error_details=error_details, _retry=_retry,
            thinking_spinner=thinking_spinner, messages=messages, api_messages=api_messages,
            api_kwargs=api_kwargs, active_system_prompt=active_system_prompt,
            conversation_history=conversation_history, retry_count=retry_count,
            max_retries=max_retries, compression_attempts=compression_attempts,
            api_call_count=api_call_count, api_request_id=api_request_id,
            api_start_time=api_start_time, api_duration=api_duration,
            effective_task_id=effective_task_id, turn_id=turn_id,
        )
        thinking_spinner = _iv.thinking_spinner
        active_system_prompt = _iv.active_system_prompt
        retry_count = _iv.retry_count
        compression_attempts = _iv.compression_attempts
        if _iv.action != "fallthrough":
            return _verdict(_iv.action, _iv.result)

    agent._turn_received_provider_response = True
    # The route answered: an outage it was parked on is over, even when the answer is a truncated partial or a
    # refusal that continues or returns before normalization (agent/provider_outage_budget.py).
    note_model_response(agent)
    request_accepted(agent)
    # The reasoning this accepted request carried (a one-shot override or an omission included): a
    # voice turn's same-runtime review fork resends it (voice_turn_route.end_voice_turn_route).
    agent._accepted_wire_reasoning = getattr(agent, "_wire_reasoning_config", None)
    end_auth_episodes(agent)
    # Every row this response becomes (truncation fragments and Codex incomplete interims are built
    # before record_response_usage runs) is stamped with THIS response's reasoning count, never a
    # previous response's.
    from agent.turn_usage import note_response_reasoning_tokens
    note_response_reasoning_tokens(agent, response)
    finish_reason, _blank_stop = _derive_finish_reason(agent, response, messages)
    from hermes_cli.observability.shared_metrics_harness import record_reply_finish
    record_reply_finish(agent, response, finish_reason)

    # Refused and length-stopped responses leave through the branches below (which also persist
    # the session) yet were billed like any other: book them in the ledger now. Their output is
    # dropped or reworked, so they never feed the compressor or the context anchor.
    # A blank stop goes to the empty-response retry/terminal path: same, ledger only.
    _ledger_only = finish_reason in ("content_filter", "length") or _blank_stop
    if _ledger_only:
        _book_ledger_only(
            agent, response, messages=messages, api_call_count=api_call_count,
            api_duration=api_duration, compression_attempts=compression_attempts,
            max_compression_attempts=max_compression_attempts,
        )
    if repetition_retry is not None:
        _check_recovery_finish_reason(
            agent, response, finish_reason=finish_reason, ledger_only=_ledger_only,
            messages=messages, api_call_count=api_call_count, api_duration=api_duration,
            compression_attempts=compression_attempts, max_compression_attempts=max_compression_attempts)

    # HTTP-200 refusals are deterministic: one fallback try, else return the refusal.
    if finish_reason == "content_filter":
        from agent.interrupt_control import note_model_response as _note_steer_response
        _note_steer_response(agent)
        _rv = handle_content_policy_refusal(
            agent, response, _retry, thinking_spinner=thinking_spinner, messages=messages,
            api_messages=api_messages, api_kwargs=api_kwargs,
            active_system_prompt=active_system_prompt, conversation_history=conversation_history,
            api_call_count=api_call_count, effective_task_id=effective_task_id, turn_id=turn_id,
            api_request_id=api_request_id, api_start_time=api_start_time, retry_count=retry_count,
            max_retries=max_retries, current_turn_user_idx=current_turn_user_idx,
            route_attempts=route_attempts,
        )
        thinking_spinner = None
        active_system_prompt = _rv.active_system_prompt
        if _rv.action == "return":
            return _verdict("return", _rv.result)
        retry_count = 0
        compression_attempts = 0
        return _verdict("break")

    if finish_reason == "length":
        _tv = recover_from_truncation(
            agent, response, finish_reason, _retry, messages=messages,
            conversation_history=conversation_history, api_kwargs=api_kwargs,
            api_call_count=api_call_count, effective_task_id=effective_task_id,
            current_turn_user_idx=current_turn_user_idx,
            length_continue_retries=length_continue_retries,
            truncated_response_parts=truncated_response_parts,
            truncated_tool_call_retries=truncated_tool_call_retries, retry_count=retry_count,
            compression_attempts=compression_attempts,
        )
        messages = _tv.messages
        length_continue_retries = _tv.length_continue_retries
        truncated_response_parts = _tv.truncated_response_parts
        truncated_tool_call_retries = _tv.truncated_tool_call_retries
        retry_count = _tv.retry_count
        compression_attempts = _tv.compression_attempts
        if _tv.action in ("return", "break", "continue"):
            return _verdict(_tv.action, _tv.result)

    # Fold provider usage into compressor / anchors / session counters / state.db
    # (agent/turn_usage.py). A rearmed budget also clears the preflight-block latch.
    # A length fall-through (unreachable in practice) was already booked above: never twice.
    if not _ledger_only:
        _usage_outcome = record_response_usage(
            agent, response, messages=messages, api_call_count=api_call_count,
            api_duration=api_duration, compression_attempts=compression_attempts,
            max_compression_attempts=max_compression_attempts,
        )
        from agent.turn_repetition_recovery import _mark_recovery_usage_booked
        _mark_recovery_usage_booked(response)
        compression_attempts = _usage_outcome.compression_attempts
        if _usage_outcome.rearmed:
            _preflight_compression_blocked = False
            _last_preflight_pressure = None
    # Arm a bounded replay (smallest output cap) of THIS request before the clock's guaranteed window
    # ends, so a tool round longer than the TTL does not turn the next request into a full-price cache write.
    if repetition_retry is None:
        start_prompt_cache_warming(agent, api_kwargs, response)

    _retry.has_retried_429 = False
    # Clearing Nous rate-limit state proves the limit reset so other sessions may resume.
    if agent.provider == "nous":
        try:
            from agent.nous_rate_guard import clear_nous_rate_limit, on_chatgpt_plan
            from hermes_cli.anon_auth import is_anonymous_agent
            if not on_chatgpt_plan(agent.api_key, agent.model):
                clear_nous_rate_limit(anonymous=is_anonymous_agent(agent))
        except Exception:
            pass
    from agent import relay_llm

    relay_llm.complete_logical_call(api_request_id, outcome="success")
    agent._touch_activity(f"API call #{api_call_count} completed")
    return _verdict("break")


@dataclass
class InvalidResponseVerdict:
    """``action``: ``"continue"`` (retry the API call after backoff), ``"break"`` (fallback
    armed / redirect pending) or ``"return"`` (``result``: terminal invalid-response result or
    interrupt during backoff). Rebinds ``thinking_spinner``/``active_system_prompt``/
    ``retry_count``/``compression_attempts``."""

    action: str
    thinking_spinner: Any
    active_system_prompt: Any
    retry_count: Any
    compression_attempts: Any
    result: Optional[dict[str, Any]] = None


def retry_invalid_response(
    agent: Any, *, response: Any, error_details: Any, _retry: Any, thinking_spinner: Any,
    messages: Any, api_messages: Any, api_kwargs: Any, active_system_prompt: Any,
    conversation_history: Any, retry_count: Any, max_retries: Any, compression_attempts: Any,
    api_call_count: Any, api_request_id: Any, api_start_time: Any, api_duration: Any,
    effective_task_id: Any, turn_id: Any,
) -> InvalidResponseVerdict:
    """Malformed/empty provider response: fire the error hook, stop the spinner, eager
    fallback (empty responses often mean rate limiting), terminal result at max retries,
    else jittered backoff that preserves a pending redirect."""
    from agent.conversation_loop import _arm_fallback_restart
    from agent.retry_utils import jittered_backoff
    from agent.turn_interrupt_exit import interruptible_backoff_sleep
    from agent.turn_recovery import describe_invalid_response
    from agent.turn_recovery_codex import classify_codex_soft_failure

    def _verdict(action: str, result: Optional[dict[str, Any]] = None) -> InvalidResponseVerdict:
        return InvalidResponseVerdict(
            action=action, thinking_spinner=thinking_spinner,
            active_system_prompt=active_system_prompt, retry_count=retry_count,
            compression_attempts=compression_attempts, result=result,
        )

    agent._invoke_api_request_error_hook(
        task_id=effective_task_id, turn_id=turn_id, api_request_id=api_request_id,
        api_call_count=api_call_count, api_start_time=api_start_time, api_kwargs=api_kwargs,
        error_type="InvalidAPIResponse",
        error_message=", ".join(error_details) or "Invalid API response",
        status_code=getattr(getattr(response, "error", None), "code", None),
        retry_count=retry_count, max_retries=max_retries, retryable=True, reason="invalid_response",
    )
    # Retry status is buffered and only surfaced if every retry+fallback exhausts.
    thinking_spinner = stop_thinking_spinner(agent, thinking_spinner)

    # Codex reports quota exhaustion as HTTP 200 ``status=failed`` — the SDK never raises, so the
    # exception path's credential-pool rotation never sees it. Same-provider recovery for the
    # pool-recoverable reasons FIRST (a healthy sibling account beats burning cross-provider
    # fallback); content-policy and other failures keep the fallback/retry path (#24159).
    _soft, _soft_ctx = classify_codex_soft_failure(agent, response)
    if _soft is not None and (_soft.reason in (FailoverReason.rate_limit, FailoverReason.billing) or _soft.is_auth):
        _recovered, _retry.has_retried_429 = agent._recover_with_credential_pool(
            status_code=None, has_retried_429=_retry.has_retried_429, classified_reason=_soft.reason,
            error_context=_soft_ctx, billing_unverified=_soft.billing_unverified,
        )
        if _recovered:
            agent._buffer_diagnostic_status(f"🔄 Codex soft failure ({_soft.reason.value}) — switched to the next pool credential, retrying...")
            return _verdict("continue")
    retry_count += 1

    # Eager fallback: empty/malformed responses often mean rate limiting.
    if agent._fallback_index < len(agent._fallback_chain):
        agent._buffer_diagnostic_status("⚠️ Empty/malformed response — switching to fallback...")
    if agent._try_activate_fallback():
        # The buffered status above is dropped once the fallback answers: log the trigger (#152101).
        logger.warning("%sInvalid API response (%s) — switched to fallback", agent.log_prefix, ", ".join(error_details))
        active_system_prompt = _arm_fallback_restart(
            agent, api_messages, active_system_prompt, _retry)
        retry_count = 0
        compression_attempts = 0
        return _verdict("break")

    error_msg, provider_name, _failure_hint = describe_invalid_response(
        agent, response, api_duration
    )
    agent._buffer_vprint(f"⚠️  Invalid API response (attempt {retry_count}/{max_retries}): {', '.join(error_details)}")
    agent._buffer_vprint(f"   🏢 Provider: {provider_name}")
    agent._buffer_vprint(f"   📝 Provider message: {agent._clean_error_message(error_msg)}")
    agent._buffer_vprint(f"   ⏱️  {_failure_hint}")

    if retry_count >= max_retries:
        if agent._has_pending_fallback():
            agent._buffer_diagnostic_status(f"⚠️ Max retries ({max_retries}) for invalid responses — trying fallback...")
        if agent._try_activate_fallback():
            active_system_prompt = _arm_fallback_restart(
                agent, api_messages, active_system_prompt, _retry)
            retry_count = 0
            compression_attempts = 0
            return _verdict("break")
        # Terminal — flush buffered retry trace so user sees what happened.
        agent._flush_status_buffer()
        agent._emit_diagnostic_status(f"❌ Max retries ({max_retries}) exceeded for invalid responses. Giving up.")
        logger.error("%sInvalid API response after %d retries.", agent.log_prefix, max_retries)
        agent._persist_session(messages, conversation_history)
        # "model=<id>" is describe_invalid_response's OpenRouter fallback, not a provider name.
        _label = (
            provider_label_for(agent.provider)
            if provider_name in ("Unknown", "") or provider_name.startswith("model=")
            else provider_name
        )
        _final_response = site_copy(
            "invalid_response", label=_label, attempts=max_retries, detail=_failure_hint,
        )
        return _verdict("return", stamp_failure({
            "final_response": _final_response,
            "messages": messages,
            "completed": False,
            "api_calls": api_call_count,
            "error": f"Invalid API response after {max_retries} retries: {_failure_hint}",
            "failed": True,
        }, invalid_response_failure_reason(response), True))

    wait_time = jittered_backoff(retry_count, base_delay=5.0, max_delay=120.0)
    agent._buffer_vprint(f"⏳ Retrying in {wait_time:.1f}s ({_failure_hint})...")
    logger.warning("Invalid API response (retry %d/%d): %s | Provider: %s", retry_count, max_retries, ', '.join(error_details), provider_name)

    # A redirect cancels only the live request; the helper preserves the pending
    # correction (restart_with_redirected_messages) instead of clear_interrupt()-ing it.
    _interrupted = interruptible_backoff_sleep(
        agent, wait_time, _retry, messages=messages, conversation_history=conversation_history,
        api_call_count=api_call_count,
        abort_message="Interrupt detected during retry wait, aborting.",
        interrupt_text=f"Operation interrupted during retry ({_failure_hint}, attempt {retry_count}/{max_retries}).",
        activity_label=f"retry backoff ({retry_count}/{max_retries})",
    )
    if _interrupted is not None:
        return _verdict("return", _interrupted)
    if _retry.restart_with_redirected_messages:
        return _verdict("break")  # rebuild this iteration from the correction
    return _verdict("continue")
