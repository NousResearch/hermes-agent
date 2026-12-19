"""Overflow recovery for the conversation turn loop: 413 payload-too-large and
context-length errors after ``classify_api_error``.

Each path either compresses and signals a restart, defers softly (compression lock /
transient block), or ends the turn with a typed result. Nothing here imports
``agent.conversation_loop`` at module level (cycle); loop-internal helpers and the token
estimators that tests patch on the loop module are imported lazily inside the handlers.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from agent.conversation_compression import (
    COMPRESSION_RETRY_MESSAGES_STATUS_TEMPLATE, COMPRESSION_RETRY_TOKENS_STATUS_TEMPLATE,
    COMPRESSION_RETRY_TOO_LARGE_STATUS_TEMPLATE, compression_blocked_transiently,
    compression_skipped_due_to_lock, context_compression_timed_out,
)
from agent.conversation_compression_image_shrink import (
    apply_cached_image_shrinks, compute_payload_image_target_bytes,
    has_cached_image_shrinks, parse_payload_limit_bytes,
    shrink_and_cache_image_parts,
)
from agent.error_classifier import FailoverReason
from agent.message_sanitization import serialized_messages_bytes
from agent.model_metadata import (
    get_context_length_from_provider_error, is_output_cap_error,
    parse_available_output_tokens_from_error,
)
from agent.model_metadata_cache import parse_prompt_tokens_from_error
from agent.process_transport import is_local_server
from agent.turn_failure_copy import site_copy, stamp_failure
from agent.turn_interrupt_exit import (
    end_turn_on_compression_interrupt, is_interrupt_requested, restart_after_compression,
)
from agent.turn_retry_state import TurnRetryState

logger = logging.getLogger("agent.conversation_loop")

_RETRY_HINT = "   💡 Try /new to start a fresh conversation, or /compress to retry compression."

_AttemptKind = Literal["payload_too_large", "context_overflow"]
_ATTEMPT_EXHAUSTED: dict[_AttemptKind, tuple[str, str]] = {
    "payload_too_large": (
        "❌ Max compression attempts ({cap}) reached for payload-too-large error.",
        "%s413 compression failed after %d attempts.",
    ),
    "context_overflow": ("❌ Max compression attempts ({cap}) reached.", "%sContext compression failed after %d attempts."),
}

# A provider "context exceeded" whose request (incl. the output reservation) is under this share
# of the known window is not explained by the transcript; the rough estimator is ±30%, so a real
# overflow (request ≈ window) never lands below half.
_UNEXPLAINED_REJECTION_FRACTION = 0.5

# Worst-case BPE token density relative to estimate_tokens_rough (4 bytes/token -> at most
# 1 token per UTF-8 byte). Multiplying the conversation estimate by this gives a conservative
# upper bound on real conversation tokens so dense tool output is never misattributed to the floor.
_WORST_CASE_MESSAGE_TOKEN_MULTIPLIER = 4
# Rough local estimates are ~±30%; discounting the fixed-floor estimate by this factor tests
# whether the floor still fills the usable window even at the upper edge of rough overestimation.
_FLOOR_ESTIMATE_CONSERVATIVE_FACTOR = 0.7
# When the provider gave no measured token count and the local fixed-floor estimate meets the
# usable window, skip pre-compression only when even the 1-byte/token upper bound on the
# conversation is negligible relative to the usable input window.
_NEGLIGIBLE_CONVERSATION_FRACTION = 0.02
_NEGLIGIBLE_CONVERSATION_MIN_TOKENS = 512

_MINIMAX_ANTHROPIC_URLS = ("https://api.minimax.io/anthropic", "https://api.minimaxi.com/anthropic")


@dataclass(frozen=True)
class _RequestFloor:
    """Breakdown of the incompressible request floor (system prompt + prefill + tools + max_tokens)."""

    window: int
    prompt_floor: int
    output_reserve: int
    messages_tokens: int
    measured_input: Optional[int]
    proves_incompressible: bool
    floor_meets_window: bool


def _output_reserve(agent: Any) -> int:
    raw = getattr(agent, "max_tokens", None)
    if raw is None or isinstance(raw, bool):
        return 0
    try:
        return max(0, int(raw))
    except (TypeError, ValueError):
        return 0


def _split_wire_request(st: _Recovery) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Partition ``st.api_messages`` into incompressible fixed rows (system + ephemeral prefill)
    and compressible conversation rows."""
    api_msgs = st.api_messages if isinstance(st.api_messages, list) else []
    system_rows = [m for m in api_msgs if isinstance(m, dict) and m.get("role") == "system"]
    non_system = [m for m in api_msgs if not (isinstance(m, dict) and m.get("role") == "system")]
    prefill = getattr(st.agent, "prefill_messages", None)
    prefill_n = len(prefill) if isinstance(prefill, list) else 0
    canonical_n = len(st.messages) if isinstance(st.messages, list) else 0
    prefill_slice = min(prefill_n, max(0, len(non_system) - canonical_n))
    return system_rows + non_system[:prefill_slice], non_system[prefill_slice:]


def _analyze_request_floor(
    st: _Recovery, *, window: Any, output_reserve: int, input_estimate: int, error_msg: str,
) -> Optional[_RequestFloor]:
    """Evaluate whether the incompressible request floor (system prompt + prefill + tool schemas
    + ``max_tokens`` output reservation) already fills ``window`` so compression cannot make the
    request fit. Returns None when the window is invalid or the request is below it."""
    if not (isinstance(window, int) and not isinstance(window, bool) and window > 0):
        return None
    measured_input = parse_prompt_tokens_from_error(error_msg)
    fixed_rows, conversation_rows = _split_wire_request(st)
    tools = st.agent.tools or None
    has_fixed_input = bool(fixed_rows or tools)
    effective_total = (measured_input if measured_input is not None else input_estimate) + output_reserve
    # Short-circuit before running extra estimators when output_reserve fits AND either there is
    # no fixed prompt overhead or the whole request sits below the window.
    if output_reserve < window and (not has_fixed_input or effective_total < window):
        return None

    from agent.model_metadata import (
        _count_image_tokens, audio_context_tokens,
        estimate_messages_tokens_rough, estimate_request_tokens_rough,
    )

    fixed_input_est = estimate_request_tokens_rough(fixed_rows, tools=tools) if has_fixed_input else 0
    if conversation_rows:
        messages_est = estimate_messages_tokens_rough(conversation_rows)
    elif st.messages and output_reserve >= window:
        messages_est = estimate_messages_tokens_rough(st.messages)
    else:
        messages_est = 0

    if output_reserve >= window:
        prompt_floor = max(0, (measured_input - messages_est) if measured_input is not None else fixed_input_est)
        return _RequestFloor(
            window=window, prompt_floor=prompt_floor, output_reserve=output_reserve,
            messages_tokens=messages_est, measured_input=measured_input,
            proves_incompressible=True, floor_meets_window=True,
        )

    conversation_has_media = any(
        _count_image_tokens(m, 1) > 0 or audio_context_tokens(m) > 0
        for m in conversation_rows if isinstance(m, dict)
    )
    usable_input_window = window - output_reserve
    messages_upper_bound = messages_est * _WORST_CASE_MESSAGE_TOKEN_MULTIPLIER

    if measured_input is not None:
        prompt_floor = max(0, measured_input - messages_est)
        measured_floor_lower = measured_input - messages_upper_bound
        # Fixed system prompt + tool schemas can only explain a floor overflow when the local
        # fixed-input estimate is at least half the usable window (same ±30–50% plausibility bound
        # as _UNEXPLAINED_REJECTION_FRACTION; a 40-token prompt cannot tokenize to 200K tokens).
        fixed_plausible = fixed_input_est >= usable_input_window * _UNEXPLAINED_REJECTION_FRACTION
        media_safe = not conversation_has_media or (
            fixed_input_est * _FLOOR_ESTIMATE_CONSERVATIVE_FACTOR >= usable_input_window
        )
        proves_incompressible = fixed_plausible and measured_floor_lower >= usable_input_window and media_safe
        floor_meets_window = (
            fixed_plausible
            and media_safe
            and (
                measured_floor_lower >= usable_input_window
                or (prompt_floor >= usable_input_window and fixed_input_est >= usable_input_window)
            )
        )
    else:
        prompt_floor = fixed_input_est
        negligible_budget = min(
            usable_input_window // 10,
            max(
                _NEGLIGIBLE_CONVERSATION_MIN_TOKENS,
                int(usable_input_window * _NEGLIGIBLE_CONVERSATION_FRACTION),
            ),
        )
        proves_incompressible = (
            fixed_input_est >= usable_input_window
            and not conversation_has_media
            and (
                fixed_input_est * _FLOOR_ESTIMATE_CONSERVATIVE_FACTOR >= usable_input_window
                or messages_upper_bound <= negligible_budget
            )
        )
        floor_meets_window = fixed_input_est >= usable_input_window and not conversation_has_media

    return _RequestFloor(
        window=window, prompt_floor=prompt_floor, output_reserve=output_reserve,
        messages_tokens=messages_est, measured_input=measured_input,
        proves_incompressible=proves_incompressible, floor_meets_window=floor_meets_window,
    )


def _fail_request_floor(st: _Recovery, floor: _RequestFloor, error_msg: str) -> OverflowVerdict:
    """Fail fast with honest attribution separating prompt overhead from ``max_tokens`` output
    reservation, stamping ``request_floor_exceeds_window`` so the gateway keeps the turn."""
    agent = st.agent
    basis = (
        f"server counted {floor.measured_input:,} prompt tokens; conversation is ~{floor.messages_tokens:,}"
        if floor.measured_input is not None
        else f"local estimate; conversation is ~{floor.messages_tokens:,}"
    )
    total_floor = floor.prompt_floor + floor.output_reserve

    if floor.output_reserve >= floor.window:
        copy = site_copy(
            "output_reserve_exceeds_window",
            model=agent.model,
            window=floor.window,
            output_reserve=floor.output_reserve,
            prompt_floor=floor.prompt_floor,
        )
        notices = (
            f"❌ Configured max_tokens={floor.output_reserve:,} alone fills the {floor.window:,}-token "
            f"window (prompt overhead ~{floor.prompt_floor:,}, conversation ~{floor.messages_tokens:,}).",
            "   💡 Lower max_tokens (or check the endpoint's default output token limit), "
            "raise model.context_length (or the server's context size), or pick a model with a bigger window.",
        )
    elif floor.prompt_floor >= floor.window:
        output_note = f"; plus {floor.output_reserve:,} reserved for max_tokens" if floor.output_reserve > 0 else ""
        copy = site_copy(
            "prompt_overhead_exceeds_window",
            model=agent.model,
            window=floor.window,
            prompt_floor=floor.prompt_floor,
            basis=basis,
            output_note=output_note,
        )
        notices = (
            f"❌ Fixed prompt overhead is ~{floor.prompt_floor:,} tokens ({basis}{output_note}) — "
            f"exceeding the {floor.window:,}-token window before any conversation is added.",
            "   💡 The system prompt + enabled tool schemas alone exceed the window. Reduce the enabled "
            "tools/toolsets, raise model.context_length (or the server's context size), or pick a model "
            "with a bigger window.",
        )
    else:
        copy = site_copy(
            "request_floor_with_output_exceeds_window",
            model=agent.model,
            window=floor.window,
            total_floor=total_floor,
            prompt_floor=floor.prompt_floor,
            output_reserve=floor.output_reserve,
            basis=basis,
        )
        notices = (
            f"❌ Fixed request floor is ~{total_floor:,} tokens (~{floor.prompt_floor:,} system prompt + "
            f"tool schemas, plus max_tokens={floor.output_reserve:,}; {basis}) — already at/over the "
            f"{floor.window:,}-token window before any conversation is added.",
            "   💡 Lower max_tokens (or check the endpoint's default output token limit), reduce the enabled "
            "tools/toolsets, raise model.context_length (or the server's context size), or pick a model "
            "with a bigger window.",
        )

    return st.fail_turn(
        copy,
        notices=notices,
        log=(
            "%sIncompressible request floor exceeds window "
            "(prompt_floor=~%s, max_tokens=%s, conversation=~%s, measured_input=%s, window=%s); "
            "not blaming conversation: %s",
            agent.log_prefix,
            f"{floor.prompt_floor:,}",
            f"{floor.output_reserve:,}",
            f"{floor.messages_tokens:,}",
            f"{floor.measured_input:,}" if floor.measured_input is not None else "none",
            f"{floor.window:,}",
            error_msg[:200],
        ),
        # Explicit non-overflow setup code (in SITE_FAILURE_CODES): the gateway keeps the turn
        # and persists transcript/session_meta even though the copy mentions context size/window.
        reason="request_floor_exceeds_window",
    )


def _pass_proved_nothing(agent: Any) -> bool:
    """The last compaction pass aborted (summariser failure, configured abort, overload) or hit the
    host timeout, so it did not show the history cannot shrink. Plugin ContextEngines may not
    declare the flag, hence getattr."""
    return (
        getattr(agent.context_compressor, "_last_compress_aborted", False) is True
        or context_compression_timed_out(agent)
    )


def _payload_too_large_verdict(user_dominates: bool) -> dict[str, Any]:
    """``fail_turn`` kwargs for a 413 that compaction could not fix (#167519): a fresh session only
    when prior turns are most of the bytes."""
    return {
        "compression_exhausted": not user_dominates,
        "reason": (FailoverReason.payload_too_large if user_dominates else FailoverReason.context_overflow).value,
    }


def _summary_server_failure_aborted(agent: Any, *, correlated_only: bool = False) -> bool:
    """True when THIS compression pass aborted on a transient summary-route server error
    (``correlated_only``: only when attempt telemetry proves it)."""
    compressor = getattr(agent, "context_compressor", None)
    if (
        getattr(compressor, "_last_compress_aborted", False) is not True
        or getattr(compressor, "_last_summary_server_failure", False) is not True
    ):
        return False
    attempt_id = getattr(agent, "_compression_attempt_id", None)
    telemetry = getattr(compressor, "_last_compression_telemetry", None)
    if isinstance(attempt_id, str) and isinstance(telemetry, dict):
        return telemetry.get("attempt_id") == attempt_id and telemetry.get("failure_class") == "summary_server_failure"
    return not correlated_only


@dataclass
class OverflowVerdict:
    """Outcome of ``recover_from_overflow``.

    ``action`` is one of ``"return"`` (end the turn with ``result``), ``"break"``
    (restart the API call — a ``_retry.restart_with_*`` flag is set), ``"continue"``
    (retry the call immediately) or ``"fallthrough"`` (not an overflow error, or
    overflow recovery declined — continue generic error handling). The remaining
    fields are the loop locals the handler may have rebound."""

    action: str
    result: Optional[dict[str, Any]]
    messages: list[dict[str, Any]]
    active_system_prompt: Any
    conversation_history: Any
    approx_tokens: int
    compression_attempts: int
    provider_overflow_recovery_pending: bool
    is_context_length_error: bool


@dataclass(kw_only=True)
class _Recovery(OverflowVerdict):
    """Working state shared by the overflow sub-handlers — the verdict itself, plus the
    read-only call context; handlers mutate the loop-local fields and ``done()`` stamps
    the action."""

    agent: Any
    api_messages: Any
    system_message: Any
    effective_task_id: Any
    api_call_count: int
    max_compression_attempts: int
    overflow_reason: Optional[str] = None  # the classifier's reason, recorded on each compression attempt
    action: str = "fallthrough"
    result: Optional[dict[str, Any]] = None
    provider_overflow_recovery_pending: bool = False
    is_context_length_error: bool = False

    def done(self, action: str, result: Optional[dict[str, Any]] = None) -> OverflowVerdict:
        self.action, self.result = action, result
        return self

    def fail_turn(
        self, final_response: str, *, notices: tuple = (), log: Optional[tuple] = None,
        compression_exhausted: bool = False, reason: str = "context_overflow",
        retryable: bool = False, **extra: Any,
    ) -> OverflowVerdict:
        """End the turn as failed/partial. ``notices`` flush the buffered retry trace
        first so the user sees what compression attempts were made. Within overflow
        recovery, only an overflow of the session's own history (a context overflow, or a 413
        whose bytes are mostly prior turns) passes ``compression_exhausted``; the gateway then
        moves future input off the session. It is dropped when the last compaction pass proved
        nothing (aborted or timed out), and every other failure keeps the session."""
        agent = self.agent
        if notices:
            agent._flush_status_buffer()
            for line in notices:
                agent._vprint(f"{agent.log_prefix}{line}", force=True, diagnostic=True)
        if log:
            logger.error(*log)
        agent._persist_session(self.messages, self.conversation_history)
        result = stamp_failure({
            "final_response": final_response,
            "messages": self.messages,
            "completed": False,
            "api_calls": self.api_call_count,
            "error": final_response,
            "partial": True,
            "failed": True,
        }, reason, retryable)
        if compression_exhausted and not _pass_proved_nothing(agent):
            result["compression_exhausted"] = True
        result.update(extra)
        return self.done("return", result)

    def count_attempt(self, kind: _AttemptKind, *, compression_exhausted: bool, **verdict: Any) -> Optional[OverflowVerdict]:
        """Bump ``compression_attempts``; once the cap is exceeded, return the terminal verdict with
        the caller's ``compression_exhausted`` (and any other ``fail_turn`` kwargs in ``verdict``)."""
        self.compression_attempts += 1
        cap = self.max_compression_attempts
        if self.compression_attempts <= cap:
            return None
        notice_tpl, log_tpl = _ATTEMPT_EXHAUSTED[kind]
        return self.fail_turn(
            site_copy(kind, model=self.agent.model),
            notices=(notice_tpl.format(cap=cap), _RETRY_HINT),
            log=(log_tpl, self.agent.log_prefix, cap),
            compression_exhausted=compression_exhausted, **verdict,
        )

    def stopped(self, _retry: TurnRetryState) -> OverflowVerdict:
        """End the turn for a Stop that landed during compaction or a request shrink."""
        stopped = end_turn_on_compression_interrupt(
            self.agent, _retry, messages=self.messages, conversation_history=self.conversation_history,
            api_call_count=self.api_call_count,
        )
        return self.done("break") if stopped is None else self.done("return", stopped)

    def compress(
        self, request_tokens: int, _retry: TurnRetryState, *, fail_on_timeout: bool = False,
    ) -> Optional[OverflowVerdict]:
        """One compression pass with the summary-failure cooldown bypassed (the
        provider proved the request doesn't fit). Returns ``None`` when history was
        compressed, or a soft-defer verdict when another path holds the compression
        lock or a timed guard no-oped the pass: the attempt is refunded and the turn
        ends WITHOUT ``compression_exhausted`` so the gateway does not auto-reset. With
        ``fail_on_timeout`` a host timeout (recovery spent its wait budget with no
        committed summary) ends the turn failed, since re-sending would hit the same
        overflow. A Stop that arrived during the pass wins over every verdict here."""
        from agent.conversation_compression import conversation_history_after_compression
        from agent.conversation_loop import _COMPRESSION_TIMEOUT_FINAL_RESPONSE, _compression_deferred_result

        agent = self.agent
        before = self.messages
        self.messages, self.active_system_prompt = agent._compress_context(
            before, self.system_message, approx_tokens=request_tokens,
            task_id=self.effective_task_id, bypass_cooldown=True, trigger="overflow",
            overflow_reason=self.overflow_reason,
        )
        if is_interrupt_requested(agent):
            self.conversation_history = conversation_history_after_compression(
                agent, self.messages, self.conversation_history
            )
            return self.stopped(_retry)
        # Rotation may abort with an adopted (grown, fully durable) parent: only correlated 5xx telemetry defers it.
        same, deferred = self.messages is before, None
        if same and compression_skipped_due_to_lock(agent):
            deferred = _compression_deferred_result(agent, self.messages, self.api_call_count)
        elif (same and compression_blocked_transiently(agent)) or _summary_server_failure_aborted(
            agent, correlated_only=not same,
        ):
            deferred = _compression_deferred_result(
                agent, self.messages, self.api_call_count, reason="transient_block",
            )
        if deferred is not None:
            self.compression_attempts -= 1
            agent._persist_session(self.messages, self.conversation_history if same else self.messages)
            return self.done("return", deferred)
        if fail_on_timeout and context_compression_timed_out(agent):
            return self.fail_turn(
                _COMPRESSION_TIMEOUT_FINAL_RESPONSE, turn_exit_reason="context_compression_timeout"
            )
        self.conversation_history = conversation_history_after_compression(
            agent, self.messages, self.conversation_history
        )
        return None

    def compress_scored_by_tokens(
        self, request_tokens: int, _retry: TurnRetryState, *, fail_on_timeout: bool = False,
    ) -> tuple[Optional[OverflowVerdict], bool, int]:
        """``compress`` scored in message count / tokens (context-overflow errors ARE
        token-budget errors). Same-message-count compression (tool-result pruning,
        in-place summarization) can shrink the request, so re-estimate rather than trust
        the array length. Returns ``(deferred_verdict, shrank, new_tokens)``."""
        from agent.model_metadata import estimate_messages_tokens_rough

        original_len = len(self.messages)
        original_tokens = estimate_messages_tokens_rough(self.messages)
        deferred = self.compress(request_tokens, _retry, fail_on_timeout=fail_on_timeout)
        if deferred is not None:
            return deferred, False, original_tokens
        messages = self.messages
        # Re-measure after compression. Same-message-count compression (tool-result pruning, in-place
        # summarization) can materially reduce request size without reducing the message array (#39550), and
        # — the image-dominated case — compaction's historical-media aging (#97160) can free megabytes of
        # base64 that the token estimate never counted. Bytes are the yardstick for a 413; tokens are kept
        # only for status display.
        # Re-estimate tokens after compression. Same-message-count compression (tool-result pruning,
        # in-place summarization) can materially reduce request size without reducing the message array.
        # (#39550)
        new_tokens = estimate_messages_tokens_rough(messages)
        shrank_tokens = new_tokens > 0 and new_tokens < original_tokens * 0.95
        if len(messages) < original_len:
            self.agent._buffer_diagnostic_status(COMPRESSION_RETRY_MESSAGES_STATUS_TEMPLATE.format(before=original_len, after=len(messages)))
        elif shrank_tokens:
            self.agent._buffer_diagnostic_status(COMPRESSION_RETRY_TOKENS_STATUS_TEMPLATE.format(before=original_tokens, after=new_tokens))
        return None, len(messages) < original_len or shrank_tokens, new_tokens

    def request_tokens(self) -> int:
        """Overhead-aware request size (msgs + tools + system) so LCM forced-overflow
        recovery arms on the TRUE request, not the tool-blind message count."""
        from agent.model_metadata import estimate_request_tokens_rough

        return estimate_request_tokens_rough(self.api_messages, tools=self.agent.tools or None)


_MAX_413_IMAGE_SHRINK_ATTEMPTS = 2


def _last_user_message_bytes(messages: Any) -> int:
    """Serialized byte size of the newest ``user`` message in ``messages``, or 0."""
    if not isinstance(messages, list):
        return 0
    for msg in reversed(messages):
        if isinstance(msg, dict) and msg.get("role") == "user":
            return serialized_messages_bytes([msg])
    return 0


def _effective_wire_messages(api_messages: Any, messages: Any) -> Any:
    """Prefer ``api_messages`` (which carries replayed/shrunk wire bytes); fall back to ``messages``."""
    return api_messages if isinstance(api_messages, list) and api_messages else messages


def _wire_equivalent_bytes(agent: Any, messages: Any) -> int:
    """Serialized bytes of ``messages`` reflecting any cached route-scoped image shrinks.

    Canonical ``messages`` stays copy-on-write untouched when 413 image shrink runs, so scoring
    post-compaction byte progress against raw canonical blobs would undercount text savings on
    a hybrid (large history + shrunk image) turn.
    """
    if not isinstance(messages, list) or not messages:
        return 0
    if not has_cached_image_shrinks(agent):
        return serialized_messages_bytes(messages)
    wire_copy = [dict(m) if isinstance(m, dict) else m for m in messages]
    apply_cached_image_shrinks(agent, wire_copy)
    return serialized_messages_bytes(wire_copy)


def _current_user_exceeds_declared_limit(api_messages: Any, messages: Any, error_msg: str) -> bool:
    """True when the server reported a byte cap and the single newest user turn alone reaches it."""
    limit_bytes = parse_payload_limit_bytes(error_msg)
    if limit_bytes is None:
        return False
    wire = _effective_wire_messages(api_messages, messages)
    return _last_user_message_bytes(wire) >= limit_bytes


def _user_turn_dominates_payload(api_messages: Any, messages: Any) -> bool:
    """True when the newest user turn accounts for at least half of the request bytes.

    Used to distinguish an oversized single turn (e.g. giant pasted text or unshrinkable image)
    from a genuinely bloated multi-turn conversation so gateway recovery does not auto-reset a
    healthy session over one rejected message.
    """
    wire = _effective_wire_messages(api_messages, messages)
    total_bytes = serialized_messages_bytes(wire)
    if total_bytes <= 0:
        return False
    return _last_user_message_bytes(wire) >= total_bytes * 0.5


def _try_shrink_413_images(st: _Recovery, _retry: TurnRetryState, error_msg: str) -> Optional[OverflowVerdict]:
    """Shrink inline image data URLs before touching history compression on HTTP 413."""
    if _retry.payload_image_shrink_attempts >= _MAX_413_IMAGE_SHRINK_ATTEMPTS:
        return None
    total_api_bytes = serialized_messages_bytes(st.api_messages)
    target_bytes = compute_payload_image_target_bytes(
        st.api_messages,
        total_serialized_bytes=total_api_bytes,
        error_msg=error_msg,
        aggressive=(_retry.payload_image_shrink_attempts > 0),
    )
    if target_bytes is None:
        return None
    _retry.payload_image_shrink_attempts += 1
    shrank = shrink_and_cache_image_parts(
        st.agent,
        st.api_messages,
        target_bytes=target_bytes,
        force_jpeg=True,
        allow_partial=True,
    )
    if is_interrupt_requested(st.agent):
        return st.stopped(_retry)
    if not shrank:
        return None
    new_api_bytes = serialized_messages_bytes(st.api_messages)
    st.agent._buffer_diagnostic_status(
        f"📐 Request payload too large — shrank inline images "
        f"({total_api_bytes:,} → {new_api_bytes:,} bytes), retrying..."
    )
    return st.done("continue")


def _recover_payload_too_large(st: _Recovery, _retry: TurnRetryState, error_msg: str = "") -> OverflowVerdict:
    """413: shrink inline images first, then compress and retry. A 413 is a BYTE-size error, so
    progress is scored strictly in payload bytes — never message count or token estimates — and an
    oversized single user turn fails without triggering gateway session auto-reset."""
    from agent.model_metadata import estimate_messages_tokens_rough

    agent = st.agent
    shrunk_verdict = _try_shrink_413_images(st, _retry, error_msg)
    if shrunk_verdict is not None:
        return shrunk_verdict

    # A single user turn that already reaches the server's declared body cap cannot be rescued by
    # compressing prior turns; fail cleanly without wiping the healthy session.
    if _current_user_exceeds_declared_limit(st.api_messages, st.messages, error_msg):
        return st.fail_turn(
            site_copy("payload_too_large", model=agent.model),
            notices=("❌ This message alone exceeds the provider's request size limit — not compressing history.",),
            log=("%s413 payload too large: current user turn exceeds declared limit (%s).",
                 agent.log_prefix, error_msg[:200]),
            reason=FailoverReason.payload_too_large.value,
        )

    user_dominates = _user_turn_dominates_payload(st.api_messages, st.messages)
    exhausted = st.count_attempt("payload_too_large", **_payload_too_large_verdict(user_dominates))
    if exhausted is not None:
        return exhausted
    agent._buffer_diagnostic_status(
        f"⚠️  Request payload too large — compression attempt "
        f"{st.compression_attempts}/{st.max_compression_attempts}..."
    )

    messages = st.messages
    original_len = len(messages)
    # A 413 is a BYTE-size error, so this branch scores progress in BYTES of the serialized messages payload
    # — exact and free — never the token estimate. The estimator prices every image at a flat per-image
    # token cost (see estimate_messages_tokens_rough) so screenshots don't trigger premature compaction;
    # that deliberate byte-blindness means compaction can free megabytes of base64 (real case: two vision
    # results = 96.6% of the request body but ~3.7% of the estimate) while the token delta stays under any
    # threshold. Token-scored progress here burned all attempts on "no progress" and wedged the session
    # permanently. (#88960 / #47339)
    original_bytes = _wire_equivalent_bytes(agent, messages)
    deferred = st.compress(st.request_tokens(), _retry)
    if deferred is not None:
        return deferred

    # Re-measure: require a real byte drop (>= 5%) on 413, or a compaction that actually moves
    # a borderline request below the provider's declared byte cap. Dropping small prior turns
    # while an unshrinkable current payload stays over the cap must not loop and wipe the chat.
    messages = st.messages
    st.approx_tokens = estimate_messages_tokens_rough(messages)
    new_bytes = _wire_equivalent_bytes(agent, messages)
    limit_bytes = parse_payload_limit_bytes(error_msg)
    fits_declared_cap = limit_bytes is not None and 0 < new_bytes < original_bytes and new_bytes < limit_bytes
    if fits_declared_cap or (0 < new_bytes < original_bytes * 0.95):
        if len(messages) < original_len:
            agent._buffer_diagnostic_status(COMPRESSION_RETRY_MESSAGES_STATUS_TEMPLATE.format(before=original_len, after=len(messages)))
        else:
            agent._buffer_diagnostic_status(
                f"🗜️ Compressed {original_bytes:,} → {new_bytes:,} " f"payload bytes, retrying..."
            )
        stopped = restart_after_compression(
            agent, _retry, messages=messages, conversation_history=st.conversation_history,
            api_call_count=st.api_call_count,
        )
        return st.done("break") if stopped is None else st.done("return", stopped)

    stripped = agent._try_strip_image_parts_from_tool_messages(st.api_messages, remember_model=False)
    if is_interrupt_requested(agent):
        return st.stopped(_retry)
    if stripped:
        agent._buffer_diagnostic_status(
            "📐 Compression could not reduce the request further — "
            "removed retained vision payloads and retrying..."
        )
        return st.done("continue")

    user_dominates = _user_turn_dominates_payload(st.api_messages, st.messages)
    return st.fail_turn(
        site_copy("payload_too_large", model=agent.model),
        notices=("❌ Payload too large and cannot compress further.", _RETRY_HINT),
        log=("%s413 payload too large. Cannot compress further.", agent.log_prefix),
        **_payload_too_large_verdict(user_dominates),
    )


def _clamp_output_cap(st: _Recovery, _retry: TurnRetryState, available_out: int, old_ctx: int) -> OverflowVerdict:
    """Output-cap error ("max_tokens too large": input fits but input + max_tokens >
    window). The provider's available_tokens is the authoritative bound; also estimate
    the real request shape (API-only content) and use the smaller minus a margin."""
    agent = st.agent
    request_input_estimate = st.request_tokens()
    local_available_out = old_ctx - request_input_estimate
    if local_available_out > 0:
        safe_out = max(1, min(available_out, local_available_out) - 64)
    else:
        # Local estimate can overshoot; fall back to the provider-reported budget.
        safe_out = max(1, available_out - 64)
    agent._ephemeral_max_output_tokens = safe_out
    agent._buffer_vprint(
        f"⚠️  Output cap too large for current prompt — retrying with max_tokens={safe_out:,} "
        f"(provider_available={available_out:,}, estimated_request_tokens={request_input_estimate:,}; "
        f"context_length unchanged at {old_ctx:,})"
    )
    # Still count against compression_attempts so a recurring error can't loop forever.
    exhausted = st.count_attempt("context_overflow", compression_exhausted=False)
    if exhausted is not None:
        return exhausted
    # Also compress history so the retry doesn't spin on max_tokens alone; dropping the
    # middle window makes the total fit. Compression must never turn an output-cap error
    # fatal — on error, fall through and retry on max_tokens alone.
    try:
        deferred, _shrank, _new_tokens = st.compress_scored_by_tokens(request_input_estimate, _retry)
        if deferred is not None:
            return deferred
    except Exception:
        logger.warning(
            "%sOutput-cap compression hit an error; retrying on max_tokens only.", agent.log_prefix
        )
    _retry.restart_with_compressed_messages = True
    return st.done("break")


def _adopt_provider_context_limit(st: _Recovery, error_msg: str, old_ctx: int) -> Optional[int]:
    """Shrink context_length only when the provider reports the real limit; else keep
    the window and compress. Guessed probe tiers can turn a configured 1M window into
    256K/128K/64K. Returns the provider-reported limit, or ``None``."""
    from agent.model_metadata import save_provider_context_length

    agent = st.agent
    compressor = agent.context_compressor
    new_ctx = get_context_length_from_provider_error(error_msg, old_ctx)
    if new_ctx is not None:
        agent._buffer_vprint(f"Context limit detected from API: {new_ctx:,} tokens (was {old_ctx:,})")
        compressor.update_model(
            model=agent.model, context_length=new_ctx, base_url=agent.base_url,
            api_key=getattr(agent, "api_key", ""), provider=agent.provider, api_mode=agent.api_mode,
        )
        # Persist the provider-reported limit BEFORE compression/retry: rate limit,
        # missing usage, or restart must not lose confirmed metadata. Probe flags
        # remain a fallback if this write fails.
        save_provider_context_length(agent.model, agent.base_url, new_ctx, agent.provider)
        # Probe flags only on the built-in compressor (plugin engines manage their
        # own); provider-sourced value, so safe to cache.
        if hasattr(compressor, "_context_probed"):
            compressor._context_probed = True
            compressor._context_probe_persistable = True
        agent._buffer_vprint(f"⚠️  Context length exceeded — using provider limit: {old_ctx:,} → {new_ctx:,} tokens")
        return new_ctx

    is_minimax_provider = (
        (getattr(agent, "provider", "") or "").lower() in {"minimax", "minimax-cn"}
        or (getattr(agent, "base_url", "") or "").rstrip("/").lower().startswith(_MINIMAX_ANTHROPIC_URLS)
    )
    if is_minimax_provider and "context window exceeds limit (" in error_msg:
        agent._buffer_vprint(
            f"Provider reported overflow amount only; "
            f"keeping context_length at {old_ctx:,} tokens."
        )
    else:
        agent._buffer_vprint(
            f"⚠️  Context length exceeded, but provider did not report a max context length; "
            f"keeping context_length at {old_ctx:,} tokens."
        )
    return None


def _recover_context_length(st: _Recovery, _retry: TurnRetryState, error_msg: str) -> OverflowVerdict:
    """Context-length error. Two shapes: "prompt too long" = INPUT overflows the window
    (shrink context_length + compress); "max_tokens too large" = input fits but
    input + max_tokens > window (shrink the OUTPUT cap only)."""
    agent = st.agent
    old_ctx = agent.context_compressor.context_length

    available_out = parse_available_output_tokens_from_error(error_msg)
    if available_out is not None:
        return _clamp_output_cap(st, _retry, available_out, old_ctx)

    # Output-cap error with unparseable budget: compression can't help (input already
    # fits) and would death-loop on the same 400. Fail fast.
    if is_output_cap_error(error_msg):
        return st.fail_turn(
            "The requested output length exceeds the provider's output cap for this model, "
            "and the error did not state the allowed limit.",
            notices=(
                "❌ The provider rejected the request because the requested output length exceeds its "
                "output cap for this model, and the error did not state the allowed limit.",
                "   💡 Hermes has no user setting for the output cap — check the endpoint's default max output "
                "(completion) tokens for this model on the server or proxy. "
                "(This is an output-cap error, not a context overflow — compression cannot fix it.)",
            ),
            log=(
                f"{agent.log_prefix}Output-cap error not routed into compression "
                f"(max_tokens over provider cap): {error_msg[:200]}",
            ),
            # A request-parameter rejection, not a full conversation: the gateway keeps the turn (#134261).
            reason=FailoverReason.format_error.value,
        )

    new_ctx = _adopt_provider_context_limit(st, error_msg, old_ctx)

    # A rejection the transcript cannot explain (#114644): the request sits far below the window
    # Hermes knows for this model (after adopting any limit the server reported), so compressing
    # would destroy history for nothing. Single-slot local servers reject like this while ANOTHER
    # request — a background review from an earlier session — holds their context. Name that,
    # keep the turn retryable and transient: no "conversation too long", no gateway auto-reset.
    # Only when the server quoted NO measurement of its own: "prompt is too long: 233153 tokens
    # > 200000" is the server's count and beats the local estimate. Local endpoints only: a hosted
    # route has no shared slot, so the same rejection means its real window is smaller than the one
    # Hermes assumes, and "wait and /retry" would fail identically forever; compress instead.
    window = agent.context_compressor.context_length
    output_reserve = _output_reserve(agent)
    input_estimate = st.request_tokens()
    request_tokens = input_estimate + output_reserve

    # Before running compression, check whether the incompressible request floor (system prompt +
    # prefill + enabled tool schemas + configured max_tokens output reservation) already fills the
    # window so that no compressor or context engine can make it fit. When proven, fail fast with
    # honest component attribution and keep the session intact instead of no-oping into
    # compression_exhausted and auto-resetting on every attempt.
    floor = _analyze_request_floor(
        st, window=window, output_reserve=output_reserve, input_estimate=input_estimate, error_msg=error_msg,
    )
    if floor is not None and floor.proves_incompressible:
        return _fail_request_floor(st, floor, error_msg)

    if (
        is_local_server(agent.base_url, agent.provider)
        and not re.search(r"\d{4,}", error_msg)
        and isinstance(window, int) and window > 0
        and request_tokens < window * _UNEXPLAINED_REJECTION_FRACTION
    ):
        return st.fail_turn(
            site_copy("server_context_rejection", model=agent.model, tokens=request_tokens, window=window),
            notices=(
                f"❌ The server rejected the request as too large, but it is only ~{request_tokens:,} "
                f"tokens against a {window:,}-token window — not compressing.",
                "   💡 Wait a moment and /retry; another request on the same server (e.g. a background "
                "review) may have been holding its context.",
            ),
            log=(
                "%sProvider context rejection not explained by request size (~%s of %s tokens); "
                "skipping compression: %s", agent.log_prefix, f"{request_tokens:,}", f"{window:,}", error_msg[:200],
            ),
            reason=FailoverReason.server_error.value, retryable=True,
        )

    exhausted = st.count_attempt("context_overflow", compression_exhausted=True)
    if exhausted is not None:
        return exhausted
    agent._buffer_diagnostic_status(COMPRESSION_RETRY_TOO_LARGE_STATUS_TEMPLATE.format(
        tokens=st.approx_tokens, attempt=st.compression_attempts, cap=st.max_compression_attempts,
    ))

    deferred, shrank, new_tokens = st.compress_scored_by_tokens(input_estimate, _retry, fail_on_timeout=True)
    if deferred is not None:
        return deferred
    st.approx_tokens = new_tokens
    if shrank or (new_ctx and new_ctx < old_ctx):
        stopped = restart_after_compression(
            agent, _retry, messages=st.messages, conversation_history=st.conversation_history,
            api_call_count=st.api_call_count,
        )
        if stopped is not None:
            return st.done("return", stopped)
        # Rebuild the full request and force normal preflight to honor it; message
        # count alone doesn't prove system/tool-inclusive pressure fell.
        st.provider_overflow_recovery_pending = True
        return st.done("break")

    # Can't compress further and already at minimum tier.
    if floor is not None and floor.floor_meets_window and not _pass_proved_nothing(agent):
        return _fail_request_floor(st, floor, error_msg)
    return st.fail_turn(
        site_copy("context_overflow", model=agent.model),
        notices=(
            f"❌ The conversation is too long for the model ({new_tokens:,} tokens) and cannot be shrunk further.",
            _RETRY_HINT,
        ),
        log=("%sContext length exceeded: %s tokens. Cannot compress further.", agent.log_prefix, f"{new_tokens:,}"),
        compression_exhausted=True,
    )


def _request_rejection_hint(status_code: Optional[int], base_url: str) -> tuple[str, ...]:
    """Every registered profile's ``request_rejection_hint`` for this endpoint, whatever route reached
    it (a free tier is commonly reached as ``custom``)."""
    from providers import list_providers
    return tuple(line for profile in list_providers()
                 for line in profile.request_rejection_hint(status_code=status_code, base_url=base_url))


def recover_from_overflow(
    agent: Any, api_error: Exception, classified: Any, _retry: TurnRetryState, *,
    status_code: Optional[int], error_msg: str, wrapped_output_cap_budget: Optional[int],
    messages: list[dict[str, Any]], api_messages: Any, system_message: Any,
    active_system_prompt: Any, conversation_history: Any, approx_tokens: int,
    compression_attempts: int, max_compression_attempts: int, api_call_count: int,
    effective_task_id: Any,
) -> OverflowVerdict:
    """413 payload-too-large and context-length recovery (compress + retry, output-cap
    clamp, provider-reported context limit, endpoint hard-cap hints). Order is
    load-bearing: 413 is checked BEFORE the generic 4xx handler, and context-length
    errors (incl. relay-wrapped output-cap 429s) BEFORE non-retryable client errors.
    Compression progress is scored in payload BYTES for 413 (never the byte-blind token
    estimate) and in tokens/message count for context overflow."""
    st = _Recovery(
        agent=agent, api_messages=api_messages, system_message=system_message,
        effective_task_id=effective_task_id, api_call_count=api_call_count,
        max_compression_attempts=max_compression_attempts, messages=messages,
        active_system_prompt=active_system_prompt, conversation_history=conversation_history,
        approx_tokens=approx_tokens, compression_attempts=compression_attempts,
        overflow_reason=getattr(classified.reason, "value", None),
    )

    # An endpoint whose hard cap no recovery can meet (a provider profile's
    # ``request_rejection_hint``, whatever route reached it): say so.
    if isinstance(agent.base_url, str):
        for line in _request_rejection_hint(status_code, agent.base_url):
            agent._vprint(f"{agent.log_prefix}{line}", force=True, diagnostic=True)

    if classified.reason == FailoverReason.payload_too_large:
        return _recover_payload_too_large(st, _retry, error_msg)

    # Relay-wrapped output-cap 429s (parsed by the caller) go to the clamp, not
    # failover or generic retries. The classifier also covers 400/disconnect +
    # large-session heuristics.
    st.is_context_length_error = (
        # Check for context-length errors BEFORE generic 4xx handler. The classifier detects context
        # overflow from: explicit error messages, generic 400 + large session heuristic (#1630), and server
        # disconnect + large session pattern (#2153).
        classified.reason == FailoverReason.context_overflow
        or wrapped_output_cap_budget is not None
    )
    if st.is_context_length_error:
        return _recover_context_length(st, _retry, error_msg)
    return st.done("fallthrough")
