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

_MINIMAX_ANTHROPIC_URLS = ("https://api.minimax.io/anthropic", "https://api.minimaxi.com/anthropic")

# Deterministic-truncation budget: messages only (no system/tool overhead) under 85% of the
# provider-reported window, so request overhead and the estimator's ±30% error still fit.
_EMERGENCY_TRUNCATION_BUDGET_RATIO = 0.85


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
    # The provider-reported window adopted for this route (0 = none): an aborted overflow
    # compression may only fall back to deterministic truncation against an explicit
    # provider maximum, never a guessed one (#173101).
    provider_reported_limit: int = 0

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
            # A host-timeout pass may still leave a recoverable transcript when the server
            # quoted an explicit window: the caller runs emergency truncation instead of
            # ending a session that re-sending would only overflow again (#173101).
            if not self.provider_reported_limit:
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


def _emergency_truncation_plan(
    messages: list[dict[str, Any]], budget: int,
) -> Optional[tuple[int, int, int, int, int]]:
    """(new_messages, cut_idx, dropped_count, dropped_tokens, new_estimate) or None when no middle
    drop brings the messages under ``budget``: an oversized head or tail cannot be truncated
    into fit (that needs /new, not history destruction). Only ``user`` rows are drop boundaries —
    dropping from an orphan ``tool`` result or mid-tool assistant would break the wire contract."""
    from agent.model_metadata import estimate_messages_tokens_rough

    if len(messages) < 3 or estimate_messages_tokens_rough(messages) <= budget:
        return None
    head_end = 1
    user_indices = [i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "user"]
    if len(user_indices) < 2:
        return None
    total = estimate_messages_tokens_rough(messages)
    # Greedy newest-first tail: the longest run of whole user turns whose estimate fits the
    # budget; the tail may never consume the head rows (a cut below the head is not a
    # middle-drop at all).
    cut_idx = None
    tail_tokens = 0
    for i in range(len(user_indices) - 1, 0, -1):
        tail_tokens = estimate_messages_tokens_rough(messages[user_indices[i]:])
        if tail_tokens <= budget and user_indices[i] > head_end:
            cut_idx = user_indices[i]
            break
    if cut_idx is None or cut_idx <= head_end:
        return None
    new_messages = messages[:head_end] + messages[cut_idx:]
    new_estimate = estimate_messages_tokens_rough(new_messages)
    if new_estimate > budget:
        return None
    return new_messages, cut_idx, cut_idx - head_end, total - new_estimate, new_estimate


def _emit_truncation_warning(agent: Any, dropped_count: int, dropped_tokens: int, new_estimate: int, limit: int) -> None:
    """Loud, explicit notice of the emergency drop: uncompressed history is being lost as a
    last resort, so the user must see exactly what was sacrificed and why."""
    message = (
        f"⚠️  Compression produced no summary, so Hermes dropped the {dropped_count:,} oldest "
        f"conversation messages (~{dropped_tokens:,} tokens) to fit the provider's "
        f"{limit:,}-token context limit; the remaining history is ~{new_estimate:,} tokens. "
        "The dropped messages are unrecoverable — use /new for a clean session."
    )
    # One loud emission: the agent's warning channel when it has one, else the buffered
    # status line flushed immediately (never both — the user would see it twice).
    emit = getattr(agent, "_emit_warning", None)
    if callable(emit):
        emit(message)
        return
    buffer = getattr(agent, "_buffer_vprint", None)
    if callable(buffer):
        buffer(message)
        flush = getattr(agent, "_flush_status_buffer", None)
        if callable(flush):
            flush()


def _emergency_truncate_overflow(st: _Recovery, _retry: TurnRetryState, limit: int) -> OverflowVerdict:
    """Last resort when an overflow-triggered compression failed/aborted (ceiling exhausted,
    cancelled, zero chunks) and the server quoted an explicit window (#173101): deterministically
    drop the oldest middle turns under a budget the provider maximum leaves room for — keeping
    the system prompt's rows and the most recent tail — then restart the request. Without this
    the session is guaranteed-dead: every retry re-sends the identical oversized payload. Only
    ever runs against a provider-confirmed maximum (``st.provider_reported_limit``); an
    unexplained rejection keeps today's fail-closed verdict."""
    from agent.conversation_compression import conversation_history_after_compression, reset_context_compression_timeout_outcome
    from agent.model_metadata import estimate_messages_tokens_rough

    agent = st.agent
    output_reservation = max(0, int(getattr(agent, "max_tokens", 0) or 0))
    budget = int(limit * _EMERGENCY_TRUNCATION_BUDGET_RATIO) - output_reservation
    if budget <= 0:
        return None
    messages = st.messages
    estimate = estimate_messages_tokens_rough(messages)
    if estimate <= budget:
        # The adopted window already fits the current history (the server's measured input can
        # exceed the local rough estimate): nothing to drop, the corrected threshold is enough.
        return None
    plan = _emergency_truncation_plan(messages, budget)
    if plan is None:
        logger.error(
            "%sEmergency truncation could not fit the %s-token limit (history ~%s tokens; head or "
            "tail alone exceeds the budget); failing closed.", agent.log_prefix, f"{limit:,}", f"{estimate:,}",
        )
        return st.fail_turn(
            "The conversation exceeds the provider's context limit and even dropping the oldest "
            f"messages cannot make the remaining history fit ({estimate:,} estimated tokens against "
            f"a {limit:,}-token limit).",
            notices=(
                "❌ Emergency truncation could not make this conversation fit the provider's context limit.",
                "   💡 Start a fresh session with /new — the current history cannot be reduced enough.",
            ),
            log=("%sEmergency truncation could not fit %s tokens under %s.", agent.log_prefix, f"{estimate:,}", f"{limit:,}"),
            reason=FailoverReason.context_overflow.value,
        )
    new_messages, _cut_idx, dropped_count, dropped_tokens, new_estimate = plan
    logger.warning(
        "%sEmergency overflow truncation: dropped %s oldest messages (~%s tokens) to fit the "
        "provider-reported %s-token limit (compression produced no summary).",
        agent.log_prefix, dropped_count, f"{dropped_tokens:,}", f"{limit:,}",
    )
    st.messages = new_messages
    # The truncated transcript IS the live in-place session: stamp the in-place flush baseline
    # BEFORE rebinding history (the helper reads these flags), clear the timeout latch so the
    # retry is not mislabelled, then persist what the user is left with.
    agent._last_compression_attempt_in_place = True
    agent._last_compression_attempt_recorded = True
    reset_context_compression_timeout_outcome(agent)
    st.conversation_history = conversation_history_after_compression(agent, new_messages, st.conversation_history)
    st.approx_tokens = new_estimate
    agent._persist_session(new_messages, st.conversation_history)
    _emit_truncation_warning(agent, dropped_count, dropped_tokens, new_estimate, limit)
    stopped = restart_after_compression(
        agent, _retry, messages=new_messages, conversation_history=st.conversation_history,
        api_call_count=st.api_call_count,
    )
    if stopped is not None:
        return st.done("return", stopped)
    st.provider_overflow_recovery_pending = True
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
    if new_ctx:
        st.provider_reported_limit = new_ctx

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
    request_tokens = st.request_tokens() + max(0, int(getattr(agent, "max_tokens", 0) or 0))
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

    deferred, shrank, new_tokens = st.compress_scored_by_tokens(st.request_tokens(), _retry, fail_on_timeout=True)
    if deferred is not None:
        return deferred
    st.approx_tokens = new_tokens
    if not shrank and _pass_proved_nothing(agent) and st.provider_reported_limit:
        # The overflow compression aborted (ceiling exhausted / cancelled / zero chunks): do
        # NOT "continue without compression" into a guaranteed-identical rejection — every
        # retry would fail the same way and the session is permanently stuck (#173101).
        truncated = _emergency_truncate_overflow(st, _retry, st.provider_reported_limit)
        if truncated is not None:
            return truncated
        # The truncation declined (the adopted window already fits the local estimate of the
        # unchanged transcript, or there is nothing droppable): the server still rejects the
        # identical request, so keep the terminal verdict instead of re-sending it (#98722).
        from agent.conversation_loop import _COMPRESSION_TIMEOUT_FINAL_RESPONSE

        return st.fail_turn(
            _COMPRESSION_TIMEOUT_FINAL_RESPONSE, turn_exit_reason="context_compression_timeout"
        )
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
