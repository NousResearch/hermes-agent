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
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Optional, Tuple

from agent.compaction.conversation_compression import (
    COMPRESSION_RETRY_MESSAGES_STATUS_TEMPLATE, COMPRESSION_RETRY_TOKENS_STATUS_TEMPLATE,
    COMPRESSION_RETRY_TOO_LARGE_STATUS_TEMPLATE, context_compression_timed_out,
)
from agent.compaction.media import (
    apply_cached_image_shrinks, compute_payload_image_target_bytes,
    has_cached_image_shrinks, parse_payload_limit_bytes,
    shrink_and_cache_image_parts,
)
from agent.compaction.guard import GuardDecision
from agent.compaction.turn import deferral
from agent.error_classifier import FailoverReason
from agent.message_sanitization import serialized_messages_bytes
from agent.model_metadata import (
    is_output_cap_error, parse_available_output_tokens_from_error,
)
from agent.process_transport import is_local_server
from agent.turn_failure_copy import site_copy, stamp_failure
from agent.turn_interrupt_exit import (
    end_turn_on_compression_interrupt, is_interrupt_requested, restart_after_compression,
)
from agent.turn_retry_state import TurnRetryState
from agent.turn_surface_tools import request_tools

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
    (``correlated_only``: only when attempt telemetry proves it). Any engine that publishes the flags and
    the correlated telemetry counts (optional capabilities, checked one by one), not only the built-in."""
    compressor = getattr(agent, "context_compressor", None)
    if (
        getattr(compressor, "_last_compress_aborted", False) is not True
        or getattr(compressor, "_last_summary_server_failure", False) is not True
    ):
        return False
    attempt_id = vars(agent).get("_compression_attempt_id")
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
    recovery_verdict: Optional[GuardDecision] = None  # the session's ``on_overflow`` verdict for this rejection
    turn_compaction_guard: Any = None  # the loop's ``TurnCompactionGuard``: counts the turn's lock waits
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
        ends WITHOUT ``compression_exhausted`` so the gateway does not auto-reset. A
        held lock is first waited out and the pass run again (``turn.deferral``), so the
        rejected request is not re-sent before it adopts the holder's commit. With
        ``fail_on_timeout`` a host timeout (recovery spent its wait budget with no
        committed summary) ends the turn failed, since re-sending would hit the same
        overflow. A Stop that arrived during the pass wins over every verdict here."""
        from agent.compaction.transcript_anchors import conversation_history_after_compression
        from agent.compaction.turn.preflight_flow import _pass_noop_signal, overflow_noop_deferral_reason
        from agent.conversation_loop import _COMPRESSION_TIMEOUT_FINAL_RESPONSE, _compression_deferred_result

        agent = self.agent
        before = self.messages
        while True:
            self.messages, self.active_system_prompt = agent._compress_context(
                self.messages, self.system_message, approx_tokens=request_tokens,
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
            # A held lock or a lapsing guard defers; the shared verdict bounds blocks re-armed every turn.
            noop_reason = overflow_noop_deferral_reason(agent, request_tokens, _pass_noop_signal(agent, unchanged=same))
            if noop_reason != "lock" or not self._waited_out_rival_compaction():
                break
            if is_interrupt_requested(agent):
                return self.stopped(_retry)
        if noop_reason is not None:
            deferred = _compression_deferred_result(agent, self.messages, self.api_call_count, reason=noop_reason)
        elif _summary_server_failure_aborted(agent, correlated_only=not same):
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

    def _waited_out_rival_compaction(self) -> bool:
        """True once the compaction holding the lock has finished, within the turn's ``deferral._MAX_WAITS``."""
        guard = self.turn_compaction_guard
        if guard is None or guard.waits >= deferral._MAX_WAITS:
            return False
        guard.waits += 1
        if deferral.wait_out_running_compaction(self.agent):
            return True
        guard.waits = deferral._MAX_WAITS  # it outran the wait: the deferred turn must not wait it out again
        return False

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

        return estimate_request_tokens_rough(self.api_messages, tools=request_tools(self.agent, self.agent.tools) or None)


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
    # Also compress history so the retry doesn't spin on max_tokens alone; dropping the middle window makes
    # the total fit. The input already fits, so compression is optional here: the session's ``on_overflow``
    # verdict (``compression.enabled``, then the latches past the elective cooldown) decides whether the pass
    # may run at all, and a refusal of any kind retries on max_tokens alone, never fatal. No window is learned
    # here (the input fits; the context-length path owns learning a stated window). Compression must never turn an
    # output-cap error fatal: an error in the admission check (a plugin engine's latch hook) or in the pass
    # falls through to the retry on max_tokens alone.
    try:
        if _output_cap_compression_admitted(st, request_input_estimate):
            deferred, _shrank, _new_tokens = st.compress_scored_by_tokens(request_input_estimate, _retry)
            if deferred is not None:
                return deferred
    except Exception:
        logger.warning(
            "%sOutput-cap compression hit an error; retrying on max_tokens only.", agent.log_prefix, exc_info=True
        )
    _retry.restart_with_compressed_messages = True
    return st.done("break")


def _output_cap_compression_admitted(st: _Recovery, request_tokens: int) -> bool:
    """The agent's ``CompactionSession.on_overflow`` verdict on compressing after an output-cap rejection."""
    from agent.compaction.turn.admission import decision_session, overflow_latch_admission, overflow_verdict

    agent = st.agent
    _policy, verdict = overflow_verdict(
        decision_session(agent), "", request_tokens, now_monotonic=time.monotonic(), now_wall=time.time(),
        admission=overflow_latch_admission(agent.context_compressor),
    )
    if not verdict.allow:
        logger.info("%sOutput-cap retry without compression: %s", agent.log_prefix, verdict.reason)
    return verdict.allow


def _adopt_provider_context_limit(st: _Recovery, error_msg: str, old_ctx: int) -> Optional[int]:
    """Ask the agent's ``CompactionSession`` (``on_overflow``) about this rejection and adopt any window the
    provider stated. Returns the provider-reported limit or None, and records the recovery verdict on
    ``st.recovery_verdict`` for the caller to act on. Guessed probe tiers can turn a configured 1M window into
    256K/128K/64K, so the window shrinks only when the provider reports the real limit; ``on_overflow`` clamps
    (never grows) the session policy and the engine adopts the clamped window. The verdict is one latch
    reading, past the elective cooldown, of the full request (system prompt and tool schemas included)."""
    from agent.compaction.policy import stated_window
    from agent.compaction.turn.admission import decision_session, overflow_latch_admission, overflow_verdict
    from agent.model_metadata import MINIMUM_CONTEXT_LENGTH, save_provider_context_length

    agent = st.agent
    compressor = agent.context_compressor
    stated = stated_window(error_msg)
    if stated is not None and stated < MINIMUM_CONTEXT_LENGTH <= old_ctx:  # LM Studio may be pinned below it on purpose
        # Adopting it would raise mid-turn, and saving it would refuse the model even after a reload with more context.
        agent._buffer_vprint(
            f"⚠️  The server's context window for {agent.model} is {stated:,} tokens; Hermes needs at least "
            f"{MINIMUM_CONTEXT_LENGTH:,}. Load the model with a larger context length."
        )
        return None
    # ``CompactionSession.on_overflow``, through the leaf that implements it (rolling-update safe).
    policy, st.recovery_verdict = overflow_verdict(
        decision_session(agent), error_msg, st.request_tokens(), now_monotonic=time.monotonic(), now_wall=time.time(),
        admission=overflow_latch_admission(compressor),
    )
    new_ctx = policy.context_length if policy.context_length < old_ctx else None
    if new_ctx is not None:
        agent._buffer_vprint(f"Context limit detected from API: {new_ctx:,} tokens (was {old_ctx:,})")
        compressor.update_model(
            model=agent.model, context_length=new_ctx, base_url=agent.base_url,
            api_key=agent.api_key, provider=agent.provider, api_mode=agent.api_mode,
        )
        # Persist the provider-reported limit BEFORE compression/retry: rate limit,
        # missing usage, or restart must not lose confirmed metadata. Probe flags
        # remain a fallback if this write fails. A window under the minimum (LM Studio pinned below it) serves this
        # session only: saved, it would refuse the model once the pin is gone.
        usable = new_ctx >= MINIMUM_CONTEXT_LENGTH
        if usable:
            save_provider_context_length(agent.model, agent.base_url, new_ctx, agent.provider)
        # Probe flags on any engine that keeps them (the built-in, or a plugin reusing them); provider-sourced,
        # so safe to cache.
        if hasattr(compressor, "_context_probed"):
            compressor._context_probed = True
            compressor._context_probe_persistable = usable
        agent._buffer_vprint(f"⚠️  Context length exceeded — using provider limit: {old_ctx:,} → {new_ctx:,} tokens")
        return new_ctx

    provider, base_url = agent.provider, agent.base_url
    is_minimax_provider = (
        (provider or "").lower() in {"minimax", "minimax-cn"}
        or (base_url or "").rstrip("/").lower().startswith(_MINIMAX_ANTHROPIC_URLS)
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


def _refused_recovery(st: _Recovery, decision: GuardDecision) -> Optional[OverflowVerdict]:
    """Act on an ``on_overflow`` verdict that refused recovery; None when it admitted the pass.

    ``disabled`` ends the turn as ``compaction_disabled``. A latch that lapses on its own, or one re-armed
    every turn that is still under its deferral cap, defers the turn without spending a pass (the shared
    ``overflow_noop_deferral_reason`` verdict). A fatal latch (the provider-confirmed ``ineffective``
    breaker, or a block past its cap) proves no pass can shrink the request: the turn ends exhausted
    without running one."""
    if decision.allow:
        return None
    from agent.compaction.turn.preflight_flow import overflow_noop_deferral_reason
    from agent.conversation_loop import _compression_deferred_result

    agent = st.agent
    if decision.reason == "disabled":
        return st.done("return", compaction_disabled_result(
            agent, st.messages, st.conversation_history, st.api_call_count, overflow_reason=st.overflow_reason,
        ))
    tokens = st.request_tokens()
    deferral = overflow_noop_deferral_reason(agent, tokens, decision.reason)
    if deferral is not None:
        agent._persist_session(st.messages, st.conversation_history)
        return st.done("return", _compression_deferred_result(agent, st.messages, st.api_call_count, reason=deferral))
    logger.info("%sOverflow recovery refused by the compaction verdict: %s", agent.log_prefix, decision.reason)
    return st.fail_turn(
        site_copy("context_overflow", model=agent.model),
        notices=(
            f"❌ The conversation is too long for the model (~{tokens:,} tokens) and automatic compression "
            f"is blocked ({decision.reason}).",
            _RETRY_HINT,
        ),
        log=("%sContext length exceeded; compression blocked (%s).", agent.log_prefix, decision.reason),
        compression_exhausted=True,
    )


# The prompt size a provider's overflow error quotes, where it quotes one (never the maximum it names):
# Anthropic/Bedrock "prompt is too long: N tokens > M maximum" and "input length and `max_tokens` exceed context
# limit: N + K > M", OpenAI "your messages resulted in N tokens" and "(N in the messages, K in the completion)".
_QUOTED_PROMPT_TOKENS = tuple(re.compile(p) for p in (
    r"\bprompt\s+(?:is\s+)?too\s+long\s*:\s*(\d[\d,]*)\s+tokens?\s*>",
    r"\binput\s+length\s+and\s+`?max_tokens`?\s+exceed\s+context\s+limit\s*:\s*(\d[\d,]*)\s*\+",
    r"\bmessages\s+resulted\s+in\s+(\d[\d,]*)\s+tokens?\b",
    r"\((\d[\d,]*)\s+in\s+the\s+messages\b",
))


def _quoted_prompt_tokens(error_msg: str) -> int:
    """The prompt size *error_msg* quotes (see ``_QUOTED_PROMPT_TOKENS``), else 0."""
    lowered = error_msg.lower()
    for match in filter(None, (pattern.search(lowered) for pattern in _QUOTED_PROMPT_TOKENS)):
        value = int(match.group(1).replace(",", ""))
        if 0 < value <= 100_000_000:
            return value
    return 0


def _prune_before_summary(st: _Recovery, error_msg: str) -> bool:
    """Commit, alone, the tool-result prune the summary pass would make when the pruned request fits (#170560).

    Built-in engine only (``ProactivePruneMixin.prune_for_overflow``: the pass's own plan, archived originals,
    the fenced commit), never under ``compression.checkpoint_required`` (the summary pass checkpoints first).
    It plans and commits under the session compression lock, like every compaction rewrite: while another
    holder has it, the summary path's own contention handling answers instead.

    The fit is the post-overflow re-check the rebuilt request faces (``overflow_needs_pass``), measured from the
    provider's proof: the rejected request was at least the session's window and any prompt size the error
    quoted, so the prune must free the gap from there down to the threshold. After a commit every recorded size
    is re-priced the way the elective projection does (``_commit_projected_sizes``), so the rebuilt request is
    not measured against a count of the rows the prune just shortened. Updates ``st.messages`` and
    ``st.approx_tokens`` and returns True once committed."""
    from agent.compaction.context_accounting import anchored_context_tokens
    from agent.compaction.stubs import ProactivePruneMixin
    from agent.compaction.turn.admission import compaction_config, decision_session, overflow_needs_pass
    from agent.compaction.turn.preflight_flow import (
        _commit_projected_sizes, _repriced_anchors, _session_compression_lock, publish_committed_prune,
    )
    from agent.model_metadata import estimate_messages_tokens_rough

    agent, messages = st.agent, st.messages
    engine = agent.context_compressor
    if not isinstance(engine, ProactivePruneMixin) or compaction_config(agent).compression_checkpoint_required:
        return False
    session = decision_session(agent)
    rejected = max(st.request_tokens(), session.policy.context_length, _quoted_prompt_tokens(error_msg))
    before = estimate_messages_tokens_rough(messages)

    def fits(rows: list[dict[str, Any]]) -> bool:
        return not overflow_needs_pass(session, rejected - (before - estimate_messages_tokens_rough(rows)))

    with _session_compression_lock(agent) as locked:
        if not locked:
            return False
        try:
            pruned, count = engine.prune_for_overflow(messages, accept=fits)
        except Exception:  # health: allow BLE001 -- the prune is optional; the summary pass still recovers
            # Also an engine class loaded before ``hermes update`` (the compressor loads with the agent, this
            # module on the first turn): it has no ``prune_for_overflow``, and the summary pass runs as it did then.
            logger.debug("%sOverflow prune unavailable; summarizing instead", agent.log_prefix, exc_info=True)
            return False
        if not count or pruned is messages:
            return False
        # The anchor priced (or not) the rows as they were: ``messages`` is the pre-prune list, untouched.
        anchor = agent._usage_anchor
        priced = anchor if anchored_context_tokens(messages, anchor) is not None else None
        _commit_projected_sizes(agent, engine, anchor, *_repriced_anchors(agent, priced, messages, pruned))
    st.messages = publish_committed_prune(
        agent, messages, pruned, count, st.effective_task_id, overflow_reason=st.overflow_reason,
    )
    st.approx_tokens = estimate_messages_tokens_rough(st.messages)
    agent._buffer_diagnostic_status(COMPRESSION_RETRY_TOKENS_STATUS_TEMPLATE.format(before=before, after=st.approx_tokens))
    return True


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

    from agent.compaction.turn.preflight_flow import cooldown_resend_deferral

    new_ctx = _adopt_provider_context_limit(st, error_msg, old_ctx)
    # Rejected again after a resend on a local fit estimate during a summary cooldown, with no smaller
    # window stated: wait out the cooldown rather than buy summaries through it or exhaust the turn.
    if (deferred := cooldown_resend_deferral(agent, st.messages, st.conversation_history, st.api_call_count)):
        return st.done("return", deferred)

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
    request_tokens = st.request_tokens() + max(0, int(agent.max_tokens or 0))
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

    # The session's verdict decides whether a recovery pass may run at all.
    if st.recovery_verdict is not None and (refused := _refused_recovery(st, st.recovery_verdict)) is not None:
        return refused
    # Its first stage needs no summary: when the deterministic prune the pass would make fits on its own, commit
    # it and resend (#170560). No attempt is spent; the resend counts toward the retry limit.
    if _prune_before_summary(st, error_msg):
        stopped = restart_after_compression(
            agent, _retry, messages=st.messages, conversation_history=st.conversation_history,
            api_call_count=st.api_call_count,
        )
        if stopped is not None:
            return st.done("return", stopped)
        st.provider_overflow_recovery_pending = True
        return st.done("break")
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
    effective_task_id: Any, turn_compaction_guard: Any = None,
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
        overflow_reason=getattr(classified.reason, "value", None), turn_compaction_guard=turn_compaction_guard,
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


# -- terminal results shared with turn_recovery (long-context tier 429, compaction disabled) ----------------

_LONG_CONTEXT_TIER_CAP = 200000


def _cap_long_context_tier(agent: Any, error_msg: str, request_tokens: int) -> tuple[int, Any]:
    """Route the long-context tier 429 through the agent's ``CompactionSession``: ``on_overflow`` with the
    tier limit as the stated window clamps the session policy (never grows it) and decides, with one latch
    reading past the elective cooldown, whether a recovery pass may run. The engine then adopts the clamped
    window. Returns ``(previous context_length, recovery verdict)``."""
    from agent.compaction.turn.admission import decision_session, overflow_latch_admission, overflow_verdict

    compressor = agent.context_compressor
    old_ctx = compressor.context_length
    policy, verdict = overflow_verdict(
        decision_session(agent), error_msg, request_tokens, now_monotonic=time.monotonic(), now_wall=time.time(),
        stated_window=_LONG_CONTEXT_TIER_CAP, admission=overflow_latch_admission(compressor),
    )
    if policy.context_length < old_ctx:
        compressor.update_model(
            model=agent.model, context_length=policy.context_length, base_url=agent.base_url,
            api_key=agent.api_key, provider=agent.provider, api_mode=agent.api_mode,
        )
        # Context probing flags on any engine that keeps them. Don't persist — a tier limit, not a model
        # capability; 1M should return if extra usage is enabled.
        if hasattr(compressor, "_context_probed"):
            compressor._context_probed = True
            compressor._context_probe_persistable = False
        agent._buffer_vprint(
            f"⚠️  Anthropic long-context tier "
            f"requires extra usage — reducing context: "
            f"{old_ctx:,} → {_LONG_CONTEXT_TIER_CAP:,} tokens"
        )
    return old_ctx, verdict


def compaction_disabled_result(
    agent: Any, messages: list[dict[str, Any]], conversation_history: Any, api_call_count: int, *,
    overflow_reason: Optional[str],
) -> dict[str, Any]:
    """The terminal turn result for a context overflow while ``compression.enabled: false`` (the session's
    ``disabled`` verdict): tell the user how to recover, persist, and keep the session."""
    agent._flush_status_buffer()
    for line in (
        "❌ The conversation is too long for the model and automatic shrinking is off (compression.enabled: false).",
        "   💡 Run /compress to shrink it now, /new to start fresh, "
        "pick a model with a bigger context window, or remove attachments.",
    ):
        agent._vprint(f"{agent.log_prefix}{line}", force=True, diagnostic=True)
    logger.error(
        f"{agent.log_prefix}Context overflow ({overflow_reason or 'context_overflow'}) with "
        f"auto-compaction disabled — not compressing."
    )
    from agent.turn_usage import flush_pending_moa_usage
    flush_pending_moa_usage(agent)
    agent._persist_session(messages, conversation_history)
    final_response = site_copy("compression_disabled", model=agent.model)
    return stamp_failure({
        "final_response": final_response, "messages": messages, "completed": False,
        "api_calls": api_call_count, "error": final_response, "partial": True, "failed": True,
        "compaction_disabled": True,
    }, "context_overflow", False)
