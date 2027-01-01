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
from typing import TYPE_CHECKING, Any, Literal, Optional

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
from agent.compaction.turn.overflow_holds import note_overflow_undercount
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

if TYPE_CHECKING:
    from agent.compaction.policy import CompactionPolicy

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

_Rows = list[dict[str, Any]]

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


def _flush_notices(agent: Any, notices: tuple[str, ...]) -> None:
    """The buffered retry trace first, so the user sees what compression attempts were made."""
    agent._flush_status_buffer()
    for line in notices:
        agent._vprint(f"{agent.log_prefix}{line}", force=True, diagnostic=True)


def _failed_result(
    final_response: str, messages: _Rows, api_calls: int, reason: str, retryable: bool = False,
) -> dict[str, Any]:
    return stamp_failure({
        "final_response": final_response, "messages": messages, "completed": False, "api_calls": api_calls,
        "error": final_response, "partial": True, "failed": True,
    }, reason, retryable)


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


_Action = Literal["return", "break", "continue", "fallthrough"]


@dataclass
class OverflowVerdict:
    """Outcome of ``recover_from_overflow``.

    ``action`` is one of ``"return"`` (end the turn with ``result``), ``"break"``
    (restart the API call — a ``_retry.restart_with_*`` flag is set), ``"continue"``
    (retry the call immediately) or ``"fallthrough"`` (not an overflow error, or
    overflow recovery declined — continue generic error handling). The remaining
    fields are the loop locals the handler may have rebound."""

    action: _Action
    result: Optional[dict[str, Any]]
    messages: _Rows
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
    action: _Action = "fallthrough"
    result: Optional[dict[str, Any]] = None
    provider_overflow_recovery_pending: bool = False
    is_context_length_error: bool = False

    def done(self, action: _Action, result: Optional[dict[str, Any]] = None) -> OverflowVerdict:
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
            _flush_notices(agent, notices)
        if log:
            logger.error(*log)
        agent._persist_session(self.messages, self.conversation_history)
        result = _failed_result(final_response, self.messages, self.api_call_count, reason, retryable)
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

    def restart(self, _retry: TurnRetryState) -> OverflowVerdict:
        """Resend the shrunk request at once, unless a Stop is pending."""
        stopped = restart_after_compression(
            self.agent, _retry, messages=self.messages, conversation_history=self.conversation_history,
            api_call_count=self.api_call_count,
        )
        return self.done("break") if stopped is None else self.done("return", stopped)

    def defer(self, reason: str, history: Any) -> OverflowVerdict:
        """End the turn softly, WITHOUT ``compression_exhausted``, so the gateway does not auto-reset."""
        from agent.conversation_loop import _compression_deferred_result

        deferred = _compression_deferred_result(self.agent, self.messages, self.api_call_count, reason=reason)
        self.agent._persist_session(self.messages, history)
        return self.done("return", deferred)

    def _adopt_history(self) -> None:
        from agent.compaction.transcript_anchors import conversation_history_after_compression

        self.conversation_history = conversation_history_after_compression(
            self.agent, self.messages, self.conversation_history)

    def compress(
        self, request_tokens: int, _retry: TurnRetryState, *, fail_on_timeout: bool = False,
    ) -> Optional[OverflowVerdict]:
        """One compression pass with the summary-failure cooldown bypassed (the provider proved the request
        doesn't fit). Returns ``None`` when history was compressed, or a soft-defer verdict (the attempt is
        refunded) when another path holds the compression lock or a timed guard no-oped the pass. A held lock is
        first waited out and the pass run again (``turn.deferral``), so the rejected request is not re-sent before
        it adopts the holder's commit. With ``fail_on_timeout`` a host timeout (recovery spent its wait budget with
        no committed summary) ends the turn failed, since re-sending would hit the same overflow. A Stop that
        arrived during the pass wins over every verdict here."""
        from agent.compaction.turn.preflight_flow import _pass_noop_signal, overflow_noop_deferral_reason

        agent, before = self.agent, self.messages
        while True:
            self.messages, self.active_system_prompt = agent._compress_context(
                self.messages, self.system_message, approx_tokens=request_tokens,
                task_id=self.effective_task_id, bypass_cooldown=True, trigger="overflow",
                overflow_reason=self.overflow_reason,
            )
            if is_interrupt_requested(agent):
                self._adopt_history()
                return self.stopped(_retry)
            same = self.messages is before
            # A held lock or a lapsing guard defers; the shared verdict bounds blocks re-armed every turn.
            reason = overflow_noop_deferral_reason(agent, request_tokens, _pass_noop_signal(agent, unchanged=same))
            if reason != "lock" or not self._waited_out_rival_compaction():
                break
            if is_interrupt_requested(agent):
                return self.stopped(_retry)
        return self._after_pass(reason, same=same, fail_on_timeout=fail_on_timeout)

    def _after_pass(self, reason: Optional[str], *, same: bool, fail_on_timeout: bool) -> Optional[OverflowVerdict]:
        agent = self.agent
        # Rotation may abort with an adopted (grown, fully durable) parent: only correlated 5xx telemetry defers it.
        if reason is None and _summary_server_failure_aborted(agent, correlated_only=not same):
            reason = "transient_block"
        if reason is not None:
            self.compression_attempts -= 1
            return self.defer(reason, self.conversation_history if same else self.messages)
        if fail_on_timeout and context_compression_timed_out(agent):
            from agent.conversation_loop import _COMPRESSION_TIMEOUT_FINAL_RESPONSE

            return self.fail_turn(_COMPRESSION_TIMEOUT_FINAL_RESPONSE, turn_exit_reason="context_compression_timeout")
        self._adopt_history()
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

        original_len, original_tokens = len(self.messages), estimate_messages_tokens_rough(self.messages)
        deferred = self.compress(request_tokens, _retry, fail_on_timeout=fail_on_timeout)
        if deferred is not None:
            return deferred, False, original_tokens
        new_len, new_tokens = len(self.messages), estimate_messages_tokens_rough(self.messages)
        shrank_tokens = 0 < new_tokens < original_tokens * 0.95
        if new_len < original_len:
            self.agent._buffer_diagnostic_status(
                COMPRESSION_RETRY_MESSAGES_STATUS_TEMPLATE.format(before=original_len, after=new_len))
        elif shrank_tokens:
            self.agent._buffer_diagnostic_status(
                COMPRESSION_RETRY_TOKENS_STATUS_TEMPLATE.format(before=original_tokens, after=new_tokens))
        return None, new_len < original_len or shrank_tokens, new_tokens

    def request_tokens(self) -> int:
        """Overhead-aware request size (msgs + tools + system) so LCM forced-overflow
        recovery arms on the TRUE request, not the tool-blind message count."""
        from agent.model_metadata import estimate_request_tokens_rough

        return estimate_request_tokens_rough(self.api_messages, tools=request_tools(self.agent, self.agent.tools) or None)


_MAX_413_IMAGE_SHRINK_ATTEMPTS = 2


@dataclass(frozen=True, slots=True)
class _WireSize:
    """Serialized bytes of the request as sent: ``api_messages`` carries replayed/shrunk wire bytes."""

    total: int
    newest_user: int

    @classmethod
    def of(cls, st: _Recovery) -> _WireSize:
        rows = st.api_messages if isinstance(st.api_messages, list) and st.api_messages else st.messages
        newest = next((row for row in reversed(rows) if isinstance(row, dict) and row.get("role") == "user"), None)
        return cls(serialized_messages_bytes(rows), 0 if newest is None else serialized_messages_bytes([newest]))

    def failure(self) -> dict[str, Any]:
        """``fail_turn`` kwargs for a 413 that compaction could not fix (#167519): the history is exhausted only when
        prior turns are most of the bytes, so one rejected message (a giant paste, an unshrinkable image) never
        auto-resets a healthy session."""
        if 0 < self.total <= self.newest_user * 2:
            return {"compression_exhausted": False, "reason": FailoverReason.payload_too_large.value}
        return {"compression_exhausted": True, "reason": FailoverReason.context_overflow.value}


def _wire_equivalent_bytes(agent: Any, messages: _Rows) -> int:
    """Serialized bytes of ``messages`` reflecting any cached route-scoped image shrinks.

    Canonical ``messages`` stays copy-on-write untouched when 413 image shrink runs, so scoring
    post-compaction byte progress against raw canonical blobs would undercount text savings on
    a hybrid (large history + shrunk image) turn.
    """
    if messages and has_cached_image_shrinks(agent):
        messages = [dict(m) if isinstance(m, dict) else m for m in messages]
        apply_cached_image_shrinks(agent, messages)
    return serialized_messages_bytes(messages)


def _try_shrink_413_images(st: _Recovery, _retry: TurnRetryState, error_msg: str) -> Optional[OverflowVerdict]:
    """Shrink inline image data URLs before touching history compression on HTTP 413."""
    if _retry.payload_image_shrink_attempts >= _MAX_413_IMAGE_SHRINK_ATTEMPTS:
        return None
    before = serialized_messages_bytes(st.api_messages)
    target_bytes = compute_payload_image_target_bytes(
        st.api_messages, total_serialized_bytes=before, error_msg=error_msg,
        aggressive=_retry.payload_image_shrink_attempts > 0,
    )
    if target_bytes is None:
        return None
    _retry.payload_image_shrink_attempts += 1
    shrank = shrink_and_cache_image_parts(
        st.agent, st.api_messages, target_bytes=target_bytes, force_jpeg=True, allow_partial=True)
    if is_interrupt_requested(st.agent):
        return st.stopped(_retry)
    if not shrank:
        return None
    st.agent._buffer_diagnostic_status(
        f"📐 Request payload too large — shrank inline images "
        f"({before:,} → {serialized_messages_bytes(st.api_messages):,} bytes), retrying..."
    )
    return st.done("continue")


def _compress_scored_by_bytes(
    st: _Recovery, _retry: TurnRetryState, limit_bytes: Optional[int],
) -> tuple[Optional[OverflowVerdict], bool]:
    """``compress`` scored in payload BYTES. The token estimate prices every image flat, so compaction can free
    megabytes of base64 (real case: two vision results = 96.6% of the body, ~3.7% of the estimate) without moving it:
    token-scored progress burned all attempts and wedged the session (#88960 / #47339). Progress is a real drop
    (>= 5%), or one that moves a borderline request below the declared cap; dropping small prior turns while an
    unshrinkable current payload stays over the cap must not loop. Returns ``(deferred_verdict, shrank)``."""
    from agent.model_metadata import estimate_messages_tokens_rough

    original_len, before = len(st.messages), _wire_equivalent_bytes(st.agent, st.messages)
    deferred = st.compress(st.request_tokens(), _retry)
    if deferred is not None:
        return deferred, False
    st.approx_tokens = estimate_messages_tokens_rough(st.messages)  # status display only
    after = _wire_equivalent_bytes(st.agent, st.messages)
    fits_declared_cap = limit_bytes is not None and after < min(before, limit_bytes)
    if after <= 0 or not (fits_declared_cap or after < before * 0.95):
        return None, False
    if len(st.messages) < original_len:
        status = COMPRESSION_RETRY_MESSAGES_STATUS_TEMPLATE.format(before=original_len, after=len(st.messages))
    else:
        status = f"🗜️ Compressed {before:,} → {after:,} payload bytes, retrying..."
    st.agent._buffer_diagnostic_status(status)
    return None, True


def _recover_payload_too_large(st: _Recovery, _retry: TurnRetryState, error_msg: str = "") -> OverflowVerdict:
    """413: shrink inline images first, then compress and retry, then strip retained vision payloads. An
    oversized single user turn fails without triggering gateway session auto-reset."""
    agent = st.agent
    shrunk_verdict = _try_shrink_413_images(st, _retry, error_msg)
    if shrunk_verdict is not None:
        return shrunk_verdict

    # A single user turn that already reaches the server's declared body cap cannot be rescued by
    # compressing prior turns; fail cleanly without wiping the healthy session.
    size, limit_bytes = _WireSize.of(st), parse_payload_limit_bytes(error_msg)
    if limit_bytes is not None and size.newest_user >= limit_bytes:
        return st.fail_turn(
            site_copy("payload_too_large", model=agent.model),
            notices=("❌ This message alone exceeds the provider's request size limit — not compressing history.",),
            log=("%s413 payload too large: current user turn exceeds declared limit (%s).",
                 agent.log_prefix, error_msg[:200]),
            reason=FailoverReason.payload_too_large.value,
        )
    exhausted = st.count_attempt("payload_too_large", **size.failure())
    if exhausted is not None:
        return exhausted
    agent._buffer_diagnostic_status(
        f"⚠️  Request payload too large — compression attempt "
        f"{st.compression_attempts}/{st.max_compression_attempts}..."
    )
    deferred, shrank = _compress_scored_by_bytes(st, _retry, limit_bytes)
    if deferred is not None:
        return deferred
    if shrank:
        return st.restart(_retry)

    stripped = agent._try_strip_image_parts_from_tool_messages(st.api_messages, remember_model=False)
    if is_interrupt_requested(agent):
        return st.stopped(_retry)
    if stripped:
        agent._buffer_diagnostic_status(
            "📐 Compression could not reduce the request further — "
            "removed retained vision payloads and retrying..."
        )
        return st.done("continue")
    return st.fail_turn(
        site_copy("payload_too_large", model=agent.model),
        notices=("❌ Payload too large and cannot compress further.", _RETRY_HINT),
        log=("%s413 payload too large. Cannot compress further.", agent.log_prefix),
        **_WireSize.of(st).failure(),
    )


def _overflow_decision(
    agent: Any, error_msg: str, request_tokens: int, *, stated_window: Optional[int] = None,
) -> tuple[CompactionPolicy, GuardDecision]:
    """The agent's ``CompactionSession.on_overflow``, through the leaf that implements it (rolling-update safe): its
    policy clamped (never grown) to any window the provider stated, and one latch reading, past the elective cooldown,
    on whether a recovery pass may run."""
    from agent.compaction.turn.admission import decision_session, overflow_latch_admission, overflow_verdict

    return overflow_verdict(
        decision_session(agent), error_msg, request_tokens, now_monotonic=time.monotonic(), now_wall=time.time(),
        stated_window=stated_window, admission=overflow_latch_admission(agent.context_compressor),
    )


def _shrink_engine_window(agent: Any, window: int, *, persistable: bool) -> None:
    """Hand the engine the clamped *window*, with the probe flags on any engine that keeps them (the built-in, or a
    plugin reusing them)."""
    compressor = agent.context_compressor
    compressor.update_model(
        model=agent.model, context_length=window, base_url=agent.base_url,
        api_key=agent.api_key, provider=agent.provider, api_mode=agent.api_mode,
    )
    if hasattr(compressor, "_context_probed"):
        compressor._context_probed = True
        compressor._context_probe_persistable = persistable


def _clamp_output_cap(st: _Recovery, _retry: TurnRetryState, available_out: int, old_ctx: int) -> OverflowVerdict:
    """Output-cap error ("max_tokens too large": input fits but input + max_tokens >
    window). The provider's available_tokens is the authoritative bound; also estimate
    the real request shape (API-only content) and use the smaller minus a margin."""
    agent = st.agent
    request_input_estimate = st.request_tokens()
    local_available_out = old_ctx - request_input_estimate
    # A local estimate can overshoot; then only the provider-reported budget counts.
    budget = min(available_out, local_available_out) if local_available_out > 0 else available_out
    agent._ephemeral_max_output_tokens = safe_out = max(1, budget - 64)
    agent._buffer_vprint(
        f"⚠️  Output cap too large for current prompt — retrying with max_tokens={safe_out:,} "
        f"(provider_available={available_out:,}, estimated_request_tokens={request_input_estimate:,}; "
        f"context_length unchanged at {old_ctx:,})"
    )
    # Still count against compression_attempts so a recurring error can't loop forever.
    exhausted = st.count_attempt("context_overflow", compression_exhausted=False)
    if exhausted is not None:
        return exhausted
    # Also compress history so the retry doesn't spin on max_tokens alone. The input already fits, so compression is
    # optional: a refusal by the session's verdict, or an error in the admission check (a plugin engine's latch hook)
    # or in the pass, retries on max_tokens alone, never fatal. No window is learned here.
    try:
        _policy, verdict = _overflow_decision(agent, "", request_input_estimate)
        if verdict.allow:
            deferred, _shrank, _new_tokens = st.compress_scored_by_tokens(request_input_estimate, _retry)
            if deferred is not None:
                return deferred
        else:
            logger.info("%sOutput-cap retry without compression: %s", agent.log_prefix, verdict.reason)
    except Exception:
        logger.warning(
            "%sOutput-cap compression hit an error; retrying on max_tokens only.", agent.log_prefix, exc_info=True
        )
    _retry.restart_with_compressed_messages = True
    return st.done("break")


def _adopt_provider_context_limit(st: _Recovery, error_msg: str, old_ctx: int) -> Optional[int]:
    """Ask the agent's ``CompactionSession`` (``on_overflow``) about this rejection and adopt any window the
    provider stated. Returns the provider-reported limit or None, and records the recovery verdict on
    ``st.recovery_verdict`` for the caller to act on. Guessed probe tiers can turn a configured 1M window into
    256K/128K/64K, so the window shrinks only when the provider reports the real limit."""
    from agent.compaction.host_views import agent_api_mode
    from agent.compaction.policy import stated_window
    from agent.compaction.protocols import live_main_credential
    from agent.model_metadata import MINIMUM_CONTEXT_LENGTH, save_provider_context_length

    agent = st.agent
    stated = stated_window(error_msg)
    if stated is not None and stated < MINIMUM_CONTEXT_LENGTH <= old_ctx:  # LM Studio may be pinned below it on purpose
        # Adopting it would raise mid-turn, and saving it would refuse the model even after a reload with more context.
        agent._buffer_vprint(
            f"⚠️  The server's context window for {agent.model} is {stated:,} tokens; Hermes needs at least "
            f"{MINIMUM_CONTEXT_LENGTH:,}. Load the model with a larger context length."
        )
        return None
    policy, st.recovery_verdict = _overflow_decision(agent, error_msg, st.request_tokens())
    new_ctx = policy.context_length
    if new_ctx >= old_ctx:
        agent._buffer_vprint(_unstated_limit_notice(agent, error_msg, old_ctx))
        return None
    agent._buffer_vprint(f"Context limit detected from API: {new_ctx:,} tokens (was {old_ctx:,})")
    # Saved BEFORE compression/retry: rate limit, missing usage, or restart must not lose confirmed metadata; the
    # probe flags remain a fallback if this write fails. A window under the minimum (LM Studio pinned below it)
    # serves this session only: saved, it would refuse the model once the pin is gone.
    usable = new_ctx >= MINIMUM_CONTEXT_LENGTH
    _shrink_engine_window(agent, new_ctx, persistable=usable)
    if usable:
        save_provider_context_length(agent.model, agent.base_url, new_ctx, agent.provider,
                                     api_key=live_main_credential(agent, agent_api_mode(agent)))
    agent._buffer_vprint(f"⚠️  Context length exceeded — using provider limit: {old_ctx:,} → {new_ctx:,} tokens")
    return new_ctx


def _unstated_limit_notice(agent: Any, error_msg: str, old_ctx: int) -> str:
    is_minimax_provider = (
        (agent.provider or "").lower() in {"minimax", "minimax-cn"}
        or (agent.base_url or "").rstrip("/").lower().startswith(_MINIMAX_ANTHROPIC_URLS)
    )
    if is_minimax_provider and "context window exceeds limit (" in error_msg:
        return f"Provider reported overflow amount only; keeping context_length at {old_ctx:,} tokens."
    return (f"⚠️  Context length exceeded, but provider did not report a max context length; "
            f"keeping context_length at {old_ctx:,} tokens.")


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

    agent = st.agent
    if decision.reason == "disabled":
        return st.done("return", compaction_disabled_result(
            agent, st.messages, st.conversation_history, st.api_call_count, overflow_reason=st.overflow_reason,
        ))
    tokens = st.request_tokens()
    deferral_reason = overflow_noop_deferral_reason(agent, tokens, decision.reason)
    if deferral_reason is not None:
        return st.defer(deferral_reason, st.conversation_history)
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
# limit: N + K > M", OpenAI "your messages resulted in N tokens" and "(N in the messages, K in the completion)",
# llama.cpp "request (N tokens) exceeds the available context size (M tokens)".
_QUOTED_PROMPT_TOKENS = tuple(re.compile(p) for p in (
    r"\bprompt\s+(?:is\s+)?too\s+long\s*:\s*(\d[\d,]*)\s+tokens?\s*>",
    r"\binput\s+length\s+and\s+`?max_tokens`?\s+exceed\s+context\s+limit\s*:\s*(\d[\d,]*)\s*\+",
    r"\bmessages\s+resulted\s+in\s+(\d[\d,]*)\s+tokens?\b",
    r"\((\d[\d,]*)\s+in\s+the\s+messages\b",
    r"\brequest\s+\((\d[\d,]*)\s+tokens?\)\s+exceeds\b",
))


def _quoted_prompt_tokens(error_msg: str) -> int:
    """The prompt size *error_msg* quotes (see ``_QUOTED_PROMPT_TOKENS``), else 0."""
    matches = filter(None, (pattern.search(error_msg.lower()) for pattern in _QUOTED_PROMPT_TOKENS))
    sizes = (int(match.group(1).replace(",", "")) for match in matches)
    return next((size for size in sizes if 0 < size <= 100_000_000), 0)


def _overflow_undercount(st: _Recovery, error_msg: str) -> Optional[int]:
    """How many tokens the local estimate missed on the rejected request, by the size the provider quoted (0 when it
    quoted none). None when the rejection disproves the known window: it refused a prompt smaller than that window,
    or stated a smaller one Hermes did not adopt."""
    from agent.compaction.policy import stated_window

    window, estimated = int(st.agent.context_compressor.context_length or 0), st.request_tokens()
    rejected, stated = _quoted_prompt_tokens(error_msg) or estimated, stated_window(error_msg)
    if not 0 < window <= rejected or (stated is not None and stated < window):
        return None
    return max(0, rejected - estimated)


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

    def fits(rows: _Rows) -> bool:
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


def _unexplained_rejection(st: _Recovery, error_msg: str) -> Optional[OverflowVerdict]:
    """End the turn on a rejection the transcript cannot explain (#114644): the request sits far below the window
    Hermes knows for this model (after adopting any limit the server reported), so compressing would destroy history
    for nothing. Single-slot local servers reject like this while ANOTHER request — a background review from an
    earlier session — holds their context. The turn stays retryable and transient: no gateway auto-reset.

    Only when the server quoted NO measurement of its own ("prompt is too long: 233153 tokens > 200000" beats the
    local estimate), and on local endpoints only: a hosted route has no shared slot, so the same rejection means its
    real window is smaller than the one Hermes assumes, and "wait and /retry" would fail identically forever."""
    agent = st.agent
    window = agent.context_compressor.context_length
    if not is_local_server(agent.base_url, agent.provider) or re.search(r"\d{4,}", error_msg) or not (
            isinstance(window, int) and window > 0):
        return None
    request_tokens = st.request_tokens() + max(0, int(agent.max_tokens or 0))
    if request_tokens >= window * _UNEXPLAINED_REJECTION_FRACTION:
        return None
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


def _unparsed_output_cap(st: _Recovery, error_msg: str) -> OverflowVerdict:
    """An output-cap error with an unparseable budget: compression can't help (input already
    fits) and would death-loop on the same 400. Fail fast."""
    prefix = st.agent.log_prefix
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
            f"{prefix}Output-cap error not routed into compression "
            f"(max_tokens over provider cap): {error_msg[:200]}",
        ),
        # A request-parameter rejection, not a full conversation: the gateway keeps the turn (#134261).
        reason=FailoverReason.format_error.value,
    )


def _recover_context_length(st: _Recovery, _retry: TurnRetryState, error_msg: str) -> OverflowVerdict:
    """Context-length error. Two shapes: "prompt too long" = INPUT overflows the window
    (shrink context_length + compress); "max_tokens too large" = input fits but
    input + max_tokens > window (shrink the OUTPUT cap only)."""
    from agent.compaction.turn.preflight_flow import cooldown_resend_deferral

    agent = st.agent
    old_ctx = agent.context_compressor.context_length
    available_out = parse_available_output_tokens_from_error(error_msg)
    if available_out is not None:
        return _clamp_output_cap(st, _retry, available_out, old_ctx)
    if is_output_cap_error(error_msg):
        return _unparsed_output_cap(st, error_msg)

    new_ctx = _adopt_provider_context_limit(st, error_msg, old_ctx)
    note_overflow_undercount(agent, _overflow_undercount(st, error_msg))
    # Rejected again after a resend on a local fit estimate during a summary cooldown, with no smaller
    # window stated: wait out the cooldown rather than buy summaries through it or exhaust the turn.
    if deferred := cooldown_resend_deferral(agent, st.messages, st.conversation_history, st.api_call_count):
        return st.done("return", deferred)
    ended = _unexplained_rejection(st, error_msg)
    if ended is None and st.recovery_verdict is not None:  # whether a recovery pass may run at all
        ended = _refused_recovery(st, st.recovery_verdict)
    if ended is not None:
        return ended
    # Its first stage needs no summary: when the deterministic prune the pass would make fits on its own, commit
    # it and resend (#170560). No attempt is spent; the resend counts toward the retry limit.
    if _prune_before_summary(st, error_msg):
        return _restart_recovered(st, _retry)
    return _compress_context_overflow(st, _retry, window_shrank=bool(new_ctx))


def _restart_recovered(st: _Recovery, _retry: TurnRetryState) -> OverflowVerdict:
    """Rebuild the full request and force normal preflight to honor it; message
    count alone doesn't prove system/tool-inclusive pressure fell."""
    verdict = st.restart(_retry)
    if verdict.action == "break":
        verdict.provider_overflow_recovery_pending = True
    return verdict


def _compress_context_overflow(st: _Recovery, _retry: TurnRetryState, *, window_shrank: bool) -> OverflowVerdict:
    agent = st.agent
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
    if shrank or window_shrank:
        return _restart_recovered(st, _retry)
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
    messages: _Rows, api_messages: Any, system_message: Any,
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

    # The classifier covers explicit messages, generic 400 + large session (#1630) and disconnect + large session
    # (#2153). Relay-wrapped output-cap 429s (parsed by the caller) go to the clamp, not failover or generic retries.
    st.is_context_length_error = (
        classified.reason == FailoverReason.context_overflow or wrapped_output_cap_budget is not None)
    if st.is_context_length_error:
        return _recover_context_length(st, _retry, error_msg)
    return st.done("fallthrough")


# -- terminal results shared with turn_recovery (long-context tier 429, compaction disabled) ----------------

_LONG_CONTEXT_TIER_CAP = 200000


def _cap_long_context_tier(agent: Any, error_msg: str, request_tokens: int) -> tuple[int, GuardDecision]:
    """Route the long-context tier 429 through ``_overflow_decision`` with the tier limit as the stated window; the
    engine then adopts the clamped window. Returns ``(previous context_length, recovery verdict)``."""
    old_ctx = agent.context_compressor.context_length
    note_overflow_undercount(agent, None)  # a tier refusal measures nothing; drop an earlier rejection's figure
    policy, verdict = _overflow_decision(agent, error_msg, request_tokens, stated_window=_LONG_CONTEXT_TIER_CAP)
    if policy.context_length < old_ctx:
        # Not persisted — a tier limit, not a model capability; 1M should return if extra usage is enabled.
        _shrink_engine_window(agent, policy.context_length, persistable=False)
        agent._buffer_vprint(
            f"⚠️  Anthropic long-context tier requires extra usage — reducing context: "
            f"{old_ctx:,} → {_LONG_CONTEXT_TIER_CAP:,} tokens"
        )
    return old_ctx, verdict


def compaction_disabled_result(
    agent: Any, messages: _Rows, conversation_history: Any, api_call_count: int, *, overflow_reason: Optional[str],
) -> dict[str, Any]:
    """The terminal turn result for a context overflow while ``compression.enabled: false`` (the session's
    ``disabled`` verdict): tell the user how to recover, persist, and keep the session."""
    from agent.turn_usage import flush_pending_moa_usage

    _flush_notices(agent, (
        "❌ The conversation is too long for the model and automatic shrinking is off (compression.enabled: false).",
        "   💡 Run /compress to shrink it now, /new to start fresh, "
        "pick a model with a bigger context window, or remove attachments.",
    ))
    logger.error("%sContext overflow (%s) with auto-compaction disabled — not compressing.", agent.log_prefix,
                 overflow_reason or "context_overflow")
    flush_pending_moa_usage(agent)
    agent._persist_session(messages, conversation_history)
    text = site_copy("compression_disabled", model=agent.model)
    return {**_failed_result(text, messages, api_call_count, "context_overflow"), "compaction_disabled": True}
