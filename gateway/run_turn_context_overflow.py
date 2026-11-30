"""The gateway's one "this failed turn is a context overflow" verdict (#1630, #7100, #134261).

Shared by transcript persistence (the #1630 no-grow skip), the failed-reply rewrite in
``gateway.run._normalize_empty_agent_response`` and the escaped-exception reply, so the three can
never disagree. The agent's classifier (``agent.error_classifier``) already weighed the provider's
words against the session size: a reason it named wins over the gateway's bare-400 guess.
"""

from __future__ import annotations

from typing import Any

_CONTEXT_OVERFLOW_ERROR_PHRASES = (
    "context length", "context size", "context window",
    "maximum context", "token limit", "too many tokens",
    "reduce the length", "exceeds the limit",
    "request entity too large", "prompt is too long",
    "payload too large", "input is too long",
)
# Classified reasons that ARE context pressure: shrinking the history is the recovery.
_CONTEXT_PRESSURE_REASONS = frozenset({"context_overflow", "payload_too_large", "long_context_tier"})
# Classified only as "a 400 of some kind": an explicit size phrase still proves overflow.
_GENERIC_REASONS = frozenset({"format_error", "unknown"})


def _overflow_verdict(reason: str, err: str, history_len: int) -> bool:
    if reason in _CONTEXT_PRESSURE_REASONS:
        return True
    if reason and reason not in _GENERIC_REASONS:
        # A content-policy block, a rejected reasoning setting, a quota wall, an overloaded local
        # server: compressing fixes none of them, and the user's turn must not be dropped for it.
        return False
    if any(p in err for p in _CONTEXT_OVERFLOW_ERROR_PHRASES):
        return True
    # Legacy guess for a result no classifier stamped: a bare 400 counts only on a long session.
    return not reason and "400" in err and history_len > 50


def is_context_overflow_failure_result(agent_result: dict, history_len: int) -> bool:
    """True when a failed agent turn is a context overflow.

    Multi-word phrases (not bare "exceed"/"token") avoid matching "rate limit exceeded" or
    "invalid authentication token"."""
    if not agent_result.get("failed"):
        return False
    if agent_result.get("compression_exhausted"):
        return True
    reason = str(agent_result.get("failure_reason") or "").strip()
    return _overflow_verdict(reason, str(agent_result.get("error") or "").lower(), history_len)


def is_context_overflow_exception(error: Exception, history: list, last_prompt_tokens: Any = 0) -> bool:
    """The same verdict for a provider exception that escaped the agent turn.

    The classifier names the failure knowing the session's size, so a long transcript alone cannot
    turn a content-policy or request-shape 400 into an overflow, while its own generic-400 +
    large-session rule still reads a bare rejection as one."""
    from agent.error_classifier import classify_api_error
    from agent.model_metadata import estimate_messages_tokens_rough

    reason = str(getattr(error, "failure_reason", "") or "").strip()
    if not reason:
        approx_tokens = int(last_prompt_tokens or 0) or estimate_messages_tokens_rough(history)
        reason = classify_api_error(error, approx_tokens=approx_tokens, num_messages=len(history)).reason.value
    return _overflow_verdict(reason, str(error or "").lower(), len(history))
