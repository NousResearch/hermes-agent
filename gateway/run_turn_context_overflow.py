"""The gateway's one "this failed turn is a context overflow" verdict (#1630, #7100, #134261).

Transcript persistence (the #1630 no-grow skip) and the failed-reply rewrite in
``gateway.run._normalize_empty_agent_response`` call one predicate on the agent's stamped result.
An exception that escaped the turn has no stamp: the gateway classifies it itself, without the
agent's provider/model context.
"""

from __future__ import annotations

import logging
from typing import Any

from agent.error_classifier import CONTEXT_PRESSURE_REASON_VALUES, FailoverReason, classify_api_error
from agent.model_metadata import (
    estimate_messages_tokens_rough, is_output_cap_error, parse_available_output_tokens_from_error,
)

logger = logging.getLogger(__name__)

_CONTEXT_OVERFLOW_ERROR_PHRASES = (
    "context length", "context size", "context window",
    "maximum context", "token limit", "too many tokens",
    "reduce the length", "exceeds the limit",
    "request entity too large", "prompt is too long",
    "payload too large", "input is too long",
)
# Said outright, these mean the input itself is too big, whatever output budget the text also quotes.
_EXPLICIT_INPUT_OVERFLOW_PHRASES = ("prompt is too long", "input is too long")
# Reasons that do not say what was wrong with the request: an explicit size phrase still means overflow.
_GENERIC_REASONS = frozenset({FailoverReason.format_error.value, FailoverReason.unknown.value})


def _overflow_verdict(reason: str, err: str, history_len: int) -> bool:
    if reason in CONTEXT_PRESSURE_REASON_VALUES:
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


def _escaped_error_reason(error: Exception, history: list, last_prompt_tokens: Any) -> str:
    """The classifier's reason for an exception that escaped the agent turn; ``""`` when the
    classification itself fails (it runs inside the error reply, so it never raises)."""
    try:
        # A malformed stored count must not cost the classification; estimate instead.
        valid = isinstance(last_prompt_tokens, int) and not isinstance(last_prompt_tokens, bool)
        known = last_prompt_tokens if valid and last_prompt_tokens > 0 else 0
        approx_tokens = known or estimate_messages_tokens_rough(history)
        return classify_api_error(error, approx_tokens=approx_tokens, num_messages=len(history)).reason.value
    except Exception:
        logger.warning("Could not classify the escaped agent error; using the bare-400 guess", exc_info=True)
        return ""


def is_context_overflow_exception(error: Exception, history: list, last_prompt_tokens: Any = 0) -> bool:
    """True when a provider exception that escaped the agent turn is a context overflow.

    An output-cap rejection is not one, so the turn is kept: the same two detectors the agent's own
    recovery uses (``agent/turn_overflow.py``), unless the text also says the prompt or input is too
    long. Runs inside the error reply, so a classification failure falls back to the
    unstamped-result guess instead of raising."""
    text = ""
    try:
        text = str(error or "")
        # A typed refusal that names its own cause is never an overflow: the SERVER's window is
        # below the floor, so the conversation is not too long and compressing it cannot help.
        # The message says "context window", which the pattern list below would otherwise claim.
        from agent.context_floor import MinimumContextWindowError
        if isinstance(error, MinimumContextWindowError):
            return False
        output_cap = is_output_cap_error(text) or parse_available_output_tokens_from_error(text) is not None
        if output_cap and not any(p in text.lower() for p in _EXPLICIT_INPUT_OVERFLOW_PHRASES):
            return False
        reason = _escaped_error_reason(error, history, last_prompt_tokens)
    except Exception:
        logger.warning("Could not classify the escaped agent error; using the bare-400 guess", exc_info=True)
        reason = ""
    return _overflow_verdict(reason, text.lower(), len(history))


def is_content_policy_exception(error: Exception, history: list, last_prompt_tokens: Any = 0) -> bool:
    """True when an exception that escaped the agent turn is a provider safety-filter block: the same
    deterministic refusal the agent stamps ``content_policy_blocked`` when it catches one itself."""
    reason = _escaped_error_reason(error, history, last_prompt_tokens)
    return reason == FailoverReason.content_policy_blocked.value
