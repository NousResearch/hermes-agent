"""Deterministic-empty detection and prompt-size-aware retry budgets.

On an empty completion the loop retries up to 3 times, then walks the fallback chain —
each attempt re-sends the full input. Signaled refusals (``content_filter``, Anthropic
``refusal``, Bedrock guardrails) are already terminal; this handles *unsignaled* empties
(success, zero output tokens, generic finish reason — typical of portal-proxied refusals).

Two independent guards, both failing OPEN to legacy behaviour:

1. **Deterministic-empty detection** — two consecutive empty attempts from
   the same (model, provider, finish_reason) are treated as deterministic
   when usage proves zero output, or when usage is absent and the assembled
   responses contain neither content nor reasoning. Remaining retries are
   skipped and the loop proceeds straight to the fallback chain (a different
   model may behave differently). Mixed evidence or any generated tokens keep
   the full retry budget.

2. **Large-prompt retry budget** — when a single empty attempt sent at least
   ``LARGE_PROMPT_TOKENS`` input tokens, the empty-retry budget for this streak
   drops from 3 to 1. Missing usage leaves the budget untouched. Token counts,
   not dollars: unpriced and subscription routes have no usable price.

``agent.empty_response_guard.enabled: false`` in ``config.yaml`` (resolved once at agent
init by ``agent_init``) restores the fixed 3 retries. The retired ``cost_threshold_usd``
key of an older config is ignored.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Optional

logger = logging.getLogger(__name__)

DEFAULT_EMPTY_RETRY_BUDGET = 3
REDUCED_EMPTY_RETRY_BUDGET = 1
#: Input tokens of one attempt that count as a large prompt (about what $0.25 bought at $5 per million).
LARGE_PROMPT_TOKENS = 50_000
DEFAULT_GUARD_ENABLED = True

# Agent-object attribute names. State is scoped to one consecutive empty streak: cleared
# whenever ``_empty_content_retries == 0`` at record time, so every existing counter-reset
# site (turn start, compaction, tool success, fallback activation) is honoured.
_ATTEMPTS_ATTR = "_empty_attempt_history"
_STREAK_TOKENS_ATTR = "_empty_streak_input_tokens"
_ENABLED_ATTR = "_empty_guard_enabled"


@dataclass(frozen=True)
class EmptyAttempt:
    """One observed empty completion within the current streak."""

    model: str
    provider: str
    finish_reason: str
    usage_present: bool
    zero_output: bool
    observed_generation: bool

    @property
    def signature(self) -> tuple:
        return (self.model, self.provider, self.finish_reason)


def resolve_guard_enabled(section: Any) -> bool:
    """``agent.empty_response_guard.enabled``; malformed input → the schema default."""
    enabled = section.get("enabled", DEFAULT_GUARD_ENABLED) if isinstance(section, dict) else DEFAULT_GUARD_ENABLED
    if isinstance(enabled, str):  # YAML quoting can turn true/false into strings.
        return enabled.strip().lower() not in ("0", "false", "no", "off")
    return enabled if isinstance(enabled, bool) else DEFAULT_GUARD_ENABLED


def guard_enabled(agent: Any) -> bool:
    """Config-resolved enabled flag; agents built without config default to enabled."""
    value = getattr(agent, _ENABLED_ATTR, DEFAULT_GUARD_ENABLED)
    return value if isinstance(value, bool) else DEFAULT_GUARD_ENABLED


def _attempts(agent: Any) -> list[EmptyAttempt]:
    attempts = getattr(agent, _ATTEMPTS_ATTR, None)
    if attempts is None:
        attempts = []
        setattr(agent, _ATTEMPTS_ATTR, attempts)
    return attempts


def _normalized_usage(agent: Any, response: Any) -> Any:
    """Canonical usage for ``response`` or None (no usage / normalization failed)."""
    raw_usage = getattr(response, "usage", None)
    if not raw_usage:
        return None
    try:
        from agent.usage_pricing import normalize_usage
        return normalize_usage(raw_usage, provider=getattr(agent, "provider", None),
                               api_mode=getattr(agent, "api_mode", None))
    except Exception:
        logger.debug("empty-guard: usage normalization failed", exc_info=True)
        return None


def _attempt_input_tokens(agent: Any, response: Any) -> int:
    """Input tokens one attempt sent, cached ones included; 0 when the provider reported no usage."""
    return getattr(_normalized_usage(agent, response), "prompt_tokens", 0) or 0


def _zero_output(agent: Any, response: Any) -> tuple:
    """Return (usage_present, zero_output) for a response, failing open."""
    canonical = _normalized_usage(agent, response)
    if canonical is None:
        return (False, False)
    output = getattr(canonical, "output_tokens", None)
    # A present-but-empty usage object (some proxies) normalizes to all zeros;
    # a genuine completion always has input tokens — no evidence, fail open.
    if output is None or getattr(canonical, "prompt_tokens", 0) <= 0:
        return (False, False)
    # Reasoning tokens are real generation: a reasoning-only response is NOT
    # a deterministic empty (the prefill-continuation path owns that case).
    reasoning = getattr(canonical, "reasoning_tokens", 0) or 0
    return (True, (output + reasoning) == 0)


def record_empty_attempt(
    agent: Any,
    *,
    finish_reason: str,
    response: Any,
    observed_generation: bool = True,
    leaked_special_tokens: bool = False,
) -> None:
    """Record one empty completion in the current streak.

    Call BEFORE ``_empty_content_retries`` is incremented: a counter of 0 marks a new
    streak and clears prior history. ``leaked_special_tokens``: the only content was
    tokenizer special tokens (``<end_of_image>``) — billed output, but deterministic
    garbage, so it counts as zero visible output for the streak."""
    attempts = _attempts(agent)
    if getattr(agent, "_empty_content_retries", 0) == 0:
        attempts.clear()
        setattr(agent, _STREAK_TOKENS_ATTR, 0)

    usage_present, zero_output = _zero_output(agent, response)
    if leaked_special_tokens and not observed_generation:
        usage_present, zero_output = True, True
    attempts.append(
        EmptyAttempt(
            model=str(getattr(agent, "model", "") or ""),
            provider=str(getattr(agent, "provider", "") or ""),
            finish_reason=str(finish_reason or ""),
            usage_present=usage_present,
            zero_output=zero_output,
            observed_generation=bool(observed_generation),
        )
    )

    setattr(agent, _STREAK_TOKENS_ATTR, streak_input_tokens(agent) + _attempt_input_tokens(agent, response))


def deterministic_empty(agent: Any) -> bool:
    """True when the current streak looks deterministic.

    Requires >= 2 consecutive attempts with an identical (model, provider,
    finish_reason) signature. Usage-backed attempts must all prove zero output.
    Usage-absent attempts must all have no observed content or reasoning. Mixed
    evidence fails open so ambiguous transients keep their retries.
    """
    if not guard_enabled(agent):
        return False
    attempts = getattr(agent, _ATTEMPTS_ATTR, None) or []
    if len(attempts) < 2:
        return False
    first = attempts[0]
    same_signature = all(a.signature == first.signature for a in attempts)
    usage_proves_empty = all(a.usage_present and a.zero_output for a in attempts)
    response_proves_empty = all(
        not a.usage_present and not a.observed_generation for a in attempts
    )
    return same_signature and (usage_proves_empty or response_proves_empty)


def empty_retry_budget(agent: Any, response: Any) -> int:
    """Empty-retry budget for the current streak (3, or 1 when a single attempt sent a large prompt)."""
    if guard_enabled(agent) and _attempt_input_tokens(agent, response) >= LARGE_PROMPT_TOKENS:
        return REDUCED_EMPTY_RETRY_BUDGET
    return DEFAULT_EMPTY_RETRY_BUDGET


def streak_input_tokens(agent: Any) -> int:
    """Input tokens the current empty streak has sent, 0 when unknown."""
    return getattr(agent, _STREAK_TOKENS_ATTR, 0) or 0
