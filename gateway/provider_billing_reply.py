"""The chat reply for a provider error that says the account cannot pay for the request."""

import re

from agent.error_classifier import (
    _BILLING_PATTERNS, _FREE_TIER_REFUSAL_PATTERNS, _RATE_LIMIT_PATTERNS, _USAGE_LIMIT_PATTERNS,
    _USAGE_LIMIT_TRANSIENT_SIGNALS)
from agent.i18n import t
from agent.retry_utils import reset_delay_from_message

_STATUS_402_RE = re.compile(r"\b(?:http|code|status)\W{0,3}402\b")
# The classifier's billing wording, without the phrases that do not prove a spent balance.
_NOT_A_SPENT_BALANCE = (*_FREE_TIER_REFUSAL_PATTERNS, "account is deactivated", "plan does not include", "out of extra usage")
_SPENT_BALANCE = tuple(p for p in _BILLING_PATTERNS if p not in _NOT_A_SPENT_BALANCE) + ("spending limit", "monthly budget")


def spent_balance_reply(text: str) -> str:
    """The "balance or quota is used up" reply for a provider error that says so, else "". Never quotes the
    error. A limit that a wait clears stays a rate limit, as in the classifier's 402 and 429 rules."""
    msg = text.lower()
    if not _STATUS_402_RE.search(msg) and not any(p in msg for p in _SPENT_BALANCE):
        return ""
    if "in_flight_budget" in msg:  # OpenRouter holds credit for running requests; the account still has some
        return ""
    if (any(p in msg for p in (*_USAGE_LIMIT_PATTERNS, *_RATE_LIMIT_PATTERNS, "rate-limited", "429"))
            and (any(p in msg for p in _USAGE_LIMIT_TRANSIENT_SIGNALS) or reset_delay_from_message(text))):
        return ""
    return "⚠️ " + t("gateway.errors.hint_quota").strip()
