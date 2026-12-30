"""The chat reply for a provider error that says the account cannot pay for the request."""

import re

from agent.error_classifier import (
    _403_404_WALL_PATTERNS, _BILLING_ERROR_CODES, _BILLING_PATTERNS, _FREE_TIER_REFUSAL_PATTERNS,
    _PERMISSION_REFUSAL_TYPES, _RATE_LIMIT_PATTERNS, _USAGE_LIMIT_PATTERNS, _USAGE_LIMIT_TRANSIENT_SIGNALS,
    _XAI_SPENDING_LIMIT_ERROR_CODE)
from agent.i18n import t
from agent.provider_error_resets import names_spent_minute_window
from agent.retry_utils import reset_delay_from_message

_STATUS_402_RE = re.compile(r"\b(?:http|code|status)\W{0,3}402\b")
_STATUS_403_RE = re.compile(r"\b(?:http|code|status)\W{0,3}403\b")
_PERMISSION_TYPE_RE = re.compile(rf"""['"]type['"]\s*:\s*['"](?:{"|".join(sorted(_PERMISSION_REFUSAL_TYPES))})['"]""")
_CODE_OR_TYPE_FIELD_RE = re.compile(r"""['"](?:code|type)['"]\s*:\s*['"][^'"]*['"]""")
_RESET_AT_FIELD_RE = re.compile(r"""\bresets?_at['"]?\s*[:=]\s*['"]?\d""")
# Refusals that topping up does not lift, whatever the status or code next to them says.
_NOT_A_SPENT_BALANCE = (
    *_FREE_TIER_REFUSAL_PATTERNS, "not supported on the free tier", "deactivated", "plan does not include", "out of extra usage")
_SPENT_CODES = tuple(_BILLING_ERROR_CODES)
_SPENT_BALANCE = (*_BILLING_PATTERNS, *_SPENT_CODES, "spending limit", "monthly budget")
_LIMITS = (*_USAGE_LIMIT_PATTERNS, *_RATE_LIMIT_PATTERNS, "rate-limited", "429")
# Without the bare "try again" and "retry": after "add credits and" they do not say that a wait helps.
_WAIT_HELPS = (*(s for s in _USAGE_LIMIT_TRANSIENT_SIGNALS if s not in ("try again", "retry")), "try again later", "retry later")


def _permission_refusal(msg: str) -> bool:
    """The classifier's 403 rule on the error's text: a relay may reuse a billing code for a refused permission,
    so only wording outside the ``code`` and ``type`` fields counts as a bill."""
    if not (_STATUS_403_RE.search(msg) and _PERMISSION_TYPE_RE.search(msg)) or _XAI_SPENDING_LIMIT_ERROR_CODE in msg:
        return False
    prose = _CODE_OR_TYPE_FIELD_RE.sub("", msg)
    return not any(p in prose for p in (*_403_404_WALL_PATTERNS, "monthly budget"))


def _about_billing(msg: str) -> bool:
    if any(p in msg for p in _NOT_A_SPENT_BALANCE) or _permission_refusal(msg):
        return False
    return bool(_STATUS_402_RE.search(msg)) or any(p in msg for p in _SPENT_BALANCE)


def _limit_reopens(msg: str) -> bool:
    """Whether the error is a limit that a wait clears: it names its reset, or it is a limit without a billing
    code and says to wait."""
    if reset_delay_from_message(msg) or _RESET_AT_FIELD_RE.search(msg) or names_spent_minute_window(msg):
        return True
    return any(p in msg for p in _LIMITS) and any(p in msg for p in _WAIT_HELPS) and not any(c in msg for c in _SPENT_CODES)


def billing_limit_reopens(text: str) -> bool:
    """Whether a billing error names a limit that a wait clears, so its reply is the rate-limit one."""
    msg = text.lower()
    return _about_billing(msg) and _limit_reopens(msg)


def spent_balance_reply(text: str) -> str:
    """The "balance or quota is used up" reply for a provider error that says so, else "". Never quotes the error."""
    msg = text.lower()
    # OpenRouter holds credit for running requests ("in_flight_budget"); the account still has some.
    if not _about_billing(msg) or "in_flight_budget" in msg or _limit_reopens(msg):
        return ""
    return "⚠️ " + t("gateway.errors.hint_quota").strip()
