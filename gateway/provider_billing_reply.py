"""The chat reply for a provider error that says the account cannot pay for the request."""

import re

from agent.error_classifier import (
    _403_404_WALL_PATTERNS, _BILLING_ERROR_CODES, _BILLING_PATTERNS, _DETAIL_WALL_CODES, _FREE_TIER_REFUSAL_PATTERNS,
    _LONG_QUOTA_WINDOW_PATTERNS, _PERMISSION_REFUSAL_TYPES, _RATE_LIMIT_PATTERNS, _RESOURCE_EXHAUSTED_PATTERNS,
    _USAGE_LIMIT_PATTERNS, _XAI_SPENDING_LIMIT_ERROR_CODE)
from agent.google_quota_errors import _SPENDING_CAP
from agent.i18n import t
from agent.provider_error_resets import body_reset, names_spent_minute_window
from agent.retry_utils import parse_retry_after_seconds, reset_delay_from_message

_STATUS_402_RE = re.compile(r"\b(?:http|code|status)\W{0,3}402\b")
_STATUS_403_RE = re.compile(r"\b(?:http|code|status)\W{0,3}403\b")
_PERMISSION_TYPE_RE = re.compile(rf"""['"]type['"]\s*:\s*['"](?:{"|".join(sorted(_PERMISSION_REFUSAL_TYPES))})['"]""")
_CODE_OR_TYPE_FIELD_RE = re.compile(r"""['"](?:code|type)['"]\s*:\s*['"][^'"]*['"]""")
# Structured reset fields as the SDKs print them; ``retryDelay`` is Google's ("34s").
_RESET_AT_FIELD_RE = re.compile(r"""\bresets?_at['"]?\s*[:=]\s*['"]?([\d.]+\b(?![-:])|[^'"}]+)""")
_RETRY_FIELD_RE = re.compile(r"""\b(?:retry_after|retrydelay)['"]?\s*[:=]\s*['"]?([\d.]+)""")
# A clock time or a calendar date ("resets 3pm", "resets 23:52", "resets on nov 20"), which the delay grammars leave out.
_RESET_CLOCK_RE = re.compile(
    r"\bresets? (?:on |at )?(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.? \d{1,2}\b"
    r"|\d{4}-\d\d-\d\d|\d{1,2}(?::\d\d(?: ?[ap]m)?| ?[ap]m)\b)")
# Refusals that topping up does not lift, whatever the status or code next to them says.
_NOT_A_SPENT_BALANCE = (
    *_FREE_TIER_REFUSAL_PATTERNS, "not supported on the free tier", "deactivated", "plan does not include", "out of extra usage")
# Google's spending cap comes without a code; its sentence is as decisive as one.
_SPENT_CODES = (
    *_BILLING_ERROR_CODES, *(code for code, wall in _DETAIL_WALL_CODES.items() if wall == "monthly_cap"), _SPENDING_CAP)
_SPENT_BALANCE = (*_BILLING_PATTERNS, *_SPENT_CODES, "spending limit", "monthly budget")
_LIMITS = (
    *_USAGE_LIMIT_PATTERNS, *_RATE_LIMIT_PATTERNS, *_LONG_QUOTA_WINDOW_PATTERNS, "requests per min", "rate-limited", "429")
# Whole phrases, since "context window" or "0 requests remaining" do not say that a wait helps.
_WAIT_HELPS_RE = re.compile(
    r"\b(?:try again|retry) (?:later|shortly|soon|tomorrow|in (?:an?|few|some|several)\b)|\bplease wait\b|\bwait (?:\d|an? |until )"
    r"|\b(?:resets?|rests?) (?:at|in|after|until)\b(?! payment)|(?<!not )\bavailable (?:again|in)\b(?! your)|\bper (?:min|minute|second)\b"
    r"|\b[1-9]\d* requests remaining|(?<!context[ -])(?<!billing )\bwindow\b|\bperiodic (?:usage|quota|limit)")
# A bare "try again" helps only where the text does not ask for money: it may mean "after you paid".
_BARE_RETRY_RE = re.compile(r"(?<!not )\b(?:try again|retry)\b")
_ASKS_FOR_MONEY = ("credit", "balance", "funds", "budget", "spending", "top up", "upgrade", "payment", "purchase", "billing limit", "hard limit")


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


def _names_reset(msg: str) -> bool:
    # Upper case again: an ISO instant's "z" is only read as "Z".
    return bool(reset_delay_from_message(msg) or names_spent_minute_window(msg) or "will regain access on " in msg
                or _RESET_CLOCK_RE.search(msg) or any(body_reset({"reset_at": at.upper()}) for at in _RESET_AT_FIELD_RE.findall(msg)))


def _limit_reopens(msg: str) -> bool:
    """Whether the error is a limit that a wait clears: it names its reset, or it is a limit without a billing
    code and says to wait."""
    # Google puts a wait of seconds beside every limit, so one next to its monthly cap is not the cap's reset.
    if _SPENDING_CAP in msg:
        return False
    if _names_reset(msg):
        return True
    if any(c in msg for c in _SPENT_CODES):
        return False
    if any(map(parse_retry_after_seconds, _RETRY_FIELD_RE.findall(msg))):
        return True
    limit = any(p in msg for p in _LIMITS)
    if limit and _WAIT_HELPS_RE.search(msg):
        return True
    exhausted = "429" in msg and any(p in msg for p in _RESOURCE_EXHAUSTED_PATTERNS)
    return bool(exhausted or limit and _BARE_RETRY_RE.search(msg)) and not any(p in msg for p in _ASKS_FOR_MONEY)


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
