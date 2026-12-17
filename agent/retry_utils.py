"""Retry utilities — jittered backoff for decorrelated retries.

Jittered delays (vs. fixed exponential) prevent thundering-herd retry spikes
when many sessions hit the same rate-limited provider concurrently.
"""

import random
import re
import threading
import time
from datetime import datetime, timedelta, timezone, UTC
from email.utils import parsedate_to_datetime
from typing import Any, Optional

# Monotonic counter for jitter-seed uniqueness within a process; locked
# because concurrent gateway sessions retry simultaneously.
_jitter_counter = 0
_jitter_lock = threading.Lock()

# Z.AI Coding Plan's GLM-5.2 endpoint often returns 429 code 1305 ("service may be
# temporarily overloaded"). Short retries hammer the same window, so after
# ``_ZAI_CODING_OVERLOAD_SHORT_ATTEMPTS`` normal retries the wait widens progressively;
# the cap stays interactive-friendly (a TUI message should fail visibly in minutes).
# The short count is shared by ``adaptive_rate_limit_backoff`` and
# ``zai_coding_overload_retry_ceiling`` so the two cannot silently desync.
_ZAI_CODING_OVERLOAD_LONG_BACKOFF = (30.0, 60.0, 90.0, 120.0)
_ZAI_CODING_OVERLOAD_SHORT_ATTEMPTS = 3


def parse_retry_after_seconds(value_or_headers: Any) -> Optional[float]:
    """Parse a ``Retry-After`` value (numeric / HTTP-date) or a headers mapping (both casings tried) into
    seconds, clamped at 0.0; None when absent / unparseable."""
    raw = value_or_headers
    if raw is not None and not isinstance(raw, (str, int, float)):
        getter = getattr(raw, "get", None)
        if not callable(getter):
            return None
        try:
            raw = getter("Retry-After")
            if raw is None:
                raw = getter("retry-after")
        except Exception:
            return None
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return max(0.0, float(raw))
    text = str(raw).strip()
    if not text:
        return None
    try:
        return max(0.0, float(text))
    except (TypeError, ValueError):
        pass
    # HTTP-date form (RFC 7231): seconds until that instant, clamped at 0.
    try:
        when = parsedate_to_datetime(text)
    except (TypeError, ValueError):
        return None
    if when is None:  # older stdlib returns None instead of raising
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return max(0.0, (when - datetime.now(UTC)).total_seconds())


# Free-text "reset" grammars providers put in error bodies, tried in order. One table so the
# conversation loop's error context and the credential pool's cooldown agree on the same wait.
_QUOTA_RESET_DELAY_RE = re.compile(r"quotaResetDelay[:\s\"]+(\d+(?:\.\d+)?)(ms|s)", re.IGNORECASE)
# "Resets in 4hr 5min" (weekly usage limits), "resets in 2 hours 5 minutes", "resets in 30s";
# proxies word the same window "(reset after 2m)" (#42167); OpenAI says "Please try again in 6m0s" /
# "in 20ms", Gemini "Please retry in 33.4s", weekly caps "resets in 6 days 4 hours" (#18697).
# A unit must not run into a letter ("20ms" is not 20 minutes), but may run into the next number ("6m0s").
_UNIT_END = r"(?![a-z])"
_RESETS_IN_RE = re.compile(
    r"(?:resets?|try\s+again|retry|available(?:\s+again)?)\s+(?:in|after)\s+"
    rf"(?:(\d+(?:\.\d+)?)\s*(?:d|day|days){_UNIT_END}\s*,?\s*)?"
    rf"(?:(\d+(?:\.\d+)?)\s*(?:h|hr|hrs|hour|hours){_UNIT_END}\s*,?\s*)?"
    rf"(?:(\d+(?:\.\d+)?)\s*(?:m|min|mins|minute|minutes){_UNIT_END}\s*,?\s*)?"
    rf"(?:(\d+(?:\.\d+)?)\s*(?:s|sec|secs|second|seconds){_UNIT_END})?"
    rf"(?:(\d+(?:\.\d+)?)\s*(?:ms|msec|milliseconds){_UNIT_END})?", re.IGNORECASE,
)
# "resets at 3:00 PM", "try again at 15:00 UTC", "resets at 2026-12-04T03:00:00Z": a stated instant.
# Also "try again after 20:38:14" (Agnes, absolute clock time with seconds, #156641).
# Capture the preposition (at/on/after) to distinguish "daily reset rolls to tomorrow" vs "drip-feed slot expired → None".
_RESETS_AT_RE = re.compile(
    r"(?:resets?|try\s+again|retry|available(?:\s+again)?)\s+((?:at|on|after))\s+"
    r"(?:(\d{4}-\d{2}-\d{2}[t ]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:z|[+-]\d{2}:\d{2})?)"
    r"|(\d{1,2})(?::(\d{2})(?::(\d{2}))?)?\s*(am|pm|a\.m\.|p\.m\.)?(?:\s*\(?(utc|gmt|z)\)?)?)(?![\d:])",
    re.IGNORECASE,
)
_RETRY_AFTER_SECONDS_RE = re.compile(r"retry\s+(?:after\s+)?(\d+(?:\.\d+)?)\s*(?:sec|secs|seconds|s\b)", re.IGNORECASE)
# The plan usage-limit body field as it appears once stringified: ``'resets_in_seconds': 30995``.
_RESETS_IN_SECONDS_FIELD_RE = re.compile(r"resets_in_seconds\W{1,4}(\d+(?:\.\d+)?)", re.IGNORECASE)


def _quota_reset_seconds(m: re.Match[str]) -> float:
    value = float(m.group(1))
    return value / 1000.0 if m.group(2).lower() == "ms" else value


def _resets_in_seconds(m: re.Match[str]) -> Optional[float]:
    if not any(m.groups()):  # "resets in" with no unit-bearing number: not this grammar
        return None
    days, hours, minutes, seconds, millis = (float(g or 0) for g in m.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds + millis / 1000.0


def _resets_at_seconds(m: re.Match[str], reference_now: Optional[datetime] = None) -> Optional[float]:
    """Seconds until the instant a "resets at ..."/"try again after ..." names. A bare clock time
    is its next occurrence (UTC when the text says so, else this host's local time); one with no
    am/pm or minutes is a bare number ("resets at 5 requests") and not a time. Also handles
    absolute clock times with seconds ("try again after 20:38:14", Agnes #156641).

    When reference_now is provided (from the HTTP Date header), it corrects local clock skew.
    For "try again after" (preposition "after"), an expired instant returns None (slot consumed);
    for "resets at/on", an expired instant rolls to tomorrow (daily reset).
    """
    # groups: 0=prep (at/on/after), 1=iso, 2=hour, 3=minute, 4=seconds, 5=meridiem, 6=utc
    groups = m.groups()
    prep, iso, hour, minute, seconds, meridiem, utc = groups
    now = reference_now or datetime.now(UTC)
    if iso:
        try:
            when = datetime.fromisoformat(iso.upper().replace(" ", "T"))
        except ValueError:
            return None
        when = when if when.tzinfo else when.astimezone()
        return max(0.0, (when - now).total_seconds())
    if minute is None and meridiem is None:
        return None
    hour_value = int(hour)
    if meridiem:
        if not 1 <= hour_value <= 12:
            return None
        hour_value = hour_value % 12 + (12 if meridiem.lower().startswith("p") else 0)
    if hour_value > 23 or int(minute or 0) > 59:
        return None
    sec = int(seconds or 0)
    if sec > 59:
        return None
    local_now = now if utc else now.astimezone()
    when = local_now.replace(hour=hour_value, minute=int(minute or 0), second=sec, microsecond=0)
    if when <= local_now:
        # "try again after" = single drip-feed slot, expired means it's gone
        # "resets at/on" = daily reset, rolls to tomorrow
        if prep and prep.lower() == "after":
            return None
        when += timedelta(days=1)
    return (when - local_now).total_seconds()


# An explicit "retry after N s" wins over "resets in ..." (the credential pool's precedence):
# a body carrying both describes a short throttle inside a long quota window, and the
# shorter explicit wait is the one the provider actually asks for.
RETRY_DELAY_PATTERNS = (
    (_QUOTA_RESET_DELAY_RE, _quota_reset_seconds),
    (_RETRY_AFTER_SECONDS_RE, lambda m: float(m.group(1))),
    (_RESETS_IN_SECONDS_FIELD_RE, lambda m: float(m.group(1))),
    (_RESETS_IN_RE, _resets_in_seconds),
    (_RESETS_AT_RE, _resets_at_seconds),
)


def format_reset_window(seconds: float) -> str:
    """``~9h`` / ``~45 min`` for chat copy naming when a quota window reopens (ceilinged)."""
    seconds = int(seconds)
    return f"~{-(-seconds // 3600)}h" if seconds >= 3600 else f"~{-(-seconds // 60)} min"


def reset_delay_from_message(message: str, date_header: Optional[str] = None) -> Optional[float]:
    """Seconds-until-reset parsed from free-text provider error messages, or None.

    When date_header is provided (HTTP Date header from the 429 response), it corrects
    local clock skew. The result is capped at RETRY_AFTER_CAP_S (600s).
    """
    if not message:
        return None

    reference_now = None
    if date_header:
        try:
            reference_now = parsedate_to_datetime(date_header)
            if reference_now.tzinfo is None:
                reference_now = reference_now.replace(tzinfo=UTC)
        except (TypeError, ValueError):
            reference_now = None

    # Build pattern list with reference_now threaded through to _resets_at_seconds
    for pattern, to_seconds in RETRY_DELAY_PATTERNS:
        for m in pattern.finditer(message):
            if pattern is _RESETS_AT_RE:
                seconds = _resets_at_seconds(m, reference_now)
            else:
                seconds = to_seconds(m)
            if seconds is not None:
                return min(seconds, RETRY_AFTER_CAP_S)
    return None


def jittered_backoff(attempt: int, *, base_delay: float = 5.0, max_delay: float = 120.0, jitter_ratio: float = 0.5) -> float:
    """min(base * 2^(attempt-1), max_delay) + uniform jitter in
    [0, jitter_ratio * delay]. ``attempt`` is 1-based."""
    global _jitter_counter
    with _jitter_lock:
        _jitter_counter += 1
        tick = _jitter_counter

    exponent = max(0, attempt - 1)
    delay = max_delay if (exponent >= 63 or base_delay <= 0) else min(base_delay * (2 ** exponent), max_delay)

    # Seed from time + counter so coarse clocks still decorrelate.
    seed = (time.time_ns() ^ (tick * 0x9E3779B9)) & 0xFFFFFFFF
    return delay + random.Random(seed).uniform(0, jitter_ratio * delay)


def _error_text(error: Any) -> str:
    """Best-effort flattened provider error text for retry classification."""
    parts = [error, getattr(error, "message", None), getattr(error, "body", None), getattr(error, "response", None)]
    return " ".join(str(part) for part in parts if part is not None).lower()


def is_zai_coding_overload_error(*, base_url: str | None, model: str | None, error: Any) -> bool:
    """True only for the narrow Z.AI Coding Plan overload shape (429 + code
    1305 / "temporarily overloaded"), so ordinary quota 429s still fail fast."""
    text = _error_text(error)
    return (
        getattr(error, "status_code", None) == 429
        and "api.z.ai/api/coding/paas/v4" in (base_url or "").lower()
        and "glm-5.2" in (model or "").lower()
        and ("1305" in text or "temporarily overloaded" in text)
    )


def adaptive_rate_limit_backoff(
    attempt: int, *, base_url: str | None, model: str | None, error: Any, default_wait: float,
    short_attempts: int = _ZAI_CODING_OVERLOAD_SHORT_ATTEMPTS,
) -> tuple[float, str | None]:
    """``(wait_seconds, reason_label)``: ``default_wait`` for most providers; Z.AI Coding GLM-5.2 overloads keep
    ``short_attempts`` short retries, then 30→60→90→120s with light jitter. ``attempt`` is 1-based."""
    if not is_zai_coding_overload_error(base_url=base_url, model=model, error=error):
        return default_wait, None
    if attempt <= short_attempts:
        return default_wait, "zai_coding_overload_short"
    idx = min(attempt - short_attempts - 1, len(_ZAI_CODING_OVERLOAD_LONG_BACKOFF) - 1)
    base_delay = _ZAI_CODING_OVERLOAD_LONG_BACKOFF[idx]
    return jittered_backoff(1, base_delay=base_delay, max_delay=base_delay, jitter_ratio=0.2), "zai_coding_overload_long"


def zai_coding_overload_retry_ceiling(short_attempts: int = _ZAI_CODING_OVERLOAD_SHORT_ATTEMPTS) -> int:
    """Retry-loop ceiling for the full Z.AI overload schedule: one past the last long entry,
    because the loop gives up when ``retry_count >= ceiling`` BEFORE computing the attempt's
    backoff (the default ``api_max_retries`` of 3 equals ``short_attempts``)."""
    return short_attempts + len(_ZAI_CODING_OVERLOAD_LONG_BACKOFF) + 1


# A wait longer than this is one a person feels: a non-rate-limit Retry-After this long is announced
# when it starts, and on the Nous free tier an attended session ends the turn instead of sitting through it.
LIVE_RETRY_WAIT_CAP_S = 60.0
# Anthropic Tier 1 input-token buckets reset in ~171s, so a 120s cap re-tripped the limit; 600s
# covers realistic provider windows while still rejecting pathological values (#26293).
RETRY_AFTER_CAP_S = 600.0


def provider_retry_after_seconds(error: Any) -> Optional[float]:
    """Provider-declared cooldown: the ``Retry-After`` header, else a ``retry_after`` body field
    (top level or nested under ``error``). None when absent, unparseable or zero: a zero or expired
    cooldown carries no usable wait, and treating it as one would hot-loop the provider."""
    value = parse_retry_after_seconds(getattr(getattr(error, "response", None), "headers", None))
    if value is None:
        body = getattr(error, "body", None)
        if isinstance(body, dict):
            nested = body.get("error")
            value = parse_retry_after_seconds((nested if isinstance(nested, dict) else body).get("retry_after"))
            if value is None and isinstance(nested, dict):
                # A top-level retry_after can coexist with a nested error object.
                value = parse_retry_after_seconds(body.get("retry_after"))
    return value if value is not None and value > 0 else None
