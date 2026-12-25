"""Retry utilities — jittered backoff for decorrelated retries.

Jittered delays (vs. fixed exponential) prevent thundering-herd retry spikes
when many sessions hit the same rate-limited provider concurrently.
"""

import json
import math
import random
import re
import threading
import time
from datetime import datetime, timedelta, timezone, UTC
from email.utils import parsedate_to_datetime
from typing import Any, Callable, Optional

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
# The same schedule rides out code 1302 ("Rate limit reached for requests"), the plan's short
# request-frequency window: it sends no ``Retry-After``, so the default 2-4s retries keep landing
# inside it and a long-running agent dies in under ten seconds. Any Coding Plan model can get it.
_ZAI_CODING_OVERLOAD_LONG_BACKOFF = (30.0, 60.0, 90.0, 120.0)
_ZAI_CODING_OVERLOAD_SHORT_ATTEMPTS = 3
# International and China Coding Plan endpoints; setup auto-detects either one.
_ZAI_CODING_ENDPOINTS = ("api.z.ai/api/coding/paas/v4", "open.bigmodel.cn/api/coding/paas/v4")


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
    try:
        seconds = float(raw)
    except OverflowError:
        return None
    except (TypeError, ValueError):
        instant = http_date_timestamp(raw) if isinstance(raw, str) else None
        return max(0.0, instant - time.time()) if instant is not None else None
    return max(0.0, seconds) if math.isfinite(seconds) else None


def http_date_timestamp(text: str) -> Optional[float]:
    """Parse an HTTP date as an instant, never a duration."""
    try:
        when = parsedate_to_datetime(text.strip())
    except (TypeError, ValueError, OverflowError):
        return None
    if when is None:  # older stdlib returns None instead of raising
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=UTC)
    return (when - datetime(1970, 1, 1, tzinfo=UTC)).total_seconds()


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
_RESETS_AT_RE = re.compile(
    r"(?:resets?|try\s+again|retry|available(?:\s+again)?)\s+(?:at|on)\s+"
    r"(?:(\d{4}-\d{2}-\d{2}[t ]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:z|[+-]\d{2}:?\d{2})?)"
    r"|(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?(?:\s*\(?(utc|gmt|z)\)?)?)(?![\d:])",
    re.IGNORECASE,
)
_RETRY_AFTER_SECONDS_RE = re.compile(r"retry\s+(?:after\s+)?(\d+(?:\.\d+)?)\s*(?:sec|secs|seconds|s\b)", re.IGNORECASE)
# The plan usage-limit body field as it appears once stringified: ``'resets_in_seconds': 30995``.
# Match a whole field, never the magnitude of a negative or the prefix of a malformed value.
_RESETS_IN_SECONDS_FIELD_RE = re.compile(
    r"\bresets_in_seconds['\"]?\s*[:=]\s*(?P<quote>['\"]?)(\d+(?:\.\d+)?)(?P=quote)(?=\s*[,}\]]|\s*$)",
    re.IGNORECASE,
)


def _quota_reset_seconds(m: re.Match[str]) -> float:
    value = float(m.group(1))
    return value / 1000.0 if m.group(2).lower() == "ms" else value


def _resets_in_seconds(m: re.Match[str]) -> Optional[float]:
    if not any(m.groups()):  # "resets in" with no unit-bearing number: not this grammar
        return None
    days, hours, minutes, seconds, millis = (float(g or 0) for g in m.groups())
    return days * 86400 + hours * 3600 + minutes * 60 + seconds + millis / 1000.0


def _resets_at_seconds(m: re.Match[str]) -> Optional[float]:
    """Seconds until the instant a "resets at ..." names. A bare clock time is its next occurrence
    (UTC when the text says so, else this host's local time); one with no am/pm or minutes is a bare
    number ("resets at 5 requests") and not a time."""
    iso, hour, minute, meridiem, utc = m.groups()
    now = datetime.now(UTC)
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
    local_now = now if utc else now.astimezone()
    when = local_now.replace(hour=hour_value, minute=int(minute or 0), second=0, microsecond=0)
    if when <= local_now:
        when += timedelta(days=1)
    return (when - local_now).total_seconds()


# An explicit "retry after N s" wins over "resets in ..." (the credential pool's precedence):
# a body carrying both describes a short throttle inside a long quota window, and the
# shorter explicit wait is the one the provider actually asks for.
RETRY_DELAY_PATTERNS = (
    (_QUOTA_RESET_DELAY_RE, _quota_reset_seconds),
    (_RETRY_AFTER_SECONDS_RE, lambda m: float(m.group(1))),
    (_RESETS_IN_SECONDS_FIELD_RE, lambda m: float(m.group(2))),
    (_RESETS_IN_RE, _resets_in_seconds),
    (_RESETS_AT_RE, _resets_at_seconds),
)


def format_reset_window(seconds: float) -> str:
    """``~9h`` / ``~45 min`` for chat copy naming when a quota window reopens (ceilinged)."""
    seconds = int(seconds)
    return f"~{-(-seconds // 3600)}h" if seconds >= 3600 else f"~{-(-seconds // 60)} min"


def reset_delay_from_message(message: str) -> Optional[float]:
    """Seconds-until-reset parsed from free-text provider error messages, or None."""
    if not message:
        return None
    for pattern, to_seconds in RETRY_DELAY_PATTERNS:
        # finditer: "try again in a moment ... resets in 8 hours" names its window in the second match.
        for m in pattern.finditer(message):
            if (seconds := to_seconds(m)) is not None and math.isfinite(seconds):
                return seconds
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


def _zai_error_code(error: Any) -> str | None:
    """Z.AI's structured ``error.code`` when the exception kept the response body, else None."""
    body = getattr(error, "body", None)
    if isinstance(body, str):
        try:
            body = json.loads(body)
        except ValueError:
            body = None
    if isinstance(body, dict):
        nested = body.get("error", body)
        code = nested.get("code") if isinstance(nested, dict) else None
        return str(code) if code is not None else None
    return None


def is_zai_coding_throttle_error(*, base_url: str | None, model: str | None, error: Any) -> bool:
    """True for the Z.AI Coding Plan 429s that a longer wait rides out: code 1302 ("Rate limit
    reached for requests" — the plan's short request-frequency window, which sends no
    ``Retry-After``) on any model, and the GLM-5.2 overload shape (code 1305 / "temporarily
    overloaded"). Quota (1308 / 1310) and fair-use (1313) errors keep the default retry policy."""
    if getattr(error, "status_code", None) != 429:
        return False
    url = (base_url or "").lower()
    # The Anthropic adapter strips a trailing /v1. Only opt in Z.AI's explicit 1302,
    # not generic Anthropic rate limits or the Coding Plan's GLM-5.2 overload rule.
    if url.rstrip("/").removesuffix("/v1") == "https://api.z.ai/api/anthropic":
        return _zai_error_code(error) == "1302"
    if not any(endpoint in url for endpoint in _ZAI_CODING_ENDPOINTS):
        return False
    code = _zai_error_code(error)
    if code == "1302" or (code is None and "rate limit reached for requests" in _error_text(error)):
        return True
    text = _error_text(error)
    return "glm-5.2" in (model or "").lower() and ("1305" in text or "temporarily overloaded" in text)


def is_zai_coding_overload_error(*, base_url: str | None, model: str | None, error: Any) -> bool:
    """Backward-compatible alias of :func:`is_zai_coding_throttle_error`."""
    return is_zai_coding_throttle_error(base_url=base_url, model=model, error=error)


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


def _from_cause_chain(error: Exception, pick: Callable[[Any], Any], default: Any) -> Any:
    """First non-None ``pick(exc)`` over the error and its __cause__/__context__ chain (max 5 deep)."""
    current = error
    for _ in range(5):
        found = pick(current)
        if found is not None:
            return found
        cause = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
        if cause is None or cause is current:
            break
        current = cause
    return default


def _status_of(exc: Any) -> Optional[int]:
    code = getattr(exc, "status_code", None)
    if isinstance(code, int):
        return code
    code = getattr(exc, "status", None)  # some SDKs use .status
    if isinstance(code, int) and 100 <= code < 600:
        return code
    # botocore ClientError / httpx HTTPStatusError keep the status on their response.
    response = getattr(exc, "response", None)
    meta = response.get("ResponseMetadata") if isinstance(response, dict) else None
    code = meta.get("HTTPStatusCode") if isinstance(meta, dict) else getattr(response, "status_code", None)
    return code if isinstance(code, int) and not isinstance(code, bool) and 100 <= code < 600 else None


def provider_error_source(error: Any, *, explicit_only: bool = False) -> Any:
    """Stop at the first provider failure; never mix its body with a previous response's headers."""
    def pick(exc: Any) -> Any:
        if (_status_of(exc) is not None or getattr(exc, "response", None) is not None
                or getattr(exc, "body", None) is not None):
            return exc
        if (explicit_only or getattr(exc, "__suppress_context__", False)) and getattr(exc, "__cause__", None) is None:
            return error
        return None

    return _from_cause_chain(error, pick, error)


def retry_error_source(error: Any) -> Any:
    """Only inherit retry hints from a wrapped HTTP 429."""
    source = provider_error_source(error, explicit_only=True)
    return source if _status_of(source) == 429 else error


def reset_envelope(error: Any, body: Any) -> Any:
    """Recover sibling reset fields when the SDK exposed just the inner error of a 429."""
    if not isinstance(body, (dict, str)) or getattr(error, "status_code", None) != 429:
        return body
    response = getattr(error, "response", None)
    if getattr(response, "status_code", None) != 429:
        return body
    try:
        content = getattr(response, "content", None)
        if not isinstance(content, (bytes, str)) or len(content) > 65536:
            return body
        envelope = json.loads(content)
        keys = ("retry_after", "reset_at", "resets_at", "resets_in_seconds")
        if isinstance(envelope, dict) and envelope.get("error") == body:
            siblings = {k: envelope[k] for k in keys if k in envelope}
            if siblings:
                return {"error": body, **siblings}
    except (ValueError, RuntimeError, RecursionError):
        return body
    return body


def edge_error_page(error: Any) -> bool:
    """True for Cloudflare's own generated 5xx page: its JSON body says ``cloudflare_error: true`` and
    always ``retry_after: 60``, echoed in a ``Retry-After`` header. That is boilerplate, not a cooldown
    the provider chose; a header that differs from the body's value is the origin's and is honoured.
    A rate limit or overload (429/503/529) is never one, whatever its body says."""
    source = provider_error_source(error)
    status = _status_of(source)
    body = getattr(source, "body", None)
    if status is None or not 500 <= status < 600 or status in (503, 529):
        return False
    if not (isinstance(body, dict) and body.get("cloudflare_error") is True):
        return False
    header = parse_retry_after_seconds(getattr(getattr(source, "response", None), "headers", None))
    return header is None or header == parse_retry_after_seconds(body.get("retry_after"))


def provider_retry_after_seconds(error: Any) -> Optional[float]:
    """Provider-declared cooldown: the ``Retry-After`` header, else a ``retry_after`` body field
    (top level or nested under ``error``). None when absent, unparseable or zero: a zero or expired
    cooldown carries no usable wait, and treating it as one would hot-loop the provider."""
    error = retry_error_source(error)
    value = parse_retry_after_seconds(getattr(getattr(error, "response", None), "headers", None))
    if not value:
        body = reset_envelope(error, getattr(error, "body", None))
        if isinstance(body, dict):
            nested = body.get("error")
            value = parse_retry_after_seconds((nested if isinstance(nested, dict) else body).get("retry_after"))
            if not value and isinstance(nested, dict):
                # A top-level retry_after can coexist with a nested error object.
                value = parse_retry_after_seconds(body.get("retry_after"))
    return value if value is not None and value > 0 else None
