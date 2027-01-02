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
from typing import Any, Callable, Iterator, Optional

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
    seconds, clamped at 0.0; None when absent / unparseable. A mapping's ``retry-after-ms`` wins over
    ``Retry-After``, matching the OpenAI SDK whose own retries Hermes disables (Azure sends it); under a second
    it counts as 1 s, the least ``Retry-After`` can ask for, so a 20 ms hint cannot spend every retry at once."""
    raw = value_or_headers
    if raw is not None and not isinstance(raw, (str, int, float)):
        getter = getattr(raw, "get", None)
        if not callable(getter):
            return None
        try:
            millis = getter("retry-after-ms")
            if millis is None:
                millis = getter("Retry-After-Ms")
            raw = getter("Retry-After")
            if raw is None:
                raw = getter("retry-after")
        except Exception:
            return None
        try:
            seconds = float(str(millis).strip()) / 1000.0 if millis is not None else math.nan
        except ValueError:
            seconds = math.nan  # malformed millis: fall back to Retry-After
        if math.isfinite(seconds):
            return max(1.0, seconds) if seconds > 0 else 0.0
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
# "resets at 3:00 PM", "try again at 15:00 UTC", "rests until 2026-12-04T03:00:00Z": a stated instant.
_RESETS_AT_RE = re.compile(
    r"(?:resets?|rests?|try\s+again|retry|available(?:\s+again)?)\s+(?:at|on|until)\s+"
    r"(?:(\d{4}-\d{2}-\d{2}[t ]\d{1,2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:z|[+-]\d{2}:?\d{2})?)"
    r"|(\d{1,2})(?::(\d{2}))?\s*(am|pm|a\.m\.|p\.m\.)?(?:\s*\(?(utc|gmt|z)\)?)?)(?![\d:])",
    re.IGNORECASE,
)
# Z.AI's plan limits state their reset in China time without saying so: "Usage limit reached for 5 hour. Your
# limit will reset at 2026-09-04 19:01:25" (codes 1308/1310, docs.z.ai/api-reference/api-code, #103038).
_ZAI_PLAN_LIMIT_RE = re.compile(r"limit (?:reached for [^.]{1,40}|exhausted)\.\s*your limit will $", re.IGNORECASE)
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


def _unstated_zone(m: re.Match[str]) -> Optional[timezone]:
    """China time for a zoneless reset in Z.AI's own sentence, None for anyone else's."""
    return timezone(timedelta(hours=8)) if _ZAI_PLAN_LIMIT_RE.search(m.string[:m.start()]) else None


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
        if when.tzinfo is None:
            zone = _unstated_zone(m)
            when = when.replace(tzinfo=zone) if zone else when.astimezone()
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


# A weekly plan wall names a wall-clock instant instead of a delay ("You've hit your weekly
# limit · resets Nov 20, 3pm (Asia/Tokyo)"), so the relative grammars above cannot answer it.
# Only these two absolute shapes are trusted, and only when a limit word sits just before the
# verb: prose that merely mentions a reset must not turn into a multi-day wait.
_MONTH_NUMBERS = {
    name: number for number, name in enumerate(
        ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)
}
_LIMIT_CONTEXT_RE = re.compile(r"rate[\s_-]?limit|limit|quota|usage|window", re.IGNORECASE)
_ABSOLUTE_RESET_RE = re.compile(
    r"resets?\s+(?:at\s+)?(?:"
    r"(?P<iso>\d{4}-\d{2}-\d{2})[T ](?P<iso_time>\d{2}:\d{2}(?::\d{2})?)"
    r"(?P<iso_zone>Z|[+-]\d{2}:?\d{2})?"
    r"|(?:(?P<mon>[a-z]{3})[a-z]*\.?\s+(?P<day>\d{1,2}),?\s+(?:at\s+)?"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<meridiem>am|pm)?)"
    r")(?:\s*\((?P<zone>[A-Za-z][A-Za-z0-9_+\-/]*)\))?",
    re.IGNORECASE,
)
# Time-first dated form: "resets at 3pm (Asia/Tokyo) on Nov 20" or "resets 3pm on Nov 20 (Asia/Tokyo)".
_TIME_FIRST_RESET_RE = re.compile(
    r"resets?\s+(?:at\s+)?"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<meridiem>am|pm)?"
    r"(?:\s*\((?P<zone>[A-Za-z][A-Za-z0-9_+\-/]*)\))?"
    r"\s+on\s+(?P<mon>[a-z]{3})[a-z]*\.?\s+(?P<day>\d{1,2})\b"
    r"(?:\s*\((?P<zone_after>[A-Za-z][A-Za-z0-9_+\-/]*)\))?",
    re.IGNORECASE,
)
# A reset instant is evidence about a window, not a licence to park forever: beyond two weeks
# the hint is more likely a misparse than a real plan boundary.
_MAX_RESET_HORIZON_SECONDS = 14 * 86400.0


# Not every wall names a date. The subscription limits this host actually hits say
#   "You've hit your weekly limit · resets 3pm (Asia/Tokyo)"   (clock + zone, no day)
#   "Limit resets at 09:31 (in 38m)"                             (clock + the provider's own delta)
#   "Limit resets at 09:31 (in 1h 38m)"                          (clock + compound delta)
#   "You've hit your daily limit · resets 23:52"                 (24-hour bare clock)
# so a bare clock is read as the NEXT occurrence of that wall-clock time. The provider's delta is
# a cross-check, not decoration: a zone-less clock may be written in the provider's zone, so when
# the two disagree the delta wins. A trailing "on <Mon D>" / "on <YYYY-MM-DD>" is refused here so
# a stale or invalid dated boundary can never silently downgrade into today/tomorrow's clock.
_CLOCK_IN_DELTA_RE = (
    r"(?:\s*\(\s*in\s*~?\s*"
    rf"(?:(?P<in_d>\d+)\s*(?:d|day|days){_UNIT_END}\s*,?\s*)?"
    rf"(?:(?P<in_h>\d+)\s*(?:h|hr|hrs|hour|hours){_UNIT_END}\s*,?\s*)?"
    rf"(?:(?P<in_m>\d+)\s*(?:m|min|mins|minute|minutes){_UNIT_END}\s*,?\s*)?"
    rf"(?:(?P<in_s>\d+)\s*(?:s|sec|secs|second|seconds){_UNIT_END})?"
    r"\s*\))?"
)
_CLOCK_RESET_RE = re.compile(
    r"resets?\s+(?:at\s+)?"
    r"(?P<hour>\d{1,2})(?::(?P<minute>\d{2}))?\s*(?P<meridiem>am|pm)?"
    r"(?!\s+\d{1,2}:\d{2})(?=[\s(]|[.,;]|$)"
    r"(?:\s*\((?P<zone>[A-Za-z][A-Za-z0-9_+\-/]*)\))?"
    + _CLOCK_IN_DELTA_RE,
    re.IGNORECASE,
)
# Checked in Python after greedy ``_CLOCK_RESET_RE`` matching so backtracking cannot drop an
# optional ``(zone)`` group to sneak past a regex lookahead.
_TRAILING_ON_DATE_RE = re.compile(
    r"\s+on\s+(?:[A-Za-z]{3,9}\.?\s+\d{1,2}|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)


def _resolve_message_zone(name: Optional[str]):
    """``tzinfo`` for an IANA name (the host's zone when absent), or None when unknown."""
    if not name:
        return datetime.now().astimezone().tzinfo
    from zoneinfo import ZoneInfo

    try:
        return ZoneInfo(name)
    except (KeyError, ValueError, OSError):  # ZoneInfoNotFoundError subclasses KeyError
        return None


def _parse_clock_hm(hour_str: str, minute_str: Optional[str], meridiem_str: Optional[str]) -> Optional[tuple[int, int]]:
    """``(hour_24, minute)`` for a clock token, or None when bare/invalid.

    A bare integer with neither ``:MM`` nor ``am``/``pm`` ("resets 5 times", "resets at 15")
    is not a trustworthy clock time.
    """
    meridiem = (meridiem_str or "").lower()
    if minute_str is None and not meridiem:
        return None
    try:
        hour = int(hour_str)
        minute = int(minute_str or 0)
    except (TypeError, ValueError):
        return None
    if meridiem:
        if not 1 <= hour <= 12:
            return None
        hour = (hour % 12) + (12 if meridiem == "pm" else 0)
    elif hour > 23:
        return None
    return (hour, minute) if 0 <= minute <= 59 else None


def _dated_reset_instant(match: "re.Match[str]", now: float, zone_name: Optional[str]) -> Optional[float]:
    """Epoch of one ``<Mon D>`` + clock match, or None when unreadable or out of horizon."""
    month = _MONTH_NUMBERS.get((match.group("mon") or "").lower()[:3])
    hm = _parse_clock_hm(match.group("hour"), match.group("minute"), match.group("meridiem"))
    tzinfo = _resolve_message_zone(zone_name)
    if month is None or hm is None or tzinfo is None:
        return None
    try:
        local_now = datetime.fromtimestamp(now, tz=tzinfo)
        instant = datetime(local_now.year, month, int(match.group("day")), hm[0], hm[1], tzinfo=tzinfo)
        if instant.timestamp() < now - 86400.0:  # a fresh year boundary, not last year
            instant = instant.replace(year=instant.year + 1)
    except (TypeError, ValueError, OverflowError):
        return None
    epoch = instant.timestamp()
    return epoch if now - 86400.0 < epoch <= now + _MAX_RESET_HORIZON_SECONDS else None


def _absolute_reset_instant(match: "re.Match[str]", now: float) -> Optional[float]:
    """Epoch of one absolute ``resets <when>`` match, or None when it cannot be trusted."""
    if not match.group("iso"):
        return _dated_reset_instant(match, now, match.group("zone"))
    try:
        instant = datetime.fromisoformat(f"{match.group('iso')}T{match.group('iso_time')}")
        designator = match.group("iso_zone")
        if designator:
            tzinfo = (UTC if designator.upper() == "Z"
                      else datetime.strptime(designator.replace(":", ""), "%z").tzinfo)
        else:
            tzinfo = (None if match.group("zone") else _unstated_zone(match)) or _resolve_message_zone(match.group("zone"))
        if tzinfo is None:
            return None
        epoch = instant.replace(tzinfo=tzinfo).timestamp()
    except (TypeError, ValueError, OverflowError):
        return None
    return epoch if now - 86400.0 < epoch <= now + _MAX_RESET_HORIZON_SECONDS else None


def _clock_reset_instant(match: "re.Match[str]", now: float) -> Optional[float]:
    """Epoch of one date-less ``resets <clock>`` match, or None when it cannot be trusted.

    The provider's own ``(in 38m)`` / ``(in 1h 38m)`` is preferred whenever it is present: it is a
    delta the provider measured, while a zone-less clock may be written in the provider's zone
    rather than the host's ("resets at 09:31" is 09:31 for the provider, not necessarily here).
    Without a delta a bare clock means the next occurrence of that wall-clock time, so a sentence
    left over from a window that already closed cannot resolve into the past and stall the task for
    a day.
    """
    if _TRAILING_ON_DATE_RE.match(match.string, match.end()):
        return None
    delta_parts = (match.group("in_d"), match.group("in_h"), match.group("in_m"), match.group("in_s"))
    if any(delta_parts):
        days, hours, minutes, seconds = (int(part or 0) for part in delta_parts)
        return now + days * 86400.0 + hours * 3600.0 + minutes * 60.0 + seconds
    hm = _parse_clock_hm(match.group("hour"), match.group("minute"), match.group("meridiem"))
    if hm is None:
        return None
    tzinfo = _resolve_message_zone(match.group("zone"))
    if tzinfo is None:  # unknown zone name: the clock is unreadable, the delta is not
        return None
    local_now = datetime.fromtimestamp(now, tz=tzinfo)
    instant = local_now.replace(hour=hm[0], minute=hm[1], second=0, microsecond=0)
    if instant.timestamp() < now - 60.0:  # that clock already passed: the next one
        instant += timedelta(days=1)
    return instant.timestamp()


def reset_instant_from_message(message: str, *, now: Optional[float] = None) -> Optional[float]:
    """Epoch a provider's absolute ``resets <when>`` names, or None when the text carries none.

    Distinct from :func:`reset_delay_from_message`: that one answers a *delay* for an in-turn
    retry and stays untouched, while this answers the calendar boundary a long quota window
    reopens at. ``now`` is injectable so callers can reason about a recorded run rather than
    the wall clock.
    """
    if not message:
        return None
    text = str(message)
    reference = time.time() if now is None else float(now)
    for pattern, parse in (
        (_ABSOLUTE_RESET_RE, _absolute_reset_instant),
        (_TIME_FIRST_RESET_RE, lambda m, ref: _dated_reset_instant(
            m, ref, m.group("zone") or m.group("zone_after"))),
        (_CLOCK_RESET_RE, _clock_reset_instant),
    ):
        for match in pattern.finditer(text):
            context = text[max(0, match.start() - 90):match.start()]
            if not _LIMIT_CONTEXT_RE.search(context):
                continue
            instant = parse(match, reference)
            if instant is not None and reference - 86400.0 < instant <= reference + _MAX_RESET_HORIZON_SECONDS:
                return instant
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


# SSL names keep provider-wrapped SSL errors (chain lost) as transport, not
# unknown; OpenAI SDK errors are not subclasses of Python builtins.
_TRANSPORT_ERROR_TYPES = frozenset({
    "ReadTimeout", "ConnectTimeout", "PoolTimeout", "ConnectError", "RemoteProtocolError",
    "ConnectionError", "ConnectionResetError", "ConnectionAbortedError", "BrokenPipeError",
    "TimeoutError", "ReadError", "ServerDisconnectedError", "ProtocolError",  # urllib3: connection cut mid-body
    "SSLError", "SSLZeroReturnError", "SSLWantReadError", "SSLWantWriteError", "SSLEOFError", "SSLSyscallError",
    "APIConnectionError", "APITimeoutError",
})
# Class-name markers of a status-less SDK transport error (botocore EndpointConnectionError, ...).
_TRANSPORT_TYPE_MARKERS = ("Connection", "Timeout", "DNS", "SSL")


def is_transport_exception(exc: BaseException) -> bool:
    name = type(exc).__name__
    return (
        name in _TRANSPORT_ERROR_TYPES
        or any(m in name for m in _TRANSPORT_TYPE_MARKERS)
        or isinstance(exc, (TimeoutError, ConnectionError, OSError))
    )


def iter_explicit_causes(error: BaseException, *, max_depth: int = 5) -> Iterator[BaseException]:
    """Yield *error* and its explicit ``__cause__`` chain (up to *max_depth*, cycle-safe).

    Follows only explicit ``raise ... from exc`` chaining, never implicit ``__context__``
    (which can hold an unrelated exception active while another error was raised).
    """
    seen: set[int] = set()
    current: Optional[BaseException] = error
    for _ in range(max_depth):
        if current is None or id(current) in seen:
            break
        seen.add(id(current))
        yield current
        current = getattr(current, "__cause__", None)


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


def unwrap_error_list(body: Any) -> Any:
    """``[{"error": {...}}]`` -> ``{"error": {...}}``: Google's OpenAI-compatible endpoints list-wrap every error."""
    if isinstance(body, list) and len(body) == 1 and isinstance(body[0], dict) and "error" in body[0]:
        return body[0]
    return body


# Requests or tokens per window ("x-ratelimit-limit-req-minute", "-tokens-month"), not audio seconds or pages.
_MODEL_LIMIT_HEADER_RE = re.compile(r"x-ratelimit-limit-(?:req|requests|tokens)(?:-(?:second|minute|hour|day|month))?")


def zero_model_allowance(headers: Any) -> bool:
    """Whether a 429's headers grant zero requests or tokens: no wait refills an allowance the plan never had."""
    return any(_MODEL_LIMIT_HEADER_RE.fullmatch(str(name).lower()) and str(value).strip() == "0"
               for name, value in (headers.items() if headers else ()))


def reset_envelope(error: Any, body: Any) -> Any:
    """Recover sibling reset fields when the SDK exposed just the inner error of a 429."""
    body = unwrap_error_list(body)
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


def in_flight_credit_hold(error: Any) -> Optional[dict[str, Any]]:
    """``error.metadata`` of the one OpenRouter 402 that clears by waiting, else None. OpenRouter sets credit
    aside for running and just-finished requests; when they fill the budget the next one is refused with this
    marker and a ``Retry-After``, though the account has credit. ``error`` is the exception or its body."""
    body = error if isinstance(error, dict) else getattr(error, "body", None)
    err = body.get("error", body) if isinstance(body, dict) else None
    metadata = err.get("metadata") if isinstance(err, dict) else None
    held = isinstance(metadata, dict) and (
        metadata.get("reason") == "in_flight_budget_exhausted"
        or metadata.get("limit_source") == "openrouter_in_flight_budget")
    return metadata if held else None


def provider_retry_after_seconds(error: Any) -> Optional[float]:
    """Provider-declared cooldown: the ``Retry-After`` header, else a ``retry_after`` body field
    (top level or nested under ``error``), else the header OpenRouter repeats in a credit hold's metadata.
    None when absent, unparseable or zero: a zero or expired cooldown carries no usable wait, and treating
    it as one would hot-loop the provider."""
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
            value = value or parse_retry_after_seconds((in_flight_credit_hold(body) or {}).get("headers"))
    return value if value is not None and value > 0 else None
