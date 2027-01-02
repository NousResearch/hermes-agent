"""Reset windows read from a provider error's headers and body, for ``extract_api_error_context``.

Each ``set_reset_from_*`` records ``reset_at`` (epoch seconds) in the context only when no
earlier, more specific source already did; the caller decides the order.
"""

from __future__ import annotations

import math
import re
import time
from typing import Any, Optional

from agent.credential_pool_timestamps import _parse_absolute_timestamp
from agent.retry_utils import http_date_timestamp, parse_retry_after_seconds


# DashScope's per-minute token throttle, in both documented wordings. "Free/hour/week/month allocated quota exceeded" are
# spent allowances, and the second wording is OpenAI's out-of-credits text: only the "#token-limit" link tells them apart.
_DASHSCOPE_TOKEN_THROTTLE_RE = re.compile(
    r"(?<!free )(?<!hour )(?<!week )(?<!month )allocated quota exceeded, please increase your quota limit"
    r"|you exceeded your current quota, please check your plan and billing details\.[^\n]*/error-code#token-limit")

# "tpm"/"rpm" (tokens/requests per minute) as the thing that ran out. A plan or credit wall that only quotes its
# allowance ("plan quota is exhausted; the plan TPM is 1000") must not match (port of can1357/oh-my-pi#13256).
_SPENT_MINUTE_WINDOW_RE = re.compile(
    r"\b[tr]pm (?:(?:rate )?limit |quota )?(?:is |was |has been )?(?:exhausted|exceeded|reached)\b"
    r"|\bexceed(?:s|ed|ing)? (?:the |your )?(?:[tr]pm/)?[tr]pm\b")


def names_spent_minute_window(message: str) -> bool:
    """Whether lowercased provider error text says a per-minute token or request window is spent: it reopens
    within a minute even when the body is typed as a quota error ("tpm exhausted (type=quota_exceeded_error)")."""
    return _DASHSCOPE_TOKEN_THROTTLE_RE.search(message) is not None or _SPENT_MINUTE_WINDOW_RE.search(message) is not None


def is_miscoded_token_throttle(code: str, message: str) -> bool:
    """Whether a billing code is only DashScope's compatible mode reporting its token throttle (#159948). No other
    minute-window wording outranks its code: "tpm exhausted" coded ``insufficient_quota`` is a spent account."""
    return code == "insufficient_quota" and _DASHSCOPE_TOKEN_THROTTLE_RE.search(message) is not None


def responses_reset_fields(error: Any) -> dict[str, Any]:
    """Keep structured reset hints across raw Responses frames and SDK error objects."""
    fields = {}
    for key in ("resets_at", "reset_at", "resets_in_seconds", "retry_after"):
        value = error.get(key) if isinstance(error, dict) else getattr(error, key, None)
        if isinstance(value, (str, int, float)) and not isinstance(value, bool) and value != "":
            fields[key] = value
    return fields


def body_reset(payload: dict[str, Any], *, keep_expired: bool = False) -> Optional[tuple[Any, float]]:
    """Return the pool's original instant and the classifier's remaining seconds, in that order."""
    for key in ("resets_at", "reset_at"):
        raw = payload.get(key)
        if isinstance(raw, bool):
            continue
        try:
            instant = _parse_absolute_timestamp(raw)
        except (OverflowError, OSError):
            continue
        if instant is None and isinstance(raw, str):
            raw = instant = http_date_timestamp(raw)
        now = time.time()
        if instant is not None and math.isfinite(instant) and instant > 0 and (instant > now or keep_expired):
            return raw, max(0.0, instant - now)
    duration = payload.get("resets_in_seconds")
    if isinstance(duration, (int, float, str)) and not isinstance(duration, bool):
        try:
            seconds = float(duration)
        except (ValueError, OverflowError):
            return None
        if math.isfinite(seconds) and seconds > 0:
            return time.time() + seconds, seconds
    return None


def set_reset_from_retry_after(context: dict[str, Any], retry_after: Any) -> None:
    if "reset_at" in context:
        return
    seconds = parse_retry_after_seconds(retry_after)
    if seconds:
        context["reset_at"] = time.time() + seconds


# OpenAI-style relative windows: "6m0s", "1.5s", "20ms", "1h2m3s" (also a bare number of seconds).
_DURATION_COMPONENT_RE = re.compile(r"(\d+(?:\.\d+)?)(ms|h|m|s)")
_DURATION_UNIT_SECONDS = {"h": 3600.0, "m": 60.0, "s": 1.0, "ms": 0.001}
# Lowest-priority reset sources, after Retry-After and x-ratelimit-reset: OpenAI's per-bucket
# durations and Anthropic's per-bucket ISO-8601 timestamps. Plain OpenAI/Anthropic 429s often
# carry only these, and without them the retry status never names the reset window.
_VENDOR_RESET_HEADERS = (
    "x-ratelimit-reset-requests", "x-ratelimit-reset-tokens",
    "anthropic-ratelimit-requests-reset", "anthropic-ratelimit-tokens-reset",
)
# Anthropic's unified headers describe the account-level 5h/7d windows and whether they are
# actually blocking the account. They rank below every other reset source, and only the
# unified-status carries their meaning: the resets of an "allowed" window are not binding.
_UNIFIED_STATUS_HEADER = "anthropic-ratelimit-unified-status"
_UNIFIED_RESET_HEADERS = ("anthropic-ratelimit-unified-5h-reset", "anthropic-ratelimit-unified-7d-reset")


def _duration_string_seconds(text: str) -> Optional[float]:
    raw = text.strip().lower()
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        pass
    parts = _DURATION_COMPONENT_RE.findall(raw)
    if not parts or "".join(n + u for n, u in parts) != raw:
        return None
    return sum(float(n) * _DURATION_UNIT_SECONDS[u] for n, u in parts)


def _header_reset_seconds(value: str) -> Optional[float]:
    """Seconds until a vendor reset header's instant, or None when absent/past/unparseable."""
    seconds = _duration_string_seconds(value)
    if seconds is None:
        absolute = _parse_absolute_timestamp(value)
        seconds = None if absolute is None else absolute - time.time()
    return seconds if seconds is not None and seconds > 0 else None


def set_reset_from_vendor_headers(context: dict[str, Any], headers: Any) -> None:
    for name in _VENDOR_RESET_HEADERS:
        value = headers.get(name)
        if not isinstance(value, str) or not value.strip():
            continue
        seconds = _header_reset_seconds(value)
        if seconds is not None:
            context["reset_at"] = time.time() + seconds
            return


def set_reset_from_unified_headers(context: dict[str, Any], headers: Any) -> None:
    """Read Anthropic's account-level 5h/7d windows.

    Two separate jobs. The status flag is read whatever else the response said: a 429 body
    claiming the *request* would exceed the account's limit arrives even while the unified
    windows stand open — a 1-token probe of such an account succeeds within seconds
    (#131360), so the pool must hear "window open" even when a bucket header named a window.

    The resets are adopted only when the status says the window refuses (``rejected``) and nothing more specific
    (retry-after, a body window, a per-bucket reset) already named one. Of the two, the
    earliest future instant wins: over-benching idles an account that has a window back,
    while a too-short bench just re-fails once and re-benches.
    """
    status = headers.get(_UNIFIED_STATUS_HEADER)
    normalized_status = status.strip().lower() if isinstance(status, str) else ""
    if normalized_status == "allowed":
        context["account_window_open"] = True
    if normalized_status not in ("blocked", "rejected") or "reset_at" in context:
        return
    # Instants (epoch seconds or ISO-8601), never durations: a bare epoch read as seconds-from-now is decades.
    now = time.time()
    resets = [until for name in _UNIFIED_RESET_HEADERS
              if (until := _parse_absolute_timestamp(headers.get(name))) is not None and until > now]
    if resets:
        context["reset_at"] = min(resets)


def metadata_header(payload: dict[str, Any], name: str) -> Any:
    """A header an aggregator copied into ``error.metadata.headers``, matched case-insensitively."""
    headers = (payload.get("metadata") or {}).get("headers") if isinstance(payload.get("metadata"), dict) else None
    if not isinstance(headers, dict):
        return None
    return next((value for key, value in headers.items() if str(key).lower() == name), None)
