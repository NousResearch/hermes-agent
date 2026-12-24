"""Prepared compaction (``compression.prepare_ahead``): adoption and every way a prepared pass is wasted.

The daily snapshot carries ``compression_prepare_ahead`` (``on``/``off``), read with the agent's own
truthiness, so "active installs with the feature on" needs no join. ``hermes.prepared_compaction.count``
counts each pass and splice outcome from ``agent/prepared_compaction.py`` (and a spliced compaction that
then failed, from ``agent/conversation_compression_telemetry.py``) over closed sets only: the event, the
hook that started the pass, a reason code (never the free-text miss reason), the compression failure
class, and how long a compaction waited on a running pass, bucketed.

The contract imports this module at load time, so it never imports the contract at module level.
"""

from __future__ import annotations

from typing import Any

PREPARED_COMPACTION_MARK = PREPARED_COMPACTION_METRIC = "hermes.prepared_compaction.count"
PREPARED_COMPACTION_EVENTS = frozenset({
    "auto_disabled", "compaction_failed", "discarded", "internal_error", "pass_cancelled", "pass_completed",
    "pass_failed", "pass_started", "saved", "skipped_busy", "used",
})
PREPARED_COMPACTION_ORIGINS = frozenset({"none", "restored", "tool_batch", "turn_end"})
PREPARED_COMPACTION_REASONS = frozenset({
    "agent_released", "aux_fallback_main", "chat_closed", "compaction_aborted", "fresh_required", "head_moved",
    "host_cancelled", "none", "other_session", "pass_failed_while_waiting", "provider_context", "rewound",
    "running_not_fit", "session_boundary", "shape_changed", "superseded", "text_changed",
    "transcript_shorter", "user_reset", "wait_timeout", "would_grow",
})
# ``session_boundary`` (shipped) is no longer emitted: it split into ``user_reset`` (/new, /reset) and
# ``chat_closed`` (the chat closed; a completed summary is then ``saved`` on the session row instead).
PREPARED_COMPACTION_WAIT_BUCKETS = frozenset({"none", "lt_1s", "1s_to_5s", "5s_to_30s", "30s_to_120s", "gte_120s"})
_WAIT_THRESHOLDS = ((1, "lt_1s"), (5, "1s_to_5s"), (30, "5s_to_30s"), (120, "30s_to_120s"))
# Outcome rows (used, discarded, saved) of a completed summary say what it cost and what it waited through:
# the chat's prompt-cache tier when the pass started (``unknown`` when the local clock had no proven or
# declared tier, ``none`` when the chat never touched a cache), how long the host was awake while the pass
# wrote it (the wait a splice avoided; the aux work a discard wasted), and how long it sat ready before that
# outcome (the pause).
PREPARED_COMPACTION_CACHE_TIERS = frozenset({"5m", "30m", "1h", "12h", "24h", "unknown", "none"})
PREPARED_COMPACTION_READY_AGE_BUCKETS = frozenset({"none", "lt_1m", "1m_to_5m", "5m_to_1h", "1h_to_24h", "gte_24h"})
_READY_AGE_THRESHOLDS = ((60, "lt_1m"), (300, "1m_to_5m"), (3600, "5m_to_1h"), (86_400, "1h_to_24h"))
# failure_class (the compression vocabulary) is added by the contract, which owns that set.
PREPARED_COMPACTION_DIMENSIONS = {
    "event": PREPARED_COMPACTION_EVENTS, "origin": PREPARED_COMPACTION_ORIGINS,
    "reason": PREPARED_COMPACTION_REASONS, "wait_bucket": PREPARED_COMPACTION_WAIT_BUCKETS,
    "cache_tier": PREPARED_COMPACTION_CACHE_TIERS, "ready_age_bucket": PREPARED_COMPACTION_READY_AGE_BUCKETS,
    "summary_bucket": PREPARED_COMPACTION_WAIT_BUCKETS,
}
# Rows recorded before the three outcome fields drain as they were counted.
PREPARED_COMPACTION_LEGACY_FIELDS = frozenset({"event", "failure_class", "origin", "reason", "wait_bucket"})
PREPARED_COMPACTION_SNAPSHOT_DIMENSIONS = {"compression_prepare_ahead": frozenset({"off", "on"})}


def prepare_ahead_state(config: Any) -> str:
    """``on`` when the profile config turns ``compression.prepare_ahead`` on, read as the agent reads it."""
    from utils import is_truthy_value

    compression = config.get("compression") if isinstance(config, dict) else None
    value = compression.get("prepare_ahead") if isinstance(compression, dict) else None
    return "on" if is_truthy_value(value, default=True) else "off"


def _bucket(seconds: Any, thresholds: tuple[tuple[int, str], ...], top: str) -> str:
    if isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or seconds < 0:
        return "none"
    return next((label for limit, label in thresholds if seconds < limit), top)


def wait_bucket(seconds: Any) -> str:
    return _bucket(seconds, _WAIT_THRESHOLDS, "gte_120s")


def ready_age_bucket(seconds: Any) -> str:
    return _bucket(seconds, _READY_AGE_THRESHOLDS, "gte_24h")


def _closed(value: Any, allowed: frozenset[str], fallback: str) -> str:
    text = str(value or "").strip().lower().replace("-", "_")
    return text if text in allowed else fallback


def prepared_compaction_fields(
    *, event: Any, origin: Any, reason: Any, failure_class: Any, wait_seconds: Any,
    cache_tier: Any = None, summary_seconds: Any = None, ready_age_seconds: Any = None,
) -> dict[str, str] | None:
    """Closed dimensions for one event; ``None`` for an event outside the set (never recorded)."""
    from .shared_metrics_fields import compression_failure_class

    name = _closed(event, PREPARED_COMPACTION_EVENTS, "")
    if not name:
        return None
    return {
        "event": name,
        "failure_class": "none" if failure_class is None else compression_failure_class("failed", failure_class),
        "origin": _closed(origin, PREPARED_COMPACTION_ORIGINS, "none"),
        "reason": _closed(reason, PREPARED_COMPACTION_REASONS, "none"),
        "wait_bucket": wait_bucket(wait_seconds),
        "cache_tier": "none" if cache_tier is None else _closed(cache_tier, PREPARED_COMPACTION_CACHE_TIERS, "unknown"),
        "ready_age_bucket": ready_age_bucket(ready_age_seconds),
        "summary_bucket": wait_bucket(summary_seconds),
    }


def record_prepared_compaction(
    event: str, *, origin: str | None = None, reason: str | None = None, failure_class: str | None = None,
    wait_seconds: float | None = None, cache_tier: str | None = None, summary_seconds: float | None = None,
    ready_age_seconds: float | None = None,
) -> None:
    """Count one prepared-compaction event (no-op unless shared metrics are on; never raises)."""
    from .shared_metrics_events import _emit

    _emit(
        PREPARED_COMPACTION_MARK, prepared_compaction_fields, event=event, origin=origin, reason=reason,
        failure_class=failure_class, wait_seconds=wait_seconds, cache_tier=cache_tier,
        summary_seconds=summary_seconds, ready_age_seconds=ready_age_seconds,
    )
