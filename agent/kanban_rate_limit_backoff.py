"""Kanban-worker-scoped exponential backoff for primary-model rate limits (t_d198fcea / t_9ece9a1a).

A dispatcher-spawned Kanban worker is not latency sensitive the way an attended chat/voice turn
is: nobody is waiting on the reply in real time, so a primary rate limit should be ridden out
with a patient exponential backoff on the SAME model instead of switching onto
``fallback_providers`` -- see ``agent/fallback_cooldown.py::switch_deferred_by_reset`` for the
suppression half of this fix (worker-scoped via ``HERMES_KANBAN_TASK``, never a
``fallback_providers``/LiteLLM routing edit). This module owns only the backoff SCHEDULE: how
long to wait before each retry, and how many retries fit inside the overall time budget before
the turn gives up and fails cleanly -- the Kanban dispatcher's own rate-limit cooldown/requeue
accounting (``KANBAN_RATE_LIMIT_EXIT_CODE``, see ``agent/kanban_turn_recovery.py`` and
``hermes_cli/kanban_db.py``) then takes over; this module never calls or knows about the rig.

Configurable via ``agent.kanban_rate_limit_backoff`` in config.yaml (every key optional; a
missing/invalid value falls back to its module default, so an empty section behaves exactly
like today's shipped defaults):

    agent:
      kanban_rate_limit_backoff:
        initial_seconds: 30      # wait before the first kanban-worker retry after a 429
        multiplier: 2.0          # exponential growth factor applied each subsequent retry
        max_seconds: 300         # per-wait cap (5 min)
        ceiling_seconds: 1800    # overall time budget before giving up (30 min)
"""

from __future__ import annotations

import logging
from typing import Any

logger = logging.getLogger(__name__)

DEFAULT_INITIAL_SECONDS = 30.0
DEFAULT_MULTIPLIER = 2.0
DEFAULT_MAX_SECONDS = 300.0
DEFAULT_CEILING_SECONDS = 1800.0

#: Sanity bounds on the retry-count ceiling derived from ``ceiling_seconds`` -- a misconfigured
#: value (0, negative, or absurdly large) can never create a zero-length or unbounded retry loop.
_MIN_RETRY_CEILING = 1
_MAX_RETRY_CEILING = 20


def _config_section() -> dict[str, Any]:
    try:
        from hermes_cli.config import load_config
        section = (load_config() or {}).get("agent", {}).get("kanban_rate_limit_backoff") or {}
        return section if isinstance(section, dict) else {}
    except Exception:
        return {}


def _positive_float(section: dict[str, Any], key: str, default: float) -> float:
    try:
        value = float(section.get(key, default))
    except (TypeError, ValueError):
        return default
    return value if value > 0 else default


def backoff_schedule_seconds() -> tuple[float, float, float, float]:
    """``(initial_seconds, multiplier, max_seconds, ceiling_seconds)`` from
    ``agent.kanban_rate_limit_backoff``, each falling back to its module default when absent,
    non-numeric, or non-positive. ``max_seconds`` is additionally floored at ``initial_seconds``
    so a misconfigured cap can never be smaller than the first wait."""
    section = _config_section()
    initial = _positive_float(section, "initial_seconds", DEFAULT_INITIAL_SECONDS)
    multiplier = _positive_float(section, "multiplier", DEFAULT_MULTIPLIER)
    max_seconds = _positive_float(section, "max_seconds", DEFAULT_MAX_SECONDS)
    ceiling = _positive_float(section, "ceiling_seconds", DEFAULT_CEILING_SECONDS)
    return initial, multiplier, max(max_seconds, initial), ceiling


def kanban_rate_limit_wait_seconds(attempt: int) -> float:
    """Deterministic wait before kanban-worker retry ``attempt`` (1-based): ``initial *
    multiplier ** (attempt - 1)``, capped at ``max_seconds``. Jitter is layered on top by
    :func:`kanban_rate_limit_backoff`; this stays pure so the retry-ceiling sum below is exact."""
    initial, multiplier, max_seconds, _ = backoff_schedule_seconds()
    exponent = max(0, attempt - 1)
    return max_seconds if exponent >= 63 else min(initial * (multiplier ** exponent), max_seconds)


def kanban_rate_limit_backoff(attempt: int, *, jitter_ratio: float = 0.2) -> float:
    """Wait before kanban-worker retry ``attempt`` (1-based): the deterministic schedule plus
    jitter in ``[0, jitter_ratio * delay]`` so concurrent workers rate-limited together don't
    retry in lockstep."""
    from agent.retry_utils import jittered_backoff
    delay = kanban_rate_limit_wait_seconds(attempt)
    return jittered_backoff(1, base_delay=delay, max_delay=delay, jitter_ratio=jitter_ratio)


def kanban_rate_limit_retry_ceiling() -> int:
    """How many retries fit inside ``ceiling_seconds`` before a kanban worker gives up on the
    primary. Sums the deterministic schedule until adding the next wait would exceed the
    overall time budget; clamped to ``[_MIN_RETRY_CEILING, _MAX_RETRY_CEILING]``."""
    _, _, _, ceiling_seconds = backoff_schedule_seconds()
    total = 0.0
    attempts = 0
    while attempts < _MAX_RETRY_CEILING:
        next_wait = kanban_rate_limit_wait_seconds(attempts + 1)
        if attempts >= _MIN_RETRY_CEILING and total + next_wait > ceiling_seconds:
            break
        total += next_wait
        attempts += 1
    return max(_MIN_RETRY_CEILING, min(attempts, _MAX_RETRY_CEILING))


__all__ = [
    "DEFAULT_CEILING_SECONDS",
    "DEFAULT_INITIAL_SECONDS",
    "DEFAULT_MAX_SECONDS",
    "DEFAULT_MULTIPLIER",
    "backoff_schedule_seconds",
    "kanban_rate_limit_backoff",
    "kanban_rate_limit_retry_ceiling",
    "kanban_rate_limit_wait_seconds",
]
