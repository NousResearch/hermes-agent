"""Single-owner compaction trigger vocabulary and automatic-compaction guard.

Owns two decisions for ``agent/compaction/``:

1. **Trigger vocabulary** (``Trigger``, ``TriggerClass``, ``trigger_class``): the closed set of
   compaction trigger names emitted in telemetry and evaluated by admission guards.
2. **Automatic-compaction guard** (``GuardSnapshot``, ``GuardDecision``, ``is_tripped``,
   ``block_reason``, ``evaluate_local``): pure evaluation of the four latches + refill watch
   (summary-failure cooldown, structural no-op backoff, provider-confirmed ineffective breaker
   with bounded wall-clock probation recovery, and rapid-refill watch).

No I/O, no ambient clocks, and no mutable globals — callers pass explicit ``now_monotonic`` and
``now_wall`` readings and apply any returned ``new_recovery_deadline`` / ``new_ineffective_count``
mutations to their durable store.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

from agent.compaction.attempt import RAPID_REFILL_REASON

INEFFECTIVE_BREAKER_STRIKES = 2


class Trigger(StrEnum):
    """Closed vocabulary of compaction triggers across CLI, TUI, gateway and providers."""

    MANUAL = "manual"
    TURN_START_THRESHOLD = "turn_start_threshold"
    PRE_API = "pre_api"
    POST_TOOL = "post_tool"
    IDLE = "idle"
    ENGINE_PREFLIGHT = "engine_preflight"
    OVERFLOW = "overflow"
    GATEWAY_HYGIENE = "gateway_hygiene"
    CACHE_EXPIRY = "cache_expiry"
    BETWEEN_TURNS = "between_turns"
    PROACTIVE_PRUNE = "proactive_prune"
    PROVIDER = "provider"
    UNKNOWN = "unknown"


class TriggerClass(StrEnum):
    """Coarse class of a compaction trigger."""

    AUTO = "auto"
    MANUAL = "manual"
    OVERFLOW = "overflow"
    PROVIDER = "provider"
    UNKNOWN = "unknown"


_EXPLICIT_TRIGGER_CLASSES: dict[str, TriggerClass] = {
    Trigger.MANUAL.value: TriggerClass.MANUAL,
    Trigger.OVERFLOW.value: TriggerClass.OVERFLOW,
    Trigger.PROVIDER.value: TriggerClass.PROVIDER,
    Trigger.UNKNOWN.value: TriggerClass.UNKNOWN,
    "other": TriggerClass.UNKNOWN,
}

_KNOWN_TRIGGERS: frozenset[str] = frozenset(t.value for t in Trigger)


def trigger_class(trigger: Trigger | str) -> TriggerClass:
    """Classify a known trigger; unknown or unlisted values return ``TriggerClass.UNKNOWN``."""
    raw = trigger.value if isinstance(trigger, Trigger) else str(trigger)
    explicit = _EXPLICIT_TRIGGER_CLASSES.get(raw)
    if explicit is not None:
        return explicit
    return TriggerClass.AUTO if raw in _KNOWN_TRIGGERS else TriggerClass.UNKNOWN


@dataclass(frozen=True, slots=True)
class GuardSnapshot:
    """Immutable snapshot of the automatic-compaction guard latches."""

    summary_failure_cooldown_until: float = 0.0
    structural_no_op_backoff_until: float = 0.0
    ineffective_count: int = 0
    anti_thrash_recovery_deadline: float = 0.0
    anti_thrash_recovery_seconds: float = 600.0
    refill_tripped: bool = False


@dataclass(frozen=True, slots=True)
class GuardDecision:
    """Pure outcome of evaluating the automatic-compaction guard on one snapshot.

    ``new_recovery_deadline`` and ``new_ineffective_count`` are non-None only when the caller
    must update (and persist, if backed by a session store) the corresponding latch state.
    """

    allow: bool
    reason: str | None = None
    remaining_seconds: float = 0.0
    probe_released: bool = False
    new_recovery_deadline: float | None = None
    new_ineffective_count: int | None = None


def is_tripped(ineffective_count: int) -> bool:
    """Only provider-confirmed ineffective compactions (>= 2 strikes) trip the breaker.

    A static fallback still reclaims the window, so blocking on it lets the prompt run into the
    provider's hard limit; the fallback streak instead benches the failing summary model.
    """
    return ineffective_count >= INEFFECTIVE_BREAKER_STRIKES


def _clock_block(snapshot: GuardSnapshot, now_monotonic: float, *, ignore_cooldown: bool) -> tuple[str, float] | None:
    """The latch still running on the monotonic clock as ``(reason, remaining seconds)``; the cooldown wins."""
    cooldown_until = 0.0 if ignore_cooldown else snapshot.summary_failure_cooldown_until
    for label, until in (
        ("cooldown", cooldown_until), ("structural_backoff", snapshot.structural_no_op_backoff_until),
    ):
        remaining = until - now_monotonic
        if remaining > 0:
            return f"{label}:{remaining:.0f}", remaining
    return None


def block_reason(snapshot: GuardSnapshot, *, now_monotonic: float, ignore_cooldown: bool = False) -> str | None:
    """Return the highest-priority active block reason, or None if no latch blocks.

    Priority order: ``cooldown:<s>`` > ``structural_backoff:<s>`` > ``ineffective`` > ``rapid_refill``.
    ``ignore_cooldown=True`` (a provider-proven overflow) bypasses ``cooldown`` and ``rapid_refill`` and
    is never refused as ``ineffective``: ``evaluate_local`` spends the breaker's probation probe on it.
    ``structural_backoff`` always blocks.
    """
    clock = _clock_block(snapshot, now_monotonic, ignore_cooldown=ignore_cooldown)
    if clock is not None:
        return clock[0]
    if is_tripped(snapshot.ineffective_count) and not ignore_cooldown:
        return "ineffective"
    return RAPID_REFILL_REASON if snapshot.refill_tripped and not ignore_cooldown else None


def evaluate_local(
    snapshot: GuardSnapshot, *, now_monotonic: float, now_wall: float, ignore_cooldown: bool = False,
) -> GuardDecision:
    """Evaluate the automatic-compaction guard on in-memory latch state.

    Matches the TLA+-checked ``CompactionGuard`` contract:
    - Summary-failure cooldown blocks elective passes (skipped when ``ignore_cooldown=True``).
    - Structural no-op backoff blocks all automatic passes until it lapses (never skipped).
    - Provider-confirmed ineffective breaker (>= 2 strikes) arms a bounded wall-clock recovery
      deadline lazily on first block, clamps backward wall-clock jumps to at most one recovery
      window, and once elapsed drops strikes to 1 (one probation probe) while disarming the clock.
    - A provider-proven overflow (``ignore_cooldown=True``) takes that probation probe at once: the
      provider already refused the request, so waiting out the window cannot help and refusing would
      leave the turn nothing but ``compression_exhausted`` (a session reset). The probe drops one
      strike, so a probe that again proves ineffective re-trips the breaker for elective passes, and
      the turn's compression-attempt budget bounds how many probes one turn can spend.
    - When not tripped, any stale recovery deadline is disarmed so a future trip starts fresh.
    - Rapid-refill pauses only elective passes (skipped when ``ignore_cooldown=True``).
    """
    clock = _clock_block(snapshot, now_monotonic, ignore_cooldown=ignore_cooldown)
    if clock is not None:
        return GuardDecision(allow=False, reason=clock[0], remaining_seconds=clock[1])
    if is_tripped(snapshot.ineffective_count):
        return _tripped_decision(snapshot, now_wall, overflow=ignore_cooldown)
    paused = snapshot.refill_tripped and not ignore_cooldown
    return GuardDecision(
        allow=not paused, reason=RAPID_REFILL_REASON if paused else None,
        new_recovery_deadline=0.0 if snapshot.anti_thrash_recovery_deadline != 0.0 else None,
    )


def _tripped_decision(snapshot: GuardSnapshot, now_wall: float, *, overflow: bool) -> GuardDecision:
    """The tripped breaker: admit one probation probe, or refuse until the recovery deadline."""
    deadline, window = snapshot.anti_thrash_recovery_deadline, snapshot.anti_thrash_recovery_seconds
    armed = deadline > 0.0 and deadline - now_wall <= window
    if overflow or (armed and now_wall >= deadline):
        # Drop to one strike, disarm the deadline and admit: never spend the probe while reporting blocked.
        return GuardDecision(
            allow=True, probe_released=True, new_recovery_deadline=0.0,
            new_ineffective_count=INEFFECTIVE_BREAKER_STRIKES - 1,
        )
    until = deadline if armed else now_wall + window
    return GuardDecision(
        allow=False, reason="ineffective", remaining_seconds=max(0.0, until - now_wall),
        new_recovery_deadline=None if armed else until,
    )
