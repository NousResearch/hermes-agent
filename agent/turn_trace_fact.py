"""Typed, replayable record of one finished turn, for an optional turn-trace observer.

``finalize_turn`` builds a :class:`TurnTraceFact` only when the agent carries a
``turn_trace_callback`` (default ``None``), so a turn with no observer allocates nothing.
The outcome is :func:`agent.turn_failure_copy.classify_turn_outcome`'s verdict on the result
dict, never re-derived here. ``to_dict``/``from_dict`` round-trip losslessly through JSON so a
captured trace can be replayed offline.
"""

from __future__ import annotations

import logging
import math
from dataclasses import asdict, dataclass, fields
from typing import Any, Callable, Mapping, get_args

from agent.turn_failure_copy import TurnOutcome, classify_turn_outcome

logger = logging.getLogger(__name__)

TURN_OUTCOMES: frozenset[str] = frozenset(get_args(TurnOutcome))

_COUNT_FIELDS = (
    "api_calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "tool_calls",
)
_FLAG_FIELDS = ("compacted", "partial", "interrupted")


def _count(value: Any) -> int:
    """A non-negative int from a result counter; anything else (bool, None, NaN, text) is 0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    if isinstance(value, float) and not math.isfinite(value):
        return 0
    return max(0, int(value))


def _seconds(value: Any) -> float:
    """A non-negative finite float duration; anything else is 0.0."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    value = float(value)
    return value if math.isfinite(value) and value > 0 else 0.0


@dataclass(frozen=True, slots=True)
class TurnTraceFact:
    turn_outcome: TurnOutcome
    provider: str
    model: str
    api_calls: int
    input_tokens: int
    output_tokens: int
    cache_read_tokens: int
    cache_write_tokens: int
    tool_calls: int
    compacted: bool
    partial: bool
    interrupted: bool
    turn_exit_reason: str | None
    duration_s: float

    def __post_init__(self) -> None:
        if self.turn_outcome not in TURN_OUTCOMES:
            raise ValueError(f"turn_outcome must be one of {sorted(TURN_OUTCOMES)}, got {self.turn_outcome!r}")
        for name in ("provider", "model"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be str")
        for name in _COUNT_FIELDS:
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative int, got {value!r}")
        for name in _FLAG_FIELDS:
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be bool")
        if self.turn_exit_reason is not None and not isinstance(self.turn_exit_reason, str):
            raise TypeError("turn_exit_reason must be str or None")
        duration = self.duration_s
        if isinstance(duration, bool) or not isinstance(duration, float) or not math.isfinite(duration) or duration < 0:
            raise ValueError(f"duration_s must be a non-negative finite float, got {duration!r}")

    @classmethod
    def from_turn_result(
        cls, result: Mapping[str, Any], *, duration_s: float = 0.0, compacted: bool = False, tool_calls: int = 0,
    ) -> TurnTraceFact:
        """The fact for a finalized ``run_conversation`` result; malformed counters clamp to 0."""
        reason = result.get("turn_exit_reason")
        return cls(
            turn_outcome=classify_turn_outcome(result),
            provider=str(result.get("provider") or ""),
            model=str(result.get("model") or ""),
            api_calls=_count(result.get("api_calls")),
            input_tokens=_count(result.get("input_tokens")),
            output_tokens=_count(result.get("output_tokens")),
            cache_read_tokens=_count(result.get("cache_read_tokens")),
            cache_write_tokens=_count(result.get("cache_write_tokens")),
            tool_calls=_count(tool_calls),
            compacted=bool(compacted),
            partial=bool(result.get("partial")),
            interrupted=bool(result.get("interrupted")),
            turn_exit_reason=None if reason is None else str(reason),
            duration_s=_seconds(duration_s),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> TurnTraceFact:
        """Strict inverse of :meth:`to_dict`: exact keys, exact types (an int ``duration_s`` from JSON is
        accepted as float); anything else raises ``ValueError``/``TypeError``."""
        expected = {f.name for f in fields(cls)}
        if (keys := set(data)) != expected:
            raise ValueError(f"TurnTraceFact keys mismatch: missing={sorted(expected - keys)} extra={sorted(keys - expected)}")
        values = dict(data)
        duration = values["duration_s"]
        if isinstance(duration, int) and not isinstance(duration, bool):
            values["duration_s"] = float(duration)
        return cls(**values)


TurnTraceCallback = Callable[[TurnTraceFact], Any]


def emit_turn_trace(
    callback: TurnTraceCallback, result: Mapping[str, Any], *,
    duration_s: float = 0.0, compacted: bool = False, tool_calls: int = 0,
) -> None:
    """Hand *callback* the fact for *result*. Never raises: an observer failure is logged, and the
    turn result is never touched."""
    try:
        callback(TurnTraceFact.from_turn_result(
            result, duration_s=duration_s, compacted=compacted, tool_calls=tool_calls))
    except Exception:
        logger.warning("turn_trace_callback failed", exc_info=True)


def turn_tool_call_count(messages: Any) -> int:
    """Tool calls the model issued after the turn's last user row."""
    count = 0
    for row in reversed(messages or ()):
        if not isinstance(row, dict):
            continue
        if row.get("role") == "user":
            break
        if row.get("role") == "assistant" and isinstance(row.get("tool_calls"), list):
            count += len(row["tool_calls"])
    return count
