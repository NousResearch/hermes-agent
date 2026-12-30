"""Typed, replayable record of one finished turn, for an optional turn-trace observer.

``run_conversation`` (the one exit every returned turn passes, early returns included) takes a
:class:`TurnTraceBaseline` at turn entry and emits one :class:`TurnTraceFact` after the result is
final, only when the agent carries a ``turn_trace_callback`` (default ``None``): a turn with no
observer allocates nothing. Usage, compaction and duration are this turn's deltas from the
baseline (the result dict keeps the cumulative session totals), and the tool-call count is the
per-turn tally of issued calls, so mid-turn user notes and compaction cannot change it. The
outcome is :func:`agent.turn_failure_copy.classify_turn_outcome`'s verdict on the result dict,
never re-derived here. ``to_dict``/``from_dict`` round-trip losslessly through JSON so a captured
trace can be replayed offline.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import asdict, dataclass, fields
from typing import Any, Callable, Mapping, get_args

from agent import turn_tool_tally
from agent.turn_failure_copy import TurnOutcome, classify_turn_outcome

logger = logging.getLogger(__name__)

TURN_OUTCOMES: frozenset[str] = frozenset(get_args(TurnOutcome))

_COUNT_FIELDS = (
    "api_calls", "input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens", "tool_calls",
)
_FLAG_FIELDS = ("compacted", "partial", "interrupted")
_TOKEN_FIELDS = ("input_tokens", "output_tokens", "cache_read_tokens", "cache_write_tokens")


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
        input_tokens: int = 0, output_tokens: int = 0, cache_read_tokens: int = 0, cache_write_tokens: int = 0,
        provider: str = "", model: str = "",
    ) -> TurnTraceFact:
        """The fact for a final ``run_conversation`` result. Per-turn usage, compaction and tool calls come
        from the caller (the result only carries session totals); ``provider``/``model`` fill in when the
        result omits them (early returns). Malformed counters clamp to 0."""
        reason = result.get("turn_exit_reason")
        return cls(
            turn_outcome=classify_turn_outcome(result),
            provider=str(result.get("provider") or provider or ""),
            model=str(result.get("model") or model or ""),
            api_calls=_count(result.get("api_calls")),
            input_tokens=_count(input_tokens),
            output_tokens=_count(output_tokens),
            cache_read_tokens=_count(cache_read_tokens),
            cache_write_tokens=_count(cache_write_tokens),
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


@dataclass(frozen=True, slots=True)
class TurnTraceBaseline:
    """The observer and the agent's cumulative counters at turn entry; the turn's fact reports deltas
    from these."""

    callback: TurnTraceCallback
    started: float  # time.monotonic()
    usage: tuple[int, int, int, int]  # session input, output, cache-read, cache-write tokens
    compactions: int


def _session_usage(agent: Any) -> tuple[int, int, int, int]:
    return (_count(agent.session_input_tokens), _count(agent.session_output_tokens),
            _count(agent.session_cache_read_tokens), _count(agent.session_cache_write_tokens))


def _compaction_count(agent: Any) -> int:
    # Bumped only when a compaction commits (a rolled-back attempt restores it; the Codex app-server
    # boundary bumps it too), and carried across a compaction's session split.
    return _count(agent.context_compressor.compression_count)


def begin_turn_trace(agent: Any) -> TurnTraceBaseline | None:
    """Snapshot what a turn's fact is measured against; ``None`` (no allocation) without an observer."""
    # Optional observer a host sets on the agent; an agent that never set one skips the trace.
    callback = getattr(agent, "turn_trace_callback", None)
    if callback is None:
        return None
    return TurnTraceBaseline(callback, time.monotonic(), _session_usage(agent), _compaction_count(agent))


def end_turn_trace(agent: Any, baseline: TurnTraceBaseline | None, result: Any) -> None:
    """Hand the turn's observer the fact for its final *result*, once. Never raises: an observer
    failure is logged, and the result is never touched."""
    if baseline is None or not isinstance(result, Mapping):
        return
    try:
        usage = dict(zip(_TOKEN_FIELDS, (now - then for now, then in zip(_session_usage(agent), baseline.usage))))
        baseline.callback(TurnTraceFact.from_turn_result(
            result, **usage,
            duration_s=time.monotonic() - baseline.started,
            compacted=_compaction_count(agent) > baseline.compactions,
            tool_calls=turn_tool_tally.issued(agent),
            provider=agent.provider or "", model=agent.model or "",
        ))
    except Exception:
        logger.warning("turn_trace_callback failed", exc_info=True)
