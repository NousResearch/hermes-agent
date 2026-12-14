"""Project when a tracked goal reaches its target from the user's own dated observations.

Pure arithmetic over values the user recorded (``hermes goals observe``): no account data, no
model. The projection is a straight-line pace, shown as a range between the overall pace (first to
latest observation) and the latest interval's pace, so a slower recent interval pushes the late
end out and is named as drift. Fewer than two dated observations, or a pace that is not moving
toward the target, yields an insufficient-trend verdict with no date.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from datetime import date, timedelta
from typing import Literal, Optional, Sequence

ForecastStatus = Literal["no-target", "insufficient", "reached", "projected"]

# A latest-interval pace within this fraction of the overall pace is not called drift.
DRIFT_TOLERANCE = 0.1


@dataclass(frozen=True)
class Observation:
    on: date
    value: float


@dataclass(frozen=True)
class Forecast:
    status: ForecastStatus
    reason: str = ""
    target: Optional[float] = None
    latest: Optional[date] = None
    earliest: Optional[date] = None
    current: Optional[Observation] = None
    remaining: Optional[float] = None
    overall_rate: Optional[float] = None
    recent_rate: Optional[float] = None
    drift: float = 0.0
    assumptions: tuple[str, ...] = field(default_factory=tuple)

    @property
    def drift_text(self) -> str:
        if abs(self.drift) <= DRIFT_TOLERANCE:
            return ""
        pct = round(abs(self.drift) * 100)
        side = "slower" if self.drift < 0 else "faster"
        return f"the latest interval is {pct}% {side} than the overall pace"

    def to_dict(self) -> dict:
        out = {k: v for k, v in self.__dict__.items() if k not in ("current", "assumptions")}
        for key in ("latest", "earliest"):
            out[key] = out[key].isoformat() if out[key] else None
        out["current"] = {"on": self.current.on.isoformat(), "value": self.current.value} if self.current else None
        out["assumptions"] = list(self.assumptions)
        out["drift_text"] = self.drift_text
        return out


def _rate(a: Observation, b: Observation, sign: float) -> float:
    return (b.value - a.value) * sign / (b.on - a.on).days


def _land(after: date, remaining: float, rate: float) -> Optional[date]:
    days = math.ceil(remaining / rate - 1e-9)
    try:
        return after + timedelta(days=days)
    except OverflowError:
        return None


def project(observations: Sequence[Observation], target: Optional[float]) -> Forecast:
    """Forecast from observations (any order; one per day) toward ``target``."""
    if target is None:
        return Forecast("no-target", "Set a target first: hermes goals target <id> <value> --unit <unit>.")
    obs = sorted(observations, key=lambda o: o.on)
    if len(obs) < 2:
        return Forecast("insufficient", f"Needs at least two dated observations (have {len(obs)}).",
                        target=target, current=obs[-1] if obs else None)
    first, prev, last = obs[0], obs[-2], obs[-1]
    sign = 1.0 if target >= first.value else -1.0
    remaining = (target - last.value) * sign
    if remaining <= 0:
        return Forecast("reached", "The latest observation meets the target.", target=target, current=last,
                        remaining=0.0)
    overall, recent = _rate(first, last, sign), _rate(prev, last, sign)
    base = Forecast("insufficient", target=target, current=last, remaining=remaining,
                    overall_rate=overall, recent_rate=recent)
    if overall <= 0 or recent <= 0:
        which = "overall" if overall <= 0 else "latest-interval"
        return replace(base, reason=f"The {which} pace is not moving toward the target.")
    late, early = _land(last.on, remaining, min(overall, recent)), _land(last.on, remaining, max(overall, recent))
    if late is None or early is None:
        return replace(base, reason="At this pace the target lies beyond the calendar.")
    assumptions = (
        f"straight-line pace from {len(obs)} observations between {first.on.isoformat()} and {last.on.isoformat()}",
        "the range spans the overall pace and the latest interval's pace",
        "only values you recorded are used; no account data, deposits or interest are assumed",
    )
    return replace(base, status="projected", latest=late, earliest=early, drift=recent / overall - 1.0,
                   assumptions=assumptions)
