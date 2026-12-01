"""Healthy decode-throughput baseline, shared process-wide per (provider, model, backend).

A rolling median over the most recent healthy samples. Only samples the controller has already judged
healthy are offered (successful, long enough, below ``min_context_tokens``, above the absolute floor,
not concurrent, not the first call after a model change). Once the baseline is confident, a sample
far below (< half) or far above (> 3x) the current median is rejected as an outlier, so a slowly
degrading backend can never redefine "degraded" as its healthy speed.

The registry is keyed by route, not by session: every session in this process that talks to the same
model on the same backend learns one baseline, and a model or backend switch lands on a different key
(the previous model's figures never apply to the new one). It also keeps the recent request windows
per backend so overlapping requests from different sessions are flagged as concurrent inference. One
small lock guards only these in-memory structures; it is never held across I/O or a model call.
"""

from __future__ import annotations

import statistics
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, Optional, Tuple

_WINDOW = 32
_LOW_OUTLIER = 0.5
_HIGH_OUTLIER = 3.0
_RECENT_INTERVALS = 64

RouteKey = tuple[str, str, str]


@dataclass
class ThroughputBaseline:
    """Rolling-median decode baseline for one route."""

    samples: deque[float] = field(default_factory=lambda: deque(maxlen=_WINDOW))
    rejected: int = 0

    def median(self) -> Optional[float]:
        return statistics.median(self.samples) if self.samples else None

    def confident(self, min_samples: int) -> bool:
        return len(self.samples) >= min_samples

    def offer(self, tps: float, min_samples: int) -> bool:
        """Add a healthy sample unless it is an outlier against a confident median. True when kept."""
        current = self.median()
        if current is not None and self.confident(min_samples) and not (
            _LOW_OUTLIER * current <= tps <= _HIGH_OUTLIER * current
        ):
            self.rejected += 1
            return False
        self.samples.append(tps)
        return True


class BaselineRegistry:
    """Process-wide baselines and recent request windows per route/backend."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._baselines: dict[RouteKey, ThroughputBaseline] = {}
        self._intervals: dict[str, deque[tuple[float, float, int]]] = {}

    def offer(self, key: RouteKey, tps: float, min_samples: int) -> tuple[bool, Optional[float], int]:
        """Offer a healthy sample -> ``(kept, median, sample_count)``."""
        with self._lock:
            baseline = self._baselines.setdefault(key, ThroughputBaseline())
            kept = baseline.offer(tps, min_samples)
            return kept, baseline.median(), len(baseline.samples)

    def snapshot(self, key: RouteKey) -> tuple[Optional[float], int]:
        """``(median, sample_count)`` for a route; ``(None, 0)`` when nothing was learned yet."""
        with self._lock:
            baseline = self._baselines.get(key)
            return (baseline.median(), len(baseline.samples)) if baseline else (None, 0)

    def record_window(self, backend: str, start: float, end: float, owner: int) -> bool:
        """Remember a request window; True when it overlapped another owner's request on that backend."""
        if not backend or end <= start:
            return False
        with self._lock:
            windows = self._intervals.setdefault(backend, deque(maxlen=_RECENT_INTERVALS))
            overlapped = any(o != owner and s < end and start < e for s, e, o in windows)
            windows.append((start, end, owner))
            return overlapped

    def clear(self) -> None:
        with self._lock:
            self._baselines.clear()
            self._intervals.clear()


REGISTRY = BaselineRegistry()
