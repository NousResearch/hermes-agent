"""Process-wide, low-cardinality metrics for adaptive compression decisions.

Labels are restricted to small closed sets (event name, reason, signal) so the series count stays
bounded no matter how many sessions, models or prompts pass through: no session id, model name, path
or content is ever used as a label. Counters and fixed-bucket histograms only; :func:`snapshot` returns
plain dicts and :func:`render_prometheus` renders the text exposition format for an exporter.
"""

from __future__ import annotations

import bisect
import re
import threading
from typing import Any, Iterable, Optional

# Closed label value sets. Anything else is folded into "other" so a new reason can never explode
# the series count.
_SIGNALS = frozenset({"decode", "prefill", "tokens", "budget", "cache", "none"})
_LABEL_SAFE = re.compile(r"^[a-z][a-z0-9_]{0,47}$")

_BUCKETS: dict[str, tuple[float, ...]] = {
    "decode_tps": (2, 4, 8, 12, 16, 24, 32, 48, 64, 96),
    "prefill_tps": (50, 100, 200, 300, 500, 750, 1000, 1500, 2000, 3000),
    "cache_hit_ratio": (0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0),
    "prefill_seconds": (1, 2, 5, 10, 20, 40, 60, 120, 240, 480),
    "prefill_lock_wait_seconds": (0.01, 0.1, 0.5, 1, 2, 5, 10, 30, 60, 120),
}


def _label(value: Any) -> str:
    text = str(value or "none").strip().lower()
    return text if _LABEL_SAFE.match(text) else "other"


class _Histogram:
    __slots__ = ("bounds", "count", "counts", "total")

    def __init__(self, bounds: Iterable[float]) -> None:
        self.bounds = tuple(sorted(float(b) for b in bounds))
        self.counts = [0] * (len(self.bounds) + 1)
        self.total = 0.0
        self.count = 0

    def observe(self, value: float) -> None:
        self.counts[bisect.bisect_left(self.bounds, value)] += 1
        self.total += value
        self.count += 1


class AdaptiveMetrics:
    """Thread-safe counters and histograms; never holds its lock across I/O."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: dict[tuple[str, str, str], int] = {}
        self._histograms: dict[str, _Histogram] = {name: _Histogram(b) for name, b in _BUCKETS.items()}

    def count_event(self, event: str, reason: Optional[str] = None, signal: Optional[str] = None) -> None:
        sig = _label(signal)
        key = (_label(event), _label(reason), sig if sig in _SIGNALS else "other")
        with self._lock:
            self._counters[key] = self._counters.get(key, 0) + 1

    def observe(self, name: str, value: Optional[float]) -> None:
        if value is None or name not in self._histograms or value != value:
            return
        with self._lock:
            self._histograms[name].observe(float(value))

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters = [{"event": e, "reason": r, "signal": s, "value": v} for (e, r, s), v in sorted(self._counters.items())]
            hists = {n: {"buckets": dict(zip([*map(str, h.bounds), "+Inf"], h.counts)), "sum": h.total, "count": h.count}
                     for n, h in self._histograms.items()}
        return {"counters": counters, "histograms": hists}

    def render_prometheus(self, prefix: str = "hermes_adaptive_compression") -> str:
        snap = self.snapshot()
        lines = [f"# TYPE {prefix}_events_total counter"]
        for c in snap["counters"]:
            lines.append(f'{prefix}_events_total{{event="{c["event"]}",reason="{c["reason"]}",signal="{c["signal"]}"}} {c["value"]}')
        for name, h in snap["histograms"].items():
            lines.append(f"# TYPE {prefix}_{name} histogram")
            running = 0
            for bound, n in h["buckets"].items():
                running += n
                lines.append(f'{prefix}_{name}_bucket{{le="{bound}"}} {running}')
            lines.append(f"{prefix}_{name}_sum {h['sum']}")
            lines.append(f"{prefix}_{name}_count {h['count']}")
        return "\n".join(lines) + "\n"

    def reset(self) -> None:
        with self._lock:
            self._counters.clear()
            self._histograms = {name: _Histogram(b) for name, b in _BUCKETS.items()}


METRICS = AdaptiveMetrics()
