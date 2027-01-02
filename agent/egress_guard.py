"""Per-origin circuit breaker + sliding-window retry budget + background freeze.

The failure shape this closes (#egress-storm): N delegated children run as threads
in one process against one provider origin. A transient fault makes them retry in
lockstep; each retry opens a new socket; nothing sheds load, so the storm outlives
the fault (Cursor's EMFILE crash; mirrored here by the 2026-12-31 16:13 swarm of
six children failing in the same second against an invalid provider response, and
the 17:27 local-vLLM connection-refused retry pairs).

Semantics, ported from the reference implementation in
``resilient-agent-client/crates/{circuit-breaker,retry-budget}``:

- **Breaker**, per origin (scheme-agnostic host[:port]): Closed → Open after
  ``TRIP_THRESHOLD`` *consecutive network-class failures*; Open rejects locally
  with zero socket consumption; after a jittered 30–60 s hold a single Half-Open
  probe is let through; a failed probe doubles the cooldown (cap 300 s); any
  success closes and resets the streak.
- **Retry budget**, per origin: at most ``BUDGET_MAX`` retries in a rolling
  ``BUDGET_WINDOW_S`` window; exhausted means fail fast, no retry.
- **Background freeze**: while any origin's breaker is Open, background work
  (polling adapters, plugin update checks, telemetry) is skipped for that
  origin instead of piling onto a dying peer. Interactive calls still go —
  and still hit the breaker's local refusal, never a socket.

Network-class failures (counted toward the streak): transport errors
(APIConnectionError, ReadError, RemoteProtocolError, TimeoutError,
APITimeoutError and their httpx/anyio counterparts), HTTP 408/425/5xx, and
provider invalid/unconvertible responses (the 16:13 signature — three streams
"could not be converted" in one second; that is the origin failing, not the
request). 4xx/429/auth are *not* counted — they carry their own remediations.

Thread-safe: children share one process, the registry is dict + Lock.
"""

from __future__ import annotations

import logging
import random
import threading
import time
from collections import deque
from typing import Optional
from urllib.parse import urlparse

logger = logging.getLogger("agent.egress_guard")

TRIP_THRESHOLD = 5                 # consecutive network-class failures → Open
OPEN_HOLD_MIN_S = 30.0
OPEN_HOLD_MAX_S = 60.0
HALF_OPEN_HOLD_CAP_S = 300.0
BUDGET_WINDOW_S = 60.0
BUDGET_MAX = 10                    # retries per origin per rolling window

_NETWORK_EXC_NAMES = {
    "APIConnectionError", "ReadError", "RemoteProtocolError",
    "TimeoutError", "APITimeoutError", "ConnectionError",
    "ConnectError", "ConnectTimeout", "ReadTimeout", "PoolTimeout",
    "WriteTimeout", "CloseError", "ProtocolError",
    "StreamError", "NetworkError",
    "IncompleteRead", "ServerDisconnectedError",
}
_NETWORK_STATUS = frozenset({408, 425, 500, 502, 503, 504, 520, 521, 522, 523, 524, 525, 526, 529})


def origin_key(base_url: object) -> str:
    """host[:port] for any URL-ish object; 'unknown' when unparsable."""
    try:
        text = str(base_url or "").strip()
        parsed = urlparse(text if "://" in text else f"https://{text}")
        host = parsed.hostname or ""
        if not host:
            return "unknown"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        return f"{host.lower()}:{port}"
    except Exception:
        return "unknown"


def is_network_error(exc: BaseException, status_code: Optional[int] = None) -> bool:
    """True when *exc* is the origin failing (transport or 5xx-class), not the request."""
    sc = status_code
    if sc is None:
        sc = getattr(exc, "status_code", None)
    if isinstance(sc, int) and sc in _NETWORK_STATUS:
        return True
    # Some SDKs nest the response code (httpx.HTTPStatusError.response.status_code).
    response = getattr(exc, "response", None)
    rcode = getattr(response, "status_code", None)
    if isinstance(rcode, int) and rcode in _NETWORK_STATUS:
        return True
    if type(exc).__name__ in _NETWORK_EXC_NAMES:
        return True
    cause = getattr(exc, "__cause__", None)
    return isinstance(cause, BaseException) and type(cause).__name__ in _NETWORK_EXC_NAMES


class CircuitBreaker:
    """Closed / Open / Half-Open per origin. One instance per origin, process-wide."""

    CLOSED, OPEN, HALF_OPEN = "closed", "open", "half_open"

    def __init__(self) -> None:
        self.state = self.CLOSED
        self.consecutive_network_failures = 0
        self.opened_at = 0.0
        self.cooldown = 0.0           # current Open hold (doubles per failed probe)
        self.half_open_probe_in_flight = False
        self.trip_count = 0

    def _jittered_hold(self) -> float:
        return random.uniform(OPEN_HOLD_MIN_S, OPEN_HOLD_MAX_S)

    def allow(self) -> bool:
        """True when a call may open a socket. Local decision, zero network I/O."""
        now = time.monotonic()
        if self.state == self.CLOSED:
            return True
        if self.state == self.OPEN:
            if now - self.opened_at < self.cooldown:
                return False
            # Cooldown elapsed → allow exactly one probe.
            self.state = self.HALF_OPEN
            self.half_open_probe_in_flight = True
            return True
        # HALF_OPEN: one probe at a time.
        if self.half_open_probe_in_flight:
            return False
        self.half_open_probe_in_flight = True
        return True

    def record_success(self) -> None:
        self.state = self.CLOSED
        self.consecutive_network_failures = 0
        self.half_open_probe_in_flight = False
        self.cooldown = 0.0

    def record_failure(self, *, network: bool) -> None:
        if not network:
            return
        self.consecutive_network_failures += 1
        if self.state == self.HALF_OPEN:
            # Probe failed: re-open with doubled hold.
            self.state = self.OPEN
            self.opened_at = time.monotonic()
            self.cooldown = min((self.cooldown or self._jittered_hold()) * 2, HALF_OPEN_HOLD_CAP_S)
            self.half_open_probe_in_flight = False
            logger.warning("circuit re-opened after failed Half-Open probe (cooldown=%.0fs)", self.cooldown)
            return
        if self.consecutive_network_failures >= TRIP_THRESHOLD and self.state == self.CLOSED:
            self.state = self.OPEN
            self.opened_at = time.monotonic()
            self.cooldown = self._jittered_hold()
            self.trip_count += 1
            logger.warning(
                "circuit OPEN after %d consecutive network failures (cooldown=%.0fs, trip #%d)",
                self.consecutive_network_failures, self.cooldown, self.trip_count,
            )


class RetryBudget:
    """Sliding-window retry allowance per origin (thread-safe)."""

    def __init__(self, window_s: float = BUDGET_WINDOW_S, maximum: int = BUDGET_MAX) -> None:
        self.window_s = window_s
        self.maximum = maximum
        self._events: deque[float] = deque()

    def grant(self) -> bool:
        now = time.monotonic()
        while self._events and now - self._events[0] > self.window_s:
            self._events.popleft()
        if len(self._events) >= self.maximum:
            return False
        self._events.append(now)
        return True

    def remaining(self) -> int:
        now = time.monotonic()
        while self._events and now - self._events[0] > self.window_s:
            self._events.popleft()
        return max(0, self.maximum - len(self._events))


_lock = threading.Lock()
_breakers: dict[str, CircuitBreaker] = {}
_budgets: dict[str, RetryBudget] = {}


def _breaker_for(origin: str) -> CircuitBreaker:
    cb = _breakers.get(origin)
    if cb is None:
        cb = _breakers[origin] = CircuitBreaker()
    return cb


def _budget_for(origin: str) -> RetryBudget:
    rb = _budgets.get(origin)
    if rb is None:
        rb = _budgets[origin] = RetryBudget()
    return rb


def breaker_state(origin: str) -> str:
    with _lock:
        return _breaker_for(origin).state


def record_success(origin: str) -> None:
    """Call on every successful origin response. Clears streaks and closes the breaker."""
    if not origin:
        return
    with _lock:
        _breaker_for(origin).record_success()


def record_failure(origin: str, *, network: bool) -> None:
    """Call on every failed origin call. Non-network failures never count."""
    if not origin:
        return
    with _lock:
        _breaker_for(origin).record_failure(network=network)


def breaker_allow(origin: str) -> bool:
    """Breaker-only gate for the *initial* call: Closed → True (no state change);
    Open (cooldown unelapsed) → False with zero socket; Open (cooldown elapsed) or
    Half-Open → claim the single probe slot. Does NOT touch the retry budget."""
    with _lock:
        return _breaker_for(origin).allow()


def guard_before_retry(origin: str) -> tuple[bool, str]:
    """Decide whether a retry may proceed: breaker closed/half-open AND budget left.

    Returns (allowed, reason). When refused, the caller must not open a new socket —
    route to the exhaustion path instead (fallback / terminal result).
    """
    with _lock:
        cb = _breaker_for(origin)
        if not cb.allow():
            return False, f"circuit open ({cb.consecutive_network_failures} consecutive network failures)"
        # The breaker slot is consumed only for a real retry; if the budget refuses we
        # must hand the slot back — a budget refusal must not burn the Half-Open probe.
        if not _budget_for(origin).grant():
            if cb.state == CircuitBreaker.HALF_OPEN:
                cb.half_open_probe_in_flight = False
            return False, f"retry budget exhausted ({BUDGET_MAX}/{BUDGET_WINDOW_S:.0f}s)"
        return True, ""


def background_frozen(origin: str) -> bool:
    """True when background work for *origin* must be skipped (breaker not Closed)."""
    if not origin:
        return False
    with _lock:
        return _breaker_for(origin).state != CircuitBreaker.CLOSED


def any_breaker_open() -> bool:
    with _lock:
        return any(cb.state != CircuitBreaker.CLOSED for cb in _breakers.values())


def reset_for_tests() -> None:
    with _lock:
        _breakers.clear()
        _budgets.clear()
