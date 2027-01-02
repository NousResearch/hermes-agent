"""Re-dial schedule for the relay WebSocket's reconnect supervisor.

The connector closes every relay socket at once when it restarts (a deploy
closed ~1.6k sockets in one second). With a fixed first delay every agent
re-dials in the same instant, so the connector absorbs the whole fleet's TLS
handshakes, upgrade auth lookups and hello drains together. This schedule
spreads them out:

* **Full jitter.** Each wait is drawn uniformly from ``[0, window]``, where the
  window doubles per attempt from ``first_window_s`` up to ``max_window_s``.
  The first re-dial after a drop lands anywhere in ``[0, first_window_s]``.
* **The ladder survives a short-lived connection.** A dial that succeeds and is
  dropped again soon after (a connector crash loop, overload shedding) still
  counts as an attempt. Only a connection that stayed up ``stable_after_s``
  puts the next drop back on the first rung.
* **Close-code hint.** 1013 (Try Again Later) is the server asking for less
  traffic, so it skips one rung. 1001 (Going Away) and 1012 (Service Restart)
  are planned restarts; they get the normal ladder, whose first rung (after a
  healthy connection) is the spread a restart needs. The relay contract defines no retry-after hint, so
  nothing else in the close frame changes the schedule.

Pure and clock-injectable so tests can assert the distribution without
sleeping.
"""

from __future__ import annotations

import random
import time
from typing import Callable, Optional

# First re-dial after a drop lands uniformly in [0, 5 s]: median 2.5 s for one
# dropped socket, and a fleet-wide drop is spread over 5 s instead of one instant.
DEFAULT_FIRST_WINDOW_S = 5.0
# Steady-state ceiling while the connector stays unreachable (mean wait 30 s).
DEFAULT_MAX_WINDOW_S = 60.0
# A connection that lived this long after its handshake was healthy: the next
# drop starts again from the first rung.
DEFAULT_STABLE_AFTER_S = 60.0

# RFC 6455 / IANA close codes a server can use to say how to come back.
CLOSE_TRY_AGAIN_LATER = 1013

# 2**_MAX_EXPONENT already exceeds any sane max/first ratio; bounding the
# exponent keeps a long outage from building an enormous float.
_MAX_EXPONENT = 30


class RedialBackoff:
    """Full-jitter exponential re-dial delays with a healthy-connection reset."""

    def __init__(
        self,
        first_window_s: float = DEFAULT_FIRST_WINDOW_S,
        max_window_s: float = DEFAULT_MAX_WINDOW_S,
        *,
        stable_after_s: float = DEFAULT_STABLE_AFTER_S,
        rng: Optional[random.Random] = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.first_window_s = max(0.0, first_window_s)
        self.max_window_s = max(self.first_window_s, max_window_s)
        self.stable_after_s = stable_after_s
        self._rng = rng if rng is not None else random.Random()
        self._clock = clock
        # Rungs climbed since the last healthy connection.
        self.attempt = 0
        # (connection token, monotonic time its handshake finished), or None.
        self._up: Optional[tuple[object, float]] = None

    def window(self) -> float:
        """Upper bound of the next delay."""
        return min(self.max_window_s, self.first_window_s * (2 ** min(self.attempt, _MAX_EXPONENT)))

    def next_delay(self) -> float:
        """Draw the next wait and climb one rung."""
        delay = self._rng.uniform(0.0, self.window())
        self.attempt += 1
        return delay

    def connection_up(self, connection: object = None) -> None:
        """``connection`` finished its handshake; start timing it. Repeat calls
        for the same connection (one descriptor per identity) keep the first time."""
        if self._up is None or self._up[0] != connection:
            self._up = (connection, self._clock())

    def connection_down(self, connection: object = None, close_code: Optional[int] = None) -> None:
        """``connection`` ended. Reset the ladder only if it was the timed one and
        it stayed up long enough, and honour a server's request to back off further.
        A stale reader ending after a newer connection came up changes nothing,
        its close code included; a connection closed before its handshake (none
        is being timed) still passes on its close code."""
        if self._up is not None:
            if self._up[0] != connection:
                return
            _, up_since = self._up
            self._up = None
            if self._clock() - up_since >= self.stable_after_s:
                self.attempt = 0
        if close_code == CLOSE_TRY_AGAIN_LATER:
            self.attempt += 1
