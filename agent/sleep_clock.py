"""Clocks that stop while the computer sleeps.

A laptop that sleeps in the middle of a request freezes Hermes and the local model server
together. Timers measured on the wall clock or on Python's ``time.monotonic`` on Windows keep
counting through the sleep, so every stall watchdog fires the moment the machine wakes and kills
work that was about to continue. Watchdogs that judge "no progress" use these clocks instead.
"""

from __future__ import annotations

import sys
import time
from collections.abc import Callable

_SLEEP_THRESHOLD_S = 5.0


def _windows_unbiased_clock() -> Callable[[], float] | None:
    """The unbiased interrupt time in seconds, or None where kernel32 lacks it."""
    try:
        import ctypes

        query = ctypes.windll.kernel32.QueryUnbiasedInterruptTime
    except (AttributeError, OSError):
        return None

    def clock() -> float:
        value = ctypes.c_ulonglong(0)
        query(ctypes.byref(value))
        return value.value / 10_000_000

    return clock


#: Seconds the machine has spent awake, from an arbitrary start. Windows: the unbiased interrupt
#: time, which excludes sleep and hibernation. Linux and macOS: ``time.monotonic``, which already
#: stops during suspend there.
awake_seconds: Callable[[], float] = (
    (_windows_unbiased_clock() if sys.platform == "win32" else None) or time.monotonic)


class SleepWatch:
    """Reports how long this process was stopped since the last check, for a caller that checks
    every ``interval`` seconds: the wall time past one interval. That covers a machine that slept
    and a process that Modern Standby froze, without relying on how any clock treats either.
    Gaps under five seconds (clock sync, scheduling noise) don't count.
    """

    def __init__(self, interval: float) -> None:
        self._interval = interval
        self._wall = time.time()

    def slept(self) -> float:
        """Seconds stopped since the previous call, or 0.0."""
        wall = time.time()
        stopped, self._wall = wall - self._wall - self._interval, wall
        return stopped if stopped >= _SLEEP_THRESHOLD_S else 0.0


#: Awake seconds a request to a remote server gets after a wake to show that it survived the sleep.
WAKE_GRACE_S = 60.0


class WakeGrace:
    """Judges one provider request across the computer's sleep, for a loop that polls every ``interval``
    seconds. The caller moves its stall clocks forward by :meth:`slept`, so sleep is never provider silence.

    A server on this machine slept too and simply continues (``loopback``). A remote one kept working, or
    dropped the connection while nobody answered it, and then the whole remaining patience would be spent on
    a dead socket. So once ``WAKE_GRACE_S`` awake seconds pass without a sign of life, the sleep counts again
    (:meth:`unanswered`): a request whose silence is past its limit only with the sleep is reconnected then.
    A short nap that stays inside the limit costs a quietly thinking model nothing.
    """

    def __init__(self, interval: float, *, loopback: bool = False) -> None:
        self._interval = interval
        self._watch = SleepWatch(interval)
        self._loopback = loopback
        self._slept = self._woke = 0.0
        self._awake = awake_seconds()

    def slept(self) -> float:
        """Seconds asleep since the previous poll, or 0.0. A late poll on an awake but busy machine is no
        sleep: a remote server was still answering, so that time stays provider silence."""
        slept = self._watch.slept()
        awake = awake_seconds()
        ran, self._awake = awake - self._awake, awake
        if self._loopback:
            return slept
        slept -= max(0.0, ran - self._interval)
        if slept < _SLEEP_THRESHOLD_S:
            return 0.0
        self._slept += slept
        self._woke = time.time()
        return slept

    def unanswered(self, now: float, last_activity: float) -> float:
        """The sleep since ``last_activity`` once the grace after the wake is over, else 0.0."""
        if last_activity >= self._woke:
            self._slept = 0.0
        return self._slept if now - self._woke > WAKE_GRACE_S else 0.0
