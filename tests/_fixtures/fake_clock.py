"""Opt-in ``fake_clock`` fixture unifying ``hermes_time.now()`` freezing and module-scoped ``time``.

Freezing ``hermes_time.datetime`` intercepts every ``from hermes_time import now`` binding without
patching individual modules. Swapping only ``module.time`` via :class:`tests.module_clock.ModuleClock`
leaves ``asyncio``'s event-loop clock on real monotonic time.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import ModuleType

import pytest

from tests.module_clock import ModuleClock


class _SteppingModuleClock(ModuleClock):
    """``ModuleClock`` that also records ``sleep(seconds)`` and optionally advances ``now``."""

    def __init__(self, clock: FakeClock, *, sleep_advances: bool = True) -> None:
        self._clock = clock
        self._sleep_advances = sleep_advances
        super().__init__(clock.monotonic_now)

    @property
    def now(self) -> float:
        return self._clock.monotonic_now

    @now.setter
    def now(self, value: float) -> None:
        self._clock.monotonic_now = float(value)

    def monotonic(self) -> float:
        return self._clock.monotonic_now

    def time(self) -> float:
        if self._clock.wall_now is not None:
            return self._clock.wall_now.timestamp()
        return super().__getattr__("time")()

    def sleep(self, seconds: float) -> None:
        self._clock.sleep_calls.append(float(seconds))
        if self._sleep_advances and seconds > 0:
            self._clock.advance(float(seconds))


class FakeClock:
    """Deterministic wall + monotonic clock for unit and integration tests."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, *, monotonic_now: float = 1000.0) -> None:
        self._monkeypatch = monkeypatch
        self.monotonic_now: float = float(monotonic_now)
        self.wall_now: datetime | None = None
        self.sleep_calls: list[float] = []
        self._wall_installed = False

    def freeze(self, when: datetime | str) -> datetime:
        """Freeze ``hermes_time.now()`` at ``when`` (ISO string or ``datetime``)."""
        import hermes_time

        dt = datetime.fromisoformat(when) if isinstance(when, str) else when
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC)
        self.wall_now = dt
        if not self._wall_installed:
            clock = self
            real_dt = datetime

            class _FrozenDateTime(real_dt):
                @classmethod
                def now(cls, tz=None):
                    current = clock.wall_now
                    if current is None:
                        return real_dt.now(tz)
                    return current.astimezone(tz) if tz is not None else current.replace(tzinfo=None)

            self._monkeypatch.setattr(hermes_time, "datetime", _FrozenDateTime)
            self._wall_installed = True
        hermes_time.reset_cache()
        return dt

    def set_monotonic(self, value: float) -> float:
        self.monotonic_now = float(value)
        return self.monotonic_now

    def advance(self, delta: float | timedelta) -> None:
        """Advance monotonic time (and frozen wall time by elapsed seconds across DST) atomically."""
        seconds = delta.total_seconds() if isinstance(delta, timedelta) else float(delta)
        self.monotonic_now += seconds
        if self.wall_now is not None:
            tz = self.wall_now.tzinfo
            advanced_utc = self.wall_now.astimezone(UTC) + timedelta(seconds=seconds)
            self.wall_now = advanced_utc.astimezone(tz) if tz is not None else advanced_utc.replace(tzinfo=None)

    def install(self, *modules: ModuleType, sleep_advances: bool = True) -> ModuleClock:
        """Swap ``module.time`` for each module without touching the global ``time`` module."""
        proxy = _SteppingModuleClock(self, sleep_advances=sleep_advances)
        for mod in modules:
            self._monkeypatch.setattr(mod, "time", proxy)
        return proxy


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> FakeClock:
    """Deterministic clock fixture (wall + module-scoped monotonic)."""
    return FakeClock(monkeypatch)
