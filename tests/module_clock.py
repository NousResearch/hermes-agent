"""One module's view of ``time`` with a test-driven ``monotonic``.

Patching ``time.monotonic`` itself also moves the running event loop's clock (its timers read the
same function); this swaps only the module's ``time`` binding, so the loop keeps real time."""
import time


class ModuleClock:
    """``time`` for one module, except that ``monotonic()`` returns ``now``."""

    def __init__(self, now: float):
        self.now = now

    def monotonic(self) -> float:
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


class TickClock(ModuleClock):
    """``time`` for one module whose ``monotonic()`` returns the next of ``ticks``.

    A finite tick list patched onto ``time.monotonic`` itself is shared by every thread in the
    process: a thread an earlier test left running takes a tick, and the code under test then
    raises ``StopIteration``. Bound to one module, the ticks reach only that module's calls."""

    def __init__(self, ticks):
        super().__init__(0.0)
        self._ticks = iter(ticks)

    def monotonic(self) -> float:
        self.now = next(self._ticks)
        return self.now


def install_module_clock(monkeypatch, module, *, now: float = 1000.0) -> ModuleClock:
    clock = ModuleClock(now)
    monkeypatch.setattr(module, "time", clock)
    return clock


def install_tick_clock(monkeypatch, module, ticks) -> TickClock:
    clock = TickClock(ticks)
    monkeypatch.setattr(module, "time", clock)
    return clock
