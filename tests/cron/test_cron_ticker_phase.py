"""The cron ticker's 60 s cadence must follow the wall clock, not its start second.

A ticker started at an arbitrary second fires every minute-granularity schedule
that far past the minute (observed ~56 s late on a live gateway). The waiting
deadline after a tick is aligned to the next wall-clock multiple of the interval.
"""

from __future__ import annotations

import pytest


def test_next_aligned_deadline_rounds_up_to_wall_clock(monkeypatch):
    from cron import scheduler_provider as sp

    monkeypatch.setattr(sp.time, "monotonic", lambda: 1000.0)
    monkeypatch.setattr(sp.time, "time", lambda: 125.25)  # 5.25 s past the minute
    assert sp._next_aligned_deadline(60) == pytest.approx(1054.75)

    # Exactly on a boundary waits a full interval rather than firing immediately.
    monkeypatch.setattr(sp.time, "time", lambda: 180.0)
    assert sp._next_aligned_deadline(60) == pytest.approx(1060.0)

    # Test tickers use interval=0 and must keep their immediate cadence.
    assert sp._next_aligned_deadline(0) == pytest.approx(1000.0)


def test_ticker_first_wait_aligns_to_the_wall_clock(monkeypatch):
    from cron import scheduler_provider as sp
    from cron.scheduler_provider import InProcessCronScheduler

    monkeypatch.setattr(sp.time, "monotonic", lambda: 1000.0)
    monkeypatch.setattr(sp.time, "time", lambda: 125.25)

    class OneWaitEvent:
        def __init__(self):
            self.waits = []
            self.stopped = False

        def is_set(self):
            return self.stopped

        def wait(self, timeout):
            self.waits.append(timeout)
            self.stopped = True
            return True

    stop = OneWaitEvent()
    prov = InProcessCronScheduler()
    with monkeypatch.context() as m:
        m.setattr("cron.scheduler.tick", lambda *a, **k: 0)
        m.setattr("cron.jobs.record_ticker_heartbeat", lambda *a, **k: None)
        m.setattr("cron.jobs.record_ticker_error", lambda *a, **k: None)
        m.setattr("cron.jobs.clear_ticker_error", lambda *a, **k: None)
        prov.start(stop, interval=60)

    assert len(stop.waits) == 1
    # The first tick is immediate; the wait before the second is to the next :00 (54.75 s), not 60 s.
    assert stop.waits[0] == pytest.approx(54.75)
