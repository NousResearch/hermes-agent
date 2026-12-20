"""agent/periodic_scheduler: one timer thread dispatches isolated callbacks."""

import threading
import time

from agent import periodic_scheduler
from agent.periodic_scheduler import PeriodicScheduler, schedule


def _wait_until(pred, timeout=3.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if pred():
            return True
        time.sleep(0.005)
    return pred()


def test_two_intervals_fire_proportionally_and_cancel_stops_one():
    sched = PeriodicScheduler()
    fast, slow = [], []
    h_fast = sched.schedule(lambda: fast.append(time.monotonic()), 0.01)
    h_slow = sched.schedule(lambda: slow.append(time.monotonic()), 0.05)

    assert _wait_until(lambda: len(slow) >= 3)
    assert len(fast) > len(slow)  # 5x interval ratio -> clearly more fast ticks
    assert sched._thread is not None and sched._thread.is_alive()

    h_fast.cancel(wait=1.0)
    n_fast = len(fast)
    time.sleep(0.1)
    assert len(fast) == n_fast, "cancelled callback kept firing"
    assert len(slow) > 3, "sibling callback stopped when another was cancelled"
    h_slow.cancel(wait=1.0)
    # With every handle quiesced, scheduling + cancelling adds no persistent thread.
    before = threading.active_count()
    sched.schedule(lambda: None, 0.01).cancel(wait=1.0)
    assert threading.active_count() == before


def test_raising_callback_is_rescheduled_and_does_not_kill_sibling():
    sched = PeriodicScheduler()
    boom, ok = [], []

    def raises():
        boom.append(1)
        raise RuntimeError("bad callback")

    h1 = sched.schedule(raises, 0.01)
    h2 = sched.schedule(lambda: ok.append(1), 0.01)
    assert _wait_until(lambda: len(boom) >= 3 and len(ok) >= 3)
    h1.cancel()
    h2.cancel()


def test_returning_false_stops_callback_and_cancel_wait_joins_inflight():
    sched = PeriodicScheduler()
    calls = []
    sched.schedule(lambda: (calls.append(1), False)[1], 0.01)
    assert _wait_until(lambda: len(calls) == 1)
    time.sleep(0.05)
    assert calls == [1]

    entered = threading.Event()
    release = threading.Event()

    def blocking():
        entered.set()
        release.wait(2.0)

    h = sched.schedule(blocking, 0.01)
    assert entered.wait(2.0)
    threading.Timer(0.05, release.set).start()
    t0 = time.monotonic()
    h.cancel(wait=2.0)  # returns once the in-flight run finished
    assert release.is_set()
    assert time.monotonic() - t0 < 1.5


def test_module_level_schedule_uses_shared_default():
    hits = []
    h = schedule(lambda: hits.append(1), 0.01)
    assert _wait_until(lambda: hits)
    h.cancel(wait=1.0)
    thread = periodic_scheduler._DEFAULT._thread
    assert thread is not None and thread.name == "hermes-periodic-scheduler"
    # Scheduling more timers on the shared default adds no persistent OS threads.
    before = threading.active_count()
    handles = [schedule(lambda: None, 0.01) for _ in range(20)]
    for handle in handles:
        handle.cancel(wait=1.0)
    assert threading.active_count() == before


def test_blocked_callback_does_not_stall_due_sibling(monkeypatch):
    scheduler = PeriodicScheduler()
    monkeypatch.setattr(periodic_scheduler, "_DEFAULT", scheduler)
    blocker_entered = threading.Event()
    release_blocker = threading.Event()
    sibling_ran = threading.Event()

    def blocker():
        blocker_entered.set()
        release_blocker.wait(5.0)
        return False

    def sibling():
        sibling_ran.set()
        return False

    blocker_handle = schedule(blocker, 0.01)
    assert blocker_entered.wait(2.0)
    sibling_handle = schedule(sibling, 0.01)
    try:
        # Ordering, not a wall-clock bound: the sibling must fire WHILE the blocker still holds
        # its worker. On main the sibling only runs after the blocker's 5 s wait expires.
        assert sibling_ran.wait(2.0) and not release_blocker.is_set(), (
            "a blocked periodic callback stalled an unrelated due callback"
        )
    finally:
        release_blocker.set()
        blocker_handle.cancel(wait=1.0)
        sibling_handle.cancel(wait=1.0)


def test_worker_start_failure_keeps_timer(monkeypatch):
    sched = PeriodicScheduler()
    fired: list = []
    real_thread = threading.Thread
    attempts = {"n": 0}

    def flaky(*args, **kwargs):
        # Only this scheduler's own callback worker fails, once; a leaked handle on the shared
        # _DEFAULT scheduler must not be the one that consumes the single Boom.
        # Bound methods are fresh objects per access: compare with ==, never `is`.
        if kwargs.get("target") == sched._run_callback and attempts["n"] == 0:
            attempts["n"] += 1

            class Boom:
                def start(self):
                    raise RuntimeError("no threads")

            return Boom()
        return real_thread(*args, **kwargs)

    monkeypatch.setattr(periodic_scheduler.threading, "Thread", flaky)
    handle = sched.schedule(lambda: fired.append(1), 0.01)
    try:
        assert _wait_until(lambda: bool(fired), timeout=3.0), (
            "worker-start failure silently retired the timer"
        )
        assert attempts["n"] == 1, "the fake never intercepted the callback worker"
        assert not handle.cancelled
    finally:
        handle.cancel(wait=1.0)


def test_schedule_does_not_hold_cond_while_starting_thread(monkeypatch):
    sched = PeriodicScheduler()
    start_entered = threading.Event()
    release_start = threading.Event()
    orig_start = threading.Thread.start

    def slow_start(self):
        if self.name == periodic_scheduler._THREAD_NAME:
            start_entered.set()
            release_start.wait(2.0)
        return orig_start(self)

    monkeypatch.setattr(threading.Thread, "start", slow_start)

    t1 = threading.Thread(target=lambda: sched.schedule(lambda: None, 0.05))
    t1.start()
    assert start_entered.wait(2.0)

    done = threading.Event()

    def concurrent():
        h = sched.schedule(lambda: None, 0.05)
        h.cancel()
        done.set()

    t2 = threading.Thread(target=concurrent)
    t2.start()
    assert done.wait(1.0), "concurrent schedule()/cancel() deadlocked on _cond during Thread.start()"
    release_start.set()
    t1.join(2.0)
    t2.join(2.0)


def test_dispatch_does_not_hold_cond_while_starting_callback_worker(monkeypatch):
    sched = PeriodicScheduler()
    worker_start_entered = threading.Event()
    release_worker_start = threading.Event()
    orig_start = threading.Thread.start

    def slow_worker_start(self):
        if self.name.startswith(periodic_scheduler._CALLBACK_THREAD_PREFIX):
            worker_start_entered.set()
            release_worker_start.wait(2.0)
        return orig_start(self)

    monkeypatch.setattr(threading.Thread, "start", slow_worker_start)

    h1 = sched.schedule(lambda: None, 0.01)
    assert worker_start_entered.wait(2.0)

    done = threading.Event()

    def concurrent():
        h2 = sched.schedule(lambda: None, 0.05)
        h2.cancel()
        done.set()

    t = threading.Thread(target=concurrent)
    t.start()
    assert done.wait(1.0), "concurrent schedule()/cancel() deadlocked on _cond during callback runner.start()"
    release_worker_start.set()
    t.join(2.0)
    h1.cancel(wait=1.0)


def test_failed_schedule_thread_start_retires_handle(monkeypatch):
    import pytest

    sched = PeriodicScheduler()
    first_fired = []
    second_fired = []
    orig_start = threading.Thread.start
    fail_once = {"done": False}

    def flaky_timer_start(self):
        if self.name == periodic_scheduler._THREAD_NAME and not fail_once["done"]:
            fail_once["done"] = True
            raise RuntimeError("can't start scheduler thread")
        return orig_start(self)

    monkeypatch.setattr(threading.Thread, "start", flaky_timer_start)

    with pytest.raises(RuntimeError, match="can't start scheduler thread"):
        sched.schedule(lambda: first_fired.append(1), 0.01)

    h2 = sched.schedule(lambda: second_fired.append(1), 0.01)
    try:
        assert _wait_until(lambda: len(second_fired) >= 3, timeout=2.0)
        assert first_fired == [], "orphaned handle from failed schedule() still fired"
    finally:
        h2.cancel(wait=1.0)


def test_concurrent_schedule_during_failed_start_still_fires(monkeypatch):
    import pytest

    sched = PeriodicScheduler()
    in_first_start = threading.Event()
    allow_first_fail = threading.Event()
    second_fired = threading.Event()
    orig_start = threading.Thread.start
    calls = {"n": 0}

    def flaky_start(self):
        if self.name == periodic_scheduler._THREAD_NAME:
            calls["n"] += 1
            if calls["n"] == 1:
                in_first_start.set()
                allow_first_fail.wait(2.0)
                raise RuntimeError("transient start failure")
        return orig_start(self)

    monkeypatch.setattr(threading.Thread, "start", flaky_start)

    exc_box = []

    def caller_a():
        try:
            sched.schedule(lambda: None, 0.01)
        except RuntimeError as e:
            exc_box.append(e)

    ta = threading.Thread(target=caller_a)
    ta.start()
    assert in_first_start.wait(2.0)

    # Concurrent caller B queues handle_b while A is in Thread.start(), before A fails.
    hb = sched.schedule(lambda: second_fired.set(), 0.01)
    allow_first_fail.set()
    ta.join(2.0)
    try:
        assert len(exc_box) == 1
        assert second_fired.wait(2.0), "concurrent handle_b starved after caller_a start() failed"
    finally:
        hb.cancel(wait=1.0)


def test_cancel_between_prepare_and_start_runner_skips_callback():
    sched = PeriodicScheduler()
    fired = []
    h = sched.schedule(lambda: fired.append(1), 0.01)
    # Simulate _prepare_dispatch followed by _cancel before _start_runner runs.
    with sched._cond:
        runner, started = sched._prepare_dispatch(h)
    h.cancel(wait=0.2)
    sched._start_runner(h, runner, started)
    assert fired == []


def test_cancel_wait_respects_single_budget():
    sched = PeriodicScheduler()
    started = threading.Event()
    runner = threading.Thread(target=lambda: started.wait(1.0), daemon=True)
    h = sched.schedule(lambda: None, 10.0)
    with sched._cond:
        h._runner = runner
        h._runner_started = started
    t0 = time.monotonic()
    h.cancel(wait=0.15)
    elapsed = time.monotonic() - t0
    started.set()
    assert elapsed < 0.28, f"cancel(wait=0.15) exceeded single budget: {elapsed:.3f}s"
    h.cancel()
