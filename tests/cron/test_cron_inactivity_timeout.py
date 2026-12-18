"""Tests for the cron inactivity watchdog loop (runs on its own daemon thread)."""

import threading
import time
from types import SimpleNamespace

import pytest


class TestInactivityWatchdogLoop:
    """The daemon-thread inactivity helper must not depend on the caller thread."""

    def test_fires_when_idle_crosses_limit(self):
        from cron.scheduler_liveness import _inactivity_watchdog_loop

        stop = threading.Event()
        idle = {"s": 0.0}
        results: list = []

        def _watch():
            results.append(
                _inactivity_watchdog_loop(
                    get_idle_seconds=lambda: idle["s"],
                    limit_s=0.2,
                    poll_s=0.05,
                    stop=stop,
                    future_done=lambda: False,
                )
            )

        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()
        time.sleep(0.12)
        idle["s"] = 1.0
        watcher.join(timeout=2.0)
        stop.set()
        assert results == [True]
        assert not watcher.is_alive()

    def test_stops_when_future_completes_before_idle_limit(self):
        from cron.scheduler_liveness import _inactivity_watchdog_loop

        stop = threading.Event()
        fired = _inactivity_watchdog_loop(
            get_idle_seconds=lambda: 0.0,
            limit_s=10.0,
            poll_s=0.05,
            stop=stop,
            future_done=lambda: True,
        )
        assert fired is False

    def test_fires_while_caller_thread_is_blocked(self):
        """#94285: a blocked run_job thread must not disable the watchdog."""
        from cron.scheduler_liveness import _inactivity_watchdog_loop

        stop = threading.Event()
        idle = {"s": 1.0}
        result = {"fired": None}

        def _watch():
            result["fired"] = _inactivity_watchdog_loop(
                get_idle_seconds=lambda: idle["s"],
                limit_s=0.15,
                poll_s=0.05,
                stop=stop,
                future_done=lambda: False,
            )

        watcher = threading.Thread(target=_watch, daemon=True)
        watcher.start()
        # Simulate the family-A stall: this thread cannot poll.
        time.sleep(0.4)
        watcher.join(timeout=2.0)
        stop.set()
        assert result["fired"] is True
        assert not watcher.is_alive()



class TestHostSleep:
    """A sleeping host freezes the whole job, so the nap is not job inactivity."""

    @pytest.mark.parametrize("during_sample", [False, True])
    def test_sleep_is_not_idle_time_but_awake_idle_still_fires(self, monkeypatch, during_sample):
        from agent import session_activity
        from cron.scheduler_liveness import _inactivity_watchdog_loop

        # Wall time keeps running while the host sleeps; monotonic time pauses (macOS, Linux).
        clock = SimpleNamespace(wall=1_000_000.0, mono=50.0)
        monkeypatch.setattr(
            session_activity, "time", SimpleNamespace(time=lambda: clock.wall, monotonic=lambda: clock.mono))
        last_activity_wall, start_mono = clock.wall, clock.mono
        polls = []

        class _Stop:
            def wait(self, timeout):
                polls.append(timeout)
                clock.wall += timeout
                clock.mono += timeout
                if len(polls) == 3 and not during_sample:
                    clock.wall += 900.0  # the laptop sleeps for 15 minutes mid-job
                return len(polls) > 1000

        def read_idle():
            idle = clock.wall - last_activity_wall
            if during_sample and len(polls) == 3:
                clock.wall += 900.0  # suspend after the activity read, before meter clocks
            return idle

        fired = _inactivity_watchdog_loop(
            get_idle_seconds=read_idle,
            limit_s=600.0,
            poll_s=5.0,
            stop=_Stop(),
            future_done=lambda: False,
        )

        assert fired is True
        awake_idle = clock.mono - start_mono
        assert 600.0 <= awake_idle < 605.0


def test_sleep_before_watchdog_thread_starts(monkeypatch):
    """The worker can record activity before the watchdog gets its first timeslice."""
    from agent import activity_tracking, session_activity
    from cron import scheduler

    clock = SimpleNamespace(wall=1000.0, mono=1000.0)
    timer = SimpleNamespace(time=lambda: clock.wall, monotonic=lambda: clock.mono)
    started, finish = threading.Event(), threading.Event()
    interrupted_at = []

    class Agent(activity_tracking.ActivityTrackingMixin):
        def run_conversation(self, *args, **kwargs):
            self._touch_activity("starting new turn")
            started.set()
            finish.wait(20)
            return {"final_response": "finished"}

        def get_activity_summary(self):
            return session_activity.build_activity_snapshot(
                last_activity_at=self._last_activity_ts,
                last_activity_description=self._last_activity_desc)

        def interrupt(self, message, **kwargs):
            interrupted_at.append(clock.mono - 1000.0)
            finish.set()

    original_start, original_wait = threading.Thread.start, threading.Event.wait

    def start(thread):
        if thread.name.startswith("cron-inactivity-"):
            assert started.wait(5), "worker did not start"
            clock.wall += 900
        return original_start(thread)

    def wait(event, timeout=None):
        if threading.current_thread().name.startswith("cron-inactivity-") and timeout == 5.0:
            clock.wall += timeout
            clock.mono += timeout
            return event.is_set()
        return original_wait(event, timeout)

    for module in (activity_tracking, session_activity, scheduler):
        monkeypatch.setattr(module, "time", timer)
    monkeypatch.setattr(threading.Thread, "start", start)
    monkeypatch.setattr(threading.Event, "wait", wait)
    monkeypatch.setattr(scheduler, "_cron_inactivity_seconds", lambda: 600.0)
    try:
        with pytest.raises(TimeoutError):
            scheduler._run_agent_with_watchdog(
                Agent(), "probe", {"schedule": {"kind": "every"}},
                "probe", "probe", "probe", None)
    finally:
        finish.set()
    assert interrupted_at and min(interrupted_at) >= 600.0


def test_timeout_reports_the_idle_sample_the_watchdog_tripped_on(monkeypatch):
    """A run that re-stamps activity between the trip and the raise (a stream resuming after a host
    sleep) must be reported with the idle figure that killed it, not "idle for 0s (limit 600s)"."""
    from cron import scheduler

    finish = threading.Event()

    class Agent:
        def run_conversation(self, *args, **kwargs):
            finish.wait(20)
            return {"final_response": "finished"}

        def get_activity_summary(self):
            # The watchdog sees 700s of silence; every later read sees the fresh re-stamp.
            on_watchdog = threading.current_thread().name.startswith("cron-inactivity-")
            return {"seconds_since_activity": 700.0 if on_watchdog else 0.0,
                    "last_activity_desc": "streaming response"}

        def interrupt(self, message, **kwargs):
            finish.set()

    original_wait = threading.Event.wait

    def wait(event, timeout=None):
        if threading.current_thread().name.startswith("cron-inactivity-") and timeout == 5.0:
            return event.is_set()
        return original_wait(event, timeout)

    monkeypatch.setattr(threading.Event, "wait", wait)
    monkeypatch.setattr(scheduler, "_cron_inactivity_seconds", lambda: 600.0)
    try:
        with pytest.raises(TimeoutError, match=r"idle for 700s \(limit 600s\)"):
            scheduler._run_agent_with_watchdog(
                Agent(), "probe", {"schedule": {"kind": "every"}},
                "probe", "probe", "probe", None)
    finally:
        finish.set()


def test_timeout_message_rounds_the_trip_sample_like_the_log_line(caplog):
    """The trip sample is wall idle minus the sleep meter's credit, so clock jitter lands it just
    under a whole second; the raised message and the log line must name the same figure."""
    from cron.scheduler_liveness import raise_inactivity_timeout

    agent = SimpleNamespace(get_activity_summary=lambda: {"last_activity_desc": "streaming response"})
    with caplog.at_level("ERROR", logger="cron.scheduler_liveness"), \
            pytest.raises(TimeoutError, match=r"idle for 700s \(limit 600s\)"):
        raise_inactivity_timeout(agent, "probe", 600.0, tripped_idle=699.99997)
    assert "idle for 700s" in caplog.text


def test_unreadable_activity_summary_cannot_hide_stale_cron_run(monkeypatch):
    """#156160: a hung agent must time out even when its diagnostics fail.

    Keep the real default 600-second inactivity limit; age the agent's actual
    activity stamp instead of shortening the policy. Only polling is sped up.
    """
    from cron import scheduler

    monkeypatch.setenv("HERMES_CRON_TIMEOUT", "600")
    monitor = scheduler._inactivity_watchdog_loop

    def quick_poll(**kwargs):
        kwargs["poll_s"] = 0.01
        return monitor(**kwargs)

    monkeypatch.setattr(scheduler, "_inactivity_watchdog_loop", quick_poll)
    real_wait = scheduler.concurrent.futures._base.wait
    monkeypatch.setattr(
        scheduler.concurrent.futures, "wait",
        lambda futures, timeout=None: real_wait(futures, timeout=0.01),
    )
    release = threading.Event()

    class Agent:
        def __init__(self):
            self._last_activity_ts = time.time() - 605.0
            self._last_activity_desc = "terminal tool stopped replying"
            self.interrupted = False

        def get_activity_summary(self):
            raise RuntimeError("diagnostic summary unavailable")

        def run_conversation(self, *args, **kwargs):
            release.wait(3.0)
            return {"final_response": "unexpected success"}

        def interrupt(self, *args, **kwargs):
            self.interrupted = True
            release.set()

    agent = Agent()
    try:
        with pytest.raises(TimeoutError, match=r"limit 600s"):
            scheduler._run_agent_with_watchdog(
                agent, "prompt", {"schedule": {"kind": "every"}},
                "job-stall", "job-stall", "task", None,
            )
    finally:
        release.set()
    assert agent.interrupted
