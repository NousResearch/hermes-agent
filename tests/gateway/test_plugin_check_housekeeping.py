"""Plugin checks are due-gated from startup, not delayed for an hour."""

import threading

from gateway import run
from hermes_cli import plugins_cadence


def test_plugin_cadence_runs_at_startup_and_each_housekeeping_tick(monkeypatch):
    stop = threading.Event()
    calls = []
    workers = []

    def check(**kwargs):
        calls.append(kwargs)
        workers.append(threading.current_thread())

    def wait(timeout=None):
        worker = workers[-1] if workers else None
        if worker is not None and worker is not threading.current_thread():
            worker.join(5)
        if len(calls) == 2:
            stop.set()
        return stop.is_set()

    # Capture the worker when the check runs; make each tick wait for it to finish
    # before asking for the next tick.
    checked = threading.Event()

    def observed_check(**kwargs):
        check(**kwargs)
        checked.set()

    def next_tick(timeout=None):
        if not checked.wait(5):
            stop.set()
            return True
        checked.clear()
        return wait(timeout)

    monkeypatch.setattr(stop, "wait", next_tick)
    monkeypatch.setattr(plugins_cadence, "maybe_run_gateway_check", observed_check)
    monkeypatch.setattr(run, "_housekeeping_deferred_fts_retry", lambda: None)
    monkeypatch.setattr(run, "_housekeeping_memory_trim", lambda: None)
    run._start_gateway_housekeeping(stop)
    assert len(calls) == 2


def test_slow_plugin_check_does_not_stall_heartbeat_or_start_another_check(monkeypatch):
    stop, started, release, heartbeat = (threading.Event() for _ in range(4))
    calls = []
    stamps = []

    def check(**kwargs):
        calls.append(kwargs)
        started.set()
        release.wait(10)

    def stamp():
        stamps.append(None)
        if len(stamps) == 3:
            heartbeat.set()

    def next_tick(timeout=None):
        if not started.wait(5) or len(stamps) >= 3:
            stop.set()
        return stop.is_set()

    monkeypatch.setattr(stop, "wait", next_tick)
    monkeypatch.setattr(plugins_cadence, "maybe_run_gateway_check", check)
    monkeypatch.setattr(run, "_write_runtime_status_quiet", stamp)
    monkeypatch.setattr(run, "_housekeeping_deferred_fts_retry", lambda: None)
    monkeypatch.setattr(run, "_housekeeping_memory_trim", lambda: None)
    housekeeping = threading.Thread(target=run._start_gateway_housekeeping, args=(stop,))
    housekeeping.start()
    try:
        assert started.wait(5)
        assert heartbeat.wait(2), "heartbeat stalled behind the blocked plugin check"
        assert len(calls) == 1
    finally:
        stop.set()
        release.set()
        housekeeping.join(5)
    assert not housekeeping.is_alive()
