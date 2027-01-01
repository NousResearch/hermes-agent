"""Plugin checks are due-gated from startup, not delayed for an hour."""

import threading
from types import SimpleNamespace

import hermes_constants
from gateway import run
from hermes_cli import plugins_auto_update, plugins_cadence, plugins_cmd, plugins_updates


def test_plugin_cadence_runs_at_startup_and_each_housekeeping_tick(monkeypatch):
    stop = threading.Event()
    calls = []

    def check(**kwargs):
        calls.append(kwargs)
        if len(calls) == 2:
            stop.set()

    # Stop an unfixed loop after its second sleep, without waiting for tick 60.
    sleeps = []

    def wait(timeout=None):
        sleeps.append(timeout)
        if len(sleeps) == 2:
            stop.set()
        return stop.is_set()

    monkeypatch.setattr(stop, "wait", wait)
    monkeypatch.setattr(plugins_cadence, "maybe_run_gateway_check", check)
    monkeypatch.setattr(run, "_housekeeping_deferred_fts_retry", lambda: None)
    monkeypatch.setattr(run, "_housekeeping_memory_trim", lambda: None)
    run._start_gateway_housekeeping(stop)
    assert len(calls) == 2


def test_gateway_stop_waits_for_the_plugin_update_in_hand_not_for_the_rest(tmp_path, monkeypatch):
    """The real housekeeping loop, stopped while the first of three updates runs, starts no other."""
    stop, started, release, applied = threading.Event(), threading.Event(), threading.Event(), []

    def apply(name):
        applied.append(name)
        started.set()
        assert release.wait(10)

    rows = [SimpleNamespace(name=name, klass="catalog", update_available=True, needs_fixing=None, current="a",
                            latest="b", min_hermes=None, to_json=dict) for name in ("one", "two", "three")]
    monkeypatch.setattr(hermes_constants, "get_hermes_home", lambda: tmp_path)
    monkeypatch.setattr(plugins_cmd, "_plugins_dir", lambda: tmp_path / "plugins")
    monkeypatch.setattr(plugins_updates, "run_checks", lambda _directory: rows)
    monkeypatch.setattr(plugins_auto_update, "apply_unattended", apply)
    monkeypatch.setattr(plugins_cadence, "auto_apply_enabled", lambda *_: True)
    monkeypatch.setattr(run, "_housekeeping_deferred_fts_retry", lambda: None)
    monkeypatch.setattr(run, "_housekeeping_memory_trim", lambda: None)
    housekeeping = threading.Thread(target=run._start_gateway_housekeeping, args=(stop,), daemon=True)
    housekeeping.start()
    try:
        assert started.wait(30)
    finally:
        stop.set()
        release.set()
        housekeeping.join(30)
    assert not housekeeping.is_alive()
    assert applied == ["one"]
