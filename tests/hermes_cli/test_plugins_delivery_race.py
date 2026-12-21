"""A hook delivered while another thread's first plugin sweep is still running must not be dropped.

``PluginManager._discovered`` flips when a sweep STARTS (it is the re-entrancy guard), so a second thread used to skip
the sweep, read the still-empty registry, and conclude no plugin listens. Invariant: that delivery waits for the sweep,
for a bounded time, and a sweep that never ends costs one wait rather than every later hook.
"""
import sys
import threading

import pytest

import hermes_cli.plugins as plugins_mod
from hermes_cli.plugins import PluginManager
from tests.waiting import wait_until


@pytest.fixture
def held_sweep(monkeypatch):
    """An undiscovered manager whose sweep blocks inside a plugin's register() until released."""
    started, release = threading.Event(), threading.Event()
    manager = PluginManager()

    def _inner(self):
        started.set()
        assert release.wait(timeout=20)
        self._hooks.setdefault("llm_http_response", []).append(lambda **kw: None)

    monkeypatch.setattr(plugins_mod, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(PluginManager, "_discover_and_load_inner", _inner)
    monkeypatch.setattr(plugins_mod, "_delivery_sweep_wait_abandoned", False)
    results: dict[str, bool] = {}
    threads = {name: threading.Thread(target=lambda n=name: results.__setitem__(n, plugins_mod.has_hook("llm_http_response")))
               for name in ("sweeping", "waiting")}
    threads["sweeping"].start()
    assert started.wait(timeout=10)
    yield threads, results, release
    release.set()
    for thread in threads.values():
        if thread.ident is not None:
            thread.join(timeout=10)


def test_a_delivery_during_another_threads_first_sweep_waits_for_it(held_sweep):
    threads, results, release = held_sweep
    threads["waiting"].start()
    # Either the delivery already returned (the bug) or it is parked in _delivery_manager on the sweep's lock.
    wait_until(lambda: not threads["waiting"].is_alive() or getattr(
        getattr(sys._current_frames().get(threads["waiting"].ident), "f_code", None), "co_name", None) == "_delivery_manager",
        what="the second delivery to return or wait for the sweep")
    release.set()
    for thread in threads.values():
        thread.join(timeout=10)
    assert results == {"sweeping": True, "waiting": True}


def test_a_sweep_that_never_ends_costs_one_bounded_wait(held_sweep, monkeypatch):
    threads, results, _release = held_sweep
    monkeypatch.setattr(plugins_mod, "_DELIVERY_SWEEP_WAIT_SECONDS", 0.2)
    threads["waiting"].start()
    threads["waiting"].join(timeout=10)
    assert not threads["waiting"].is_alive() and results == {"waiting": False}
    assert plugins_mod._delivery_sweep_wait_abandoned is True  # later hooks stop waiting, as with a hung background scan
