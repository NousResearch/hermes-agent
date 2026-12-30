"""A hook delivered while another thread's first plugin sweep is still running must not be dropped.

``PluginManager._discovered`` flips when a sweep STARTS (it is the re-entrancy guard), so a second thread used to skip
the sweep, read the still-empty registry, and conclude no plugin listens. Invariant: that delivery waits for the sweep,
for a bounded time, and a sweep that never ends costs one wait rather than every later hook.
"""
import asyncio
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
        assert release.wait(timeout=300)  # far past every join below: only teardown ends the sweep
        self._hooks.setdefault("llm_http_response", []).append(lambda **kw: None)

    monkeypatch.setattr(plugins_mod, "get_plugin_manager", lambda: manager)
    monkeypatch.setattr(PluginManager, "_discover_and_load_inner", _inner)
    results: dict[str, bool] = {}
    threads = {name: threading.Thread(target=lambda n=name: results.__setitem__(n, plugins_mod.has_hook("llm_http_response")),
                                    daemon=True)  # a failed setup must not hold interpreter exit for the sweep
               for name in ("sweeping", "waiting")}
    threads["sweeping"].start()
    assert started.wait(timeout=10)
    yield threads, results, release, manager
    release.set()
    for thread in threads.values():
        if thread.ident is not None:
            thread.join(timeout=10)


def _thread_in_function(thread_id: int | None, name: str) -> bool:
    frame = sys._current_frames().get(thread_id) if thread_id is not None else None
    while frame is not None:
        if frame.f_code.co_name == name:
            return True
        frame = frame.f_back
    return False


def test_a_delivery_during_another_threads_first_sweep_waits_for_it(held_sweep):
    threads, results, release, _manager = held_sweep
    threads["waiting"].start()
    # Either the delivery already returned (the bug) or it is parked in _delivery_manager on the sweep's lock.
    wait_until(lambda: not threads["waiting"].is_alive() or _thread_in_function(threads["waiting"].ident, "_delivery_manager"),
        what="the second delivery to return or wait for the sweep")
    release.set()
    for thread in threads.values():
        thread.join(timeout=10)
    assert results == {"sweeping": True, "waiting": True}


def test_a_sweep_that_never_ends_costs_that_manager_one_bounded_wait_off_the_event_loop(held_sweep, monkeypatch):
    _threads, results, _release, manager = held_sweep
    monkeypatch.setattr(plugins_mod, "_DELIVERY_SWEEP_WAIT_SECONDS", 1.0)
    ticks = 0

    async def deliver_while_ticking():
        async def tick():
            nonlocal ticks
            while True:
                await asyncio.sleep(0)  # yield only: every pass is the loop getting a turn
                ticks += 1
        ticker = asyncio.ensure_future(tick())
        try:
            return await asyncio.wait_for(plugins_mod.ainvoke_hook("llm_http_response"), timeout=30)
        finally:
            ticker.cancel()

    assert asyncio.run(deliver_while_ticking()) == []  # returned while the sweep is still held
    assert ticks > 100, f"the event loop got {ticks} turns while the delivery waited: it was held behind the sweep"
    assert manager._sweep_wait_abandoned is True
    # This manager's later hooks stop waiting: with the budget now far past the join below, one that waited would hang.
    monkeypatch.setattr(plugins_mod, "_DELIVERY_SWEEP_WAIT_SECONDS", 600.0)
    later = threading.Thread(target=lambda: results.__setitem__("later", plugins_mod.has_hook("llm_http_response")), daemon=True)
    later.start()
    later.join(timeout=10)
    assert not later.is_alive(), "a later delivery waited on the sweep again"
    assert results == {"later": False}
    assert PluginManager()._sweep_wait_abandoned is False  # another profile's manager still waits