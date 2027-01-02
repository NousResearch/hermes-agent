import contextvars
import threading

import pytest

from hermes_cli import plugins_loader


def test_nested_plugin_load_runs_inline_on_deadline_worker(monkeypatch):
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 0.3)
    abandoned = []

    class Context:
        def __init__(self, name):
            self.name = name

        def _abandon_load(self):
            abandoned.append(self.name)

    observed_threads = []
    release = threading.Event()

    def outer_load():
        observed_threads.append(threading.current_thread())
        plugins_loader.run_with_load_deadline(
            "done", Context("done"), lambda: observed_threads.append(threading.current_thread()),
        )
        plugins_loader.run_with_load_deadline("hung", Context("hung"), release.wait)

    with pytest.raises(plugins_loader.PluginLoadTimeout):
        plugins_loader.run_with_load_deadline("outer", Context("outer"), outer_load)
    release.set()

    assert len(observed_threads) == 2
    assert observed_threads[0] is observed_threads[1]
    # The outer timeout abandons only contexts still loading, not a nested load that already finished.
    assert abandoned == ["outer", "hung"]


def _manager_and_context(tmp_path, monkeypatch, name):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    manager = PluginManager()
    return manager, PluginContext(PluginManifest(name=name, key=name, source="user"), manager)


def test_an_abandoned_worker_neither_waits_for_the_sweep_nor_loads_without_a_deadline(tmp_path, monkeypatch):
    """It can be inside an import that runs discovery. Waiting for the sweep there would keep that module's
    import lock from the plugins the sweep loads next, and they would time out as well."""
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 1)
    manager, ctx = _manager_and_context(tmp_path, monkeypatch, "slow")
    manager._discovered = True  # a sweep sets it before its first load
    late = _manager_and_context(tmp_path, monkeypatch, "late")[1]
    timed_out, rediscovered, finished, hang = (threading.Event() for _ in range(4))
    outcome = []

    def register():
        timed_out.wait(10)
        manager.discover_and_load()
        rediscovered.set()
        try:
            plugins_loader.run_with_load_deadline("late", late, lambda: hang.wait(10))
        except plugins_loader.PluginLoadTimeout:
            outcome.append("timed out")
        finished.set()

    try:
        with manager._discovery_lock:  # the sweep goes on to its next plugin
            with pytest.raises(plugins_loader.PluginLoadTimeout):
                plugins_loader.run_with_load_deadline("slow", ctx, register)
            timed_out.set()
            assert rediscovered.wait(5), "the abandoned worker waited for the sweep"
        assert finished.wait(5), "a load begun after the deadline had none of its own"
    finally:
        timed_out.set()
        hang.set()
    assert outcome == ["timed out"]
    assert late._load_abandoned


def test_an_interrupted_join_no_longer_counts_as_waiting(tmp_path, monkeypatch):
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 5)
    manager, ctx = _manager_and_context(tmp_path, monkeypatch, "slow")
    started, release = threading.Event(), threading.Event()
    saved, workers = [], []

    def register():
        workers.append(threading.current_thread())
        saved.append(contextvars.copy_context())
        started.set()
        release.wait(10)

    real_join = threading.Thread.join

    def interrupted(thread, timeout=None):
        if not thread.name.startswith(plugins_loader._LOADER_THREAD_PREFIX):
            return real_join(thread, timeout)
        assert started.wait(5)
        assert saved[0].run(plugins_loader.plugin_load_parent_holds, manager._discovery_lock)
        raise KeyboardInterrupt

    try:
        with monkeypatch.context() as patch, pytest.raises(KeyboardInterrupt):
            patch.setattr(threading.Thread, "join", interrupted)
            plugins_loader.run_with_load_deadline("slow", ctx, register)
        assert not saved[0].run(plugins_loader.plugin_load_parent_holds, manager._discovery_lock)
    finally:
        release.set()
        workers[0].join(5)


def test_completed_load_context_can_start_an_independent_load(monkeypatch):
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 5)
    run = plugins_loader.run_with_load_deadline
    copied = run("done", object(), contextvars.copy_context)
    assert not copied.run(plugins_loader.in_plugin_load_worker)
    assert copied.run(run, "next", object(), threading.current_thread) is not threading.current_thread()
