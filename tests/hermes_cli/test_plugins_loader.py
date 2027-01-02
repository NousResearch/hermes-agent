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


def test_a_nested_load_that_outlives_the_deadline_is_not_reported_loaded(monkeypatch):
    """Its registrars closed with the outer load's, so success would publish it half registered."""
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 2)

    class Context:
        def _abandon_load(self):
            pass

    release, finished = threading.Event(), threading.Event()
    results = []

    def outer_load():
        try:
            results.append(plugins_loader.run_with_load_deadline("nested", Context(), lambda: release.wait(10)))
        except plugins_loader.PluginLoadTimeout:
            results.append("timed out")
        finished.set()

    try:
        with pytest.raises(plugins_loader.PluginLoadTimeout):
            plugins_loader.run_with_load_deadline("outer", Context(), outer_load)
    finally:
        release.set()
    assert finished.wait(5)
    assert results == ["timed out"]


def test_a_timed_out_worker_does_not_join_the_background_discovery(tmp_path, monkeypatch):
    """The sweep it would wait for goes on to import other plugins, which may need the module it is inside."""
    from hermes_cli import plugins

    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 1)
    manager, ctx = _manager_and_context(tmp_path, monkeypatch, "slow")
    manager._discovered = True  # a sweep sets it before its first load
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    finish_sweep, timed_out, returned = (threading.Event() for _ in range(3))
    sweep = threading.Thread(target=finish_sweep.wait, args=(30,), daemon=True)
    sweep.start()
    monkeypatch.setattr(plugins, "_background_discovery_thread", sweep)

    def register():
        timed_out.wait(10)
        plugins.discover_plugins()
        returned.set()

    try:
        with pytest.raises(plugins_loader.PluginLoadTimeout):
            plugins_loader.run_with_load_deadline("slow", ctx, register)
        timed_out.set()
        assert returned.wait(5), "the abandoned worker waited for the background discovery"
    finally:
        timed_out.set()
        finish_sweep.set()
        sweep.join(5)


@pytest.mark.parametrize("failures", [{"outer"}, {"inner"}, {"outer", "inner"}])
def test_host_notification_failure_preserves_timeout_cleanup(tmp_path, monkeypatch, failures):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 2)
    manager = PluginManager()
    release = threading.Event()
    workers, reports = [], []

    def context(name):
        ctx = PluginContext(PluginManifest(name=name, key=name, source="user"), manager)
        ctx._on_abandon = lambda: notify(name)
        return ctx

    def notify(name):
        # The first host notification can block or fail. All registrars must already be closed.
        reports.append((name, outer._load_abandoned, inner._load_abandoned,
                        workers[0] in plugins_loader._ABANDONED_LOADERS))
        if name in failures:
            raise RuntimeError("host notification unavailable")

    outer, inner = context("outer"), context("inner")

    def nested():
        workers.append(threading.current_thread())
        release.wait(15)

    def load():
        plugins_loader.run_with_load_deadline("inner", inner, nested)

    try:
        with pytest.raises(plugins_loader.PluginLoadTimeout, match="load timed out"):
            plugins_loader.run_with_load_deadline("outer", outer, load)
        assert reports == [("outer", True, True, True), ("inner", True, True, True)]
    finally:
        release.set()
        if workers:
            workers[0].join(5)


def test_mixed_load_defers_reentry_until_the_middle_manager_can_run(tmp_path, monkeypatch):
    from agent.memory_provider import spawn_context_thread
    from gateway.platform_registry import PlatformRegistry
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 10)
    registry = PlatformRegistry()
    calls, results = [], []

    def context(name):
        manager = PluginManager(scope_key=str(tmp_path / name))
        return PluginContext(PluginManifest(name=name, key=name, source="user"), manager)

    outer, middle, child = (context(name) for name in ("outer", "middle", "child"))
    middle_lock = middle._manager._discovery_lock

    def deferred():
        calls.append(threading.current_thread())

    deferred.runs_under = middle_lock
    registry.register_deferred("adapter", deferred)

    def load(ctx, fn):
        with ctx._manager._discovery_lock:
            return plugins_loader.run_with_load_deadline(ctx.plugin_id, ctx, fn)

    def nested():
        # The child cannot take the middle lock while its owner waits for this thread.
        thread = spawn_context_thread(lambda: results.append(load(child, lambda: (
            plugins_loader.plugin_load_parent_holds(middle_lock), registry.get("adapter")))), name="child-discovery")
        thread.start()
        thread.join(3)
        assert not thread.is_alive(), "child waited for the synchronous middle load"
        assert results == [(True, None)] and not calls
        # The middle load itself can re-enter its own lock and finish the pending work.
        assert not plugins_loader.plugin_load_parent_holds(middle_lock)
        registry.get("adapter")
        assert calls == [threading.current_thread()]

    load(outer, lambda: load(middle, nested))


@pytest.mark.parametrize("value, expected", [
    (float("nan"), 10), ("NaN", 10), ("invalid", 10), (-1, 10),
    (float("-inf"), 10), (float("inf"), 600), (0, 0), (2.5, 2.5),
])
def test_plugin_timeout_is_valid_before_starting_a_worker(monkeypatch, value, expected):
    from hermes_cli import config

    monkeypatch.setattr(config, "load_config_readonly", lambda: {"plugins": {"load_timeout_seconds": value}})
    assert plugins_loader._resolve_plugin_load_timeout() == expected


def test_interrupted_join_blocks_late_registration(tmp_path, monkeypatch):
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.setattr(plugins_loader, "_resolve_plugin_load_timeout", lambda: 10)
    manager = PluginManager()
    ctx = PluginContext(PluginManifest(name="late", key="late", source="user"), manager)
    release, entered = threading.Event(), threading.Event()
    workers = []
    join = threading.Thread.join

    def register():
        workers.append(threading.current_thread())
        entered.set()
        release.wait(15)
        ctx.register_hook("post_tool_call", lambda **kw: None)

    def interrupted(thread, timeout=None):
        if entered.wait(5) and thread is workers[0]:
            raise InterruptedError("wait interrupted")
        return join(thread, timeout)

    try:
        with monkeypatch.context() as patch, pytest.raises(InterruptedError, match="wait interrupted"):
            patch.setattr(threading.Thread, "join", interrupted)
            plugins_loader.run_with_load_deadline("late", ctx, register)
    finally:
        release.set()
        if workers:
            workers[0].join(5)
    assert workers and not workers[0].is_alive()
    assert not manager._hooks.get("post_tool_call")
