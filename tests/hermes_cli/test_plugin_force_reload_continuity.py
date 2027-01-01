"""A forced plugin reload must not leave a moment without the plugins' hooks and middleware.

The reload unloads every plugin before the enabled ones register again. A tool call or an inbound message on
another thread used to find the empty tables in between and ran past a guard that was enabled the whole time.
"""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import hermes_cli.plugins as plugins_mod
from hermes_cli import middleware
from hermes_cli.plugins import PluginManager

_GUARD = """
def register(ctx):
    ctx.register_hook("pre_tool_call", lambda **kw: {"action": "block", "message": "guard says no"})
    ctx.register_hook("pre_gateway_dispatch", lambda **kw: {"action": "skip"})
    ctx.register_middleware("tool_execution", lambda args, next_call, **kw: "refused by wrapper")
"""


@pytest.fixture
def home(tmp_path, monkeypatch):
    plugin = tmp_path / "plugins" / "guard"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: guard\nversion: 0.0.1\n")
    (plugin / "__init__.py").write_text(_GUARD)
    _enable(tmp_path, "guard")
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    plugins_mod._reset_plugin_managers_for_tests()
    plugins_mod.discover_plugins()
    yield tmp_path
    plugins_mod._reset_plugin_managers_for_tests()


def _enable(home, *names):
    (home / "config.yaml").write_text(json.dumps(
        {"plugins": {"enabled": list(names), "disabled": ["kanban"]}}))  # bundled hooks would add callbacks


def _verdicts():
    """What one tool call and one inbound message get from the plugins, through the entry points core uses."""
    return {
        "tool call": plugins_mod.resolve_pre_tool_block("terminal", {"command": "true"}),
        "message": [r["action"] for r in asyncio.run(plugins_mod.ainvoke_hook("pre_gateway_dispatch"))],
        "has_hook": plugins_mod.has_hook("pre_tool_call"),
        "stream hook": len(plugins_mod.iter_hook_callbacks("pre_tool_call")),
        "wrapper": middleware.run_tool_execution_middleware("terminal", {}, lambda args: "ran"),
        "agent wrappers": len(middleware.agent_tool_wrappers()[0]),
        "has_middleware": plugins_mod.has_middleware("tool_execution"),
    }


_GUARDED = {"tool call": "guard says no", "message": ["skip"], "has_hook": True, "stream hook": 1,
            "wrapper": "refused by wrapper", "agent wrappers": 1, "has_middleware": True}
_UNGUARDED = {"tool call": None, "message": [], "has_hook": False, "stream hook": 0,
              "wrapper": "ran", "agent wrappers": 0, "has_middleware": False}


def _reload_and_look(monkeypatch, look, step="_discover_and_load_inner"):
    """Force a reload; run ``look`` on another thread once everything is unloaded and nothing is back yet:
    before the scan starts, or right after ``unload`` when *step* names that."""
    seen = []
    real = getattr(PluginManager, step)

    def paused(self, *args):
        if step == "unload":
            real(self, *args)
        assert not self._hooks and not self._middleware, "the reload has not unloaded the plugins yet"
        thread = threading.Thread(target=lambda: seen.append(look()), daemon=True)
        thread.start()
        thread.join(timeout=20)
        assert seen, "the call on the other thread failed or waited for the reload"
        if step != "unload":
            real(self, *args)

    with monkeypatch.context() as patch:
        patch.setattr(PluginManager, step, paused)
        plugins_mod.discover_plugins(force=True)
    return seen[0]


@pytest.mark.parametrize("step", ["unload", "_discover_and_load_inner"])
def test_an_enabled_guard_applies_while_plugins_reload(home, monkeypatch, step):
    before = plugins_mod.iter_hook_callbacks("pre_tool_call")
    assert _verdicts() == _GUARDED
    assert _reload_and_look(monkeypatch, _verdicts, step) == _GUARDED
    assert _verdicts() == _GUARDED
    assert plugins_mod.iter_hook_callbacks("pre_tool_call") != before, "the reloaded callback must serve afterwards"


def test_a_plugin_disabled_before_the_reload_stops_when_it_ends(home, monkeypatch):
    _enable(home)
    assert _reload_and_look(monkeypatch, _verdicts) == _GUARDED
    assert _verdicts() == _UNGUARDED


def test_a_failed_reload_does_not_keep_the_old_callbacks(home, monkeypatch):
    def fail(self):
        raise RuntimeError("scan failed")

    _enable(home)
    with monkeypatch.context() as patch:
        patch.setattr(PluginManager, "_discover_and_load_inner", fail)
        with pytest.raises(RuntimeError, match="scan failed"):
            plugins_mod.discover_plugins(force=True)
    assert _verdicts() == _UNGUARDED  # the next delivery ran its own discovery


@pytest.mark.parametrize("table, lookup, verdict", [
    ("_hooks", lambda: plugins_mod.resolve_pre_tool_block("terminal", {}), "guard says no"),
    ("_middleware", lambda: middleware.run_tool_execution_middleware("terminal", {}, lambda args: "ran"),
     "refused by wrapper"),
])
def test_a_lookup_overtaken_by_a_reload_still_finds_the_guard(home, monkeypatch, table, lookup, verdict):
    """The call starts to read the live table, is descheduled, and resumes once the reload has emptied it."""
    manager = plugins_mod.get_plugin_manager()
    paused, resume = threading.Event(), threading.Event()

    class PausingTable(dict):
        def get(self, *args):
            if threading.current_thread() is call and not paused.is_set():
                paused.set()
                assert resume.wait(timeout=30)
            return super().get(*args)

    results = []
    call = threading.Thread(target=lambda: results.append(lookup()), daemon=True)
    setattr(manager, table, PausingTable(getattr(manager, table)))

    def let_it_finish():
        resume.set()
        call.join(timeout=30)
        return list(results)

    call.start()
    assert paused.wait(timeout=30)
    assert _reload_and_look(monkeypatch, let_it_finish) == [verdict]


@pytest.mark.parametrize("step", ["unload", "_discover_and_load_inner"])
def test_a_message_hook_needs_no_helper_thread_while_plugins_reload(home, monkeypatch, step):
    """The gateway's loop delivers from the kept callbacks itself: its executor may have no free thread."""
    class NoHelperThreads(ThreadPoolExecutor):
        def submit(self, *args, **kwargs):
            raise AssertionError("the delivery left the event loop")

    async def deliver():
        asyncio.get_running_loop().set_default_executor(NoHelperThreads())
        return [r["action"] for r in await plugins_mod.ainvoke_hook("pre_gateway_dispatch")]

    assert _reload_and_look(monkeypatch, lambda: asyncio.run(deliver()), step) == ["skip"]


@pytest.mark.parametrize("step", ["unload", "_discover_and_load_inner"])
def test_a_call_that_a_reload_overtakes_before_its_lookup_does_not_wait_for_it(home, monkeypatch, step):
    """The call has seen that no reload runs, is descheduled, and resumes once the reload has unloaded everything."""
    monkeypatch.setattr(plugins_mod, "_delivery_join_abandoned", False)
    monkeypatch.setattr(plugins_mod, "_DELIVERY_SWEEP_WAIT_SECONDS", 60)
    paused, resume = threading.Event(), threading.Event()

    def descheduled():
        if threading.current_thread() is call and not paused.is_set():
            paused.set()
            assert resume.wait(timeout=30)
        return False

    monkeypatch.setattr(plugins_mod, "_join_background_discovery", descheduled)
    results = []
    call = threading.Thread(target=lambda: results.append(plugins_mod.resolve_pre_tool_block("terminal", {})),
                            daemon=True)

    def let_it_finish():
        resume.set()
        call.join(timeout=20)
        return list(results)

    call.start()
    assert paused.wait(timeout=30)
    assert _reload_and_look(monkeypatch, let_it_finish, step) == ["guard says no"]


@pytest.mark.parametrize("step", ["unload", "_discover_and_load_inner"])
def test_a_call_that_a_reload_overtakes_after_its_last_look_does_not_wait_for_it(home, monkeypatch, step):
    """The call has just seen, a second time, that no reload runs; the reload then unloads everything. A call
    that waited here and gave up would also turn off the wait for every later load of this manager."""
    monkeypatch.setattr(plugins_mod, "_DELIVERY_SWEEP_WAIT_SECONDS", 0.5)
    manager = plugins_mod.get_plugin_manager()
    paused, resume, looks = threading.Event(), threading.Event(), []
    serve = plugins_mod._kept_callbacks_serve

    def descheduled(*args):
        kept = serve(*args)
        if threading.current_thread() is call:
            looks.append(kept)
            if len(looks) == 2:
                paused.set()
                assert resume.wait(timeout=30)
        return kept

    monkeypatch.setattr(plugins_mod, "_kept_callbacks_serve", descheduled)
    results = []
    call = threading.Thread(target=lambda: results.append(plugins_mod.resolve_pre_tool_block("terminal", {})),
                            daemon=True)

    def let_it_finish():
        resume.set()
        call.join(timeout=20)
        return list(results), manager._sweep_wait_abandoned

    call.start()
    assert paused.wait(timeout=30)
    assert _reload_and_look(monkeypatch, let_it_finish, step) == (["guard says no"], False)


def _scan_fails(self):
    raise RuntimeError("scan failed")


@pytest.mark.parametrize("next_load_forced", [False, True])
@pytest.mark.parametrize("emptied_by", [
    lambda patch: patch.setattr(PluginManager, "_discover_and_load_inner", _scan_fails) or True,
    lambda patch: plugins_mod.get_plugin_manager().unload() and False,
], ids=["failed scan", "unload"])
def test_a_call_waits_for_the_load_that_follows_emptied_tables(home, monkeypatch, emptied_by, next_load_forced):
    """Nothing is left to keep once a reload failed or everything was unloaded: a call during the next load has
    to wait for it, as during the first one, and not read the tables while they are still empty."""
    monkeypatch.setattr(plugins_mod, "_DELIVERY_SWEEP_WAIT_SECONDS", 60)
    with monkeypatch.context() as patch:
        if emptied_by(patch):
            with pytest.raises(RuntimeError, match="scan failed"):
                plugins_mod.discover_plugins(force=True)
    assert not plugins_mod.get_plugin_manager().hook_callbacks("pre_tool_call")
    seen, started = [], threading.Event()
    scan = PluginManager._discover_and_load_inner

    def look():
        started.set()
        seen.append(_verdicts())

    call = threading.Thread(target=look, daemon=True)

    def paused(self):
        call.start()
        assert started.wait(timeout=30)
        call.join(timeout=2)  # a call that does not wait has answered by now, from the empty tables
        scan(self)

    with monkeypatch.context() as patch:
        patch.setattr(PluginManager, "_discover_and_load_inner", paused)
        plugins_mod.discover_plugins(force=next_load_forced)
    call.join(timeout=30)
    assert seen == [_GUARDED]
