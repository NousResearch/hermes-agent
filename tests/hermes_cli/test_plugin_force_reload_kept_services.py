"""The callbacks a forced plugin reload keeps delivering must stay usable until the reload ends.

The reload unloads every plugin first. An SDK callback reads its activation's services and a plugin in the
plugin host is called through a reference the host holds; both used to end with the unload, so a kept callback
raised: an allowed tool call was refused, and a turn veto or a request block was lost with the logged error.
"""

import builtins
import json
import threading

import pytest

import hermes_cli.plugins as plugins_mod
from agent.context_references import get_context_reference_providers
from hermes_cli import middleware
from hermes_cli.plugins import PluginManager
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import PROBE_PLUGIN, _home_with_plugins

_SDK = """
from hermes_sdk import Plugin, middleware as mw, tool, turn
from hermes_sdk.hooks import BlockTurn, ToolBlock
plugin = Plugin()

@plugin.on(tool.before_call)
def guard(ctx, event):
    ctx.services.profile_home
    if event.tool_name == "denied":
        return ToolBlock("denied")

@plugin.on(turn.before_start)
def veto(ctx, event):
    ctx.services.profile_home
    return BlockTurn("vetoed")

@plugin.middleware(mw.llm_request)
def check(ctx, event):
    ctx.services.profile_home
    return mw.BlockRequest("refused")

@plugin.middleware(mw.tool_execution)
def wrap(ctx, event, next_call):
    ctx.services.profile_home
    return mw.Return("wrapped")
"""
_NATIVE = """
def register(ctx):
    ctx.register_hook("pre_tool_call", lambda tool_name="", **kw:
                      {"action": "block", "message": "denied"} if tool_name == "denied" else None)
    ctx.register_hook("pre_llm_call", lambda **kw: {"action": "block", "message": "vetoed"})
    ctx.register_middleware("tool_execution", lambda args, next_call, **kw: "wrapped")
"""
_SERVED = {"allowed": None, "denied": "denied", "turn": ["block"], "wrapper": "wrapped"}
_STOPPED = {"allowed": None, "denied": None, "turn": [], "wrapper": "ran", "request": "sent"}
_KINDS = pytest.mark.parametrize("body, isolation, served", [
    (_SDK, "in_process", {**_SERVED, "request": "refused"}),
    (_SDK, "host", {**_SERVED, "request": "refused"}),
    (_NATIVE, "host", {**_SERVED, "request": "sent"}),
], ids=["sdk", "hosted sdk", "hosted native"])
_AFTER_THE_SCAN = "_refresh_secret_sources_after_discovery"  # the last step of a reload before it ends


def _look():
    """What a tool call, a turn and a model request get from the plugin, through the entry points core uses."""
    seen = {name: plugins_mod.resolve_pre_tool_block(name, {}) for name in ("allowed", "denied")}
    seen["turn"] = [result["action"] for result in plugins_mod.invoke_hook(
        "pre_llm_call", user_message="hi", conversation_history=[], is_first_turn=False)]
    seen["wrapper"] = middleware.run_tool_execution_middleware("allowed", {}, lambda args: "ran")
    try:
        middleware.apply_llm_request_middleware({"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                                                model="m")
        seen["request"] = "sent"
    except middleware.RequestBlocked as refusal:
        seen["request"] = str(refusal)
    return seen


def _scan_fails(self):
    raise RuntimeError("scan failed")


def _reload_and_look(monkeypatch, step="_discover_and_load_inner", fails=False, look=_look):
    """Force a reload and look from another thread while it runs, right before its *step*."""
    seen = []
    real = getattr(PluginManager, step)

    def paused(self, *args):
        thread = threading.Thread(target=lambda: seen.append(look()), daemon=True)
        thread.start()
        thread.join(timeout=60)
        return real(self, *args)

    with monkeypatch.context() as patch:
        patch.setattr(PluginManager, step, paused)
        if fails:
            patch.setattr(PluginManager, _AFTER_THE_SCAN, _scan_fails)
        try:
            plugins_mod.discover_plugins(force=True)
        except RuntimeError as failure:
            seen.append(str(failure))
    return seen


def _torn_down(monkeypatch, callbacks) -> bool:
    """Whether the guard in *callbacks*, which an earlier load registered, has lost what it needs to run."""
    with monkeypatch.context() as patch:
        patch.setattr(PluginManager, "hook_callbacks", lambda self, name: callbacks)
        refusal = plugins_mod.resolve_pre_tool_block("allowed", {}) or ""
    return "has been disposed" in refusal or "was released" in refusal


@pytest.fixture
def plugin(tmp_path, monkeypatch, body, isolation):
    home = _home_with_plugins(tmp_path, monkeypatch, {"guard": body}, isolation=isolation)
    plugins_mod._reset_plugin_managers_for_tests()
    plugins_mod.discover_plugins(force=True)
    manager = plugins_mod.get_plugin_manager()
    assert not manager.failed_loads()
    yield home
    manager.finalize()
    plugins_mod._reset_plugin_managers_for_tests()


@_KINDS
@pytest.mark.parametrize("step", ["_discover_and_load_inner", _AFTER_THE_SCAN])
def test_kept_callbacks_decide_as_before_while_plugins_reload(plugin, monkeypatch, served, step):
    first_load = plugins_mod.iter_hook_callbacks("pre_tool_call")
    assert _look() == served
    assert _reload_and_look(monkeypatch, step) == [served]
    assert _look() == served
    assert _torn_down(monkeypatch, first_load), "the reload ended: what the first load's callbacks used must too"


@_KINDS
@pytest.mark.parametrize("step", ["_discover_and_load_inner", _AFTER_THE_SCAN])
def test_a_plugin_disabled_before_the_reload_serves_until_it_ends(plugin, monkeypatch, isolation, served, step):
    first_load = plugins_mod.iter_hook_callbacks("pre_tool_call")
    (plugin / "config.yaml").write_text(json.dumps({"plugins": {"enabled": [], "isolation": isolation}}))
    assert _reload_and_look(monkeypatch, step) == [served]
    assert _look() == _STOPPED
    assert _torn_down(monkeypatch, first_load)


@_KINDS
def test_a_failed_reload_ends_what_the_kept_callbacks_used(plugin, monkeypatch, served):
    first_load = plugins_mod.iter_hook_callbacks("pre_tool_call")
    assert _reload_and_look(monkeypatch, fails=True) == [served, "scan failed"]
    assert _torn_down(monkeypatch, first_load)


@_KINDS
def test_an_unload_outside_a_reload_ends_them_at_once(plugin, monkeypatch, served):
    first_load = plugins_mod.iter_hook_callbacks("pre_tool_call")
    assert not _torn_down(monkeypatch, first_load)
    plugins_mod.get_plugin_manager().unload()
    assert _torn_down(monkeypatch, first_load)


_REFERENCES = _SDK + """
from hermes_sdk.providers import ContextReferenceProvider

class Tickets(ContextReferenceProvider):
    name = prefix = "tickets"
    def process(self): return "served"
    def is_available(self): return True
    def unused(self, *args, **kwargs): raise AssertionError("unexpected provider call")
    autocomplete = expand = unused

plugin.provider(Tickets())
"""


def test_a_hosted_provider_object_still_goes_with_the_unload(tmp_path, monkeypatch):
    """Only the callbacks are delivered during the reload. A table may still list the object of a plugin that
    was disabled, so it stops answering at the unload and not when the reload ends."""
    _home_with_plugins(tmp_path, monkeypatch, {"guard": _REFERENCES}, isolation="host")
    plugins_mod._reset_plugin_managers_for_tests()
    manager = plugins_mod.get_plugin_manager()

    def look():
        try:
            return plugins_mod.resolve_pre_tool_block("denied", {}), tickets.process()
        except LookupError as gone:
            return plugins_mod.resolve_pre_tool_block("denied", {}), str(gone)

    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            assert not manager.failed_loads()
            tickets = get_context_reference_providers()["tickets"]
            assert look() == ("denied", "served")
            [(verdict, answer)] = _reload_and_look(monkeypatch, look=look)
            assert verdict == "denied" and "was released" in answer
        finally:
            manager.finalize()
            plugins_mod._reset_plugin_managers_for_tests()


_IMPORTS_LATE = """
def guard(tool_name="", **kw):
    from .rules import verdict
    return verdict(tool_name)

def register(ctx):
    ctx.register_hook("pre_tool_call", guard)
"""
_RULES = """
def verdict(name):
    return {"action": "block", "message": "denied"} if name == "denied" else None
"""
_LOADED_MODULES = """
import sys

def register(ctx):
    ctx.register_hook("post_tool_call", lambda **kw: sorted(name for name in sys.modules if "guard" in name))
"""


@pytest.mark.parametrize("isolation", ["in_process", "host"])
@pytest.mark.parametrize("enabled", [["guard"], []], ids=["enabled", "disabled"])
@pytest.mark.parametrize("step", ["_discover_and_load_inner", _AFTER_THE_SCAN])
def test_a_kept_callback_can_still_import_from_its_package(tmp_path, monkeypatch, isolation, enabled, step):
    home = _home_with_plugins(tmp_path, monkeypatch, {"guard": _IMPORTS_LATE, "watch": _LOADED_MODULES},
                              isolation=isolation)
    (home / "plugins" / "guard" / "rules.py").write_text(_RULES)
    plugins_mod._reset_plugin_managers_for_tests()
    manager = plugins_mod.get_plugin_manager()

    def look():
        return [plugins_mod.resolve_pre_tool_block(name, {}) for name in ("allowed", "denied")]

    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads() and look() == [None, "denied"]
        (home / "config.yaml").write_text(json.dumps(
            {"plugins": {"enabled": [*enabled, "watch"], "isolation": isolation}}))
        assert _reload_and_look(monkeypatch, step, look=look) == [[None, "denied"]]
        assert look() == [None, "denied" if enabled else None]
        if isolation == "host" and not enabled:  # the plugin host lets go of a stopped plugin's package
            assert plugins_mod.invoke_hook("post_tool_call", tool_name="allowed") == [[]]
    finally:
        manager.finalize()
        plugins_mod._reset_plugin_managers_for_tests()


_SECOND_LOAD_FAILS_LATE = """
from pathlib import Path

def guard(tool_name="", **kw):
    from .rules import verdict
    return verdict(tool_name)

def register(ctx):
    ctx.register_hook("pre_tool_call", guard)
    loads = Path(__file__).with_name("loads")
    loads.write_text(loads.read_text() + "x" if loads.exists() else "x")
    if len(loads.read_text()) == 2:
        raise RuntimeError("the second load fails")
"""


def test_a_hosted_load_that_fails_during_the_reload_leaves_the_kept_callbacks(tmp_path, monkeypatch):
    """The failed load is unloaded at once, with what it registered. What the reload kept of the plugin's
    earlier load is not part of that: it serves until the reload ends, and ends with it."""
    home = _home_with_plugins(tmp_path, monkeypatch, {"guard": _SECOND_LOAD_FAILS_LATE}, isolation="host")
    (home / "plugins" / "guard" / "rules.py").write_text(_RULES)
    plugins_mod._reset_plugin_managers_for_tests()
    manager = plugins_mod.get_plugin_manager()

    def look():
        return [plugins_mod.resolve_pre_tool_block(name, {}) for name in ("allowed", "denied")]

    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads() and look() == [None, "denied"]
        first_load = plugins_mod.iter_hook_callbacks("pre_tool_call")
        assert _reload_and_look(monkeypatch, _AFTER_THE_SCAN, look=look) == [[None, "denied"]]
        assert manager.failed_loads() and look() == [None, None]
        assert _torn_down(monkeypatch, first_load)
        assert manager._plugin_host_instance._held == {}
    finally:
        manager.finalize()
        plugins_mod._reset_plugin_managers_for_tests()


_QUIET = """
def register(ctx):
    ctx.register_hook("pre_tool_call", lambda **kw: None)
"""


def test_a_reload_started_by_a_loading_plugin_leaves_nothing_held(tmp_path, monkeypatch):
    """The inner reload unloads what the outer one had loaded so far. That is not the outer one's kept load of
    the same plugin, which the plugin host goes on holding until the outer reload ends."""
    _home_with_plugins(tmp_path, monkeypatch, {"a": _QUIET, "b": _QUIET}, isolation="host")
    plugins_mod._reset_plugin_managers_for_tests()
    manager = plugins_mod.get_plugin_manager()
    load, nested = PluginManager._load_plugin, []

    def load_and_reload_once(self, manifest):
        load(self, manifest)
        if not nested:
            nested.append(manifest)
            self.discover_and_load(force=True)

    try:
        manager.discover_and_load(force=True)
        first_load = plugins_mod.iter_hook_callbacks("pre_tool_call")
        with monkeypatch.context() as patch:
            patch.setattr(PluginManager, "_load_plugin", load_and_reload_once)
            plugins_mod.discover_plugins(force=True)
        assert nested and plugins_mod.has_hook("pre_tool_call")
        assert plugins_mod.resolve_pre_tool_block("allowed", {}) is None
        assert _torn_down(monkeypatch, first_load)
        assert manager._plugin_host_instance._held == {}
    finally:
        manager.finalize()
        plugins_mod._reset_plugin_managers_for_tests()


_EMITS = """
from hermes_cli.plugin_events import emit_plugin_session_event

def register(ctx):
    ctx.register_hook("pre_llm_call", lambda **kw: str(emit_plugin_session_event("guard", "s1", "seen", {})))
"""


def test_a_kept_hosted_callback_still_sends_as_its_own_load(tmp_path, monkeypatch):
    """Hermes takes a session event only from a load it knows: the unloaded one, while its callbacks are kept."""
    import gateway.session_plugin_rpc as rpc
    monkeypatch.setattr(rpc, "publish_session_event", lambda *args: True)
    _home_with_plugins(tmp_path, monkeypatch, {"guard": _EMITS}, isolation="host")
    plugins_mod._reset_plugin_managers_for_tests()
    manager = plugins_mod.get_plugin_manager()

    def look():
        return plugins_mod.invoke_hook("pre_llm_call", user_message="hi")

    try:
        manager.discover_and_load(force=True)
        assert look() == ["True"]
        assert _reload_and_look(monkeypatch, look=look) == [["True"]]
        assert look() == ["True"]
    finally:
        manager.finalize()
        plugins_mod._reset_plugin_managers_for_tests()


def test_a_failed_reload_leaves_a_hosted_provider_object_in_use(tmp_path, monkeypatch):
    """The reload loaded nothing again, which does not make its plugins stopped ones: the next delivery loads
    them, and an object someone still holds has to work then, as it does without kept callbacks."""
    from agent.image_gen_registry import get_provider
    _home_with_plugins(tmp_path, monkeypatch, {"hostprobe": PROBE_PLUGIN})
    plugins_mod._reset_plugin_managers_for_tests()
    manager = plugins_mod.get_plugin_manager()
    with isolated_provider_registry():
        try:
            manager.discover_and_load(force=True)
            painter = get_provider("hostpainter")
            assert painter.generate("a")["success"]
            with monkeypatch.context() as patch:
                patch.setattr(PluginManager, "_discover_and_load_inner", _scan_fails)
                with pytest.raises(RuntimeError, match="scan failed"):
                    plugins_mod.discover_plugins(force=True)
            plugins_mod.invoke_hook("post_tool_call", tool_name="x")  # the next delivery loads again
            assert painter.generate("b")["success"]
        finally:
            manager.finalize()
            plugins_mod._reset_plugin_managers_for_tests()


_SECOND_LOAD_FAILS = """
import builtins
from hermes_sdk import Plugin
plugin = Plugin()

@plugin.setup
def setup(ctx):
    builtins._kept_services_loads.append(ctx.services)
    if len(builtins._kept_services_loads) == 2:
        raise RuntimeError("the second load fails")
"""


def test_a_load_that_fails_during_the_reload_ends_at_once(tmp_path, monkeypatch):
    """No kept callback belongs to it, so its services refuse as soon as it has failed, not when the reload ends."""
    monkeypatch.setattr(builtins, "_kept_services_loads", [], raising=False)
    _home_with_plugins(tmp_path, monkeypatch, {"guard": _SECOND_LOAD_FAILS}, isolation="in_process")
    plugins_mod._reset_plugin_managers_for_tests()
    manager = plugins_mod.get_plugin_manager()

    def look():
        try:
            return str(builtins._kept_services_loads[1].profile_home)
        except RuntimeError as refusal:
            return str(refusal)

    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        [during] = _reload_and_look(monkeypatch, _AFTER_THE_SCAN, look=look)
        assert manager.failed_loads() and "has been disposed" in during
    finally:
        manager.finalize()
        plugins_mod._reset_plugin_managers_for_tests()


def _offer_during_the_reloads_unload(monkeypatch, offer):
    """Reload, and call ``offer(manager)`` while the reload's own unload runs, before it tears anything down."""
    real, offered = PluginManager._dispose_registrations, []

    def dispose(self, registrations):
        if not offered:
            offered.append(offer(self))
        return real(self, registrations)

    with monkeypatch.context() as patch:
        patch.setattr(PluginManager, "_dispose_registrations", dispose)
        plugins_mod.discover_plugins(force=True)
    return offered[0]


_IN_PROCESS_SDK = pytest.mark.parametrize("body, isolation", [(_SDK, "in_process")], ids=["sdk"])


@_IN_PROCESS_SDK
def test_a_teardown_from_another_thread_is_not_put_off(plugin, monkeypatch):
    """A load that timed out is unloaded from its own thread whenever its ``register()`` returns. The reload
    may be over before that unload has run, so it must not wait for the reload's end."""
    ran = []

    def offer(manager):
        answers = []
        other = threading.Thread(target=lambda: answers.append(manager._after_kept_callbacks(lambda: ran.append(1))))
        other.start()
        other.join(timeout=30)
        return answers

    assert _offer_during_the_reloads_unload(monkeypatch, offer) == [False]
    assert not ran


@_IN_PROCESS_SDK
def test_a_teardown_that_fails_loses_no_other(plugin, monkeypatch, caplog):
    first_load = plugins_mod.iter_hook_callbacks("pre_tool_call")

    def fails():
        raise RuntimeError("the plugin host went away")

    assert _offer_during_the_reloads_unload(monkeypatch, lambda manager: manager._after_kept_callbacks(fails))
    assert "teardown after the reload failed" in caplog.text
    assert _torn_down(monkeypatch, first_load)
    assert plugins_mod.resolve_pre_tool_block("denied", {}) == "denied"


_INSTALLED = """
import sys
VERSION = "%s"

def seen(**kw):
    import kept_services_installed
    return VERSION, sys.modules["kept_services_installed"].__dict__ is globals()

def register(ctx):
    ctx.register_hook("post_tool_call", seen)
"""


@pytest.fixture
def installed_plugin(tmp_path, monkeypatch):
    """A plugin installed as a distribution with an entry point, loaded in the plugin host. Python imports such
    a package again only once it was released, unlike a plugin directory, which every load imports anew."""
    site = tmp_path / "site"
    (site / "kept_services_installed").mkdir(parents=True)
    source = site / "kept_services_installed" / "__init__.py"
    source.write_text(_INSTALLED % "first")
    metadata = site / "kept_services_installed-1.0.dist-info"
    metadata.mkdir()
    (metadata / "METADATA").write_text("Metadata-Version: 2.1\nName: kept-services-installed\nVersion: 1.0\n")
    (metadata / "entry_points.txt").write_text("[hermes_agent.plugins]\ninstalled = kept_services_installed\n")
    monkeypatch.syspath_prepend(str(site))
    monkeypatch.setenv("PYTHONPATH", str(site))
    home = _home_with_plugins(tmp_path, monkeypatch, {}, isolation="host")
    (home / "config.yaml").write_text(json.dumps({"plugins": {"enabled": ["installed"], "isolation": "host"}}))
    plugins_mod._reset_plugin_managers_for_tests()
    manager = plugins_mod.get_plugin_manager()
    manager.discover_and_load(force=True)
    assert not manager.failed_loads()
    yield source
    manager.finalize()
    plugins_mod._reset_plugin_managers_for_tests()


def _installed_says():
    return [tuple(answer) for answer in plugins_mod.invoke_hook("post_tool_call", tool_name="allowed")]


def test_a_reload_loads_an_installed_hosted_plugin_anew(installed_plugin, monkeypatch):
    """Its package is released at the unload, as without kept callbacks: the reload then runs the updated code,
    and the callbacks it registers live in the one copy of the package that later imports find."""
    assert _installed_says() == [("first", True)]
    installed_plugin.write_text(_INSTALLED % "updated")
    [during] = _reload_and_look(monkeypatch, look=_installed_says)
    assert [version for version, _ in during] == ["first"], "the kept callback serves while the reload runs"
    assert _installed_says() == [("updated", True)]


def test_a_stopped_hosted_plugin_that_registered_nothing_leaves_no_package(tmp_path, monkeypatch):
    """No callable of it is kept, so nothing would end the keeping of its package when the reload ends."""
    quiet = "def register(ctx):\n    pass\n"
    home = _home_with_plugins(tmp_path, monkeypatch, {"guard": quiet, "watch": _LOADED_MODULES}, isolation="host")
    (home / "config.yaml").write_text(json.dumps({"plugins": {"enabled": ["guard"], "isolation": "host"}}))
    plugins_mod._reset_plugin_managers_for_tests()
    manager = plugins_mod.get_plugin_manager()
    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        (home / "config.yaml").write_text(json.dumps({"plugins": {"enabled": ["watch"], "isolation": "host"}}))
        plugins_mod.discover_plugins(force=True)
        assert plugins_mod.invoke_hook("post_tool_call", tool_name="allowed") == [[]]
    finally:
        manager.finalize()
        plugins_mod._reset_plugin_managers_for_tests()


_THIRD_LOAD_FAILS = _SECOND_LOAD_FAILS.replace("== 2", "== 3").replace("second", "third")


def test_a_load_that_fails_after_a_nested_reload_ends_at_once(tmp_path, monkeypatch):
    """A reload that a loading plugin starts finishes while the outer one still loads. What fails after it in
    the outer reload is as little a kept load as before it."""
    monkeypatch.setattr(builtins, "_kept_services_loads", [], raising=False)
    _home_with_plugins(tmp_path, monkeypatch, {"a": "from hermes_sdk import Plugin\nplugin = Plugin()\n",
                                               "b": _THIRD_LOAD_FAILS}, isolation="in_process")
    plugins_mod._reset_plugin_managers_for_tests()
    manager = plugins_mod.get_plugin_manager()
    load, nested, seen = PluginManager._load_plugin, [], []

    def load_and_reload_once(self, manifest):
        load(self, manifest)
        if not nested:
            nested.append(manifest)
            self.discover_and_load(force=True)
        elif len(builtins._kept_services_loads) == 3 and not seen:
            try:
                seen.append(str(builtins._kept_services_loads[2].profile_home))
            except RuntimeError as refusal:
                seen.append(str(refusal))

    try:
        manager.discover_and_load(force=True)
        assert not manager.failed_loads()
        with monkeypatch.context() as patch:
            patch.setattr(PluginManager, "_load_plugin", load_and_reload_once)
            plugins_mod.discover_plugins(force=True)
        assert manager.failed_loads() and "has been disposed" in seen[0]
    finally:
        manager.finalize()
        plugins_mod._reset_plugin_managers_for_tests()
