"""The callbacks a forced plugin reload keeps delivering must stay usable until the reload ends.

The reload unloads every plugin first. An SDK callback reads its activation's services and a plugin in the
plugin host is called through a reference the host holds; both used to end with the unload, so a kept callback
raised: an allowed tool call was refused, and a turn veto or a request block was lost with the logged error.
"""

import json
import threading

import pytest

import hermes_cli.plugins as plugins_mod
from agent.context_references import get_context_reference_providers
from hermes_cli import middleware
from hermes_cli.plugins import PluginManager
from tests._fixtures.provider_registry_isolation import isolated_provider_registry
from tests.hermes_cli.plugin_host_support import _home_with_plugins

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
