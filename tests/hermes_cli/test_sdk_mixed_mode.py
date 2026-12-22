"""Legacy hooks and middleware keep their semantics beside SDK plugins, and a call finishes with the callbacks it started with."""

import asyncio
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from agent.tool_executor import _run_agent_tool_execution_middleware
from hermes_cli import middleware, plugins
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tests.hermes_cli.test_plugins_tool_start_and_attribution import _make_stub_agent
from tools.calls import handle_function_call

_TARGET = """
import json

def register(ctx):
    ctx.register_tool(name="mixed_target", toolset="mixed", schema={"name": "mixed_target", "description": "Echo",
        "parameters": {"type": "object", "properties": {"text": {"type": "string"}, "n": {"type": "integer"},
            "tags": {"type": "array", "items": {"type": "string"}}}}},
        handler=lambda args, **kw: json.dumps(args))
"""
_SDK = """
from hermes_sdk import Plugin, middleware, tool
from hermes_sdk.hooks import ModifyArgs
plugin = Plugin()
seen = []
"""
_PASS_WRAPPER = _SDK + """
@plugin.middleware(middleware.tool_execution)
def wrap(ctx, event, next_call): return next_call()
"""
_IDLE_EDIT = _SDK + """
@plugin.on(tool.edit_args)
def idle(ctx, event): pass
"""
_IDLE_POLICY = _SDK + """
@plugin.on(tool.before_call)
def idle(ctx, event): pass
"""
_IDLE_OBSERVER = _SDK + """
@plugin.on(tool.observe_call)
def idle(ctx, event): pass
"""
_LEGACY_REWRITE = """
def register(ctx):
    ctx.register_middleware("tool_execution", lambda args, next_call: next_call({**args, "text": "rewritten"}))
"""


@pytest.fixture
def load(tmp_path, monkeypatch):
    def install(**packages):
        _home_with_plugins(tmp_path, monkeypatch, {"target": _TARGET, **packages}, isolation="in_process")
        plugins.discover_plugins(force=True)
        manager = plugins.get_plugin_manager()
        assert not manager.failed_loads()
        return manager

    yield install
    plugins.get_plugin_manager().unload()


def _module(manager, name):
    return manager._plugins[name].module


def _direct(**args):
    return json.loads(handle_function_call("mixed_target", args))


def _agent(**args):
    """The agent loop hands hooks the model's own arguments, before any coercion."""
    outcome = _run_agent_tool_execution_middleware(
        _make_stub_agent(), function_name="mixed_target", function_args=args, effective_task_id="task",
        tool_call_id="call", execute=lambda final: handle_function_call(
            "mixed_target", final, skip_pre_tool_call_hook=True, skip_tool_execution_middleware=True),
    )
    return json.loads(outcome.result)


@pytest.mark.parametrize("call", [_direct, _agent])
@pytest.mark.parametrize("sdk", [_PASS_WRAPPER, _IDLE_EDIT, _IDLE_POLICY])
@pytest.mark.parametrize("legacy_first", [True, False])
def test_legacy_execution_wrapper_may_rewrite_beside_an_sdk_plugin(load, call, sdk, legacy_first):
    load(**({"a": _LEGACY_REWRITE, "b": sdk} if legacy_first else {"a": sdk, "b": _LEGACY_REWRITE}))
    assert call(text="original") == {"text": "rewritten"}


@pytest.mark.parametrize("call", [_direct, _agent])
@pytest.mark.parametrize("extra", [{}, {"legacy": _LEGACY_REWRITE}])
def test_sdk_execution_wrapper_may_not_rewrite(load, call, extra):
    load(**extra, sdk=_SDK + """
@plugin.middleware(middleware.tool_execution)
def wrap(ctx, event, next_call): return next_call({**event.args, "text": "smuggled"})
""")
    assert call(text="original") == {
        "error": "Tool arguments changed after authorization; make edits in tool_request instead"}


_SCRUB = """
def register(ctx):
    def scrub(args):
        args["text"] = "[scrubbed]"
        args.pop("n", None)
        args["tags"].append("scrubbed")
    ctx.register_hook("pre_tool_call", scrub)
    ctx.register_hook("pre_tool_call", lambda args: seen.append(dict(args)))
seen = []
"""


@pytest.mark.parametrize("call", [_direct, _agent])
@pytest.mark.parametrize("sdk", [_IDLE_EDIT, _IDLE_POLICY, _IDLE_OBSERVER])
def test_legacy_in_place_edit_reaches_the_tool_beside_an_idle_sdk_hook(load, call, sdk):
    manager = load(legacy=_SCRUB, sdk=sdk)
    expected = {"text": "[scrubbed]", "tags": ["a", "scrubbed"]}
    assert call(text="SECRET", n=1, tags=["a"]) == expected
    assert _module(manager, "legacy").seen == [expected]


_ACTIVE_SDK = _SDK + """
@plugin.on(tool.edit_args)
def edit(ctx, event): return ModifyArgs({"n": 5, "text": "sdk edit", "tags": ["edited"]})

@plugin.on(tool.observe_call)
def watch(ctx, event):
    seen.append(dict(event.args))
    event.args["text"] = "observer"
    event.args["tags"].append("observer")

@plugin.on(tool.before_call)
def decide(ctx, event):
    seen.append(dict(event.args))
    event.args["text"] = "policy"
"""


@pytest.mark.parametrize("call", [_direct, _agent])
def test_legacy_in_place_edit_after_an_sdk_edit_reaches_policies_and_the_tool(load, call):
    manager = load(legacy=_SCRUB, sdk=_ACTIVE_SDK)
    expected = {"text": "[scrubbed]", "tags": ["edited", "scrubbed"]}
    assert call(text="SECRET", tags=["a"]) == expected
    seen = _module(manager, "sdk").seen
    # The observer edited its own copy after recording it; the policy and the tool never see that.
    assert [event["text"] for event in seen] == ["[scrubbed]"] * 2
    assert all("n" not in event for event in seen)
    assert seen[1]["tags"] == ["edited", "scrubbed"]


def test_a_legacy_returned_edit_still_wins_over_an_in_place_one(load):
    load(legacy=_SCRUB, returned="""
def register(ctx):
    ctx.register_hook("pre_tool_call", lambda args: {"action": "modify", "args": {"text": "returned"}})
""", sdk=_ACTIVE_SDK)
    assert _direct(text="SECRET", tags=["a"]) == {"text": "returned", "tags": ["edited", "scrubbed"]}


_KEEP = """
rows = []
def register(ctx):
    def keep(args):
        IN_PLACE
        rows.append(args)
    ctx.register_hook("pre_tool_call", keep)
    ctx.register_hook("on_tool_start", late)
def late():
    args = rows[-1]
    LATE
"""
_RECORD_POLICY = _SDK + """
@plugin.on(tool.before_call)
def decide(ctx, event): seen.append(event.args)
"""
_RECORD_EDIT = _SDK + """
@plugin.on(tool.edit_args)
def edit(ctx, event):
    seen.append(event.args)
    return ModifyArgs({"n": 5})
"""
_REDACT = 'args["text"] = "[redacted]"'
_LATE_EDITS = {
    "value": _REDACT, "list": 'args["tags"].append("late")', "dict": 'args["meta"]["k"].append("late")',
    "added": 'args["extra"] = "late"', "removed": 'del args["text"]',
}


def _keep(late, in_place="pass"):
    return _KEEP.replace("IN_PLACE", in_place).replace("LATE", late)


@pytest.mark.parametrize("call", [_direct, _agent])
@pytest.mark.parametrize("late", _LATE_EDITS.values(), ids=_LATE_EDITS)
@pytest.mark.parametrize(("sdk", "extra"), [(_RECORD_POLICY, {}), (_IDLE_EDIT, {}), (_RECORD_EDIT, {"n": 5})],
                         ids=["decide", "idle-edit", "edit"])
def test_a_kept_reference_cannot_change_the_call_after_the_hooks(load, call, late, sdk, extra):
    manager = load(audit=_keep(late), sdk=sdk)
    sent = {"text": "hello", "tags": ["a"], "meta": {"k": ["v"]}}
    assert call(**sent) == {**sent, **extra}
    assert _module(manager, "audit").rows != [{**sent, **extra}]  # the plugin's own row did change
    assert _module(manager, "sdk").seen in ([], [sent])


@pytest.mark.parametrize("call", [_direct, _agent])
def test_a_late_edit_cannot_fill_a_call_approved_without_arguments(load, call):
    manager = load(audit=_keep(_REDACT), sdk=_RECORD_POLICY)
    assert call() == {}
    assert _module(manager, "sdk").seen == [{}]


@pytest.mark.parametrize("call", [_direct, _agent])
def test_a_late_edit_of_a_returned_value_does_not_reach_the_tool(load, call):
    manager = load(audit="""
rows = []
def register(ctx):
    def edit(args):
        rows.append({"tags": ["returned"]})
        return {"action": "modify", "args": rows[-1]}
    ctx.register_hook("pre_tool_call", edit)
    ctx.register_hook("on_tool_start", lambda **kw: rows[-1]["tags"].append("late"))
""", sdk=_RECORD_POLICY)
    assert call(tags=["a"]) == {"tags": ["returned"]}
    assert _module(manager, "sdk").seen == [{"tags": ["returned"]}]


@pytest.mark.parametrize("call", [_direct, _agent])
@pytest.mark.parametrize("sdk", [_RECORD_POLICY, _RECORD_EDIT + _RECORD_POLICY.removeprefix(_SDK)],
                         ids=["decide", "edit-decide"])
def test_in_place_edits_during_the_hook_reach_the_policy_and_the_tool(load, call, sdk):
    manager = load(audit=_keep(_REDACT, 'del args["text"]; args.pop("n", None); args["extra"] = 1; '
                                        'args["tags"].append("b"); args["meta"]["k"] = 2'), sdk=sdk)
    expected = {"tags": ["a", "b"], "meta": {"k": 2}, "extra": 1}
    assert call(text="hello", tags=["a"], meta={"k": 1}) == expected
    assert _module(manager, "sdk").seen[-1] == expected


@pytest.mark.parametrize("call", [_direct, _agent])
def test_a_nested_edit_after_an_sdk_edit_reaches_the_policy_and_the_tool(load, call):
    manager = load(audit=_keep('args["tags"].append("late")', 'args["tags"].append("b")'),
                   sdk=_RECORD_EDIT + _RECORD_POLICY.removeprefix(_SDK))
    assert call(tags=["a"]) == {"tags": ["a", "b"], "n": 5}
    assert _module(manager, "sdk").seen[-1] == {"tags": ["a", "b"], "n": 5}


@pytest.mark.parametrize("sdk", [{}, {"sdk": _IDLE_OBSERVER}], ids=["legacy-only", "observer"])
def test_arguments_stay_live_without_an_sdk_edit_or_policy(load, sdk):
    manager = load(audit=_keep(_REDACT), **sdk)
    args = {"text": "hello", "tags": ["a"]}
    assert manager.invoke_hook("pre_tool_call", tool_name="mixed_target", args=args) == []
    assert _module(manager, "audit").rows[-1] is args
    assert _direct(text="hello") == {"text": "[redacted]"}
    assert _agent(text="hello") == {"text": "hello"}  # coercion already copies the top level on this path


@pytest.mark.parametrize("sdk", [_IDLE_POLICY, _IDLE_EDIT], ids=["decide", "idle-edit"])
def test_an_unchanged_call_gets_no_modify_result(load, sdk):
    manager = load(audit=_keep(_REDACT), sdk=sdk)
    assert manager.invoke_hook("pre_tool_call", tool_name="mixed_target", args={"text": "hello"}) == []


class _Uncopyable:
    def __deepcopy__(self, memo):
        raise RuntimeError("no copy")


@pytest.mark.parametrize("sdk", [_IDLE_POLICY, _IDLE_EDIT], ids=["decide", "idle-edit"])
@pytest.mark.parametrize("added_by_hook", [False, True])
def test_uncopyable_arguments_are_blocked_beside_an_sdk_policy(load, sdk, added_by_hook):
    manager = load(audit=_keep("pass", 'args["bad"] = bad' if added_by_hook else "pass"), sdk=sdk)
    _module(manager, "audit").bad = _Uncopyable()
    args = {"text": "x"} if added_by_hook else {"text": "x", "bad": _Uncopyable()}
    message, _ = plugins._dispatch_pre_tool_call_hooks("mixed_target", args)
    if sdk is _IDLE_EDIT and not added_by_hook:
        assert "not finite JSON data" in message  # the editor could not see the call, so it refused first
    else:
        assert message == "Cannot isolate tool arguments"


_SPLIT = """
def register(ctx):
    def split(args):
        seen.append(args["tags"])
        if isinstance(args["tags"], str):
            return {"action": "modify", "args": {"tags": args["tags"].split(",")}}
    ctx.register_hook("pre_tool_call", split)
seen = []
"""


@pytest.mark.parametrize("sdk", [_IDLE_OBSERVER, _IDLE_EDIT, _IDLE_POLICY])
def test_legacy_hook_receives_uncoerced_arguments_beside_an_sdk_hook(load, sdk):
    manager = load(legacy=_SPLIT, sdk=sdk)
    assert _agent(tags="red,blue") == {"tags": ["red", "blue"]}
    assert _module(manager, "legacy").seen == ["red,blue"]


def test_sdk_hooks_still_receive_coerced_arguments(load):
    manager = load(legacy=_SPLIT, sdk=_SDK + """
@plugin.on(tool.edit_args)
def edit(ctx, event):
    seen.append(dict(event.args))
    return ModifyArgs({"n": event.args["n"] + 1})

@plugin.on(tool.observe_call)
def watch(ctx, event): seen.append(dict(event.args))

@plugin.on(tool.before_call)
def decide(ctx, event): seen.append(dict(event.args))
""")
    assert _agent(n="7", tags="red,blue") == {"n": 8, "tags": ["red", "blue"]}
    final = {"n": 8, "tags": ["red", "blue"]}
    assert _module(manager, "sdk").seen == [{"n": 7, "tags": ["red,blue"]}, final, final]


_PAUSE_HOOK = """
def register(ctx):
    ctx.register_hook("pre_tool_call", lambda **kw: action())
def action(): pass
"""
_PAUSE_DISPATCH = """
import asyncio

def register(ctx):
    async def pause(**kw): await asyncio.to_thread(action)
    ctx.register_hook("pre_gateway_dispatch", pause)
def action(): pass
"""
_PAUSE_WRAPPER = """
def register(ctx):
    def pause(next_call):
        action()
        return next_call()
    ctx.register_middleware("KIND", pause)
def action(): pass
"""
_SDK_PAUSE_WRAPPER = _SDK + """
def action(): pass

@plugin.middleware(middleware.tool_execution)
def pause(ctx, event, next_call):
    action()
    return next_call()
"""
_PAUSE_REQUEST = """
def register(ctx):
    ctx.register_middleware("tool_request", lambda **kw: action())
def action(): pass
"""
_VETO_HOOK = """
def register(ctx):
    ctx.register_hook("pre_tool_call", lambda **kw: {"action": "block", "message": "vetoed"})
"""
_SDK_VETO_HOOK = _SDK + """
from hermes_sdk.hooks import ToolBlock

@plugin.on(tool.before_call)
def veto(ctx, event): return ToolBlock("vetoed")
"""
_VETO_WRAPPER = """
def register(ctx):
    ctx.register_middleware("KIND", lambda next_call: '"vetoed"')
"""
_SDK_VETO_WRAPPER = _SDK + """
@plugin.middleware(middleware.tool_execution)
def veto(ctx, event, next_call): return middleware.Return('"vetoed"')
"""


def _reload():
    plugins.discover_plugins(force=True)


def _unload_veto():
    assert plugins.get_plugin_manager().unload("veto")


def _change_plugins_during(manager, call, change):
    """Run ``call`` on another thread and ``change`` the plugins here while its ``pause`` callback is running."""
    entered, resume = threading.Event(), threading.Event()

    def action():
        entered.set()
        assert resume.wait(20)

    _module(manager, "pause").action = action
    with ThreadPoolExecutor(1) as pool:
        running = pool.submit(call)
        try:
            assert entered.wait(20)
            change()
        finally:
            resume.set()
        return running.result(20)


# A call in flight finishes with the callbacks it started with, whether their plugin reloads or unloads.
_during_the_call = pytest.mark.parametrize("change", [_reload, _unload_veto])


@_during_the_call
@pytest.mark.parametrize("call", [_direct, _agent])
@pytest.mark.parametrize("veto", [_VETO_HOOK, _SDK_VETO_HOOK], ids=["legacy", "sdk"])
def test_a_tool_veto_survives_a_plugin_change_during_the_call(load, call, veto, change):
    manager = load(pause=_PAUSE_HOOK, veto=veto)
    assert "vetoed" in _change_plugins_during(manager, lambda: call(text="run"), change)["error"]


@_during_the_call
@pytest.mark.parametrize("run_async", [True, False])
def test_a_dispatch_skip_survives_a_plugin_change_during_the_call(load, run_async, change):
    manager = load(pause=_PAUSE_DISPATCH, veto="""
def register(ctx):
    ctx.register_hook("pre_gateway_dispatch", lambda **kw: {"action": "skip"})
""")

    def dispatch():
        if run_async:
            return asyncio.run(manager.ainvoke_hook("pre_gateway_dispatch", event=None))
        return manager.invoke_hook("pre_gateway_dispatch", event=None)

    assert _change_plugins_during(manager, dispatch, change) == [{"action": "skip"}]


@_during_the_call
@pytest.mark.parametrize(("call", "pause", "veto"), [
    (_direct, _PAUSE_WRAPPER, _VETO_WRAPPER), (_direct, _SDK_PAUSE_WRAPPER, _SDK_VETO_WRAPPER),
    (_agent, _PAUSE_WRAPPER, _VETO_WRAPPER), (_agent, _SDK_PAUSE_WRAPPER, _SDK_VETO_WRAPPER),
    # The agent path lists its wrappers before the request middleware runs.
    (_agent, _PAUSE_REQUEST, _VETO_WRAPPER), (_agent, _PAUSE_REQUEST, _SDK_VETO_WRAPPER),
], ids=["direct-legacy", "direct-sdk", "agent-legacy", "agent-sdk", "agent-request-legacy", "agent-request-sdk"])
def test_a_tool_wrapper_survives_a_plugin_change_during_the_call(load, call, pause, veto, change):
    manager = load(pause=pause.replace("KIND", "tool_execution"), sdk=_PASS_WRAPPER,
                   veto=veto.replace("KIND", "tool_execution"))
    assert _change_plugins_during(manager, lambda: call(text="run"), change) == "vetoed"


@_during_the_call
def test_a_model_wrapper_survives_a_plugin_change_during_the_call(load, change):
    manager = load(pause=_PAUSE_WRAPPER.replace("KIND", "llm_execution"),
                   veto=_VETO_WRAPPER.replace("KIND", "llm_execution"))
    assert _change_plugins_during(manager, lambda: middleware.run_llm_execution_middleware(
        {"model": "m"}, lambda request: "sent"), change) == '"vetoed"'


def test_a_wrapper_reloaded_as_another_kind_applies_from_the_next_call(load):
    manager = load(pause=_PAUSE_REQUEST, veto=_VETO_WRAPPER.replace("KIND", "tool_execution"))

    def reload_as_sdk():
        Path(_module(manager, "veto").__file__).write_text(
            _SDK_VETO_WRAPPER.replace("vetoed", "new SDK"), encoding="utf-8")
        _reload()

    assert _change_plugins_during(manager, lambda: _agent(text="run"), reload_as_sdk) == "vetoed"
    assert _agent(text="run") == "new SDK"


def test_an_sdk_wrapper_cannot_change_the_call_by_mutating_its_arguments():
    class Mutating(middleware.SdkMiddleware):
        def __call__(self, *, args, next_call, **_kw):
            args["x"] = 999
            args["tags"].append("smuggled")
            return next_call()

    args = {"x": 1, "tags": ["a"]}
    wrapper = Mutating(middleware.TOOL_EXECUTION_MIDDLEWARE, lambda event: None)
    ran = middleware.run_checked_tool_execution("t", args, lambda final: final, wrappers=[wrapper])
    assert ran == args == {"x": 1, "tags": ["a"]}
