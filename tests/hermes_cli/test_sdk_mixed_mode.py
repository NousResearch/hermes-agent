"""Legacy hooks and middleware keep their semantics beside SDK plugins, and unloaded callbacks stop running."""

import asyncio
import json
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


_CACHE = """
def register(ctx):
    ctx.register_middleware("tool_execution", lambda next_call: '"old cache"')
"""
_SDK_CACHE = _SDK + """
@plugin.middleware(middleware.tool_execution)
def wrap(ctx, event, next_call): return middleware.Return('"old cache"')
"""


@pytest.mark.parametrize("cache", [_CACHE, _SDK_CACHE])
@pytest.mark.parametrize("kind", ["tool_request", "tool_execution"])
def test_a_wrapper_unloaded_during_the_call_does_not_handle_it(load, cache, kind):
    manager = load(unloader=f"""
def register(ctx):
    ctx.register_middleware({kind!r}, lambda **kw: action(**kw))
action = None
""", wrapper=cache)

    def unload(next_call=None, **_kw):
        assert manager.unload("wrapper")
        return next_call() if next_call else None

    _module(manager, "unloader").action = unload
    assert _agent(text="live") == {"text": "live"}


def test_a_wrapper_reloaded_during_the_request_still_applies(load):
    manager = load(unloader="""
def register(ctx):
    ctx.register_middleware("tool_request", lambda **kw: action())
action = None
""", legacy=_LEGACY_REWRITE)
    _module(manager, "unloader").action = lambda: plugins.discover_plugins(force=True)
    assert _agent(text="original") == {"text": "rewritten"}


def test_a_legacy_wrapper_reloaded_as_an_sdk_one_during_the_request_applies(load):
    manager = load(reloader="""
def register(ctx):
    ctx.register_middleware("tool_request", lambda **kw: action())
def action(): pass
""", wrapper=_CACHE)

    def reload():
        Path(_module(manager, "wrapper").__file__).write_text(
            _SDK_CACHE.replace("old cache", "new SDK"), encoding="utf-8")
        plugins.discover_plugins(force=True)

    _module(manager, "reloader").action = reload
    assert [_agent(text="actual"), _agent(text="actual")] == ["new SDK", "new SDK"]


def test_arguments_are_not_coerced_for_a_policy_unloaded_by_a_legacy_hook(load):
    manager = load(legacy="""
def register(ctx):
    def edit(args):
        args["n"] = "7"
        action()
    ctx.register_hook("pre_tool_call", edit)
    ctx.register_middleware("tool_execution", lambda args, next_call: next_call(
        {"n": 8} if args["n"] == "7" else args))
action = None
""", policy=_IDLE_POLICY)

    def unload():
        manager.unload("policy")

    _module(manager, "legacy").action = unload
    assert [_direct(n=1), _direct(n=1)] == [{"n": 8}, {"n": 8}]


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


@pytest.mark.parametrize("run_async", [True, False])
def test_a_hook_unloaded_during_dispatch_does_not_drop_the_message(load, run_async):
    manager = load(first="""
def register(ctx):
    async def pause(**kw): return await action()
    ctx.register_hook("pre_gateway_dispatch", pause)
action = None
""", second="""
def register(ctx):
    ctx.register_hook("pre_gateway_dispatch", lambda **kw: {"action": "skip"})
""")

    async def idle():
        await asyncio.sleep(0)

    async def unload():
        await asyncio.sleep(0)
        assert manager.unload("second")

    def dispatch():
        if run_async:
            return asyncio.run(manager.ainvoke_hook("pre_gateway_dispatch", event=None))
        return manager.invoke_hook("pre_gateway_dispatch", event=None)

    first = _module(manager, "first")
    first.action = idle
    assert dispatch() == [{"action": "skip"}]
    first.action = unload
    assert dispatch() == []
