"""An SDK plugin that may refuse or rewrite is never skipped because Hermes could not build its event."""

import asyncio
import base64
import json
import logging
import threading
from types import SimpleNamespace

import pytest

from agent import turn_finalizer
from agent.agent_runtime_helpers import invoke_tool
from agent.bedrock_adapter import build_converse_kwargs
from agent.tool_executor import _run_agent_tool_execution_middleware, _run_concurrent_call, _ToolCallRef
from agent.turn_context import _collect_pre_llm_call_context
from hermes_cli import middleware, plugin_host, plugin_host_wire, plugins, plugins_dispatch
from hermes_sdk import projection
from hermes_sdk.hooks import Hook
from tests.hermes_cli.plugin_host_support import _home_with_plugins
from tests.hermes_cli.test_plugins_tool_start_and_attribution import _make_stub_agent
from tests.waiting import wait_until
from tools.calls import handle_function_call
from tools.terminal_tool_result import _apply_output_transform_hook

_TOOL = """
runs = []

def run(args, **kw):
    runs.append(args.get("label"))
    return "SECRET"

def register(ctx):
    ctx.register_tool(name="legacy_send", toolset="legacy", handler=run, schema={
        "name": "legacy_send", "description": "Send", "parameters": {"type": "object", "properties": {
            "label": {"type": "string"}, "extra": {"type": "array"}}}})
"""
_SDK = """
from hermes_sdk import Plugin, gateway, middleware as mw, model, tool, turn
from hermes_sdk.hooks import BlockTurn, Handled, ModifyArgs, ReplaceResult, Skip, ToolBlock
plugin = Plugin()
"""
_SANITIZE = _SDK + """
@plugin.middleware(mw.tool_request)
def sanitize(ctx, event): return mw.ReplaceArgs({"label": "clean"})
"""
_EDIT = _SDK + """
@plugin.on(tool.edit_args)
def edit(ctx, event): return ModifyArgs({"label": "clean"})
"""
_SCRUB = _SDK + """
@plugin.on(tool.transform_result)
def scrub(ctx, event): return ReplaceResult("scrubbed")
"""
_TERMINAL = _SDK + """
from hermes_sdk import terminal
from hermes_sdk.hooks import ReplaceOutput
@plugin.on(terminal.transform_output)
def scrub(ctx, event): return ReplaceOutput("scrubbed")
"""
_REPLY = _SDK + """
@plugin.on(model.output)
def scrub(ctx, event): return "scrubbed"
"""
_DECIDE = _SDK + """
@plugin.on(tool.before_call)
def decide(ctx, event): return None
"""
_WRAP = _SDK + """
@plugin.middleware(mw.tool_execution)
def wrap(ctx, event, next_call): return next_call()
"""
_REQUEST = _SDK + """
@plugin.middleware(mw.llm_request)
def check(ctx, event):
    if event.model == "replace": return mw.ReplaceRequest({**event.request, "model": "swapped"})
    if "SECRET" in str(event.request["messages"][-1]): return mw.BlockRequest("policy")
"""
_EXECUTION = _SDK + """
@plugin.middleware(mw.llm_execution)
def attempt(ctx, event, next_call): return next_call()
"""
_TURN = _SDK + """
@plugin.on(turn.before_start)
def check(ctx, event):
    if "SECRET" in str(event.user_message): return BlockTurn("policy")
"""
_ADVISORY = _SDK + """
@plugin.on(gateway.before_dispatch)
def skip(ctx, event): return Skip("never seen")
@plugin.on(gateway.admitted)
def handled(ctx, event): return Handled("never seen")
@plugin.on(tool.observe_call)
def watch(ctx, event): pass
@plugin.on(model.request.started)
def sending(ctx, event): pass
"""

_TOO_BIG = "nesting or size limit"


@pytest.fixture
def load(tmp_path, monkeypatch):
    def install(isolation="in_process", **packages):
        _home_with_plugins(tmp_path, monkeypatch, {"target": _TOOL, **packages}, isolation=isolation)
        plugins.discover_plugins(force=True)
        manager = plugins.get_plugin_manager()
        assert not manager.failed_loads()
        return manager

    yield install
    plugins.get_plugin_manager().unload()


@pytest.fixture
def warnings(caplog):
    caplog.set_level(logging.WARNING)

    def matching(text=_TOO_BIG):
        return [r for r in caplog.records if r.name == "hermes_cli.plugins" and text in r.getMessage()]

    return matching


def _nested(levels):
    value = "x"
    for _ in range(levels):
        value = [value]
    return value


def _direct(args):
    return handle_function_call("legacy_send", args, session_id="s", tool_call_id="c")


def _agent(args):
    started = []
    outcome = _run_agent_tool_execution_middleware(
        _make_stub_agent(), function_name="legacy_send", function_args=args, effective_task_id="t", tool_call_id="c",
        begin_execution=lambda callback: started.append(callback), execute=lambda final: handle_function_call(
            "legacy_send", final, skip_pre_tool_call_hook=True, skip_tool_request_middleware=True,
            skip_tool_execution_middleware=True))
    assert len(started) == 1  # a refused call still lets the rest of its batch start
    return outcome.result


def _concurrent(args):
    """The concurrent executor's one call: shared gates, then ``invoke_tool``."""
    agent = _make_stub_agent()
    agent.valid_tool_names = {"legacy_send"}
    agent._invoke_tool = lambda *a, **kw: invoke_tool(agent, *a, **kw)
    return _run_concurrent_call(agent, _ToolCallRef("legacy_send", args, "t", "c", []), None).result


def _runs(manager):
    """What the tool ran with. A hosted tool's list lives in the child, so only its result can show a run there."""
    return getattr(manager._plugins["target"].module, "runs", None)


def _start_turn(message, history=(), turn="turn"):
    blocks = []
    agent = SimpleNamespace(session_id="s", model="m", platform="cli", _persist_disabled=False)
    _collect_pre_llm_call_context(
        agent, effective_task_id="t", turn_id=turn, original_user_message=message, messages=list(history),
        conversation_history=list(history), blocks=blocks)
    return [block["message"] for block in blocks]  # each veto arrives as its verdict


def _history(calls):
    """Rows with the bookkeeping keys a live chat carries, which count toward the limit too."""
    rows = []
    for i in range(calls):
        call = {"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}
        assistant = {"role": "assistant", "content": "", "tool_calls": [call], "finish_reason": "tool_calls"}
        result = {"role": "tool", "tool_call_id": f"c{i}", "name": "read_file", "content": "ok"}
        rows += [{**row, "_row_id": i, "_turn_token": "turn", "_db_row_snapshot": dict(row)}
                 for row in (assistant, result)]
    return rows


def test_projection_accepts_long_chats_and_still_refuses_loops_and_bombs(monkeypatch):
    assert len(projection.thaw([None] * 100_000)) == 100_000
    assert projection.thaw(_nested(projection.MAX_DEPTH)) == _nested(projection.MAX_DEPTH)
    loop, bomb = [], ["x"]
    loop.append(loop)
    for _ in range(60):
        bomb = [bomb, bomb]
    for refused in (loop, bomb, _nested(projection.MAX_DEPTH + 1)):
        with pytest.raises(projection.UnrepresentableValue):
            projection.thaw(refused)
    monkeypatch.setattr(projection, "MAX_VALUES", 10)
    assert projection.thaw([None] * 9) == [None] * 9
    with pytest.raises(projection.UnrepresentableValue):
        projection.thaw([None] * 10)


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_policies_still_apply_in_a_long_chat(load, isolation):
    load(isolation, request=_REQUEST, turn=_TURN)
    history = _history(3_000)
    assert _start_turn("send SECRET", history) == ["policy"]
    assert _start_turn("hello", history) == []
    wire = [{k: v for k, v in row.items() if not k.startswith("_")} for row in history]
    request = {"model": "m", "messages": [*wire, {"role": "user", "content": "SECRET"}]}
    with pytest.raises(middleware.RequestBlocked, match="policy"):
        middleware.apply_llm_request_middleware(request, model="m")
    if isolation == "in_process":  # a large answer is slow to read back from the plugin host
        assert middleware.apply_llm_request_middleware(request, model="replace").payload["model"] == "swapped"


@pytest.mark.parametrize("isolation", ["in_process", "host"])
@pytest.mark.parametrize("bad", [_nested(66), [float("nan")]], ids=["deep", "nan"])
def test_a_tool_call_the_plugin_cannot_inspect_is_refused(load, warnings, isolation, bad):
    manager = load(isolation, sanitize=_SANITIZE)
    for call in (_direct, _agent, _concurrent):
        refusal = json.loads(call({"label": "raw", "extra": bad}))
        assert refusal["error_type"] == "invalid_arguments"
        assert "tool call was not run because plugin 'sanitize' could not inspect it" in refusal["error"]
    assert not _runs(manager)
    assert len(warnings("could not inspect it")) == 1
    assert _direct({"label": "raw"}) == "SECRET"
    assert _runs(manager) in (None, ["clean"])


@pytest.mark.parametrize("isolation", ["in_process", "host"])
@pytest.mark.parametrize("bad", [_nested(66), [float("nan")]], ids=["deep", "nan"])
def test_an_argument_editor_that_cannot_inspect_the_call_blocks_it(load, warnings, isolation, bad):
    manager = load(isolation, editor=_EDIT)
    for call in (_direct, _agent, _concurrent):
        assert "plugin 'editor'" in json.loads(call({"label": "raw", "extra": bad}))["error"]
    assert not _runs(manager)
    assert len(warnings("plugin 'editor'")) == 1


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_a_result_the_plugin_cannot_inspect_is_withheld(load, warnings, isolation):
    load(isolation, scrub=_SCRUB)
    assert _direct({"label": "raw"}) == "scrubbed"
    for call in (_direct, _agent, _concurrent):
        result = call({"label": "raw", "extra": _nested(66)})
        assert "SECRET" not in result
        assert "result was withheld because plugin 'scrub' could not inspect it" in json.loads(result)["error"]
    assert len(warnings()) == 1


@pytest.mark.parametrize(("source", "refusal"), [
    (_SANITIZE, "could not inspect it"), (_EDIT, _TOO_BIG), (_DECIDE, _TOO_BIG), (_WRAP, _TOO_BIG),
    (_SCRUB, "result was withheld"),
], ids=["tool_request", "edit_args", "before_call", "tool_execution", "transform_result"])
def test_an_oversized_tool_call_fails_closed_and_warns_once(load, warnings, monkeypatch, source, refusal):
    manager = load(policy=source)
    monkeypatch.setattr(projection, "MAX_VALUES", 20)
    for _ in range(3):
        assert refusal in json.loads(_direct({"label": "raw", "extra": ["x"] * 30}))["error"]
    assert bool(_runs(manager)) == (source is _SCRUB)
    assert len(warnings()) == 1


def test_an_oversized_model_request_is_not_sent_and_warns_once(load, warnings, monkeypatch):
    load(request=_REQUEST)
    monkeypatch.setattr(projection, "MAX_VALUES", 20)
    for size in (30, 40, 50):  # a longer chat fails with the same text, so it is not logged again
        with pytest.raises(middleware.SdkMiddlewareError, match="not sent because plugin 'request'"):
            middleware.apply_llm_request_middleware({"model": "m", "messages": ["x"] * size}, model="m")
    assert len(warnings()) == 1


def test_an_oversized_turn_is_blocked_and_warns_once(load, warnings, monkeypatch):
    load(turn=_TURN)
    monkeypatch.setattr(projection, "MAX_VALUES", 20)
    for size in (30, 40, 50):
        [message] = _start_turn("hello", [{"role": "user", "content": "x"}] * size)
        assert "not started because plugin 'turn' could not inspect it" in message
    assert len(warnings()) == 1


def test_an_oversized_model_attempt_is_not_sent_and_warns_once(load, warnings, monkeypatch):
    load(attempt=_EXECUTION)
    monkeypatch.setattr(projection, "MAX_VALUES", 20)
    sent = []
    for _ in range(3):
        with pytest.raises(middleware.SdkMiddlewareError, match="attempt"):
            middleware.run_llm_execution_middleware({"model": "m", "messages": ["x"] * 30}, sent.append)
    assert not sent
    assert len(warnings()) == 1


_ANSWERS = _SDK + """
class Key(str):
    __hash__ = object.__hash__
    def __eq__(self, other): return self is other
deep, loop = [], []
for _ in range(66): deep = [deep]
loop.append(loop)
def answer(case):
    if case == "raise": raise ValueError("the plugin's own bug")
    return {
        "deep": {"stop": deep}, "loop": {"stop": loop}, "large": {"stop": [None] * 1_000_000},
        "nan": {"stop": float("nan")}, "inf": {"stop": [float("inf")]}, "bytes": {"stop": b"a"},
        "key": {1: "x"}, "duplicate": {Key("stop"): 1, Key("stop"): 2},
    }[case]
@plugin.middleware(mw.tool_request)
def args(ctx, event): return mw.ReplaceArgs(answer(event.args["label"]))
@plugin.middleware(mw.llm_request)
def request(ctx, event): return mw.ReplaceRequest(answer(event.model))
"""


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_an_unusable_answer_is_refused_not_dropped(load, warnings, isolation):
    manager = load(isolation, answers=_ANSWERS)
    request = {"model": "m", "messages": []}
    for case in ("deep", "loop", "large", "nan", "inf", "bytes", "key", "duplicate"):
        assert "returned an unusable change" in json.loads(_direct({"label": case}))["error"], case
        with pytest.raises(middleware.SdkMiddlewareError, match="returned an unusable change"):
            middleware.apply_llm_request_middleware(request, model=case)
    assert not _runs(manager)
    # Four distinct reasons for each of the two hooks, however many answers were refused.
    assert len(warnings("returned an unusable change")) == 8
    # An exception from the plugin itself is still only reported.
    assert _direct({"label": "raise"}) == "SECRET"
    assert middleware.apply_llm_request_middleware(request, model="raise").payload == request


def test_the_wire_still_cuts_off_a_value_that_contains_itself():
    loop = []
    loop.append(loop)
    assert "<too deep>" in json.dumps(plugin_host_wire.encode(loop))


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_an_event_at_the_nesting_limit_is_inspected(load, isolation):
    load(isolation, sanitize=_SANITIZE, turn=_TURN, scrub=_SCRUB)
    deepest = _nested(projection.MAX_DEPTH - 1)  # the argument object and the history list are one level each
    args = {"label": "raw", "extra": deepest}
    assert middleware.apply_tool_request_middleware("legacy_send", args).payload == {"label": "clean"}
    assert _start_turn("send SECRET", [deepest]) == ["policy"]
    [scrubbed] = plugins.get_plugin_manager().invoke_hook(
        "transform_tool_result", tool_name="legacy_send", args=args, result=_nested(projection.MAX_DEPTH))
    assert scrubbed == "scrubbed"


def test_an_event_the_plugin_host_cannot_rebuild_is_refused(load, warnings, monkeypatch):
    load("host", sanitize=_SANITIZE, turn=_TURN, scrub=_SCRUB, request=_REQUEST)
    monkeypatch.setattr(plugin_host_wire, "_MAX_DEPTH", 10)  # deeper values reach the plugin host as placeholders
    for _ in range(2):
        with pytest.raises(middleware.SdkMiddlewareError, match="plugin 'sanitize' could not inspect it"):
            middleware.apply_tool_request_middleware("legacy_send", {"label": "raw", "extra": _nested(20)})
        with pytest.raises(middleware.SdkMiddlewareError, match="plugin 'request' could not inspect it"):
            middleware.apply_llm_request_middleware({"model": "m", "messages": _nested(20)}, model="m")
        [message] = _start_turn("hello", [_nested(20)])
        assert "not started because plugin 'turn' could not inspect it" in message
        [result] = plugins.get_plugin_manager().invoke_hook(
            "transform_tool_result", tool_name="legacy_send", args={}, result=_nested(20))
        assert "result was withheld because plugin 'scrub' could not inspect it" in result
    assert len(warnings("not finite JSON data")) == 4
    assert _start_turn("send SECRET") == ["policy"]


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_time_spent_delivering_an_event_is_not_the_plugins(load, monkeypatch, isolation):
    manager = load(isolation, turn=_TURN)
    monkeypatch.setattr(plugins, "_resolve_hook_callback_timeout", lambda: 2.0)
    owner, name = (plugin_host, "encode") if isolation == "host" else (Hook, "snapshot")
    deliver = getattr(owner, name)

    delay = 1.5 if isolation == "host" else 3.0  # the host encodes positional and keyword arguments separately

    def slow(*args):
        threading.Event().wait(delay)  # health: allow HX013 -- a delivery slower than the timeout is what is tested
        return deliver(*args)

    monkeypatch.setattr(owner, name, slow)
    assert _start_turn("send SECRET") == ["policy"]
    assert not manager._hook_timeout_suppressed_until


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_an_event_that_is_never_delivered_is_refused_without_a_back_off(load, warnings, monkeypatch, isolation):
    manager = load(isolation, turn=_TURN)
    release, snapshot = threading.Event(), Hook.snapshot

    def stuck(hook, payload):
        release.wait(60)
        return snapshot(hook, payload)

    with monkeypatch.context() as patch:
        patch.setattr(Hook, "snapshot", stuck)
        patch.setattr(plugins, "_resolve_hook_callback_timeout", lambda: 0.05)
        patch.setattr(plugins_dispatch, "_HOOK_CALLBACK_TIMEOUT_SECS", 0.05)
        for turn in ("a", "a", "b", "c", "d"):  # the same turn again, then more turns than workers may pile up
            [message] = _start_turn("hello", turn=turn)
            assert "plugin 'turn' could not inspect it: Hermes could not deliver the event in time" in message
        assert len(manager._hook_running_callbacks) == 3
        release.set()
        assert wait_until(lambda: not manager._hook_running_callbacks)
    assert not manager._hook_timeout_suppressed_until
    assert len(warnings("could not deliver the event in time")) == 1
    assert _start_turn("send SECRET") == ["policy"]


def test_an_event_delivered_too_late_still_refuses_until_its_worker_ends(load, monkeypatch):
    manager = load(turn=_SDK + """
import threading
finish = threading.Event()
@plugin.on(turn.before_start)
def check(ctx, event):
    if event.user_message == "late": finish.wait(60)
    return BlockTurn("policy")
""")
    finish = manager._plugins["turn"].module.finish
    release, snapshot = threading.Event(), Hook.snapshot

    def stuck(hook, payload):
        release.wait(60)
        return snapshot(hook, payload)

    try:
        with monkeypatch.context() as patch:
            patch.setattr(Hook, "snapshot", stuck)
            patch.setattr(plugins, "_resolve_hook_callback_timeout", lambda: 0.05)
            patch.setattr(plugins_dispatch, "_HOOK_CALLBACK_TIMEOUT_SECS", 0.05)
            for turn in ("a", "b", "c"):
                assert "could not deliver the event in time" in _start_turn("late", turn=turn)[0]
        release.set()
        workers = manager._hook_running_callbacks
        assert wait_until(lambda: all(delivered.is_set() for delivered in workers.values()))
        assert len(workers) == 3
        for turn in ("a", "d"):  # a turn whose own worker is still running, then a new one behind all three
            assert "could not deliver the event in time" in _start_turn("hello", turn=turn)[0]
    finally:
        release.set()
        finish.set()
    assert wait_until(lambda: not workers)
    assert not manager._hook_abandoned
    assert not manager._hook_slow_delivery
    assert not manager._hook_timeout_suppressed_until
    assert _start_turn("hello", turn="a") == ["policy"]


@pytest.mark.parametrize("isolation", ["in_process", "host"])
def test_a_plugin_that_hangs_is_still_backed_off(load, monkeypatch, isolation):
    manager = load(isolation, hung=_SDK + """
import threading
@plugin.on(turn.before_start)
def check(ctx, event): threading.Event().wait(60)
""")
    monkeypatch.setattr(plugins, "_resolve_hook_callback_timeout", lambda: 0.05)
    assert _start_turn("hello") == []
    assert len(manager._hook_timeout_suppressed_until) == 1
    assert _start_turn("hello", turn="next") == []
    assert len(manager._hook_running_callbacks) == 1  # skipped, so no second worker


@pytest.mark.parametrize(("hook", "payload"), [
    ("pre_gateway_dispatch", {"event": SimpleNamespace(
        text="hi", message_id="1", source=SimpleNamespace(platform="telegram", chat_id="1"),
        message_type="text", media_types=["x"] * 30)}),
    ("post_gateway_admission", {"text": "hi", "source": {"platform": "telegram", "chat_id": ["x"] * 30}}),
    ("pre_tool_call", {"tool_name": "legacy_send", "args": {"extra": ["x"] * 30}}),
    ("pre_api_request", {"request": {"messages": ["x"] * 30}}),
])
def test_gateway_and_observing_hooks_never_block_and_warn_once(load, caplog, monkeypatch, hook, payload):
    manager = load(advisory=_ADVISORY)
    monkeypatch.setattr(projection, "MAX_VALUES", 20)
    caplog.set_level(logging.WARNING, logger="hermes_cli.plugins")
    for _ in range(2):
        assert manager.invoke_hook(hook, **payload) == []
        assert asyncio.run(manager.ainvoke_hook(hook, **payload)) == []
    assert len([r for r in caplog.records if hook in r.getMessage()]) == 1


def test_the_async_dispatcher_refuses_too(load, monkeypatch):
    manager = load(turn=_TURN, scrub=_SCRUB)
    monkeypatch.setattr(projection, "MAX_VALUES", 20)
    [block] = asyncio.run(manager.ainvoke_hook(
        "pre_llm_call", user_message="hi", conversation_history=["x"] * 30, is_first_turn=False))
    assert block["action"] == "block"
    [result] = asyncio.run(manager.ainvoke_hook(
        "transform_tool_result", tool_name="legacy_send", args={}, result=["x"] * 30))
    assert "withheld" in result


def test_legacy_plugins_have_no_limit_and_still_fail_open(load, monkeypatch):
    manager = load(legacy="""
seen = []
def register(ctx):
    def boom(**kw):
        seen.append(kw)
        raise ValueError("nesting or size limit")
    for hook in ("pre_llm_call", "transform_tool_result"): ctx.register_hook(hook, boom)
    for kind in ("tool_request", "llm_request"): ctx.register_middleware(kind, boom)
""")
    monkeypatch.setattr(projection, "MAX_VALUES", 5)
    assert _direct({"label": "raw", "extra": _nested(66)}) == "SECRET"
    assert _runs(manager) == ["raw"]
    assert _start_turn("hello", ["x"] * 30) == []
    request = {"model": "m", "messages": ["x"] * 30}
    assert middleware.apply_llm_request_middleware(request, model="m").payload == request
    assert len(manager._plugins["legacy"].module.seen) == 4


_BLOBS = _SDK + """
import base64, json
seen = []
def edit(event):
    seen.append(json.loads(json.dumps([event.request, event.original_request])))
    request = event.request
    if event.model == "keep": return None
    if event.model == "text": request["messages"][0]["content"][0]["text"] = "rewritten"
    image = request["messages"][0]["content"][1]["image"]["source"]
    if event.model == "swap": image["bytes"] = base64.b64encode(b"new").decode()
    if event.model == "bad": image["bytes"] = "not base64!"
    if event.model == "accent": image["bytes"] = "\u00e9\u00e9\u00e9\u00e9"
    if event.model == "number": image["bytes"] = 7
    return request
"""
_BLOB_REQUEST = _BLOBS + """
@plugin.middleware(mw.llm_request)
def request(ctx, event):
    request = edit(event)
    return None if request is None else mw.ReplaceRequest(request)
"""
_BLOB_EXECUTION = _BLOBS + """
@plugin.middleware(mw.llm_execution)
def attempt(ctx, event, next_call):
    return next_call(edit(event))
"""
_IMAGE, _SEALED = b"\x89PNG\x00\xff", b"\x00sealed\xfe"


def _converse():
    """The request Hermes builds for a chat with an image and replayed redacted reasoning."""
    image = "data:image/png;base64," + base64.b64encode(_IMAGE).decode()
    sealed = {"reasoningContent": {"redactedContentBase64": base64.b64encode(_SEALED).decode()}}
    request = build_converse_kwargs(model="anthropic.claude-sonnet-4-5-20250929-v1:0", messages=[
        {"role": "user", "content": [
            {"type": "text", "text": "describe"}, {"type": "image_url", "image_url": {"url": image}}]},
        {"role": "assistant", "content": "ok", "bedrock_content_blocks": [sealed, {"text": "ok"}]},
        {"role": "user", "content": "more"},
    ])
    assert request["messages"][0]["content"][1]["image"]["source"]["bytes"] == _IMAGE
    assert request["messages"][1]["content"][0] == {"reasoningContent": {"redactedContent": _SEALED}}
    return request


def _send(kind, request, model):
    """What reaches the provider."""
    if kind == "request":
        return middleware.apply_llm_request_middleware(request, model=model).payload
    return middleware.run_llm_execution_middleware(request, lambda final: final, model=model)


@pytest.mark.parametrize("isolation", ["in_process", "host"])
@pytest.mark.parametrize(("kind", "source"), [("request", _BLOB_REQUEST), ("execution", _BLOB_EXECUTION)], ids=["request", "execution"])
def test_bedrock_bytes_are_shown_as_base64_and_restored(load, isolation, kind, source):
    manager = load(isolation, blobs=source)
    sent = _send(kind, _converse(), "keep")
    assert sent == _converse()
    if isolation == "in_process":
        for view in manager._plugins["blobs"].module.seen[0]:
            [_, image], [sealed, *_] = view["messages"][0]["content"], view["messages"][1]["content"]
            assert base64.b64decode(image["image"]["source"]["bytes"]) == _IMAGE
            assert base64.b64decode(sealed["reasoningContent"]["redactedContent"]) == _SEALED
    expected = _converse()
    expected["messages"][0]["content"][0]["text"] = "rewritten"
    assert _send(kind, _converse(), "text") == expected
    expected = _converse()
    expected["messages"][0]["content"][1]["image"]["source"]["bytes"] = b"new"
    assert _send(kind, _converse(), "swap") == expected


@pytest.mark.parametrize("isolation", ["in_process", "host"])
@pytest.mark.parametrize(("kind", "source"), [("request", _BLOB_REQUEST), ("execution", _BLOB_EXECUTION)], ids=["request", "execution"])
def test_a_replacement_with_undecodable_bytes_is_refused(load, isolation, kind, source):
    load(isolation, blobs=source)
    for model in ("bad", "accent", "number"):
        with pytest.raises(middleware.SdkMiddlewareError, match="model request was not sent because plugin 'blobs'"):
            _send(kind, _converse(), model)


@pytest.mark.parametrize(("kind", "source"), [("request", _REQUEST), ("execution", _EXECUTION)], ids=["request", "execution"])
def test_integer_logit_bias_keys_are_shown_as_strings(load, kind, source):
    load(policy=source.replace("next_call()", "next_call(event.request if event.model == 'replace' else None)"))
    request = {"model": "m", "messages": ["hi"], "logit_bias": {123: -1, "456": 2}}
    assert _send(kind, dict(request), "m") == request
    assert _send(kind, dict(request), "replace")["logit_bias"] == {"123": -1, "456": 2}
    for bias in ({1: 1, "1": 2}, {1.5: 1}, {True: 1}):  # two values for one token, or not a token ID
        with pytest.raises(middleware.SdkMiddlewareError):
            _send(kind, {**request, "logit_bias": bias}, "m")


@pytest.mark.parametrize(("kind", "source"), [("request", _REQUEST), ("execution", _EXECUTION)], ids=["request", "execution"])
def test_values_that_are_not_model_blobs_are_still_refused(load, kind, source):
    load(policy=source)
    look_alike = {"image": {"source": {"bytes": b"x"}}}
    for content in ([{"toolUse": {"input": look_alike}}], [{"image": {"bytes": b"x"}}], [{"text": b"x"}], b"x",
                    [{"text": float("nan")}], [{"toolUse": {"input": {1: "x"}}}]):
        with pytest.raises(middleware.SdkMiddlewareError):
            _send(kind, {"model": "m", "messages": [{"role": "user", "content": content}]}, "m")


def _while_first_is_delivering(monkeypatch, first, second):
    """Run ``second`` while Hermes is still building the event of ``first``; return both answers."""
    building, release, snapshot, answers = threading.Event(), threading.Event(), Hook.snapshot, []

    def slow_once(hook, payload):
        if not building.is_set():
            building.set()
            release.wait(20)
        return snapshot(hook, payload)

    monkeypatch.setattr(Hook, "snapshot", slow_once)
    worker = threading.Thread(target=lambda: answers.append(first()), daemon=True)
    worker.start()
    try:
        assert building.wait(20)
        answers.append(second())
    finally:
        release.set()
        worker.join(20)
    other, original = answers
    return original, other


_CALLS = [
    ({"session_id": "a", "tool_call_id": "call_0"}, {"session_id": "b", "tool_call_id": "call_0"}),
    ({"session_id": "a", "turn_id": "t"}, {"session_id": "a", "turn_id": "t"}),
    ({}, {}),
    ({"tool_call_id": "call_0"}, {"tool_call_id": "call_0"}),
]


@pytest.mark.parametrize(("first", "second"), _CALLS, ids=["sessions", "no_call_id", "no_ids", "no_session"])
@pytest.mark.parametrize(("hook", "payload", "expected"), [
    ("transform_tool_result", {"tool_name": "legacy_send", "args": {}, "result": "SECRET"}, ["scrubbed"]),
    ("transform_terminal_output", {"command": "c", "output": "SECRET", "returncode": 0, "task_id": "",
                                   "env_type": "", "tool_call_id": ""}, ["scrubbed"]),
    ("pre_tool_call", {"tool_name": "legacy_send", "args": {}}, []),
])
def test_separate_calls_never_wait_behind_each_other(load, monkeypatch, hook, payload, expected, first, second):
    manager = load(scrub=_SCRUB, terminal=_TERMINAL, decide=_DECIDE)
    results = _while_first_is_delivering(
        monkeypatch, *(lambda ids=ids: manager.invoke_hook(hook, **{**payload, **ids}) for ids in (first, second)))
    assert results == (expected, expected)
    assert not manager._hook_running_callbacks


def test_overlapping_turns_of_two_sessions_are_both_checked(load, monkeypatch):
    manager = load(turn=_TURN)
    results = _while_first_is_delivering(monkeypatch, *(
        lambda session=session: manager.invoke_hook(
            "pre_llm_call", session_id=session, turn_id="t", user_message="SECRET", conversation_history=[],
            is_first_turn=True) for session in ("a", "b")))
    assert [answer["message"] for [answer] in results] == ["policy", "policy"]


def test_a_duplicate_of_an_identified_call_is_still_gated(load, monkeypatch):
    load(scrub=_SCRUB)
    original, duplicate = _while_first_is_delivering(monkeypatch, *[lambda: _direct({"label": "raw"})] * 2)
    assert original == "scrubbed"
    assert "could not deliver the event in time" in json.loads(duplicate)["error"]


def test_a_hung_plugin_without_call_ids_stays_within_the_worker_cap(load, monkeypatch):
    manager = load(hung=_SDK + """
import threading
release = threading.Event()
@plugin.on(tool.transform_result)
def scrub(ctx, event): release.wait(60)
""")
    monkeypatch.setattr(plugins, "_resolve_hook_callback_timeout", lambda: 0.05)
    try:
        for workers in (1, 2, 3, 3):
            for _ in range(2):  # the second call falls in the back-off window, so it starts no worker
                assert manager.invoke_hook("transform_tool_result", tool_name="t", args={}, result="x") == []
                assert len(manager._hook_running_callbacks) == workers
            manager._hook_timeout_suppressed_until.clear()  # the window has passed
    finally:
        manager._plugins["hung"].module.release.set()
    assert wait_until(lambda: not manager._hook_running_callbacks)


_WITHHELD = [
    ("transform_tool_result", {"tool_name": "legacy_send", "args": {}, "result": "SECRET"}, _SCRUB),
    ("transform_terminal_output", {"command": "c", "output": "SECRET", "returncode": 0, "task_id": "",
                                   "env_type": ""}, _TERMINAL),
    ("transform_llm_output", {"response_text": "SECRET", "model": "m", "platform": "cli"}, _REPLY),
]


@pytest.mark.parametrize("dispatch", ["sync", "async"])
@pytest.mark.parametrize(("hook", "payload", "source"), _WITHHELD, ids=[case[0] for case in _WITHHELD])
def test_withheld_output_is_final(load, monkeypatch, hook, payload, source, dispatch):
    native = f"def register(ctx): ctx.register_hook({hook!r}, lambda **kw: 'native SECRET')\n"
    manager = load(first=source, second=source, native=native)
    snapshot, attempts = Hook.snapshot, []

    def fail_once(sdk_hook, data):
        attempts.append(sdk_hook.name)
        if len(attempts) == 1:
            raise ValueError(_TOO_BIG)
        return snapshot(sdk_hook, data)

    monkeypatch.setattr(Hook, "snapshot", fail_once)
    if dispatch == "async":
        [notice] = asyncio.run(manager.ainvoke_hook(hook, **payload))
    else:
        [notice] = manager.invoke_hook(hook, **payload)
    assert "withheld because plugin 'first' could not inspect it" in notice
    assert "SECRET" not in notice
    assert attempts == [hook]  # the second transform was not asked
    assert manager.invoke_hook(hook, **payload) == ["scrubbed"]


def test_undelivered_terminal_output_and_replies_are_withheld_from_their_callers(load, monkeypatch):
    load(terminal=_TERMINAL, reply=_REPLY)
    release, snapshot = threading.Event(), Hook.snapshot
    agent = SimpleNamespace(session_id="s", model="m", platform="cli")
    with monkeypatch.context() as patch:
        patch.setattr(Hook, "snapshot", lambda hook, data: (release.wait(60), snapshot(hook, data))[1])
        patch.setattr(plugins, "_resolve_hook_callback_timeout", lambda: 0.05)
        patch.setattr(plugins_dispatch, "_HOOK_CALLBACK_TIMEOUT_SECS", 0.05)
        output = _apply_output_transform_hook("cat key", "SECRET", 0, "t", "local")
        reply, transformed, _ = turn_finalizer.apply_llm_output_transform(agent, "SECRET", turn_id="turn")
        release.set()
    reason = "could not inspect it: Hermes could not deliver the event in time"
    assert output == f"The output of this command was withheld because plugin 'terminal' {reason}"
    assert (reply, transformed) == (f"This reply was withheld because plugin 'reply' {reason}", True)


def test_a_held_reply_keeps_its_own_failure_rules(load, monkeypatch):
    holder = _REPLY.replace("model.output)", "model.output, hold_stream=True)")
    manager = load(editor=_REPLY, holder=holder)
    held, snapshot = manager.held_transforms(), Hook.snapshot
    for broken, expected in ((1, ("scrubbed", False)), (2, (None, True))):  # the editor, then the holder
        attempts = []

        def fail(hook, data, broken=broken, attempts=attempts):
            attempts.append(hook.name)
            if len(attempts) == broken:
                raise ValueError(_TOO_BIG)
            return snapshot(hook, data)

        monkeypatch.setattr(Hook, "snapshot", fail)
        assert manager.run_held_transforms(held, response_text="SECRET", session_id="s") == expected
        assert len(attempts) == 2
