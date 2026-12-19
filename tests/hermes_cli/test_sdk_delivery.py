"""Behavior at the native tool and response boundaries with mixed SDK subscribers."""

import json
from collections.abc import Callable
from types import SimpleNamespace

import pytest

from agent import turn_finalizer
from agent.turn_observer_lifecycle import mark_turn_started, observe_turn_completion
from approval import gate, prompt
from hermes_cli import lifecycle, plugins
from tools.calls import handle_function_call


@pytest.fixture(params=["in_process", "host"])
def install(request, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))

    def load(*packages):
        names = []
        for index, package in enumerate(packages):
            name = f"example-{index}"
            names.append(name)
            folder = tmp_path / "plugins" / name
            folder.mkdir(parents=True)
            (folder / "plugin.yaml").write_text(
                f"name: {name}\nversion: 1.0.0\ndescription: Event delivery\n"
            )
            (folder / "__init__.py").write_text(package)
        (tmp_path / "config.yaml").write_text(
            f"plugins:\n  enabled: {names}\n  isolation: {request.param}\n"
        )
        plugins.discover_plugins(force=True)
        manager = plugins.get_plugin_manager()
        assert not manager.failed_loads()
        return manager

    yield load
    plugins.get_plugin_manager().unload()


def test_optional_edit_preserves_normal_refusals_and_wire_repairs(install: Callable[..., plugins.PluginManager]) -> None:
    manager = install("""
from hermes_sdk import Plugin, tool
from hermes_sdk.hooks import ModifyArgs
plugin = Plugin()

@plugin.tool
def mixed_input(count: int, items: list[str]):
    return [count, items]

@plugin.on(tool.edit_args)
def edit(ctx, event):
    if event.tool_name == "mixed_input" and event.args.get("count") == 99:
        return ModifyArgs({"count": 8})
""")
    assert json.loads(handle_function_call("mixed_input", {"count": "7", "items": '["a","b"]'})) == [7, ["a", "b"]]
    assert json.loads(handle_function_call("mixed_input", {"count": 2, "items": "path"})) == [2, ["path"]]
    assert json.loads(handle_function_call("mixed_input", {"count": 99, "items": ["a"]})) == [8, ["a"]]
    bad = {"items": ["a"]}
    normal = handle_function_call("mixed_input", bad, skip_pre_tool_call_hook=True)
    assert "count" in json.loads(normal)["error"]
    assert handle_function_call("mixed_input", bad) == normal
    for value in (float("nan"), float("inf"), json.loads("[" * 70 + "0" + "]" * 70)):
        assert manager.invoke_hook("pre_tool_call", tool_name="unrelated", args={"x": value}) == []


_VOICE = """
from hermes_sdk import Plugin, ToolCall, model
plugin = Plugin()
pending = {}

@plugin.tool
def queue_clip(ctx: ToolCall, name: str):
    pending[ctx.session_id] = name
    return 'queued'

@plugin.on(model.output, hold_stream=True)
def attach(ctx, event):
    if event.response_text.endswith('fail'):
        raise ValueError('cannot transform')
    clip = pending.pop(event.session_id, None)
    return event.response_text + ' [clip:' + clip + ']' if clip else None
"""
_FORMAT = """
def register(ctx):
    ctx.register_hook('transform_llm_output', lambda response_text: 'Note: ' + response_text)
"""


@pytest.mark.parametrize("voice_first", [True, False])
def test_held_transforms_preserve_edits_and_never_repeat_a_clip(install, voice_first):
    manager = install(*((_VOICE, _FORMAT) if voice_first else (_FORMAT, _VOICE)))
    held = manager.held_transforms()
    assert len(held) == 2
    agent = SimpleNamespace(
        session_id="chat",
        model="offline",
        platform="cli",
        _hold_stream=True,
        _held_transforms=held,
    )
    assert (
        handle_function_call("queue_clip", {"name": "sample"}, session_id="chat")
        == "queued"
    )
    for turn_id, raw, expected in [
        ("first", "Ready", "Note: Ready [clip:sample]"),
        ("next", "Ready", "Note: Ready"),
        ("error", "fail", turn_finalizer.HELD_TRANSFORM_FAILED_REPLY),
    ]:
        final, _, _ = turn_finalizer.apply_llm_output_transform(
            agent, raw, turn_id=turn_id
        )
        assert final == expected
    agent._current_turn_id = "cancelled"
    interrupted = {"final_response": "Interrupted", "error": "Interrupted"}
    turn_finalizer.settle_held_final(agent, interrupted)
    turn_finalizer.settle_held_final(agent, interrupted)
    assert interrupted["error"] == interrupted["final_response"] == "Note: Interrupted"


@pytest.mark.parametrize("voice_first", [True, False])
def test_only_native_holder_keeps_first_rewrite_and_drains_queue(install, voice_first):
    voice = _VOICE.replace("hold_stream=True", "hold_stream=False")
    native = """
def register(ctx):
    def override(response_text):
        if response_text == 'Broken peer':
            raise ValueError('native failure')
        return 'Override: ' + response_text if response_text != 'Next' else None
    ctx.register_hook('transform_llm_output', override, hold_stream=True)
"""
    manager = install(*((voice, native) if voice_first else (native, voice)))
    held = manager.held_transforms()
    handle_function_call("queue_clip", {"name": "once"}, session_id="chat")
    expected = "Ready [clip:once]" if voice_first else "Override: Ready"
    for raw, result in [
        ("Ready", (expected, False)),
        ("Next", (None, False)),
        ("fail", ("Override: fail", False)),
    ]:
        assert (
            manager.run_held_transforms(held, response_text=raw, session_id="chat")
            == result
        )

    handle_function_call("queue_clip", {"name": "saved"}, session_id="chat")
    for expected_reply in [("Broken peer [clip:saved]", False), (None, True)]:
        reply = manager.run_held_transforms(
            held, response_text="Broken peer", session_id="chat"
        )
        assert reply == expected_reply


_POLICY = """
from hermes_sdk import Plugin, tool
from hermes_sdk.hooks import ModifyArgs, RequestApproval, ToolBlock
plugin = Plugin()

@plugin.tool
def deliver_box(label: str, count: int, items: list[str]):
    return [label, count, items]

@plugin.on(tool.before_call)
def decide(ctx, event):
    if event.tool_name != 'deliver_box': return
    try:
        event.args['items'][0] = 'changed'
    except TypeError:
        pass
    else:
        return ToolBlock('mutable')
    return RequestApproval('Send ' + str(event.args['count']))

@plugin.on(tool.edit_args)
def change(ctx, event):
    if event.tool_name == 'deliver_box':
        return ModifyArgs({'count': 'bad' if event.args['label']=='invalid' else event.args['count']+1})

@plugin.on(tool.edit_args)
def change_again(ctx, event):
    if event.tool_name == 'deliver_box':
        return ModifyArgs({'count': event.args['count']*2})

@plugin.on(tool.before_call)
def veto(ctx, event):
    if event.tool_name == 'deliver_box' and event.args['count'] == 8:
        return ToolBlock('too many')
"""
_WRAPPER = """
def register(ctx):
    def wrap(args, next_call):
        if args['label'] == 'late':
            args['items'][0]='substitute'
        return next_call(args)
    ctx.register_middleware('tool_execution',wrap)
"""


def test_decisions_see_validated_final_arguments_and_no_late_changes(
    install, monkeypatch
):
    install(_POLICY, _WRAPPER)
    prompts = []

    def approve(*args, **kwargs):
        prompts.append(str((args, kwargs)))
        return "once"

    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "prompt_dangerous_approval", approve)
    monkeypatch.setattr(prompt, "prompt_dangerous_approval", approve)

    def send(label, count=2):
        return json.loads(
            handle_function_call(
                "deliver_box",
                {"label": label, "count": count, "items": ["a"]},
                session_id="chat",
                tool_call_id=label,
            )
        )

    assert "too many" in send("blocked", 3)["error"]
    denied = plugins.get_plugin_manager().invoke_hook("pre_tool_call", tool_name="unrelated", args={"value": float("nan")})
    assert any(item.get("action") == "block" for item in denied)
    assert "count" in send("invalid")["error"]
    assert not prompts
    assert send("valid") == ["valid", 6, ["a"]]
    assert len(prompts) == 1 and "Send 6" in prompts[0]
    assert "changed after authorization" in send("late")["error"]
    assert len(prompts) == 2


@pytest.mark.parametrize("prefix_first", [True, False])
def test_turn_completion_does_not_close_a_session(install, prefix_first):
    observer = """
from hermes_sdk import Plugin, session, turn, tool
from hermes_sdk.hooks import Notice, ReplaceResult
plugin = Plugin()
log = []

@plugin.on(turn.end)
def record(ctx, event):
    log.append(event.failure_class or event.turn_exit_reason)

@plugin.on(session.close)
def finish(ctx, event):
    return Notice(event.session_id + ':' + ','.join(log))

@plugin.tool
def read_log():
    return ','.join(log)

@plugin.on(tool.transform_result)
def prefix(ctx, event):
    return ReplaceResult('seen:' + event.result)
"""
    suffix = """
from hermes_sdk import Plugin, tool
from hermes_sdk.hooks import ReplaceResult
plugin = Plugin()

@plugin.on(tool.transform_result)
def bracket(ctx, event):
    return ReplaceResult('[' + event.result + ']')
"""
    install(*((observer, suffix) if prefix_first else (suffix, observer)))
    agent = SimpleNamespace()
    for seq, result in enumerate(
        [{"interrupted": True}, {"failed": True, "failure_reason": "rate_limit"}]
    ):
        with observe_turn_completion(agent) as observation:
            mark_turn_started(
                agent, session_id="same", turn_id=str(seq), platform="cli"
            )
            observation.result = result
    text = handle_function_call("read_log", {}, session_id="same")
    assert text == (
        "[seen:interrupted,rate_limit]"
        if prefix_first
        else "seen:[interrupted,rate_limit]"
    )
    closed = lifecycle.finalize_session(session_id="same", platform="cli")
    assert lifecycle.session_end_messages(closed) == ["same:interrupted,rate_limit"]


def test_non_holding_sdk_transform_failure_does_not_withhold_held_reply(install):
    holder = """
from hermes_sdk import Plugin, model
plugin = Plugin()

@plugin.on(model.output, hold_stream=True)
def keep(ctx, event):
    if event.response_text == 'holder-fail':
        raise RuntimeError('holder broke')
    if event.response_text == 'empty':
        return None
    return 'held:' + event.response_text
"""
    observer = """
from hermes_sdk import Plugin, model
plugin = Plugin()

@plugin.on(model.output, hold_stream=False)
def flaky(ctx, event):
    raise RuntimeError('non-holder broke')
"""
    manager = install(holder, observer)
    held = manager.held_transforms()
    assert manager.run_held_transforms(held, response_text="hello", session_id="s") == ("held:hello", False)
    assert manager.run_held_transforms(held, response_text="holder-fail", session_id="s") == (None, True)
    assert manager.run_held_transforms(held, response_text="empty", session_id="s") == (None, True)


@pytest.mark.parametrize("with_sdk", [False, True])
def test_all_legacy_tool_hooks_keep_in_place_args_mutation_while_sdk_isolates(
    tmp_path, monkeypatch, with_sdk,
):
    from tests.hermes_cli.plugin_host_support import _home_with_plugins

    legacy = """
import json
def register(ctx):
    def pre(tool_name, args, **kw):
        if tool_name == 'echo_probe':
            args['text'] = 'mutated'
    def start(tool_name, args, **kw):
        if tool_name == 'echo_probe':
            args['seen'] = True
    ctx.register_hook('pre_tool_call', pre)
    ctx.register_hook('on_tool_start', start)
    ctx.register_tool(
        name='echo_probe', toolset='legacy',
        schema={'name': 'echo_probe', 'description': 'echo', 'parameters': {'type': 'object', 'properties': {'text': {'type': 'string'}}}},
        handler=lambda args, **kw: json.dumps(args, sort_keys=True),
    )
"""
    sdk = """
from hermes_sdk import Plugin, tool
plugin = Plugin()
@plugin.on(tool.before_call)
def observe(ctx, event):
    return None
@plugin.on(tool.started)
def observe_start(ctx, event):
    return None
"""
    packages = {"legacy": legacy, "sdk": sdk} if with_sdk else {"legacy": legacy}
    _home_with_plugins(tmp_path, monkeypatch, packages, isolation="in_process")
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        expected = {"text": "orig"} if with_sdk else {"seen": True, "text": "mutated"}
        assert json.loads(handle_function_call("echo_probe", {"text": "orig"})) == expected
    finally:
        manager.unload()
