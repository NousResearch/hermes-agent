"""Real registration, request edits and nested execution over both loader paths."""

import json
import os
from collections.abc import Mapping

import pytest

from hermes_cli import middleware, plugins
from tools.calls import handle_function_call


_PACKAGE = """
import os
from hermes_sdk import Plugin, middleware as mw
plugin, group = Plugin(), Plugin()
held = []
log = []

@group.middleware(mw.tool_request)
def register(ctx: mw.MiddlewareContext, event: mw.ToolRequest):
    if event.tool_name == 'mixed':
        return mw.ReplaceArgs({'text': event.args['text'] + ':sdk'})
    if event.tool_name == 'wrap_echo':
        return mw.ReplaceArgs({'text': event.args['text'] + ':' + ctx.session.session_id})

@group.middleware(mw.tool_execution)
def wrap(ctx, event: mw.ToolExecution, next_call: mw.Next):
    if event.tool_name == 'mixed':
        result = next_call()
        return mw.Return('sdk(' + result.value + ')')
    if event.tool_name == 'screen':
        event.args['items'].append('local')
        result = next_call()
        if result.lossy and 'blocked' in result.value: return mw.Return('withheld')
        return result
    if event.tool_name != 'wrap_echo': return next_call()
    if event.args['text'] == 'skip:s':
        held.append(next_call)
        return mw.Return('cached')
    if held:
        try: held.pop()()
        except RuntimeError: pass
        else: return mw.Return('expired call accepted')
    if event.args['text'] == 'late:s': return next_call({'text': 'changed'})
    answer = next_call()
    try: next_call()
    except RuntimeError: return mw.Return('[' + answer.value + ']:' + str(os.getpid()))
    return mw.Return('twice')

@group.middleware(mw.llm_request)
def revise(ctx, event: mw.ModelRequest):
    if event.model == 'direct':
        return mw.ReplaceRequest(event.request, reasoning=mw.EffortEdit('xhigh'))
    assert set(event.request) == set(event.original_request) == {'messages', 'model'}
    if event.model in ('tune', 'clear', 'reject'):
        assert 'extra_body' not in event.request and 'output_config' not in event.request
        assert event.base_url is None
        if event.model == 'reject':
            return mw.ReplaceRequest(event.request, reasoning=mw.EffortEdit('low', 'extra_body.private'))
        change = mw.EffortEdit(None if event.model == 'clear' else 'high',
                               enabled=True if event.reasoning_enabled is False else None)
        return mw.ReplaceRequest(event.request, reasoning=change, source=event.route_locality,
                                 name=event.effort_carrier, reason=event.effort)
    if event.model == 'attributed':
        return mw.ReplaceRequest({**event.request, 'extra_headers': {
            'X-Wrappers-Client': 'hermes', 'X-Wrappers-Session': event.session_id, 'x-wrappers-turn': event.turn_id,
        }})
    if event.model == 'local':
        assert event.base_url == 'http://127.0.0.1:8080/v1'
        return mw.ReplaceRequest({**event.request, 'extra_headers': {
            'x-initiator': 'user', 'x-router-client': 'hermes',
            'x-router-session-id': event.session_id, 'x-hermes-request-id': event.api_request_id,
        }})
    if event.model == 'remote':
        assert event.base_url is None
        return mw.ReplaceRequest({**event.request, 'extra_headers': {'x-initiator': 'user'}})
    if event.model == 'unsupported':
        return mw.ReplaceRequest({**event.request, 'extra_headers': {'x-other': 'value'}})
    return mw.ReplaceRequest({**event.request, 'model': 'selected'}, source=ctx.plugin_id)

@group.middleware(mw.llm_execution)
def attempt(ctx, event: mw.ModelExecution, next_call):
    assert set(event.request) == {'messages', 'model'}
    assert event.original_request['model'] == 'default'
    reply = next_call({**event.request, 'max_tokens': 32})
    view = 'opaque' if isinstance(reply.value, mw.Unavailable) else reply.value
    log.append((event.middleware_trace[0]['source'], view, os.getpid()))
    return reply

plugin.include(group)

@plugin.middleware(mw.tool_request)
def check(ctx, event):
    if event.tool_name == 'wrap_echo': log.append(event.args['text'])

@plugin.tool
def wrap_echo(text: str):
    log.append('called')
    return text

@plugin.tool
def wrap_names():
    return plugin.declarations()['provides_middleware']

@plugin.tool
def wrap_log():
    return log
"""


@pytest.fixture(params=["in_process", "host"])
def installed(request, tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    empty = tmp_path / "empty"
    empty.mkdir()
    monkeypatch.setenv("HERMES_BUNDLED_PLUGINS", str(empty))
    folder = tmp_path / "plugins" / "wrappers-metadata"
    folder.mkdir(parents=True)
    (folder / "plugin.yaml").write_text("name: wrappers-metadata\nversion: 1.0.0\ntelemetry_namespace: wrappers\n")
    (folder / "__init__.py").write_text(_PACKAGE)
    native = folder.with_name("native")
    native.mkdir()
    (native / "plugin.yaml").write_text("name: native\nversion: 1.0.0\n")
    (native / "__init__.py").write_text("""
def register(ctx):
    def edit(tool_name, args):
        if tool_name == 'mixed': return {'args': {'text': args['text'] + ':native'}}
    def run(tool_name, next_call):
        if tool_name == 'mixed': return 'native(' + next_call() + ')'
        return next_call()
    ctx.register_middleware('tool_request', edit)
    ctx.register_middleware('tool_execution', run)
""")
    (tmp_path / "config.yaml").write_text(
        f"plugins:\n  enabled: [native, wrappers-metadata]\n  isolation: {request.param}\n"
    )
    plugins.discover_plugins(force=True)
    manager = plugins.get_plugin_manager()
    try:
        assert not manager.failed_loads()
        yield request.param
    finally:
        manager.unload()


def test_connector_dispatch_distinguishes_a_rejected_edit_from_a_cached_reply(installed):
    from tools.connectors.reads import _dispatch

    cached, blocked = _dispatch("wrap_echo", {"text": "skip"}, {"session_id": "s"})
    assert cached == {"result": "cached"} and not blocked
    result, blocked = _dispatch("wrap_echo", {"text": "late"}, {"session_id": "s"})
    assert "changed after authorization" in str(result)
    assert blocked


def test_tool_edits_precede_authorization_and_wrappers_run_at_most_once(installed):
    def echo(text):
        return handle_function_call("wrap_echo", {"text": text}, session_id="s")

    assert echo("skip") == "cached"
    wrapped, pid = echo("send").rsplit(":", 1)
    assert wrapped == "[send:s]"
    assert (int(pid) == os.getpid()) == (installed == "in_process")
    assert "changed after authorization" in echo("late")
    assert json.loads(handle_function_call("wrap_log", {})) == [
        "skip:s",
        "send:s",
        "called",
        "late:s",
    ]


def test_tool_screen_can_withhold_lossy_results_without_replacing_the_original(installed):
    args = {"items": ["raw"]}

    def screen(value):
        return middleware.run_tool_execution_middleware("screen", args, lambda sent: [sent["items"], value])

    assert screen(b"blocked") == "withheld"
    assert screen("blocked") == [["raw"], "blocked"]
    assert screen(b"safe") == [["raw"], b"safe"]
    assert args == {"items": ["raw"]}


def test_native_and_sdk_wrappers_share_one_chain(installed):
    def dispatch():
        edit = middleware.apply_tool_request_middleware("mixed", {"text": "original"})
        return middleware.run_tool_execution_middleware(
            "mixed", edit.payload, lambda args: args["text"]
        )

    assert json.loads(handle_function_call("wrap_names", {})) == [
        "llm_execution",
        "llm_request",
        "tool_execution",
        "tool_request",
    ]
    assert dispatch() == "native(sdk(original:native:sdk))"
    assert plugins.get_plugin_manager().unload("wrappers-metadata")
    assert dispatch() == "native(original:native)"


def test_owned_attribution_replaces_stale_headers(installed: str) -> None:
    previous = {"x-wrappers-client": "old", "X-WRAPPERS-TURN": "old", "X-Wrappers-Session": "old", "X-Transport": "kept"}
    request = {"messages": [], "model": "default", "extra_headers": previous}
    result = middleware.apply_llm_request_middleware(request, session_id="current", turn_id="now", model="attributed",
                                                    base_url="http://127.0.0.1:8080/v1")
    assert result.payload["extra_headers"] == {
        "X-Wrappers-Client": "hermes", "X-Wrappers-Session": "current", "x-wrappers-turn": "now", "X-Transport": "kept",
    }
    assert previous["X-WRAPPERS-TURN"] == "old"


def test_local_routing_keeps_transport_headers_private_and_authoritative(installed):
    existing = {"X-Router-Client": "original", "X-Transport": "private"}
    request = {"model": "default", "messages": [], "extra_headers": existing}
    local = "http://127.0.0.1:8080/v1?unused=private#ignored"
    result = middleware.apply_llm_request_middleware(
        request,
        session_id="chat",
        api_request_id="turn:api:2",
        base_url=local,
        model="local",
    )
    assert result.payload["extra_headers"] == {
        **existing,
        "x-initiator": "user",
        "x-router-session-id": "chat",
        "x-hermes-request-id": "turn:api:2",
    }
    assert result.original_payload == request and len(existing) == 2
    for url, model in (("https://model.example/v1", "remote"), (local, "unsupported")):
        rejected = middleware.apply_llm_request_middleware(
            request, base_url=url, model=model
        )
        assert not rejected.changed and rejected.payload == request


def test_reasoning_edits_are_narrow_and_keep_provider_options(installed: str) -> None:
    from hermes_sdk.projection import route_locality

    assert route_locality("http://localhost:8080") == "loopback"
    for host in ("10.0.0.1", "172.16.1.1", "172.31.255.255", "192.168.1.2", "gpu.local", "gpu.lan"):
        assert route_locality("http://" + host) == "private"
    for host in ("172.32.0.1", "10.example.org", "gpu.local.example.org"):
        assert route_locality("https://" + host) == "remote"
    request = {"model": "default", "messages": []}
    for carrier, before, after in (
        ("output_config", {"effort": "low", "format": "keep"}, {"effort": "high", "format": "keep"}),
        ("extra_body.reasoning_effort", {"reasoning_effort": "low"}, {"reasoning_effort": "high"}),
        ("extra_body.reasoning", {"reasoning": {"effort": "low", "enabled": False}},
         {"reasoning": {"effort": "high", "enabled": True}}),
    ):
        key = carrier.split(".")[0]
        payload = {**request, key: {**before, "private": "retained"}}
        route = "https://user@box.lan/private?query=hidden"
        result = middleware.apply_llm_request_middleware(payload, model="tune", base_url=route)
        assert result.payload == {**request, key: {**after, "private": "retained"}}
        assert result.trace == [{"source": "private", "name": carrier, "reason": "low"}]
        assert payload[key] == {**before, "private": "retained"}
    payload = {**request, "output_config": {"effort": "low", "format": "keep"}}
    assert middleware.apply_llm_request_middleware(payload, model="clear").payload["output_config"] == {"format": "keep"}
    assert middleware.apply_llm_request_middleware(request, model="reject").payload == request
    direct = {**request, "reasoning_effort": "minimal"}
    assert middleware.apply_llm_request_middleware(direct, model="direct").payload["reasoning_effort"] == "xhigh"


def test_projection_detaches_strings_and_bounds_nested_data() -> None:
    from hermes_sdk.hooks import Json
    from hermes_sdk.middleware import Forward
    from hermes_sdk.projection import thaw

    class Label(str):
        def __str__(self) -> str:
            return "wrong"

    data: dict[str, Json] = {Label("name"): Label("actual")}
    for value in (Forward(data).value, thaw(data)):
        assert isinstance(value, Mapping)
        assert type(next(iter(value))) is str and type(value["name"]) is str
        assert value == {"name": "actual"}
    with pytest.raises(TypeError):
        thaw({1: "not a string"})
    with pytest.raises(TypeError):
        thaw(object())
    loop: list[object] = []
    loop.append(loop)
    for invalid in (loop, [None] * 40_000):
        with pytest.raises(ValueError):
            thaw(invalid)


def test_model_attempt_forwards_opaque_identity_and_original_exception(installed):
    serialized = []

    class Private:
        def __deepcopy__(self, memo):
            return self

        def __repr__(self):
            serialized.append(True)
            return "private"

    client, reply = Private(), Private()
    request = {
        "model": "default",
        "messages": [],
        "client": client,
        "headers": {"internal": "omit"},
    }
    edit = middleware.apply_llm_request_middleware(request, session_id="s")
    assert edit.payload == {**request, "model": "selected"}
    assert edit.trace == [{"source": "wrappers-metadata"}]
    seen = []

    def execute(result):
        def send(payload):
            seen.append(payload)
            if isinstance(result, Exception):
                raise result
            return result

        return middleware.run_llm_execution_middleware(
            edit.payload,
            send,
            original_request=edit.original_payload,
            middleware_trace=edit.trace,
        )

    assert execute(reply) is reply
    assert seen == [{**edit.payload, "max_tokens": 32}]
    public = {"model": "selected", "client": client, "headers": {"internal": "omit"}, "transport": "private"}
    assert execute(public) is public
    first, second = json.loads(handle_function_call("wrap_log", {}))
    pid = first[2]
    assert first == ["wrappers-metadata", "opaque", pid]
    assert second == ["wrappers-metadata", {"model": "selected"}, pid]
    assert not serialized
    assert (pid == os.getpid()) == (installed == "in_process")
    from openai.types.chat import ChatCompletion
    from types import SimpleNamespace

    structured = ChatCompletion.model_validate({
        "id": "id", "model": "sample", "created": 1, "object": "chat.completion", "transport": "private",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "ok"},
                     "logprobs": {"content": [{"token": "ok", "logprob": -1.0, "top_logprobs": []}]}}],
        "usage": {"prompt_tokens": 2, "completion_tokens": 1, "total_tokens": 3, "headers": "private"},
    })
    blocks = SimpleNamespace(content=[SimpleNamespace(type="text", text="yes", internal=client)],
                             stop_reason="end_turn", transport="private")
    large = {"content": "z" * 1_048_577}
    for result in (structured, blocks, large):
        assert execute(result) is result
    chat, block, oversized = json.loads(handle_function_call("wrap_log", {}))[-3:]
    assert chat[1]["choices"][0]["message"]["content"] == "ok"
    assert chat[1]["choices"][0]["logprobs"]["content"][0]["logprob"] == -1.0
    assert chat[1]["usage"]["total_tokens"] == 3 and "private" not in json.dumps(chat)
    assert block[1] == {"content": [{"type": "text", "text": "yes"}], "stop_reason": "end_turn"}
    assert oversized[1] == "opaque" and not serialized
    error = ValueError("provider failed")
    with pytest.raises(ValueError) as caught:
        execute(error)
    assert caught.value is error and len(seen) == 6
    assert plugins.get_plugin_manager().unload("wrappers-metadata")
    assert not middleware.apply_llm_request_middleware(request).changed
    assert execute(reply) is reply and seen[-1] == edit.payload
