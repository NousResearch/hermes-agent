"""Real registration, request edits and nested execution over both loader paths."""

import json
import os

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
    assert set(event.request) == set(event.original_request) == {'messages', 'model'}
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
    view = 'opaque' if isinstance(reply.value, mw.Unavailable) else dict(reply.value)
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
    public = {"model": "selected", "client": client, "headers": {"internal": "omit"}}
    assert execute(public) is public
    first, second = json.loads(handle_function_call("wrap_log", {}))
    pid = first[2]
    assert first == ["wrappers-metadata", "opaque", pid]
    assert second == ["wrappers-metadata", {"model": "selected"}, pid]
    assert not serialized
    assert (pid == os.getpid()) == (installed == "in_process")
    error = ValueError("provider failed")
    with pytest.raises(ValueError) as caught:
        execute(error)
    assert caught.value is error and len(seen) == 3
    assert plugins.get_plugin_manager().unload("wrappers-metadata")
    assert not middleware.apply_llm_request_middleware(request).changed
    assert execute(reply) is reply and seen[-1] == edit.payload
