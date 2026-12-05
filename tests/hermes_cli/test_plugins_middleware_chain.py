"""Plugin middleware chaining and the context delivered by the agent."""

from types import SimpleNamespace

import pytest

from hermes_cli import plugins
from hermes_cli.middleware import apply_llm_request_middleware, apply_tool_request_middleware
from hermes_cli.plugins import PluginManager

_REQUEST_KINDS = [
    ("llm_request", apply_llm_request_middleware),
    ("tool_request", lambda payload: apply_tool_request_middleware("fixture", payload)),
]

# Per request kind: ``first`` rewrites, ``meddler`` mutates its views in place and returns None,
# ``second`` records what it saw and rewrites.
_PLUGIN = """
SEEN = {}

def register(ctx):
    for kind, key in [('llm_request', 'request'), ('tool_request', 'args')]:
        def first(_key=key, **kw):
            return {_key: {**kw[_key], 'steps': ['first']}, 'source': 'first'}
        def meddler(_key=key, **kw):
            kw[_key].setdefault('steps', []).append('meddler')
            kw['original_' + _key]['input'].append('meddler')
        def second(_key=key, _kind=kind, **kw):
            SEEN[_kind] = (kw[_key], kw['original_' + _key])
            return {_key: {**kw[_key], 'second': True}, 'source': 'second'}
        for callback in (first, meddler, second):
            ctx.register_middleware(kind, callback)
"""


@pytest.fixture
def seen(tmp_path, monkeypatch):
    home = tmp_path / "home"
    plugin = home / "plugins" / "request_chain"
    plugin.mkdir(parents=True)
    (plugin / "plugin.yaml").write_text("name: request_chain\nversion: 0.1.0\n")
    (plugin / "__init__.py").write_text(_PLUGIN)
    (home / "config.yaml").write_text("plugins:\n  enabled: [request_chain]\n")
    monkeypatch.setenv("HERMES_HOME", str(home))
    manager = PluginManager()
    manager.discover_and_load()
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    return manager._plugins["request_chain"].module.SEEN


@pytest.mark.parametrize("kind,apply", _REQUEST_KINDS, ids=[k for k, _ in _REQUEST_KINDS])
def test_request_middleware_rewrites_compose(seen, kind, apply):
    result = apply({"input": ["original"]})

    # The second callback sees the first one's rewrite, not the original request.
    assert seen[kind][0] == {"input": ["original"], "steps": ["first"]}
    assert result.payload == {"input": ["original"], "steps": ["first"], "second": True}
    assert [entry["source"] for entry in result.trace] == ["first", "second"]


@pytest.mark.parametrize("kind,apply", _REQUEST_KINDS, ids=[k for k, _ in _REQUEST_KINDS])
def test_request_middleware_in_place_mutation_does_not_leak(seen, kind, apply):
    original = {"input": ["original"]}

    result = apply(original)

    # Each callback gets its own copy of the payload and of the pre-middleware snapshot.
    assert "meddler" not in result.payload["steps"]
    assert seen[kind][1] == result.original_payload == original == {"input": ["original"]}


def test_tool_request_original_args_is_the_pre_relay_call(seen, monkeypatch):
    from agent import relay_tools, tool_executor

    def relay_rewrites(_name, args, callback, **_kwargs):
        relay_args = {**args, "relay": True}
        return callback(relay_args), relay_args

    dispatched = []
    monkeypatch.setattr(relay_tools, "execute", relay_rewrites)
    monkeypatch.setattr(tool_executor, "_dispatch_authorized_once", lambda _agent, _state, ref, **_k: dispatched.append(ref.args))

    tool_executor._run_agent_tool_execution_middleware(
        SimpleNamespace(session_id="s1"), function_name="fixture", function_args={"input": ["original"]},
        effective_task_id="t1", tool_call_id="c1", execute=None,
    )

    # Middleware sees Relay's rewrite as ``args`` but the model's own call as ``original_args``.
    assert seen["tool_request"] == ({"input": ["original"], "relay": True, "steps": ["first"]},
                                    {"input": ["original"]})
    assert dispatched == [{"input": ["original"], "relay": True, "steps": ["first"], "second": True}]


@pytest.mark.parametrize(
    "enabled,disabled,expected",
    [
        (["my-plugin"], [], (("my-plugin",), ())),
        ([], ["my-plugin"], ((), ("my-plugin",))),
        (None, None, (None, None)),
    ],
    ids=["enabled", "disabled", "unset"],
)
def test_llm_execution_receives_session_toolsets(monkeypatch, enabled, disabled, expected):
    from agent.turn_api_call import perform_api_call

    def legacy(next_call):
        return "legacy", next_call()

    def inspect_context(**context):
        return {key: context[key] for key in ("enabled_toolsets", "disabled_toolsets") if key in context}

    manager = PluginManager()
    manager._middleware["llm_execution"] = [legacy, inspect_context]
    monkeypatch.setattr(plugins, "_delivery_manager", lambda: manager)
    agent = SimpleNamespace(
        session_id="job", platform="cron", model="fixture", provider="fixture", base_url="",
        api_mode="chat_completions", enabled_toolsets=enabled, disabled_toolsets=disabled,
        _disable_streaming=True, _has_pending_redirect=lambda: False,
    )
    request = {"tools": [{"type": "function", "function": {"name": "tool_call"}}]}
    verdict = perform_api_call(
        agent, api_kwargs=request, _original_api_kwargs=request, _llm_middleware_trace=[],
        _moa_prepared_request=None, _retry=None, thinking_spinner=None, retry_count=0,
        api_call_count=1, api_request_id="req", effective_task_id=None, turn_id="turn", interrupted=False,
    )

    assert verdict.response == ("legacy", {"enabled_toolsets": expected[0], "disabled_toolsets": expected[1]})
