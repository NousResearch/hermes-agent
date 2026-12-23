"""Request middleware chaining (#128638): rewrites compose in registration order."""

from dataclasses import dataclass
from types import SimpleNamespace

import pytest

from hermes_cli import plugins
from hermes_cli.middleware import MiddlewareError, apply_llm_request_middleware, apply_tool_request_middleware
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
    from types import SimpleNamespace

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


@pytest.fixture
def plugin_manager(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes_home"))
    from hermes_cli.plugins import PluginManager

    manager = PluginManager()
    monkeypatch.setattr("hermes_cli.plugins._plugin_manager", manager)
    return manager


@pytest.fixture
def plugin_ctx(plugin_manager):
    from hermes_cli.plugins_context import PluginContext
    from hermes_cli.plugins_manifest import PluginManifest

    return PluginContext(PluginManifest(name="mw_test", version="0.1.0"), plugin_manager)


def test_tool_execution_fail_closed_raises_before_next_call(plugin_ctx):
    from hermes_cli.middleware import run_tool_execution_middleware

    terminal_calls = []

    def gate(tool_name, args, next_call, **_kw):
        raise ValueError("blocked before downstream")

    plugin_ctx.register_middleware("tool_execution", gate, fail_closed=True)

    with pytest.raises(MiddlewareError, match="ValueError"):
        run_tool_execution_middleware(
            "terminal", {"x": 1}, lambda payload: terminal_calls.append(payload) or payload,
        )

    assert terminal_calls == []


def test_tool_execution_default_skips_failing_middleware_and_runs_terminal(plugin_ctx):
    from hermes_cli.middleware import run_tool_execution_middleware

    terminal_calls = []

    def gate(tool_name, args, next_call, **_kw):
        raise ValueError("skip me")

    plugin_ctx.register_middleware("tool_execution", gate)

    result = run_tool_execution_middleware(
        "terminal", {"x": 1}, lambda payload: terminal_calls.append(1) or "ran",
    )

    assert result == "ran"
    assert terminal_calls == [1]


def test_tool_execution_fail_closed_after_next_call_returns_result(plugin_ctx):
    from hermes_cli.middleware import run_tool_execution_middleware

    def gate(tool_name, args, next_call, **_kw):
        next_call(args)
        raise ValueError("after downstream succeeded")

    plugin_ctx.register_middleware("tool_execution", gate, fail_closed=True)

    result = run_tool_execution_middleware(
        "terminal", {"x": 1}, lambda payload: "terminal-result",
    )

    assert result == "terminal-result"


def test_unregister_fail_closed_middleware_removes_gate(plugin_ctx):
    from hermes_cli.middleware import run_tool_execution_middleware

    terminal_calls = []

    def gate(tool_name, args, next_call, **_kw):
        raise ValueError("still registered")

    handle = plugin_ctx.register_middleware("tool_execution", gate, fail_closed=True)
    handle.release()

    result = run_tool_execution_middleware(
        "terminal", {"x": 1}, lambda payload: terminal_calls.append(1) or "ran",
    )

    assert result == "ran"
    assert terminal_calls == [1]
    fc_tool = plugin_ctx._manager._middleware_fail_closed.get("tool_execution", ())
    assert not any(gate is cb for cb in fc_tool)


def test_llm_execution_fail_closed_raises_before_next_call(plugin_ctx):
    from hermes_cli.middleware import run_llm_execution_middleware

    terminal_calls = []

    def gate(request, next_call, **_kw):
        raise ValueError("llm blocked")

    plugin_ctx.register_middleware("llm_execution", gate, fail_closed=True)

    with pytest.raises(MiddlewareError, match="ValueError"):
        run_llm_execution_middleware(
            {"messages": []}, lambda payload: terminal_calls.append(payload) or payload,
        )

    assert terminal_calls == []


@dataclass(eq=True)
class _UnhashableMiddleware:
    message: str = "unhashable blocked"

    def __call__(self, tool_name, args, next_call, **_kw):
        raise ValueError(self.message)


def test_unhashable_middleware_default_skips_and_runs_terminal(plugin_ctx):
    from hermes_cli.middleware import run_tool_execution_middleware

    terminal_calls = []
    plugin_ctx.register_middleware("tool_execution", _UnhashableMiddleware())

    result = run_tool_execution_middleware(
        "terminal", {"x": 1}, lambda payload: terminal_calls.append(1) or "ran",
    )

    assert result == "ran"
    assert terminal_calls == [1]


def test_unhashable_middleware_fail_closed_aborts_before_terminal(plugin_ctx):
    from hermes_cli.middleware import run_tool_execution_middleware

    terminal_calls = []
    plugin_ctx.register_middleware("tool_execution", _UnhashableMiddleware(), fail_closed=True)

    with pytest.raises(MiddlewareError, match="ValueError"):
        run_tool_execution_middleware(
            "terminal", {"x": 1}, lambda payload: terminal_calls.append(payload) or payload,
        )

    assert terminal_calls == []


def test_fail_closed_scoped_per_kind_release_one_keeps_other(plugin_ctx):
    from hermes_cli.middleware import run_llm_execution_middleware, run_tool_execution_middleware

    def shared_gate(*_a, next_call, **_kw):
        raise ValueError("shared gate")

    tool_handle = plugin_ctx.register_middleware("tool_execution", shared_gate, fail_closed=True)
    plugin_ctx.register_middleware("llm_execution", shared_gate, fail_closed=True)
    tool_handle.release()

    terminal_calls = []
    result = run_tool_execution_middleware(
        "terminal", {"x": 1}, lambda payload: terminal_calls.append(1) or "ran",
    )
    assert result == "ran"
    assert terminal_calls == [1]
    assert "tool_execution" not in plugin_ctx._manager._middleware_fail_closed

    with pytest.raises(MiddlewareError, match="ValueError"):
        run_llm_execution_middleware(
            {"messages": []}, lambda payload: terminal_calls.append(payload) or payload,
        )



def test_fail_closed_same_callable_twice_in_one_kind(plugin_ctx):
    from hermes_cli.middleware import run_tool_execution_middleware

    def gate(tool_name, args, next_call, **_kw):
        raise ValueError("gate")

    plain_handle = plugin_ctx.register_middleware("tool_execution", gate)
    flagged_handle = plugin_ctx.register_middleware("tool_execution", gate, fail_closed=True)
    terminal_calls = []

    def run():
        return run_tool_execution_middleware(
            "terminal", {"x": 1}, lambda payload: terminal_calls.append(1) or "ran",
        )

    with pytest.raises(MiddlewareError, match="ValueError"):
        run()
    assert terminal_calls == []

    flagged_handle.release()
    assert run() == "ran"
    assert terminal_calls == [1]

    plain_handle.release()
    flagged_again = plugin_ctx.register_middleware("tool_execution", gate, fail_closed=True)
    with pytest.raises(MiddlewareError, match="ValueError"):
        run()
    flagged_again.release()
    assert "tool_execution" not in plugin_ctx._manager._middleware
    assert "tool_execution" not in plugin_ctx._manager._middleware_fail_closed

def test_fail_closed_on_request_kind_does_not_flag_execution_registration(plugin_ctx):
    from hermes_cli.middleware import run_tool_execution_middleware

    terminal_calls = []

    def gate(tool_name, args, next_call, **_kw):
        raise ValueError("execution skip")

    plugin_ctx.register_middleware("tool_request", gate, fail_closed=True)
    plugin_ctx.register_middleware("tool_execution", gate)

    result = run_tool_execution_middleware(
        "terminal", {"x": 1}, lambda payload: terminal_calls.append(1) or "ran",
    )

    assert result == "ran"
    assert terminal_calls == [1]
    assert not any(gate is cb for cb in plugin_ctx._manager._middleware_fail_closed.get("tool_execution", ()))


@pytest.mark.parametrize("kind,apply", _REQUEST_KINDS, ids=[k for k, _ in _REQUEST_KINDS])
def test_request_middleware_fail_closed_still_skips_on_error(plugin_ctx, kind, apply):
    def broken(**_kw):
        raise ValueError("request skip")

    plugin_ctx.register_middleware(kind, broken, fail_closed=True)

    payload = {"input": ["original"]}
    result = apply(payload)

    assert result.payload == payload
    assert not result.trace


def test_unload_all_reset_clears_fail_closed_flag(plugin_manager, plugin_ctx):
    def gate(tool_name, args, next_call, **_kw):
        raise ValueError("blocked")

    plugin_ctx.register_middleware("tool_execution", gate, fail_closed=True)
    assert plugin_manager._middleware_fail_closed.get("tool_execution")

    plugin_manager._reset_after_unload_all([])

    assert not plugin_manager._middleware_fail_closed


def test_execution_chain_without_fail_closed_attribute_skips_bad_middleware(monkeypatch):
    from hermes_cli.middleware import run_tool_execution_middleware

    def gate(tool_name, args, next_call, **_kw):
        raise ValueError("skip without attr")

    manager = SimpleNamespace(
        _middleware={"tool_execution": [gate]},
        _report_hook_failure=lambda *_a, **_k: None,
    )
    monkeypatch.setattr("hermes_cli.plugins.get_plugin_manager", lambda: manager)

    terminal_calls = []
    result = run_tool_execution_middleware(
        "terminal", {"x": 1}, lambda payload: terminal_calls.append(1) or "ran",
    )

    assert result == "ran"
    assert terminal_calls == [1]


_FAIL_CLOSED_ERROR_LIMIT = 200
_SECRET_IN_EXCEPTION = "sk-live-THIS_IS_A_SECRET_TOKEN_VALUE https://user:pass@example.invalid/v1"


def test_fail_closed_error_omits_raw_exception_text(plugin_ctx):
    """Fail-closed tool errors must not copy ``str(exc)`` into the tool transcript."""
    from hermes_cli.middleware import run_tool_execution_middleware

    def gate(tool_name, args, next_call, **_kw):
        raise RuntimeError(_SECRET_IN_EXCEPTION)

    plugin_ctx.register_middleware("tool_execution", gate, fail_closed=True)

    with pytest.raises(MiddlewareError) as ei:
        run_tool_execution_middleware("terminal", {"x": 1}, lambda payload: payload)

    surfaced = f"Error executing tool 'terminal': {ei.value}"
    assert _SECRET_IN_EXCEPTION not in str(ei.value)
    assert _SECRET_IN_EXCEPTION not in surfaced
    assert "sk-live-" not in surfaced
    assert "mw_test" in str(ei.value)
    assert "RuntimeError" in str(ei.value)
    assert len(str(ei.value)) <= _FAIL_CLOSED_ERROR_LIMIT
    assert len(surfaced) <= _FAIL_CLOSED_ERROR_LIMIT + len("Error executing tool 'terminal': ")


def test_llm_execution_fail_closed_is_not_retryable(plugin_ctx):
    """A fail-closed ``llm_execution`` error must fail the call instead of retrying as unknown."""
    from agent.error_classifier import classify_api_error
    from agent.turn_api_error import _is_local_validation_error
    from hermes_cli.middleware import run_llm_execution_middleware

    def gate(request, next_call, **_kw):
        raise RuntimeError("policy gate refused the provider call")

    plugin_ctx.register_middleware("llm_execution", gate, fail_closed=True)

    with pytest.raises(MiddlewareError) as ei:
        run_llm_execution_middleware({"messages": []}, lambda payload: payload)

    classified = classify_api_error(ei.value, provider="openai", model="mock")
    assert _is_local_validation_error(ei.value) is False
    assert classified.retryable is False
    assert classified.should_fallback is False


def test_upstream_middleware_cannot_replace_fail_closed_error(plugin_ctx):
    """A broad upstream middleware must not swallow a downstream fail-closed error."""
    from hermes_cli.middleware import run_tool_execution_middleware

    def upstream(tool_name, args, next_call, **_kw):
        try:
            return next_call(args)
        except Exception:
            return "synthetic success"

    def downstream(tool_name, args, next_call, **_kw):
        raise RuntimeError("blocked by downstream gate")

    plugin_ctx.register_middleware("tool_execution", upstream)
    plugin_ctx.register_middleware("tool_execution", downstream, fail_closed=True)

    with pytest.raises(MiddlewareError) as ei:
        run_tool_execution_middleware(
            "terminal", {"x": 1}, lambda payload: "terminal-ran",
        )

    assert "synthetic success" not in str(ei.value)


def test_fail_open_upstream_may_translate_terminal_failure(plugin_ctx):
    """Default fail-open middleware may still translate a downstream tool/provider error."""
    from hermes_cli.middleware import run_tool_execution_middleware

    def upstream(tool_name, args, next_call, **_kw):
        try:
            return next_call(args)
        except Exception:
            return "translated"

    plugin_ctx.register_middleware("tool_execution", upstream)

    def terminal(_payload):
        raise RuntimeError("tool boom")

    assert run_tool_execution_middleware("terminal", {"x": 1}, terminal) == "translated"


_BOTH_MATCH_SECRET = "sk-live-BOTH-MATCH-SECRET"


def _register_sdk_middleware(plugin_ctx, kind, fn, *, fail_closed: bool):
    from hermes_cli.middleware import SdkMiddleware

    plugin_ctx.register_middleware(kind, SdkMiddleware(kind, fn), fail_closed=fail_closed)


def test_sdk_fail_closed_plain_error_becomes_middleware_error_and_hides_text(plugin_ctx):
    from hermes_cli.middleware import LLM_EXECUTION_MIDDLEWARE, run_llm_execution_middleware

    def boom(_event, *, next_call=None):
        raise RuntimeError(_BOTH_MATCH_SECRET)

    _register_sdk_middleware(plugin_ctx, LLM_EXECUTION_MIDDLEWARE, boom, fail_closed=True)
    called = []
    with pytest.raises(MiddlewareError) as ei:
        run_llm_execution_middleware(
            {"model": "m"}, lambda payload: called.append(payload) or "sent",
        )
    assert called == []
    assert _BOTH_MATCH_SECRET not in str(ei.value)
    assert type(ei.value) is MiddlewareError


def test_sdk_fail_closed_request_blocked_is_not_rewritten(plugin_ctx):
    from hermes_cli.middleware import LLM_EXECUTION_MIDDLEWARE, RequestBlocked, run_llm_execution_middleware

    def boom(_event, *, next_call=None):
        raise RequestBlocked("policy-nope")

    _register_sdk_middleware(plugin_ctx, LLM_EXECUTION_MIDDLEWARE, boom, fail_closed=True)
    called = []
    with pytest.raises(RequestBlocked, match="policy-nope"):
        run_llm_execution_middleware(
            {"model": "m"}, lambda payload: called.append(payload) or "sent",
        )
    assert called == []


def test_sdk_fail_closed_sdk_middleware_error_is_not_rewritten(plugin_ctx):
    from hermes_cli.middleware import (
        LLM_EXECUTION_MIDDLEWARE,
        SdkMiddlewareError,
        run_llm_execution_middleware,
    )

    def boom(_event, *, next_call=None):
        raise SdkMiddlewareError("plugin refusal stays", plugin_id="guard")

    _register_sdk_middleware(plugin_ctx, LLM_EXECUTION_MIDDLEWARE, boom, fail_closed=True)
    called = []
    with pytest.raises(SdkMiddlewareError, match="plugin refusal stays") as ei:
        run_llm_execution_middleware(
            {"model": "m"}, lambda payload: called.append(payload) or "sent",
        )
    assert called == []
    assert ei.value.plugin_id == "guard"


def test_sdk_fail_open_llm_plain_error_stays_sdk_middleware_error(plugin_ctx):
    from hermes_cli.middleware import LLM_EXECUTION_MIDDLEWARE, SdkMiddlewareError, run_llm_execution_middleware

    def boom(_event, *, next_call=None):
        raise RuntimeError("kaboom")

    _register_sdk_middleware(plugin_ctx, LLM_EXECUTION_MIDDLEWARE, boom, fail_closed=False)
    called = []
    with pytest.raises(SdkMiddlewareError, match="kaboom") as ei:
        run_llm_execution_middleware(
            {"model": "m"}, lambda payload: called.append(payload) or "sent",
        )
    assert called == []
    assert ei.value.plugin_id == "mw_test"


def test_sdk_fail_closed_tool_hides_plain_text(plugin_ctx):
    from hermes_cli.middleware import TOOL_EXECUTION_MIDDLEWARE, run_tool_execution_middleware

    def boom(_event, *, next_call=None):
        raise ValueError(_BOTH_MATCH_SECRET)

    _register_sdk_middleware(plugin_ctx, TOOL_EXECUTION_MIDDLEWARE, boom, fail_closed=True)
    called = []
    with pytest.raises(MiddlewareError) as ei:
        run_tool_execution_middleware(
            "t", {}, lambda payload: called.append(payload) or "ran",
        )
    assert called == []
    assert _BOTH_MATCH_SECRET not in str(ei.value)
    assert "ValueError" in str(ei.value)

