"""Native middleware contract tests using real registrations and reducers."""

from __future__ import annotations

import ast
import inspect
import sys
from asyncio import CancelledError
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import FrozenInstanceError
from pathlib import Path
from threading import Barrier, Event, get_ident
from types import SimpleNamespace

import pytest

from hermes_cli import middleware as native
from hermes_cli import plugins
from hermes_sdk import middleware as m


@pytest.fixture
def manager(monkeypatch):
    manager = plugins.PluginManager()
    manager._discovered = True  # No discovery of unrelated plugins.
    monkeypatch.setattr(plugins, "get_plugin_manager", lambda: manager)
    return manager


@pytest.fixture
def ctx(manager):
    context = plugins.PluginContext(
        plugins.PluginManifest(name="sdk-middleware"), manager
    )
    yield context
    manager.unload(context.plugin_id)
    assert not any(manager._middleware.values())


class Transport:
    def __deepcopy__(self, memo):
        raise TypeError("transport cannot be copied")


def test_tokens_match_native_contract():
    assert m.MIDDLEWARE == {
        "tool_request": m.tool_request,
        "llm_request": m.llm_request,
        "tool_execution": m.tool_execution,
        "llm_execution": m.llm_execution,
    }
    assert m.MIDDLEWARE.keys() == native.VALID_MIDDLEWARE
    for kind, token in m.MIDDLEWARE.items():
        assert token.name == kind
        assert token.contract_id == token.key == f"plugins.middleware.{kind}"
        assert isinstance(token, m.Rewrite if kind.endswith("_request") else m.Around)


@pytest.mark.parametrize("filename", ["middleware.py", "_mw_projection.py"])
def test_sdk_imports_are_stdlib_or_local_projection(filename):
    source = Path(m.__file__).with_name(filename).read_text(encoding="utf-8")
    for node in ast.walk(ast.parse(source, feature_version=(3, 11))):
        if isinstance(node, ast.Import):
            assert all(
                alias.name.split(".")[0] in sys.stdlib_module_names
                for alias in node.names
            )
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                assert (node.level, node.module) == (1, "_mw_projection")
            else:
                assert (
                    node.module and node.module.split(".")[0] in sys.stdlib_module_names
                )


def test_tool_legacy_sdk_legacy(ctx):
    steps = []
    events = []

    def rewrite(event):
        events.append(event)
        return m.ReplaceArgs({"text": event.args["text"] + "B"}, reason="edit")

    def wrap(event, call):
        steps.append("B+")
        events.append(event)
        result = call({"text": event.args["text"] + "!"})
        steps.append("B-")
        return m.Return({"text": result.value["text"] + "?"})

    def legacy(label):
        def wrapper(next_call):
            steps.append(label + "+")
            result = next_call()
            steps.append(label + "-")
            return result

        return wrapper

    def first(args):
        return {"args": {"text": args["text"] + "A", "drop": True}, "source": "A"}

    def last(args):
        steps.append(tuple(args))
        return {"args": {"text": args["text"] + "C"}, "source": "C"}

    for cb in (first, m.tool_request.adapt(rewrite), last):
        ctx.register_middleware("tool_request", cb)
    for cb in (legacy("A"), m.tool_execution.adapt(wrap), legacy("C")):
        ctx.register_middleware("tool_execution", cb)
    result = native.apply_tool_request_middleware(
        "echo",
        {"text": "relay"},
        original_args={"text": "original"},
        skip_relay=True,
        session_id="session",
        task_id="task",
        tool_call_id="call",
        conversation_id="chat",
    )
    assert result.trace == [{"source": "A"}, {"reason": "edit"}, {"source": "C"}]
    value = native.run_tool_execution_middleware(
        "echo",
        result.payload,
        lambda args: steps.append(args) or args,
        original_args=result.original_payload,
        route="inline",
        turn_id="turn",
        middleware_trace=result.trace,
    )
    assert value == {"text": "relayABC!?"}
    assert steps == [
        ("text",),
        "A+",
        "B+",
        "C+",
        {"text": "relayABC!"},
        "C-",
        "B-",
        "A-",
    ]
    edit, execution = events
    assert type(edit) is m.ToolRequest and edit.tool_name == "echo"
    assert (edit.session_id, edit.task_id, edit.tool_call_id, edit.conversation_id) == (
        "session",
        "task",
        "call",
        "chat",
    )
    assert edit.args == {"text": "relayA", "drop": True}
    assert edit.original_args == execution.original_args == {"text": "original"}
    assert type(execution) is m.ToolExecution and execution.route == "inline"
    assert execution.turn_id == "turn" and execution.args == {"text": "relayABC"}
    assert execution.middleware_trace == tuple(
        m.TraceEntry(**item) for item in result.trace
    )


def test_model_legacy_sdk_legacy_with_shallow_copy_fallback(ctx):
    client = Transport()
    raw = {
        "model": "m",
        "client": client,
        "messages": [{"content": "base"}],
        "extra_headers": {"header": "private"},
        "temperature": 0,
        "stream": False,
    }
    events = []
    steps = []
    response = object()

    def first(request):
        steps.append(request["messages"] is raw["messages"])
        return {"request": {**request, "model": "A"}, "source": "A"}

    def rewrite(event):
        events.append(event)
        return m.ReplaceRequest(
            {
                "model": "B",
                "messages": event.request["messages"],
                "temperature": None,
                "stop": [],
            },
            source="B",
            name="edit",
        )

    def last(request, original_request):
        steps.append((tuple(request), request["model"], original_request["model"]))
        request["messages"][0]["content"] = "changed"
        return {"request": {**request, "model": "C"}}

    def outer(next_call, request):
        steps.append("outer+")
        answer = next_call({**request, "model": "outer"})
        steps.append("outer-")
        return answer

    def wrap(event, call):
        events.append(event)
        forwarded = call({"model": "inner", "messages": event.request["messages"]})
        steps.append(forwarded.value)
        return forwarded

    def inner(request, next_call):
        steps.append(request)
        return next_call()

    for cb in (first, m.llm_request.adapt(rewrite), last):
        ctx.register_middleware("llm_request", cb)
    for cb in (outer, m.llm_execution.adapt(wrap), inner):
        ctx.register_middleware("llm_execution", cb)
    result = native.apply_llm_request_middleware(
        raw,
        base_url="private",
        unknown=client,
        api_call_count=0,
        session_id="",
    )
    assert result.changed and result.trace == [
        {"source": "A"},
        {"source": "B", "name": "edit"},
        {"source": "plugin"},
    ]
    assert result.payload["model"] == "C" and result.payload["temperature"] is None
    assert raw["messages"] == [{"content": "base"}]
    answer = native.run_llm_execution_middleware(
        result.payload,
        lambda payload: steps.append("terminal") or response,
        original_request=result.original_payload,
        middleware_trace=result.trace,
        api_request_id="attempt",
    )
    assert answer is response
    assert steps == [
        True,
        (
            ("model", "client", "messages", "extra_headers", "temperature", "stop"),
            "B",
            "m",
        ),
        "outer+",
        {
            "model": "inner",
            "client": client,
            "messages": [{"content": "changed"}],
            "extra_headers": raw["extra_headers"],
        },
        "terminal",
        m.Unavailable("no response codec"),
        "outer-",
    ]
    edit, execution = events
    assert type(edit) is m.ModelRequest and type(execution) is m.ModelExecution
    assert (
        edit.api_call_count == 0
        and edit.session_id is None
        and "private" not in repr(edit)
    )
    assert edit.request["model"] == "A" and edit.request["stream"] is False
    assert (
        execution.request["model"] == "outer" and execution.api_request_id == "attempt"
    )
    assert execution.middleware_trace[1] == m.TraceEntry(source="B", name="edit")
    assert edit.original_request == execution.original_request
    raw["messages"][0]["content"] = "later"
    for view in (edit.request, edit.original_request, execution.original_request):
        assert tuple(view) == ("model", "messages", "temperature", "stream")
        assert view["messages"] == ({"content": "base"},)
        with pytest.raises(TypeError):
            view["messages"][0]["content"] = "mutate"
    with pytest.raises(FrozenInstanceError):
        edit.model = "mutate"


@pytest.mark.parametrize(
    "action",
    [
        None,
        {"request": {}},
        m.ReplaceArgs({}),
        m.ReplaceRequest({"client": 1}),
        m.ReplaceRequest({"top_p": float("nan")}),
    ],
)
def test_invalid_or_declined_rewrite_keeps_input(ctx, action):
    seen = []
    ctx.register_middleware(
        "llm_request", m.llm_request.adapt(lambda e: seen.append(e) or action)
    )
    ctx.register_middleware("llm_request", lambda request: seen.append(request))
    raw = {"model": "m", "client": Transport()}
    result = native.apply_llm_request_middleware(raw)
    assert len(seen) == 2 and seen[1] == raw == result.payload
    assert not result.changed and not result.trace


def test_equivalent_rewrite_still_contributes_a_trace(ctx):
    ctx.register_middleware(
        "llm_request",
        m.llm_request.adapt(lambda event: m.ReplaceRequest(event.request)),
    )
    raw = {"model": "m", "client": Transport(), "messages": [{"role": "user"}]}
    result = native.apply_llm_request_middleware(raw)
    assert result.changed and result.trace == [{"source": "plugin"}]
    assert result.payload == raw and result.payload["messages"] is not raw["messages"]


def test_unprojectable_required_data_skips_callback(ctx):
    seen = []
    ctx.register_middleware("llm_request", m.llm_request.adapt(seen.append))
    raw = {"input": [Transport()]}
    result = native.apply_llm_request_middleware(raw)
    assert not seen and not result.changed and result.payload == raw


@pytest.fixture(
    params=[m.tool_execution, m.llm_execution], ids=lambda token: token.name
)
def execution(request, ctx):
    token = request.param

    def bind(fn, **options):
        return ctx.register_middleware(token.name, token.adapt(fn, **options))

    def run(terminal):
        if token is m.tool_execution:
            return native.run_tool_execution_middleware("echo", {}, terminal)
        return native.run_llm_execution_middleware(
            {}, terminal, provider="local", api_mode="chat"
        )

    return bind, run, token


@pytest.mark.parametrize(
    "mode", ["once", "short", "before", "after", "twice", "forged", "bare"]
)
def test_single_use_and_expiration(execution, manager, mode):
    bind, run, token = execution
    retained = []
    calls = []
    answer = {"nested": [1]}

    def handler(event, call):
        retained.append(call)
        if mode == "short":
            return m.Return(None if token is m.tool_execution else {})
        if mode == "before":
            raise InterruptedError("wrapper failed")
        if mode == "bare":
            return None
        forward = call()
        if mode == "after":
            raise ValueError("wrapper failed")
        if mode == "twice":
            return call()
        if mode == "forged":
            return m.Forward(forward.value)
        return forward

    codec = m.ResponseCodec("local", "chat", lambda value: {}, lambda view: None)
    bind(handler, codec=codec)
    value = run(lambda payload: calls.append(payload) or answer)
    assert value is (None if mode == "short" else answer)
    with pytest.raises(RuntimeError, match="continuation"):
        retained[0]()
    assert calls == ([] if mode == "short" else [{}])
    diagnostics = [key[-1] for key in manager._hook_failures_reported]
    if mode in ("forged", "bare"):
        assert any("expected Return" in msg for msg in diagnostics)
    elif mode == "twice":
        assert any("continuation" in msg for msg in diagnostics)
    elif mode in ("once", "short"):
        assert not diagnostics


def test_legacy_late_first_call_is_unchanged(ctx):
    legacy = []
    calls = []
    ctx.register_middleware(
        "tool_execution", lambda next_call: legacy.append(next_call)
    )
    assert native.run_tool_execution_middleware("echo", {}, calls.append) is None
    assert calls == []
    legacy[0]()
    assert calls == [{}]


def test_next_rejects_invalid_replacement_before_entry(execution):
    bind, run, _ = execution
    calls = []
    rejected = []

    def handler(event, call):
        try:
            call({"model": object()})
        except ValueError:
            rejected.append("invalid")
        return call({"model": "retry"})

    bind(handler)
    # The invalid first use consumes Next. Native pre-entry fallback runs once
    # with the original payload, not the second replacement.
    run(calls.append)
    assert rejected == ["invalid"] and calls == [{}]


def test_wrong_frame_competing_threads_and_stale_forward(execution, manager):
    bind, run, _ = execution
    calls = []
    kept = []
    rejected = []
    original_thread = get_ident()
    ready = Barrier(2, timeout=5)

    def terminal(payload):
        calls.append(get_ident())
        return Transport()

    def foreign_call():
        if get_ident() != original_thread:
            ready.wait()
        try:
            kept[0]()
        except RuntimeError:
            return "denied"
        return "entered"

    def handler(event, call):
        if not kept:
            kept.append(call)
            with ThreadPoolExecutor(2) as pool:
                rivals = [
                    pool.submit(copy_context().run, foreign_call) for _ in range(2)
                ]
                rejected.extend(f.result(timeout=5) for f in rivals)
            run(terminal)
            return call()
        if len(kept) == 1:
            rejected.append(copy_context().run(foreign_call))
            kept.append(call())
        return kept[1]

    bind(handler)
    assert isinstance(run(terminal), Transport)
    assert rejected == ["denied"] * 3 and calls == [original_thread] * 2
    assert isinstance(kept[1].value, m.Unavailable)
    assert not manager._hook_failures_reported
    assert isinstance(run(terminal), Transport)
    assert calls == [original_thread] * 3
    assert any("expected Return" in key[-1] for key in manager._hook_failures_reported)


@pytest.mark.parametrize("cancel", [False, True])
def test_downstream_failure_identity_without_replay(execution, cancel):
    bind, run, _ = execution
    error = CancelledError() if cancel else LookupError("owner detail")
    calls = []
    signals = []

    def terminal(payload):
        calls.append(payload)
        raise error

    def handler(event, call):
        try:
            return call()
        except CancelledError:
            signals.append("stopped")
            return m.Return("cannot suppress owner cancellation")
        except m.DownstreamFailed as exc:
            signals.append((str(exc), exc.__context__))
            raise ValueError("secondary failure") from None

    bind(handler)
    with pytest.raises(type(error)) as caught:
        run(terminal)
    assert caught.value is error and calls == [{}]
    assert signals == (
        ["stopped"] if cancel else [("downstream execution failed", None)]
    )


@pytest.mark.parametrize("entered", [False, True])
def test_inflight_owner_unload(execution, manager, ctx, entered):
    bind, run, _ = execution
    paused, resume = Event(), Event()
    kept = []
    calls = []

    def pending(event, call):
        kept.append(call)
        if entered:
            call()
        paused.set()
        if not resume.wait(5):
            raise TimeoutError("test did not resume")
        return m.Return("stale") if entered else call()

    handle = bind(pending, active=lambda: handle.active)
    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(run, calls.append)
        try:
            assert paused.wait(5)
            assert manager.unload(ctx.plugin_id) and not handle.active
        finally:
            resume.set()
        with pytest.raises(CancelledError):
            future.result(timeout=5)
    with pytest.raises(RuntimeError):
        kept[0]()
    assert calls == ([{}] if entered else [])


def test_expired_owner_prevents_native_error_fallback(execution):
    bind, run, _ = execution
    live = Event()
    live.set()
    calls = []

    def handler(event, call):
        live.clear()
        raise InterruptedError("would otherwise fall through")

    bind(handler, active=live.is_set)
    with pytest.raises(CancelledError):
        run(calls.append)
    assert calls == []


def test_rewrite_lease_revoked_before_result(ctx):
    def rewrite(event):
        handle.dispose()
        return m.ReplaceArgs({"stale": True})

    handle = ctx.register_middleware(
        "tool_request", m.tool_request.adapt(rewrite, active=lambda: handle.active)
    )
    with pytest.raises(CancelledError):
        native.apply_tool_request_middleware("echo", {})


@pytest.mark.parametrize(
    "mode", ["forward", "post", "short", "mismatch", "invalid", "opaque"]
)
def test_owner_response_codec(ctx, manager, mode):
    raw = SimpleNamespace(items=[{"text": "original"}])
    observed = []
    calls = []

    def project(reply):
        if mode == "opaque":
            raise ValueError("private provider error")
        return {"items": reply.items}

    def decode(view):
        if "items" not in view:
            raise ValueError("private decoder error")
        return SimpleNamespace(items=view["items"])

    def wrapper(event, call):
        if mode == "short":
            return m.Return({"items": []})
        result = call()
        observed.append(result.value)
        if mode == "post":
            return m.Return(result.value)
        if mode in ("invalid", "mismatch"):
            return m.Return({"items": []} if mode == "mismatch" else {})
        return result

    codec = m.ResponseCodec("local", "chat", project, decode)
    ctx.register_middleware(
        "llm_execution", m.llm_execution.adapt(wrapper, codec=codec)
    )
    reply = native.run_llm_execution_middleware(
        {},
        lambda payload: calls.append(payload) or raw,
        provider="other" if mode == "mismatch" else "local",
        api_mode="chat",
    )
    assert calls == ([] if mode == "short" else [{}])
    if mode in ("post", "short"):
        assert reply is not raw and reply.items == (
            [] if mode == "short" else raw.items
        )
        assert reply.items is not raw.items
    else:
        assert reply is raw
    if mode in ("mismatch", "opaque"):
        assert isinstance(observed[0], m.Unavailable)
    elif mode != "short":
        with pytest.raises(TypeError):
            observed[0]["items"][0]["text"] = "mutate"
    assert "private" not in str(manager._hook_failures_reported)
    if mode == "invalid":
        assert any(
            key[-1] == "invalid model replacement"
            for key in manager._hook_failures_reported
        )


@pytest.mark.parametrize("kind", sorted(native.VALID_MIDDLEWARE))
def test_sync_only_at_binding_and_invocation(kind, ctx, manager):
    async def asynchronous(*args):
        return None

    class AsyncCallable:
        __call__ = asynchronous

    for fn in (asynchronous, AsyncCallable()):
        with pytest.raises(TypeError, match="synchronous"):
            m.adapt(kind, fn)
    pending = asynchronous()
    callback = m.adapt(kind, lambda *args: pending)
    ctx.register_middleware(kind, callback)
    if kind == "tool_request":
        assert not native.apply_tool_request_middleware("echo", {}).changed
    elif kind == "llm_request":
        assert not native.apply_llm_request_middleware({}).changed
    elif kind == "tool_execution":
        assert (
            native.run_tool_execution_middleware("echo", {}, lambda args: "tool")
            == "tool"
        )
    else:
        assert (
            native.run_llm_execution_middleware({}, lambda request: "model") == "model"
        )
    assert inspect.getcoroutinestate(pending) == inspect.CORO_CLOSED
    assert any("synchronous" in key[-1] for key in manager._hook_failures_reported)


def test_invalid_registrations():
    with pytest.raises(TypeError):
        m.adapt("tool_request", lambda event, call: call())
    with pytest.raises(TypeError):
        m.adapt("llm_execution", lambda event: None)
    with pytest.raises(ValueError):
        m.adapt("not_a_kind", lambda event: None)
