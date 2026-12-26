"""An abandoned concurrent worker cannot publish another terminal outcome."""
import json
import threading
import time
from types import SimpleNamespace

import pytest

from tests.agent.test_sequential_tool_timeout import _make_agent
from tools.registry import registry


@pytest.mark.parametrize("pause_at", ["handler", "after_dispatch"])
def test_late_worker_has_one_committed_terminal_event(tmp_path, monkeypatch, pause_at):
    import agent.tool_executor as executor
    from hermes_cli import lifecycle
    from agent import daemon_pool

    agent = _make_agent(tmp_path)
    entered, release = threading.Event(), threading.Event()
    events, futures = [], []
    clock = SimpleNamespace(value=0.0)
    monkeypatch.setattr(executor, "time", SimpleNamespace(monotonic=lambda: clock.value, time=time.time))
    monkeypatch.setattr(executor, "_resolve_concurrent_tool_timeout", lambda: 420.0)
    monkeypatch.setattr(lifecycle, "has_hook", lambda _name: True)
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda hook, **kw: (
        events.append(kw) if hook == "post_tool_call" else []
    ))
    real_pool = daemon_pool.DaemonThreadPoolExecutor

    class TrackedPool(real_pool):
        def submit(self, fn, *args, **kwargs):
            f = super().submit(fn, *args, **kwargs)
            futures.append(f)
            return f

    monkeypatch.setattr(daemon_pool, "DaemonThreadPoolExecutor", TrackedPool)

    def pause():
        entered.set()
        assert release.wait(5)

    def handler(args, **kwargs):
        if pause_at == "handler":
            pause()
        return json.dumps({"result": "late"})

    name = "late_terminal_probe"
    registry.register(name=name, toolset=name, schema={"name": name, "parameters": {"type": "object"}}, handler=handler)
    agent.valid_tool_names = {name}
    original_dispatch = executor._ConcurrentBatch._dispatch_worker

    def dispatch(*args, **kwargs):
        result = original_dispatch(*args, **kwargs)
        if pause_at == "after_dispatch":
            pause()
        return result

    monkeypatch.setattr(executor._ConcurrentBatch, "_dispatch_worker", dispatch)
    original_await = executor._ConcurrentBatch.await_completion

    def await_completion(*args, **kwargs):
        assert entered.wait(5)
        clock.value = 421.0
        return original_await(*args, **kwargs)

    monkeypatch.setattr(executor._ConcurrentBatch, "await_completion", await_completion)
    call = SimpleNamespace(id="late-1", function=SimpleNamespace(name=name, arguments="{}"))
    messages = []
    try:
        executor.execute_tool_calls_concurrent(agent, SimpleNamespace(tool_calls=[call]), messages, "task")
        assert len(messages) == 1
        assert "timed out after 420.0s" in messages[0]["content"]
        release.set()
        for future in futures:
            future.result(timeout=5)
        own = [e for e in events if e.get("tool_call_id") == "late-1"]
        assert len(own) == 1
        # Preserve already-fired post-before-transform semantics. If dispatch has
        # finished, its success event cannot be retracted when outer work stalls.
        assert own[0]["error_type"] == ("tool_timeout" if pause_at == "handler" else None)
        assert not agent._tool_worker_threads
    finally:
        release.set()
        for future in futures:
            future.result(timeout=5)
        registry.deregister(name)


def test_sibling_landed_early_keeps_one_terminal_event_per_call(tmp_path, monkeypatch):
    """A fast sibling's result is saved as soon as it finishes, ahead of the slow call the batch
    later times out: the synthesized timeout is still that call's one terminal event."""
    import agent.tool_executor as executor
    from hermes_cli import lifecycle
    from agent import daemon_pool

    agent = _make_agent(tmp_path)
    entered, release = threading.Event(), threading.Event()
    events, futures, flushed = [], [], []
    clock = SimpleNamespace(value=0.0)
    monkeypatch.setattr(executor, "time", SimpleNamespace(monotonic=lambda: clock.value, time=time.time))
    monkeypatch.setattr(executor, "_resolve_concurrent_tool_timeout", lambda: 420.0)
    monkeypatch.setattr(lifecycle, "has_hook", lambda _name: True)
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda hook, **kw: (
        events.append(kw) if hook == "post_tool_call" else []
    ))
    real_flush = agent._flush_messages_to_session_db
    monkeypatch.setattr(agent, "_flush_messages_to_session_db", lambda rows, **kw: (
        flushed.append([r.get("tool_call_id") for r in rows if r.get("role") == "tool"]), real_flush(rows, **kw))[1])

    class TrackedPool(daemon_pool.DaemonThreadPoolExecutor):
        def submit(self, fn, *args, **kwargs):
            futures.append(super().submit(fn, *args, **kwargs))
            return futures[-1]

    monkeypatch.setattr(daemon_pool, "DaemonThreadPoolExecutor", TrackedPool)

    def slow(args, **kwargs):
        entered.set()
        assert release.wait(5)
        return json.dumps({"result": "late"})

    slow_name, fast_name = "early_sibling_slow", "early_sibling_fast"
    for name, handler in ((slow_name, slow), (fast_name, lambda args, **kw: json.dumps({"result": "fast"}))):
        registry.register(name=name, toolset=name, schema={"name": name, "parameters": {"type": "object"}},
                          handler=handler)
    agent.valid_tool_names = {slow_name, fast_name}
    original_await = executor._ConcurrentBatch.await_completion

    def await_completion(batch, *args, **kwargs):
        assert entered.wait(5)
        futures[1].result(timeout=5)  # the sibling finished before the deadline passes
        clock.value = 421.0
        return original_await(batch, *args, **kwargs)

    monkeypatch.setattr(executor._ConcurrentBatch, "await_completion", await_completion)
    calls = [SimpleNamespace(id=cid, function=SimpleNamespace(name=name, arguments="{}"))
             for cid, name in (("slow-1", slow_name), ("fast-2", fast_name))]
    messages = []
    try:
        executor.execute_tool_calls_concurrent(agent, SimpleNamespace(tool_calls=calls), messages, "task")
        assert [m["tool_call_id"] for m in messages] == ["slow-1", "fast-2"]
        assert "timed out after 420.0s" in messages[0]["content"]
        assert any(ids == ["fast-2"] for ids in flushed), "the sibling was saved before the slow call landed"
        release.set()
        for future in futures:
            future.result(timeout=5)
        assert [e.get("error_type") for e in events if e.get("tool_call_id") == "slow-1"] == ["tool_timeout"]
        assert len([e for e in events if e.get("tool_call_id") == "fast-2"]) == 1
    finally:
        release.set()
        for future in futures:
            future.result(timeout=5)
        registry.deregister(slow_name)
        registry.deregister(fast_name)


def test_nested_dispatch_with_own_call_id_keeps_outer_terminal_event(tmp_path, monkeypatch):
    """The claim is per outer call: a nested dispatch under its own call id (as a connector
    batch entry ``<id>#<n>``) neither takes nor shares the outer call's one terminal event."""
    import agent.tool_executor as executor
    from hermes_cli import lifecycle
    from tools import calls as call_path

    agent = _make_agent(tmp_path)
    events = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda _name: True)
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda hook, **kw: (
        events.append(kw.get("tool_call_id")) if hook == "post_tool_call" else []
    ))
    inner, outer = "nested_own_id_inner", "nested_own_id_outer"
    registry.register(name=inner, toolset=inner, schema={"name": inner, "parameters": {"type": "object"}},
                      handler=lambda args, **kwargs: json.dumps({"result": "inner"}))

    def handler(args, **kwargs):
        return call_path.handle_function_call(inner, {}, task_id=kwargs.get("task_id"), tool_call_id="own-1#0")

    registry.register(name=outer, toolset=outer, schema={"name": outer, "parameters": {"type": "object"}},
                      handler=handler)
    agent.valid_tool_names = {outer}
    call = SimpleNamespace(id="own-1", function=SimpleNamespace(name=outer, arguments="{}"))
    messages = []
    try:
        executor.execute_tool_calls_concurrent(agent, SimpleNamespace(tool_calls=[call]), messages, "task")
        assert events == ["own-1#0", "own-1"]
        assert json.loads(messages[0]["content"]) == {"result": "inner"}
    finally:
        registry.deregister(inner)
        registry.deregister(outer)


def test_nested_call_tool_under_the_outer_id_keeps_outer_terminal_event(tmp_path, monkeypatch):
    """``ctx.call_tool`` re-enters checked execution under the caller's own ids: the nested call
    reports its own event and never takes the outer call's one terminal event."""
    import agent.tool_executor as executor
    from hermes_cli import lifecycle
    from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest

    agent = _make_agent(tmp_path)
    events = []
    monkeypatch.setattr(lifecycle, "has_hook", lambda _name: True)
    monkeypatch.setattr(lifecycle, "invoke_hook", lambda hook, **kw: (
        events.append((kw.get("tool_name"), kw.get("tool_call_id"))) if hook == "post_tool_call" else []
    ))
    ctx = PluginContext(PluginManifest(name="nested-same-id-plugin", source="user"), PluginManager())
    inner, outer = "nested_same_id_inner", "nested_same_id_outer"
    registry.register(name=inner, toolset=inner, schema={"name": inner, "parameters": {"type": "object"}},
                      handler=lambda args, **kwargs: json.dumps({"result": "inner"}))
    registry.register(name=outer, toolset=outer, schema={"name": outer, "parameters": {"type": "object"}},
                      handler=lambda args, **kwargs: json.dumps(ctx.call_tool(inner, {})))
    agent.valid_tool_names = {outer, inner}
    call = SimpleNamespace(id="same-1", function=SimpleNamespace(name=outer, arguments="{}"))
    messages = []
    try:
        executor.execute_tool_calls_concurrent(agent, SimpleNamespace(tool_calls=[call]), messages, "task")
        assert json.loads(messages[0]["content"]) == {"result": "inner"}
        assert events == [(inner, "same-1"), (outer, "same-1")]
    finally:
        registry.deregister(inner)
        registry.deregister(outer)


@pytest.mark.parametrize("inline", [False, True])
def test_real_concurrent_executor_preserves_post_before_transform(tmp_path, monkeypatch, inline):
    import agent.tool_executor as executor
    from hermes_cli import lifecycle
    agent = _make_agent(tmp_path)
    order = []
    def hook(name, **kwargs):
        if name == "post_tool_call":
            order.append("post")
        if name == "transform_tool_result":
            order.append("transform")
            return ["after-post" if order == ["post", "transform"] else "WRONG ORDER"]
        return []
    monkeypatch.setattr(lifecycle, "has_hook", lambda name: True)
    monkeypatch.setattr(lifecycle, "invoke_hook", hook)
    name = "todo_list" if inline else "terminal_order_probe"
    if inline:
        monkeypatch.setattr("tools.todo_tool.todo_tool", lambda **kwargs: "original")
    else:
        registry.register(name=name, toolset=name, schema={"name": name, "parameters": {"type": "object"}},
                          handler=lambda args, **kwargs: "original")
    agent.valid_tool_names = {name}
    call = SimpleNamespace(id="order-1", function=SimpleNamespace(name=name, arguments="{}"))
    messages = []
    try:
        executor.execute_tool_calls_concurrent(agent, SimpleNamespace(tool_calls=[call]), messages, "task")
        assert order == ["post", "transform"]
        assert messages[0]["content"] == "after-post"
    finally:
        if not inline:
            registry.deregister(name)
