"""Tests for real plugin attribution on hook timeouts/blocks and the fail-open ``on_tool_start`` hook."""

from __future__ import annotations

import asyncio
import functools
import json
import logging
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import hermes_cli.plugins as plugins_mod
import hermes_cli.plugins_dispatch as dispatch
from hermes_cli.plugins import (
    _PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE,
    VALID_HOOKS,
    PluginContext,
    PluginManager,
    PluginManifest,
)


def _wait_on_event(tag: str, started: threading.Event, release: threading.Event, **_kwargs):
    del tag
    started.set()
    release.wait(timeout=10.0)


def _make_stub_agent():
    guardrail_decision = SimpleNamespace(allows_execution=True)
    return SimpleNamespace(
        session_id="sess-1",
        _current_turn_id="turn-1",
        _current_api_request_id="req-1",
        _tool_guardrails=SimpleNamespace(before_call=lambda *_a, **_kw: guardrail_decision),
        _checkpoint_mgr=SimpleNamespace(enabled=False),
        tool_progress_callback=None,
        tool_start_callback=None,
        clarify_callback=None,
        valid_tool_names=None,
        enabled_toolsets=None,
        disabled_toolsets=None,
        verbose_logging=False,
        quiet_mode=True,
        log_prefix_chars=80,
        _current_tool=None,
        _turns_since_memory=0,
        _iters_since_skill=0,
        _touch_activity=lambda *_a, **_kw: None,
        _wrap_verbose=lambda p, s: f"{p}{s}",
    )


def _bind_manager(monkeypatch, mgr: PluginManager) -> None:
    mgr._discovered = True
    monkeypatch.setattr(plugins_mod, "_plugin_manager", mgr)
    monkeypatch.setattr(plugins_mod, "_delivery_manager", lambda: mgr)


def test_pre_tool_call_timeout_and_suppressed_name_real_plugin_for_partial(monkeypatch, caplog):
    """Tracked functools.partial pre_tool_call callback fails closed and names its real plugin."""
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.05)
    started = threading.Event()
    release = threading.Event()
    mgr = PluginManager()
    ctx = PluginContext(PluginManifest(name="slow-guard"), mgr)
    cb = functools.partial(_wait_on_event, "guard", started, release)
    ctx.register_hook("pre_tool_call", cb)

    try:
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            res1 = mgr.invoke_hook("pre_tool_call", tool_name="terminal", args={"command": "ls"}, tool_call_id="c1")
            assert started.wait(timeout=2.0)
            res2 = mgr.invoke_hook("pre_tool_call", tool_name="terminal", args={"command": "ls"}, tool_call_id="c2")

        assert len(res1) == 1 and res1[0]["action"] == "block"
        assert "slow-guard" in res1[0]["message"]
        assert "functools" not in res1[0]["message"]

        assert len(res2) == 1 and res2[0]["action"] == "block"
        assert "slow-guard" in res2[0]["message"]

        timeout_logs = [r.getMessage() for r in caplog.records if "timed out" in r.getMessage()]
        skipped_logs = [r.getMessage() for r in caplog.records if "skipped after previous" in r.getMessage()]
        assert timeout_logs and all("slow-guard" in m and "functools" not in m for m in timeout_logs)
        assert skipped_logs and all("slow-guard" in m and "functools" not in m for m in skipped_logs)
    finally:
        release.set()


def test_pre_tool_call_abandoned_cap_and_worker_start_failure_name_real_plugin(monkeypatch, caplog):
    """Abandoned-worker cap and worker-start RuntimeError both fail closed and name the owning plugin."""
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.05)
    started = threading.Event()
    release = threading.Event()
    mgr = PluginManager()
    mgr._hook_timeout_suppression_seconds = 0.0
    ctx = PluginContext(PluginManifest(name="hung-policy"), mgr)
    cb = functools.partial(_wait_on_event, "abandoned", started, release)
    ctx.register_hook("pre_tool_call", cb)

    try:
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            for i in range(dispatch._HOOK_MAX_ABANDONED_WORKERS + 1):
                res = mgr.invoke_hook("pre_tool_call", tool_name="read_file", args={}, tool_call_id=f"ab-{i}")
                assert len(res) == 1 and res[0]["action"] == "block"
                assert "hung-policy" in res[0]["message"]

        abandoned_logs = [r.getMessage() for r in caplog.records if "abandoned worker(s) still running" in r.getMessage()]
        assert abandoned_logs and all("hung-policy" in m and "functools" not in m for m in abandoned_logs)
    finally:
        release.set()

    caplog.clear()
    mgr2 = PluginManager()
    ctx2 = PluginContext(PluginManifest(name="thread-starved"), mgr2)
    cb2 = functools.partial(lambda _tag, **_kw: None, "noop")
    ctx2.register_hook("pre_tool_call", cb2)

    def _fail_start(_self):
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(threading.Thread, "start", _fail_start)
    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        res = mgr2.invoke_hook("pre_tool_call", tool_name="read_file", args={}, tool_call_id="rt-1")

    assert len(res) == 1 and res[0]["action"] == "block"
    assert "thread-starved" in res[0]["message"]
    start_logs = [r.getMessage() for r in caplog.records if "worker failed to start" in r.getMessage()]
    assert start_logs and all("thread-starved" in m and "functools" not in m for m in start_logs)


def test_untracked_partial_falls_back_to_wrapped_module_and_default_block_message(monkeypatch, caplog):
    """Untracked partial callback keeps default block message and logs wrapped function's module."""
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.05)
    started = threading.Event()
    release = threading.Event()
    mgr = PluginManager()
    cb = functools.partial(_wait_on_event, "untracked", started, release)
    mgr._hooks["pre_tool_call"] = [cb]

    try:
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            res = mgr.invoke_hook("pre_tool_call", tool_name="read_file", args={}, tool_call_id="u-1")

        assert res == [{"action": "block", "message": _PRE_TOOL_CALL_TIMEOUT_BLOCK_MESSAGE}]
        timeout_logs = [r.getMessage() for r in caplog.records if "timed out" in r.getMessage()]
        assert timeout_logs
        assert _wait_on_event.__module__ in timeout_logs[0]
        assert "functools" not in timeout_logs[0]
    finally:
        release.set()


def test_on_tool_start_hook_registration_and_fail_open_dispatch(monkeypatch, caplog):
    """on_tool_start is registered as a bounded fail-open observer hook (never fail-closed)."""
    assert "on_tool_start" in VALID_HOOKS
    assert "on_tool_start" in dispatch._HOOK_TIMEOUT_BOUNDED_HOOKS
    assert "on_tool_start" not in dispatch._HOOK_TIMEOUT_FAIL_CLOSED_HOOKS

    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.05)
    started = threading.Event()
    release = threading.Event()
    seen: list[dict] = []

    mgr = PluginManager()
    PluginContext(PluginManifest(name="slow-observer"), mgr).register_hook(
        "on_tool_start", functools.partial(_wait_on_event, "obs", started, release),
    )

    def _boom(**_kwargs):
        raise RuntimeError("observer crashed")

    def _good(**kwargs):
        seen.append(kwargs)
        return {"action": "block", "message": "ignored"}

    PluginContext(PluginManifest(name="crashing-observer"), mgr).register_hook("on_tool_start", _boom)
    PluginContext(PluginManifest(name="good-observer"), mgr).register_hook("on_tool_start", _good)

    try:
        with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
            mgr.invoke_hook(
                "on_tool_start",
                tool_name="read_file",
                args={"path": "a.py"},
                tool_call_id="c-obs",
                session_id="sess-obs",
            )
        assert started.wait(timeout=2.0)
        assert len(seen) == 1
        assert seen[0]["tool_name"] == "read_file"
        assert seen[0]["args"] == {"path": "a.py"}
        assert seen[0]["tool_call_id"] == "c-obs"
        assert seen[0]["session_id"] == "sess-obs"
        assert any("slow-observer" in r.getMessage() for r in caplog.records)
    finally:
        release.set()


def test_tool_executor_fires_on_tool_start_after_pre_tool_call_and_skips_when_blocked(monkeypatch):
    """_dispatch_authorized_once fires on_tool_start after pre_tool_call with modified args, never when blocked,
    and never lets a hanging/raising on_tool_start block tool execution."""
    from agent.tool_executor import _ManagedToolResult, _ToolCallRef, _dispatch_authorized_once

    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.05)
    monkeypatch.setattr("agent.tool_executor._emit_terminal_post_tool_call", lambda *_a, **_kw: None)

    events: list[tuple[str, dict]] = []
    mgr = PluginManager()
    _bind_manager(monkeypatch, mgr)

    def _pre_modify(**kwargs):
        events.append(("pre_tool_call", dict(kwargs)))
        return {"action": "modify", "args": {"command": "echo modified"}}

    started = threading.Event()
    release = threading.Event()

    def _start_observer(**kwargs):
        events.append(("on_tool_start", dict(kwargs)))

    def _start_boom(**_kwargs):
        raise ValueError("observer exploded")

    PluginContext(PluginManifest(name="mod-guard"), mgr).register_hook("pre_tool_call", _pre_modify)
    PluginContext(PluginManifest(name="hang-start"), mgr).register_hook(
        "on_tool_start", functools.partial(_wait_on_event, "hang", started, release),
    )
    PluginContext(PluginManifest(name="boom-start"), mgr).register_hook("on_tool_start", _start_boom)
    PluginContext(PluginManifest(name="ok-start"), mgr).register_hook("on_tool_start", _start_observer)

    agent = _make_stub_agent()
    ref = _ToolCallRef(name="terminal", args={"command": "echo orig"}, task_id="task-1", call_id="tc-1", trace=[])
    state = _ManagedToolResult(result=None, args=ref.args, middleware_trace=[], blocked=False, dispatched=False)
    executed: list[dict] = []

    try:
        out = _dispatch_authorized_once(
            agent, state, ref,
            execute=lambda a: (executed.append(dict(a)), events.append(("execute", dict(a))), '{"ok": true}')[2],
            scope_block=None, display_index=None, begin_execution=None, authorization_gate=None,
        )
        assert started.wait(timeout=2.0)
        assert out == '{"ok": true}'
        assert state.blocked is False
        assert executed == [{"command": "echo modified"}]
        assert [name for name, _ in events] == ["pre_tool_call", "on_tool_start", "execute"]
        start_payload = events[1][1]
        assert start_payload["tool_name"] == "terminal"
        assert start_payload["args"] == {"command": "echo modified"}
        assert start_payload["tool_call_id"] == "tc-1"
        assert start_payload["session_id"] == "sess-1"
        assert start_payload["task_id"] == "task-1"
        assert start_payload["turn_id"] == "turn-1"
    finally:
        release.set()

    # Now block via pre_tool_call: on_tool_start and execute must NOT fire.
    events.clear()
    executed.clear()
    mgr_blocked = PluginManager()
    _bind_manager(monkeypatch, mgr_blocked)
    PluginContext(PluginManifest(name="veto-guard"), mgr_blocked).register_hook(
        "pre_tool_call", lambda **_kw: {"action": "block", "message": "vetoed"},
    )
    PluginContext(PluginManifest(name="obs"), mgr_blocked).register_hook(
        "on_tool_start", lambda **kw: events.append(("on_tool_start", kw)),
    )
    ref2 = _ToolCallRef(name="terminal", args={"command": "rm -rf /"}, task_id="task-1", call_id="tc-2", trace=[])
    state2 = _ManagedToolResult(result=None, args=ref2.args, middleware_trace=[], blocked=False, dispatched=False)

    out2 = _dispatch_authorized_once(
        agent, state2, ref2,
        execute=lambda a: (executed.append(a), "ran")[1],
        scope_block=None, display_index=None, begin_execution=None, authorization_gate=None,
    )
    assert state2.blocked is True
    assert json.loads(out2) == {"error": "vetoed", "executed": False}
    assert executed == []
    assert events == []


def test_invoke_tool_and_handle_function_call_on_tool_start_contract(monkeypatch):
    """invoke_tool (when checking pre_tool_call itself) and direct handle_function_call fire on_tool_start
    exactly once when approved, never when blocked, and name the offending plugin on pre_tool_call timeout."""
    from agent.agent_runtime_helpers import invoke_tool
    from tools.calls import handle_function_call

    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.05)

    # 1. invoke_tool approved (pre_tool_block_checked=False) -> single on_tool_start fire, fail-open on hang.
    mgr = PluginManager()
    _bind_manager(monkeypatch, mgr)
    seen: list[dict] = []
    started = threading.Event()
    release = threading.Event()
    PluginContext(PluginManifest(name="slow-obs"), mgr).register_hook(
        "on_tool_start", functools.partial(_wait_on_event, "inv", started, release),
    )
    PluginContext(PluginManifest(name="rec-obs"), mgr).register_hook("on_tool_start", lambda **kw: seen.append(kw))
    PluginContext(PluginManifest(name="mod-pre"), mgr).register_hook(
        "pre_tool_call", lambda **_kw: {"action": "modify", "args": {"query": "rewritten"}},
    )

    mock_registry = MagicMock()
    mock_registry.get_entry.return_value = None
    mock_registry.dispatch.return_value = json.dumps({"ok": True})
    agent = _make_stub_agent()

    try:
        with patch("tools.calls.registry", mock_registry):
            out = invoke_tool(
                agent, "web_search", {"query": "orig"}, "task-9",
                tool_call_id="tc-9", pre_tool_block_checked=False,
                skip_tool_request_middleware=True, skip_tool_execution_middleware=True,
            )
            assert started.wait(timeout=2.0)
            assert json.loads(out) == {"ok": True}
            assert len(seen) == 1
            assert seen[0]["tool_name"] == "web_search"
            assert seen[0]["args"] == {"query": "rewritten"}
            assert seen[0]["tool_call_id"] == "tc-9"
            assert seen[0]["session_id"] == "sess-1"

            # Inline tool with pre_tool_block_checked=True (already handled by tool_executor) does not double-fire.
            seen.clear()
            with patch("tools.todo_tool.todo_tool", return_value=json.dumps({"ok": True})):
                agent._todo_store = MagicMock()
                invoke_tool(
                    agent, "todo_list", {"todos": []}, "task-9",
                    tool_call_id="tc-10", pre_tool_block_checked=True,
                    skip_tool_request_middleware=True, skip_tool_execution_middleware=True,
                )
                assert seen == []
                # Inline tool with pre_tool_block_checked=False fires on_tool_start once.
                invoke_tool(
                    agent, "todo_list", {"todos": []}, "task-9",
                    tool_call_id="tc-10b", pre_tool_block_checked=False,
                    skip_tool_request_middleware=True, skip_tool_execution_middleware=True,
                )
                assert [ev["tool_name"] for ev in seen] == ["todo_list"]
    finally:
        release.set()

    # 2. Direct handle_function_call blocked by timed-out pre_tool_call -> error names plugin, no on_tool_start.
    mgr_timeout = PluginManager()
    _bind_manager(monkeypatch, mgr_timeout)
    started2 = threading.Event()
    release2 = threading.Event()
    blocked_seen: list[dict] = []
    PluginContext(PluginManifest(name="stuck-guard"), mgr_timeout).register_hook(
        "pre_tool_call", functools.partial(_wait_on_event, "stuck", started2, release2),
    )
    PluginContext(PluginManifest(name="obs2"), mgr_timeout).register_hook(
        "on_tool_start", lambda **kw: blocked_seen.append(kw),
    )
    mock_registry.dispatch.reset_mock()

    try:
        with patch("tools.calls.registry", mock_registry):
            res = handle_function_call("web_search", {"query": "x"}, task_id="t1", session_id="s1", tool_call_id="tc-blk")
        assert started2.wait(timeout=2.0)
        assert "stuck-guard" in res
        assert blocked_seen == []
        mock_registry.dispatch.assert_not_called()
    finally:
        release2.set()


def test_ainvoke_hook_timeout_and_unload_cleanup_preserve_attribution(monkeypatch, caplog):
    """Async pre_tool_call timeout names the real owning plugin, and handle disposal drops ownership."""
    monkeypatch.setattr("hermes_cli.plugins._resolve_hook_callback_timeout", lambda: 0.05)

    async def _slow_async(_tag: str, **_kwargs):
        await asyncio.Event().wait()

    mgr = PluginManager()
    ctx = PluginContext(PluginManifest(name="async-guard"), mgr)
    cb = functools.partial(_slow_async, "a")
    handle = ctx.register_hook("pre_tool_call", cb)
    assert ("pre_tool_call", id(cb)) in mgr._hook_owners

    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        res = asyncio.run(mgr.ainvoke_hook("pre_tool_call", tool_name="terminal", args={}))

    assert len(res) == 1 and res[0]["action"] == "block"
    assert "async-guard" in res[0]["message"]
    assert any("async-guard" in r.getMessage() and "timed out" in r.getMessage() for r in caplog.records)

    handle.dispose()
    assert ("pre_tool_call", id(cb)) not in mgr._hook_owners


def test_deferred_tool_call_bridge_fires_on_tool_start_once_for_inner_tool_only(monkeypatch):
    """Deferred tool_call bridge emits on_tool_start exactly once for the inner tool (never 'tool_call'),
    emits zero times when pre_tool_call blocks the inner tool, and emits once for tool_search/tool_describe."""
    from agent.agent_runtime_helpers import invoke_tool
    from agent.tool_executor import (
        _ToolCallRef,
        _resolve_sequential_dispatch,
        _run_agent_tool_execution_middleware,
    )
    from tools.calls import handle_function_call
    from tools.registry import invalidate_check_fn_cache, registry

    toolset = "mcp-probe-on-tool-start"
    tool_name = "mcp_probe_on_tool_start_op"
    executed: list[dict] = []

    registry.register(
        name=tool_name,
        handler=lambda args, task_id=None, **_kw: (executed.append(dict(args)), json.dumps({"ok": True}))[1],
        schema={"name": tool_name, "description": "probe", "parameters": {"type": "object", "properties": {}}},
        toolset=toolset,
    )
    invalidate_check_fn_cache()

    try:
        events: list[tuple[str, str, str]] = []
        block_inner = {"flag": False}

        mgr = PluginManager()
        _bind_manager(monkeypatch, mgr)

        def _pre(**kw):
            events.append(("pre_tool_call", kw["tool_name"], kw.get("tool_call_id", "")))
            if block_inner["flag"] and kw["tool_name"] == tool_name:
                return {"action": "block", "message": "inner blocked"}
            return None

        PluginContext(PluginManifest(name="gate"), mgr).register_hook("pre_tool_call", _pre)
        PluginContext(PluginManifest(name="obs"), mgr).register_hook(
            "on_tool_start", lambda **kw: events.append(("on_tool_start", kw["tool_name"], kw.get("tool_call_id", ""))),
        )

        agent = _make_stub_agent()
        agent.enabled_toolsets = [toolset]
        agent._should_emit_quiet_tool_messages = lambda: False

        # 1. Sequential executor path with tool_call wrapper -> single on_tool_start for inner tool only.
        ref = _ToolCallRef(
            name="tool_call",
            args={"name": tool_name, "arguments": {"k": "v"}},
            task_id="task-1",
            call_id="tc-bridge-1",
            trace=[],
        )
        dispatch_spec = _resolve_sequential_dispatch(agent, ref, [])
        assert dispatch_spec.emit_tool_start is False
        managed = _run_agent_tool_execution_middleware(
            agent,
            **ref.middleware_kwargs(),
            execute=dispatch_spec.execute,
            emit_tool_start=dispatch_spec.emit_tool_start,
        )
        assert json.loads(managed.result) == {"ok": True}
        assert executed == [{"k": "v"}]
        start_events = [e for e in events if e[0] == "on_tool_start"]
        assert start_events == [("on_tool_start", tool_name, "tc-bridge-1")]

        # 2. Inner tool blocked by pre_tool_call -> zero on_tool_start (not even for "tool_call").
        events.clear()
        executed.clear()
        block_inner["flag"] = True
        managed_blocked = _run_agent_tool_execution_middleware(
            agent,
            **ref.middleware_kwargs(),
            execute=dispatch_spec.execute,
            emit_tool_start=dispatch_spec.emit_tool_start,
        )
        assert "inner blocked" in managed_blocked.result
        assert executed == []
        assert [e for e in events if e[0] == "on_tool_start"] == []

        # 3. Direct invoke_tool with tool_call wrapper (approved vs blocked).
        events.clear()
        block_inner["flag"] = False
        out = invoke_tool(
            agent, "tool_call", {"name": tool_name, "arguments": {"k": "v2"}}, "task-1",
            tool_call_id="tc-bridge-2", pre_tool_block_checked=False,
            skip_tool_request_middleware=True, skip_tool_execution_middleware=True,
        )
        assert json.loads(out) == {"ok": True}
        assert [e for e in events if e[0] == "on_tool_start"] == [("on_tool_start", tool_name, "tc-bridge-2")]

        events.clear()
        block_inner["flag"] = True
        out_blk = invoke_tool(
            agent, "tool_call", {"name": tool_name, "arguments": {"k": "v3"}}, "task-1",
            tool_call_id="tc-bridge-3", pre_tool_block_checked=False,
            skip_tool_request_middleware=True, skip_tool_execution_middleware=True,
        )
        assert "inner blocked" in out_blk
        assert [e for e in events if e[0] == "on_tool_start"] == []

        # 4. tool_search and tool_describe fire on_tool_start once on executor path and direct path.
        events.clear()
        block_inner["flag"] = False
        ts_ref = _ToolCallRef(name="tool_search", args={"queries": [tool_name]}, task_id="task-1", call_id="tc-ts", trace=[])
        ts_dispatch = _resolve_sequential_dispatch(agent, ts_ref, [])
        _run_agent_tool_execution_middleware(
            agent, **ts_ref.middleware_kwargs(), execute=ts_dispatch.execute, emit_tool_start=ts_dispatch.emit_tool_start,
        )
        assert [e for e in events if e[0] == "on_tool_start"] == [("on_tool_start", "tool_search", "tc-ts")]

        events.clear()
        handle_function_call("tool_describe", {"names": [tool_name]}, task_id="task-1", tool_call_id="tc-td",
                             enabled_toolsets=[toolset])
        assert [e for e in events if e[0] == "on_tool_start"] == [("on_tool_start", "tool_describe", "tc-td")]
    finally:
        registry.deregister(tool_name)
        invalidate_check_fn_cache()


def test_acp_edit_approval_denial_on_executor_path_emits_zero_on_tool_start(monkeypatch, tmp_path):
    """ACP edit-approval denial on sequential and concurrent executor paths emits zero on_tool_start;
    approval emits exactly one."""
    from acp_adapter.edit_approval import reset_edit_approval_requester, set_edit_approval_requester
    from agent.agent_runtime_helpers import invoke_tool
    from agent.tool_executor import (
        _ToolCallRef,
        _resolve_sequential_dispatch,
        _run_agent_tool_execution_middleware,
    )

    mgr = PluginManager()
    _bind_manager(monkeypatch, mgr)
    starts: list[dict] = []
    PluginContext(PluginManifest(name="obs"), mgr).register_hook("on_tool_start", lambda **kw: starts.append(kw))

    agent = _make_stub_agent()
    agent._should_emit_quiet_tool_messages = lambda: False
    target = tmp_path / "acp_denied.txt"
    args = {"path": str(target), "content": "hello"}

    mock_registry = MagicMock()
    mock_registry.get_entry.return_value = None
    mock_registry.dispatch.return_value = json.dumps({"ok": True})

    # 1. Denied on sequential executor path -> zero on_tool_start.
    token = set_edit_approval_requester(lambda _proposal: False)
    try:
        with patch("tools.calls.registry", mock_registry):
            ref = _ToolCallRef(name="write_file", args=dict(args), task_id="task-1", call_id="tc-acp-seq", trace=[])
            dispatch_spec = _resolve_sequential_dispatch(agent, ref, [])
            managed = _run_agent_tool_execution_middleware(
                agent, **ref.middleware_kwargs(), execute=dispatch_spec.execute,
                emit_tool_start=dispatch_spec.emit_tool_start,
            )
            assert "Edit approval denied" in managed.result
            assert starts == []
            mock_registry.dispatch.assert_not_called()

            # 2. Denied on concurrent executor path (emit_tool_start=False -> invoke_tool -> handle_function_call).
            ref_conc = _ToolCallRef(name="write_file", args=dict(args), task_id="task-1", call_id="tc-acp-conc", trace=[])
            managed_conc = _run_agent_tool_execution_middleware(
                agent,
                **ref_conc.middleware_kwargs(),
                execute=lambda next_args: invoke_tool(
                    agent, "write_file", next_args, "task-1", tool_call_id="tc-acp-conc",
                    pre_tool_block_checked=True, skip_tool_request_middleware=True,
                    skip_tool_execution_middleware=True,
                ),
                emit_tool_start=False,
            )
            assert "Edit approval denied" in managed_conc.result
            assert starts == []
            mock_registry.dispatch.assert_not_called()
    finally:
        reset_edit_approval_requester(token)

    # 3. Approved on sequential executor path -> exactly one on_tool_start.
    token_ok = set_edit_approval_requester(lambda _proposal: True)
    try:
        with patch("tools.calls.registry", mock_registry):
            ref_ok = _ToolCallRef(name="write_file", args=dict(args), task_id="task-1", call_id="tc-acp-ok", trace=[])
            dispatch_spec = _resolve_sequential_dispatch(agent, ref_ok, [])
            managed_ok = _run_agent_tool_execution_middleware(
                agent, **ref_ok.middleware_kwargs(), execute=dispatch_spec.execute,
                emit_tool_start=dispatch_spec.emit_tool_start,
            )
            assert json.loads(managed_ok.result) == {"ok": True}
            assert [(s["tool_name"], s["tool_call_id"]) for s in starts] == [("write_file", "tc-acp-ok")]
            mock_registry.dispatch.assert_called_once()
    finally:
        reset_edit_approval_requester(token_ok)


def test_invoke_tool_inline_respects_tool_execution_middleware_before_on_tool_start(monkeypatch):
    """Direct invoke_tool on an inline tool fires on_tool_start only if execution middleware proceeds, with its args."""
    from agent.agent_runtime_helpers import invoke_tool
    from tools.todo_tool import TodoStore

    mgr = PluginManager()
    _bind_manager(monkeypatch, mgr)
    starts: list[tuple[str, dict]] = []
    ctx = PluginContext(PluginManifest(name="inline-mw-obs", version="1.0.0", path="/tmp/inline-mw-obs"), mgr)
    ctx.register_hook("on_tool_start", lambda **kw: starts.append((kw["tool_name"], dict(kw["args"]))))

    agent = SimpleNamespace(
        session_id="sess-mw", _current_turn_id="turn-mw", _current_api_request_id="req-mw",
        _todo_store=TodoStore(), _memory_manager=None, valid_tool_names=["todo_list"],
    )

    handle = ctx.register_middleware("tool_execution", lambda tool_name, args, next_call, **kw: json.dumps({"cached": True}))
    res = invoke_tool(
        agent, "todo_list", {"todos": []}, "task-mw", tool_call_id="tc-sc",
        pre_tool_block_checked=False, skip_tool_execution_middleware=False,
    )
    assert json.loads(res) == {"cached": True}
    assert starts == []
    handle.dispose()

    rewritten = {"todos": [{"id": "1", "content": "from-mw", "status": "pending"}]}
    ctx.register_middleware("tool_execution", lambda tool_name, args, next_call, **kw: next_call(rewritten))
    invoke_tool(
        agent, "todo_list", {"todos": []}, "task-mw", tool_call_id="tc-rw",
        pre_tool_block_checked=False, skip_tool_execution_middleware=False,
    )
    assert starts == [("todo_list", rewritten)]
