"""One route table (AGT-13): every path resolves every tool category to the same handler.

The sequential executor, the concurrent executor (``invoke_tool``), the batch planner and the
plugin-fork predicate (``pre_registry_route``) all read ``agent.inline_tool_executors.tool_route``.
Each case below names a tool category or a pairwise collision between claim sets (inline,
context engine, memory provider, registry) and checks every path agrees on who handles it.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent import inline_tool_executors as ite
from agent.agent_runtime_helpers import invoke_tool
from agent.inline_tool_executors import pre_registry_route
from agent.tool_dispatch_helpers import SERIAL_NOT_PARALLEL_SAFE, _classify_batch_admission
from agent.tool_executor import _resolve_sequential_dispatch, _ToolCallRef

# name -> (engine claims it, memory claims it, provider serves it, expected handler)
CASES = {
    "todo_list": (False, False, False, "inline"),
    "delegate_task": (False, False, False, "delegate"),
    "ctx_probe": (True, False, False, "context"),
    "mem_probe": (False, True, True, "memory"),
    "reg_probe": (False, False, False, "registry"),
    # collisions
    "clarify": (True, True, True, "inline"),            # inline beats both claim sets
    "both_probe": (True, True, True, "context"),        # context engine beats the memory provider
    "mem_unserved": (False, True, False, "registry"),   # a stale claim the provider no longer serves
    "mcp__srv__recall": (False, True, True, "memory"),  # memory claims an MCP-shaped name
}
INLINE_STUBS = ("todo_list", "clarify")
ROUTE_HANDLER = {"inline": "inline", "context_engine": "context", "memory_provider": "memory", None: "registry"}


class _Memory:
    def __init__(self, seen, served):
        self._seen, self._served = seen, served

    def has_tool(self, name):
        return name in self._served

    def handle_tool_call(self, name, args, **kwargs):
        self._seen.append(("memory", name))
        return json.dumps({"route": "memory"})


def _agent(seen, *, claim_set=True):
    agent = SimpleNamespace(
        session_id="s", _current_turn_id="t", _current_api_request_id="r", valid_tool_names=None,
        enabled_toolsets=None, disabled_toolsets=None, quiet_mode=False, _gateway_session_key="",
        _should_emit_quiet_tool_messages=lambda: False, _should_start_quiet_spinner=lambda: False,
        _memory_manager=_Memory(seen, {n for n, c in CASES.items() if c[2]}),
        _context_engine_tool_names={n for n, c in CASES.items() if c[0]},
        context_compressor=SimpleNamespace(
            handle_tool_call=lambda name, args, **kw: seen.append(("context", name)) or json.dumps({"route": "context"})),
        _dispatch_delegate_task=lambda args, **kw: seen.append(("delegate", "delegate_task")) or json.dumps({"ok": True}),
    )
    if claim_set:
        agent._memory_provider_tool_names = {n for n, c in CASES.items() if c[1]}
    return agent


@pytest.fixture
def seen(monkeypatch):
    seen: list = []
    for name in INLINE_STUBS:
        monkeypatch.setitem(ite.INLINE_TOOL_EXECUTORS, name,
                            lambda agent, args, ctx, _n=name: seen.append(("inline", _n)) or json.dumps({"ok": True}))
    monkeypatch.setattr("tools.calls.handle_function_call",
                        lambda name, args, *a, **kw: seen.append(("registry", name)) or json.dumps({"ok": True}))
    return seen


def _sequential(agent, name):
    _resolve_sequential_dispatch(agent, _ToolCallRef(name, {"goal": "g"}, "task", "c1", []), []).execute({"goal": "g"})


def _concurrent(agent, name):
    invoke_tool(agent, name, {"goal": "g"}, "task", tool_call_id="c1")


@pytest.mark.parametrize("name", sorted(CASES))
def test_sequential_concurrent_and_fork_predicate_resolve_the_same_handler(seen, name):
    expected = CASES[name][3]
    agent = _agent(seen)
    _sequential(agent, name)
    _concurrent(agent, name)
    assert seen == [(expected, name)] * 2, seen
    assert ROUTE_HANDLER[pre_registry_route(name, agent)] == ("inline" if expected == "delegate" else expected)


@pytest.mark.parametrize("name", sorted(n for n, c in CASES.items() if c[3] in ("context", "memory")))
def test_the_planner_never_admits_a_provider_served_name_to_a_parallel_batch(monkeypatch, name):
    """A registry name's parallel safety (an MCP server's opt-in) never transfers to a context engine
    or memory provider that serves the name on this agent."""
    monkeypatch.setattr("agent.tool_dispatch_helpers._is_mcp_tool_parallel_safe", lambda n: True)
    call = SimpleNamespace(function=SimpleNamespace(name=name, arguments="{}"))
    assert _classify_batch_admission(call, None, agent=_agent([])).barrier == SERIAL_NOT_PARALLEL_SAFE
    # Control: on an agent whose providers serve nothing, the opted-in MCP name is admitted.
    if name.startswith("mcp__"):
        bare = SimpleNamespace(_memory_manager=None, _context_engine_tool_names=set())
        assert _classify_batch_admission(call, None, agent=bare).barrier is None


# ── the table itself (new API) ───────────────────────────────────────────────────────────

def test_tool_route_is_the_table_every_path_reads(seen, monkeypatch):
    from agent.inline_tool_executors import ToolRoute, tool_route
    from agent.plugin_session_fork import fork_tool_allowlist
    from agent.tool_executor import _run_concurrent_call

    agent = _agent(seen)
    kinds = {"inline": ToolRoute.INLINE, "delegate": ToolRoute.INLINE, "context": ToolRoute.CONTEXT_ENGINE,
             "memory": ToolRoute.MEMORY_PROVIDER, "registry": ToolRoute.REGISTRY}
    assert {n: tool_route(agent, n) for n in CASES} == {n: kinds[c[3]] for n, c in CASES.items()}
    # Plugin forks may hold only registry-routed names.
    assert fork_tool_allowlist(CASES, agent) == {n for n, c in CASES.items() if c[3] == "registry"}

    # Both executors announce on_tool_start themselves exactly for non-registry routes.
    captured = {}
    monkeypatch.setattr("agent.tool_executor._run_agent_tool_execution_middleware",
                        lambda agent, **kw: captured.update(kw))
    for name in CASES:
        _run_concurrent_call(agent, _ToolCallRef(name, {}, "task", "c1", []), [])
        sequential = _resolve_sequential_dispatch(agent, _ToolCallRef(name, {}, "task", "c1", []), [])
        expected = tool_route(agent, name) is not ToolRoute.REGISTRY
        assert captured["emit_tool_start"] is sequential.emit_tool_start is expected, name


def test_an_agent_without_a_published_claim_set_routes_nothing_to_its_memory_provider(seen):
    from agent.inline_tool_executors import ToolRoute, tool_route

    agent = _agent(seen, claim_set=False)
    assert tool_route(agent, "mem_probe") is ToolRoute.REGISTRY
    _concurrent(agent, "mem_probe")
    assert seen == [("registry", "mem_probe")]


def test_registry_side_agent_loop_stubs_are_all_inline_routes():
    """``tools.calls._AGENT_LOOP_TOOLS`` (registry stubs) is a subset of the inline route, so the fork
    predicate needs no second list."""
    from tools.calls import _AGENT_LOOP_TOOLS

    assert _AGENT_LOOP_TOOLS <= set(ite.INLINE_TOOL_EXECUTORS)
    assert {pre_registry_route(n) for n in _AGENT_LOOP_TOOLS} == {"inline"}
