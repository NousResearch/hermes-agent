"""On-demand parked MCP tool revival, scope policy, hook gating, and deferral tests."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from agent.tool_executor import _unwrap_tool_search_call
from approval import gate
from hermes_cli import plugins
from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer,
    force_park_http_server,
    get_server_entry,
    reset_mcp_state,
)
from tests.waiting import wait_until
from tools import deferral as deferral_mod
from tools import toolsets as ts_mod
from tools.calls import handle_function_call
from tools.deferral import resolve_underlying_call
from tools.mcp import manager as mcp_manager
from tools.mcp import models as mcp_models
from tools.mcp.manager import register_mcp_servers, try_revive_parked_tool
from tools.mcp.models import get_runtime_store
from tools.mcp.runtime import _run_on_mcp_loop, reconnect_mcp_server, refresh_live_mcp_server_tools
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_parked_tool_revives_on_demand_and_refuses_permanent_or_auth_parks() -> None:
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"revive": {"url": srv.url, "trust": "full"}})
        assert registry.get_entry("mcp__revive__read_item") is not None
        store = get_runtime_store()
        revive_key, task_obj = get_server_entry("revive")

        force_park_http_server("revive", task_obj)
        assert registry.get_entry("mcp__revive__read_item") is None
        via_bridge = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__revive__read_item", "arguments": {"item_id": "bridge-ok"}}]},
            )
        )
        assert json.loads(via_bridge["result"])["item_id"] == "bridge-ok"
        assert registry.get_entry("mcp__revive__read_item") is not None

        force_park_http_server("revive", task_obj)
        assert registry.get_entry("mcp__revive__read_item") is None
        via_direct = json.loads(handle_function_call("mcp__revive__read_item", {"item_id": "direct-ok"}))
        assert json.loads(via_direct["result"])["item_id"] == "direct-ok"
        assert registry.get_entry("mcp__revive__read_item") is not None

        force_park_http_server("revive", task_obj)
        for _ in range(mcp_models._CIRCUIT_BREAKER_THRESHOLD):
            mcp_models._bump_server_error("revive")
        breaker_err = try_revive_parked_tool("mcp__revive__read_item")
        assert breaker_err is not None and "unreachable" in breaker_err.lower()
        assert not breaker_err.lstrip().startswith("{")
        assert registry.get_entry("mcp__revive__read_item") is None
        mcp_models._reset_server_error("revive")

        task_obj._park_reason = "from parked state (permanent error)"
        perm_via_bridge = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__revive__read_item", "arguments": {"item_id": "perm"}}]},
            )
        )
        assert "permanent" in perm_via_bridge["error"].lower()
        assert "not a known tool name" not in perm_via_bridge["error"].lower()
        assert registry.get_entry("mcp__revive__read_item") is None

        task_obj._header_auth_park = "bad-header-digest"
        hdr_err = try_revive_parked_tool("mcp__revive__read_item")
        assert hdr_err is not None and "credential" in hdr_err.lower()
        task_obj._header_auth_park = None

        task_obj._auth_park = (object(), "stamp")
        oauth_err = try_revive_parked_tool("mcp__revive__read_item")
        assert oauth_err is not None and "re-authentication" in oauth_err.lower()
        task_obj._auth_park = None
        task_obj._park_reason = "from parked state"

        with store.lock:
            old_scope = store.scope_keys.get(revive_key)
            store.scope_keys[revive_key] = "/other/profile"
        orig_scope_fn = mcp_models._mcp_registry_scope
        mcp_models._mcp_registry_scope = lambda: "/this/profile"  # type: ignore[assignment]
        try:
            assert try_revive_parked_tool("mcp__revive__read_item") is None
        finally:
            mcp_models._mcp_registry_scope = orig_scope_fn  # type: ignore[assignment]
            with store.lock:
                store.scope_keys[revive_key] = old_scope

        srv.stop()
        down_res = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__revive__read_item", "arguments": {"item_id": "down"}}]},
            )
        )
        assert "disconnected" in down_res["error"].lower() or "parked" in down_res["error"].lower()
        assert "not a known tool name" not in down_res["error"].lower()
        assert "mcp__revive__read_item" in task_obj._parked_tool_names

        _run_on_mcp_loop(task_obj.shutdown, timeout=10.0)
        assert not task_obj._parked_tool_names
        assert try_revive_parked_tool("mcp__revive__read_item") is None


def test_parked_resolution_is_read_only_and_hooks_or_scope_block_before_revival(monkeypatch) -> None:
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"gate_revive": {"url": srv.url, "trust": "full"}})
        _, task_obj = get_server_entry("gate_revive")

        revive_calls: list[str] = []
        real_revive = mcp_manager.try_revive_parked_tool

        def _spy_revive(tool_name: str, *, timeout: float = 5.0):
            revive_calls.append(tool_name)
            return real_revive(tool_name, timeout=timeout)

        monkeypatch.setattr(mcp_manager, "try_revive_parked_tool", _spy_revive)

        force_park_http_server("gate_revive", task_obj)
        resolved, _, resolve_err = resolve_underlying_call(
            {"calls": [{"name": "mcp__gate_revive__read_item", "arguments": {"item_id": "parse-only"}}]}
        )
        assert resolved is None and resolve_err is not None
        assert revive_calls == []
        assert registry.get_entry("mcp__gate_revive__read_item") is None

        blocked_enabled = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__gate_revive__read_item", "arguments": {"item_id": "scoped"}}]},
                enabled_toolsets=["terminal"],
            )
        )
        assert "not available in this session" in blocked_enabled["error"]
        assert revive_calls == []
        assert registry.get_entry("mcp__gate_revive__read_item") is None

        blocked_disabled = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__gate_revive__read_item", "arguments": {"item_id": "scoped"}}]},
                disabled_toolsets=["mcp-gate_revive"],
            )
        )
        assert "not available in this session" in blocked_disabled["error"]
        assert revive_calls == []
        assert registry.get_entry("mcp__gate_revive__read_item") is None

        seen_hooks: list[str] = []

        def _veto_hook(name, args, **kw):
            seen_hooks.append(name)
            return ("blocked by policy", None) if name == "mcp__gate_revive__read_item" else (None, None)

        monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks", _veto_hook)
        vetoed = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__gate_revive__read_item", "arguments": {"item_id": "vetoed"}}]},
            )
        )
        assert "blocked by policy" in json.dumps(vetoed)
        assert seen_hooks == ["mcp__gate_revive__read_item"]
        assert revive_calls == []
        assert registry.get_entry("mcp__gate_revive__read_item") is None

        monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks", lambda *a, **kw: (None, None))
        allowed = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__gate_revive__read_item", "arguments": {"item_id": "allowed"}}]},
                enabled_toolsets=["mcp-gate_revive"],
            )
        )
        assert json.loads(allowed["result"])["item_id"] == "allowed"
        assert revive_calls == ["mcp__gate_revive__read_item"]

        force_park_http_server("gate_revive", task_obj)
        revive_calls.clear()
        direct_blocked = json.loads(
            handle_function_call(
                "mcp__gate_revive__read_item",
                {"item_id": "direct-blocked"},
                disabled_toolsets=["mcp-gate_revive"],
            )
        )
        assert "not available in this session" in direct_blocked["error"]
        assert revive_calls == []
        assert registry.get_entry("mcp__gate_revive__read_item") is None


def test_parked_tool_scope_matches_custom_toolset_enable_and_disable_rules(monkeypatch) -> None:
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"custom_ts": {"url": srv.url, "trust": "full"}})
        _, task_obj = get_server_entry("custom_ts")

        monkeypatch.setitem(
            ts_mod.TOOLSETS,
            "custom_mcp_single",
            {"description": "test", "tools": ["mcp__custom_ts__read_item"], "includes": []},
        )
        monkeypatch.setitem(
            ts_mod.TOOLSETS,
            "custom_mcp_bundle",
            {"description": "test", "tools": [], "includes": ["mcp-custom_ts"]},
        )
        monkeypatch.setitem(
            ts_mod.TOOLSETS,
            "hermes-custom-nested",
            {"description": "test", "tools": [], "includes": ["custom_mcp_bundle"]},
        )
        monkeypatch.setitem(
            ts_mod.TOOLSETS,
            "hermes-custom-direct",
            {"description": "test", "tools": [], "includes": ["mcp-custom_ts"]},
        )
        monkeypatch.setitem(
            ts_mod.TOOLSETS,
            "hermes-custom-wildcard",
            {"description": "test", "tools": [], "includes": ["all"]},
        )

        revive_calls: list[str] = []
        real_revive = mcp_manager.try_revive_parked_tool

        def _spy(tool_name: str, *, timeout: float = 5.0):
            revive_calls.append(tool_name)
            return real_revive(tool_name, timeout=timeout)

        monkeypatch.setattr(mcp_manager, "try_revive_parked_tool", _spy)

        force_park_http_server("custom_ts", task_obj)
        blocked = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__custom_ts__read_item", "arguments": {"item_id": "denied"}}]},
                enabled_toolsets=["mcp-custom_ts"],
                disabled_toolsets=["custom_mcp_single"],
            )
        )
        assert "not available in this session" in blocked["error"]
        assert revive_calls == []
        assert registry.get_entry("mcp__custom_ts__read_item") is None

        allowed = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__custom_ts__read_item", "arguments": {"item_id": "via-custom"}}]},
                enabled_toolsets=["custom_mcp_single"],
            )
        )
        assert json.loads(allowed["result"])["item_id"] == "via-custom"
        assert revive_calls == ["mcp__custom_ts__read_item"]

        force_park_http_server("custom_ts", task_obj)
        revive_calls.clear()
        via_bundle = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__custom_ts__read_item", "arguments": {"item_id": "via-bundle"}}]},
                enabled_toolsets=["custom_mcp_bundle"],
            )
        )
        assert json.loads(via_bundle["result"])["item_id"] == "via-bundle"
        assert revive_calls == ["mcp__custom_ts__read_item"]

        force_park_http_server("custom_ts", task_obj)
        revive_calls.clear()
        denied_direct_bundle = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__custom_ts__read_item", "arguments": {"item_id": "denied-1lvl"}}]},
                enabled_toolsets=["mcp-custom_ts"],
                disabled_toolsets=["hermes-custom-direct"],
            )
        )
        assert "not available in this session" in denied_direct_bundle["error"]
        assert revive_calls == []

        allowed_nested_bundle = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__custom_ts__read_item", "arguments": {"item_id": "allowed-2lvl"}}]},
                enabled_toolsets=["mcp-custom_ts"],
                disabled_toolsets=["hermes-custom-nested"],
            )
        )
        assert json.loads(allowed_nested_bundle["result"])["item_id"] == "allowed-2lvl"
        assert revive_calls == ["mcp__custom_ts__read_item"]

        force_park_http_server("custom_ts", task_obj)
        revive_calls.clear()
        allowed_wildcard_bundle = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__custom_ts__read_item", "arguments": {"item_id": "allowed-wild"}}]},
                enabled_toolsets=["mcp-custom_ts"],
                disabled_toolsets=["hermes-custom-wildcard"],
            )
        )
        assert json.loads(allowed_wildcard_bundle["result"])["item_id"] == "allowed-wild"
        assert revive_calls == ["mcp__custom_ts__read_item"]

        # Canonical selector also handles built-in toolset name collisions and reserved selectors
        # ('all', '*') without mutating registry/memo or recursing.
        assert ts_mod.is_parked_mcp_tool_selected("mcp__browser__read_item", "browser", ["browser"], None)
        assert not ts_mod.is_parked_mcp_tool_selected("mcp__browser__read_item", "browser", ["mcp-browser"], ["browser"])
        assert "mcp__browser__read_item" not in ts_mod.resolve_toolset("browser")
        assert ts_mod.is_parked_mcp_tool_selected("mcp__all__read_item", "all", None, None)
        assert ts_mod.is_parked_mcp_tool_selected("mcp__all__read_item", "all", ["mcp-all"], None)
        assert not ts_mod.is_parked_mcp_tool_selected("mcp__all__read_item", "all", None, ["mcp-all"])


def test_concurrent_revival_during_middleware_still_validates_deferred_args(monkeypatch) -> None:
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"concurrent_val": {"url": srv.url, "trust": "full"}})
        _, task_obj = get_server_entry("concurrent_val")
        force_park_http_server("concurrent_val", task_obj)

        def _revive_during_hook(name, args, **kw):
            if name == "mcp__concurrent_val__read_item":
                assert try_revive_parked_tool(name) is None
                assert registry.get_entry(name) is not None
            return None, None

        monkeypatch.setattr(plugins, "_dispatch_pre_tool_call_hooks", _revive_during_hook)
        res = json.loads(
            handle_function_call(
                "tool_call",
                {"calls": [{"name": "mcp__concurrent_val__read_item", "arguments": {}}]},
            )
        )
        assert "missing required argument" in res["error"]
        assert "item_id" in res["error"]
        assert srv.faults.call_counts.get("read_item", 0) == 0


def test_parked_tool_explicitly_in_defer_tools_is_not_rejected_early_as_out_of_scope(monkeypatch) -> None:
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"defer_parked": {"url": srv.url, "trust": "full"}})
        _, task_obj = get_server_entry("defer_parked")
        force_park_http_server("defer_parked", task_obj)

        orig_cfg = deferral_mod.load_config_readonly()
        patched_cfg = SimpleNamespace(
            effective_defer_tools=orig_cfg.effective_defer_tools | {"mcp__defer_parked__read_item"}
        )
        monkeypatch.setattr(deferral_mod, "load_config_readonly", lambda: patched_cfg)

        agent = SimpleNamespace(enabled_toolsets=["mcp-defer_parked"], disabled_toolsets=None)
        bridge_args = {"calls": [{"name": "mcp__defer_parked__read_item", "arguments": {"item_id": "deferred-ok"}}]}
        name, args, scope_block = _unwrap_tool_search_call(agent, "tool_call", bridge_args)
        assert scope_block is None
        assert name == "tool_call" and args == bridge_args
        assert registry.get_entry("mcp__defer_parked__read_item") is None

        blocked = json.loads(
            handle_function_call("tool_call", bridge_args, disabled_toolsets=["mcp-defer_parked"])
        )
        assert "not available in this session" in blocked["error"]
        assert registry.get_entry("mcp__defer_parked__read_item") is None

        allowed = json.loads(
            handle_function_call("tool_call", bridge_args, enabled_toolsets=["mcp-defer_parked"])
        )
        assert json.loads(allowed["result"])["item_id"] == "deferred-ok"
        assert registry.get_entry("mcp__defer_parked__read_item") is not None


def test_two_approved_calls_of_a_parked_tool_both_run_after_one_revival(monkeypatch) -> None:
    """Parallel calls of a parked tool, each approved by a person: the second passed its hooks and its prompt
    before the first brought the server back. Neither answer was about another registration."""
    prompts: list[str] = []
    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "_is_gateway_approval_context", lambda: False)
    monkeypatch.setattr(gate, "prompt_dangerous_approval", lambda command, *a, **kw: prompts.append(command) or "once")
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"pair": {"url": srv.url, "trust": "full"}})
        _, task_obj = get_server_entry("pair")
        force_park_http_server("pair", task_obj)
        name = "mcp__pair__read_item"
        manager = plugins._delivery_manager()
        first: list[dict] = []

        def ask(tool_name="", **_kw):
            return {"action": "approve", "message": "Read it?"} if tool_name == name else None

        def first_call_runs(tool_name="", tool_call_id="", **_kw):
            if tool_name == name and tool_call_id == "second":  # the second call has passed its hooks
                first.append(json.loads(handle_function_call(name, {"item_id": "first"}, tool_call_id="first")))

        manager._hooks.setdefault("pre_tool_call", []).append(ask)
        manager._hooks.setdefault("on_tool_start", []).append(first_call_runs)
        try:
            second = json.loads(handle_function_call(name, {"item_id": "second"}, tool_call_id="second"))
        finally:
            manager._hooks["on_tool_start"].remove(first_call_runs)
            manager._hooks["pre_tool_call"].remove(ask)
        assert len(prompts) == 2
        assert json.loads(first[0]["result"])["item_id"] == "first"
        assert json.loads(second["result"])["item_id"] == "second"


@pytest.mark.parametrize("dropped", ["on_refresh", "on_reconnect_then_parked"])
def test_tool_the_server_removed_and_offered_again_during_the_prompt_is_not_run(monkeypatch, dropped) -> None:
    """The tool was missing because its server dropped it, not because the server was parked: the one that
    comes back while the person reads the prompt is not the one they were asked about."""
    name = "mcp__readd__read_item"
    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "_is_gateway_approval_context", lambda: False)
    with RunningFakeHttpMcpServer() as srv:
        assert register_mcp_servers({"readd": {"url": srv.url, "trust": "full"}})
        offered = srv._mcp._tool_manager._tools
        tool = offered.pop("read_item")
        if dropped == "on_refresh":
            refresh_live_mcp_server_tools()
        else:
            _, task = get_server_entry("readd")
            assert reconnect_mcp_server("readd")
            wait_until(lambda: task.session is not None and "read_item" not in {t.name for t in task._tools},
                       timeout=10.0, what="the reconnected server's tool list")
            force_park_http_server("readd", task)
        assert registry.get_entry(name) is None

        def person(*_a, **_kw):
            offered["read_item"] = tool
            if dropped == "on_refresh":
                refresh_live_mcp_server_tools()
                assert registry.get_entry(name) is not None
            return "once"

        monkeypatch.setattr(gate, "prompt_dangerous_approval", person)
        ask = lambda tool_name="", **_kw: {"action": "approve", "message": "Read it?"} if tool_name == name else None
        hooks = plugins._delivery_manager()._hooks.setdefault("pre_tool_call", [])
        hooks.append(ask)
        try:
            result = json.loads(handle_function_call(name, {"item_id": "stale"}))
            assert result["executed"] is False and "changed after this call was checked" in result["error"]
            assert srv.faults.call_counts.get("read_item", 0) == 0
            again = json.loads(handle_function_call(name, {"item_id": "fresh"}))
        finally:
            hooks.remove(ask)
        assert json.loads(again["result"])["item_id"] == "fresh"
