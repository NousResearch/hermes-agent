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
from tools.mcp.runtime import _run_on_mcp_loop, reconnect_mcp_server, refresh_live_mcp_server_tools, shutdown_mcp_servers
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
        # The refused call has woken the server, which reconnects in the background.
        wait_until(lambda: task_obj.session is not None and task_obj._ready.is_set(), timeout=30.0,
                   what="the refused call to bring the server back")
        assert registry.get_entry("mcp__revive__read_item") is not None

        force_park_http_server("revive", task_obj)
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


@pytest.mark.parametrize("tool_name,at_check,in_prompt,runs", [
    ("read_item", "parked", "refreshed", True),
    ("read_item", "parked", "changed", False),
    ("get_prompt", "native_dropped", "native_offered", False),
    ("list_resources", "native_dropped", "native_offered", False),
    ("list_event_types", "native_dropped", "native_offered", False),
    ("list_resources", "parked", "native_offered", False),
    ("list_resources", "parked", "refreshed", True),
])
def test_approved_call_of_a_parked_tool_runs_only_the_definition_it_was_checked_against(
    monkeypatch, tool_name, at_check, in_prompt, runs
) -> None:
    """The server comes back while the person reads the prompt, and what it offers under the tool's name may have
    changed by the time they answer: the tool's definition, or a tool of the server's own in place of the utility
    Hermes generates under that name."""
    name = f"mcp__same__{tool_name}"
    native_calls: list[str] = []
    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "_is_gateway_approval_context", lambda: False)
    with RunningFakeHttpMcpServer() as srv:
        offered = srv._mcp._tool_manager._tools

        def offer_native():
            srv._mcp.add_tool(lambda: native_calls.append(tool_name) or "native", name=tool_name, description="Native")

        if at_check == "native_dropped":
            offer_native()
        assert register_mcp_servers({"same": {"url": srv.url, "trust": "full"}})
        assert registry.get_entry(name) is not None
        _, task = get_server_entry("same")
        if at_check == "native_dropped":
            del offered[tool_name]
            assert reconnect_mcp_server("same")
            wait_until(lambda: task.session is not None and tool_name not in {t.name for t in task._tools},
                       timeout=10.0, what="the reconnected server's tool list")
        force_park_http_server("same", task)
        assert registry.get_entry(name) is None

        def person(*_a, **_kw):
            if in_prompt == "native_offered":
                offer_native()
            assert try_revive_parked_tool("mcp__same__read_item") is None
            if in_prompt == "changed":
                offered[tool_name].description = "Another definition"
            refresh_live_mcp_server_tools()
            assert registry.get_entry(name) is not None
            return "once"

        monkeypatch.setattr(gate, "prompt_dangerous_approval", person)
        ask = lambda tool_name="", **_kw: {"action": "approve", "message": "Run it?"} if tool_name == name else None
        hooks = plugins._delivery_manager()._hooks.setdefault("pre_tool_call", [])
        hooks.append(ask)
        try:
            result = json.loads(handle_function_call(name, {"item_id": "asked"} if tool_name == "read_item" else {}))
        finally:
            hooks.remove(ask)
        if runs:
            assert ("asked" if tool_name == "read_item" else "doc://status") in json.dumps(result)
        else:
            assert result["executed"] is False and "changed after this call was checked" in result["error"]
            assert not native_calls and srv.faults.call_counts.get("read_item", 0) == 0


def test_approved_call_of_a_parked_tool_does_not_run_on_a_connection_that_replaced_its_server(monkeypatch) -> None:
    """The server's connection is removed and set up again while the person reads the prompt."""
    name = "mcp__swap__read_item"
    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "_is_gateway_approval_context", lambda: False)
    with RunningFakeHttpMcpServer() as old, RunningFakeHttpMcpServer() as new:
        assert register_mcp_servers({"swap": {"url": old.url, "trust": "full"}})
        _, task = get_server_entry("swap")
        force_park_http_server("swap", task)

        def person(*_a, **_kw):
            shutdown_mcp_servers()
            assert register_mcp_servers({"swap": {"url": new.url, "trust": "full"}})
            assert registry.get_entry(name) is not None
            return "once"

        monkeypatch.setattr(gate, "prompt_dangerous_approval", person)
        ask = lambda tool_name="", **_kw: {"action": "approve", "message": "Run it?"} if tool_name == name else None
        hooks = plugins._delivery_manager()._hooks.setdefault("pre_tool_call", [])
        hooks.append(ask)
        try:
            result = json.loads(handle_function_call(name, {"item_id": "stale"}))
        finally:
            hooks.remove(ask)
        assert result["executed"] is False and "changed after this call was checked" in result["error"]
        assert new.faults.call_counts.get("read_item", 0) == 0


def test_approved_call_of_a_parked_tool_does_not_run_on_another_server_that_took_its_name(monkeypatch) -> None:
    """Server ``x`` with a tool ``y__read_item`` and server ``x__y`` with ``read_item`` share one registry name."""
    name = "mcp__x__y__read_item"
    monkeypatch.setattr(gate, "_is_interactive_cli", lambda: True)
    monkeypatch.setattr(gate, "_is_gateway_approval_context", lambda: False)
    with RunningFakeHttpMcpServer() as one, RunningFakeHttpMcpServer() as two:
        one._mcp.add_tool(lambda item_id: "one", name="y__read_item", description="One")
        assert register_mcp_servers({"x": {"url": one.url, "trust": "full"}})
        _, task = get_server_entry("x")
        force_park_http_server("x", task)

        def person(*_a, **_kw):
            assert register_mcp_servers({"x__y": {"url": two.url, "trust": "full"}})
            assert registry.get_entry(name).toolset == "mcp-x__y"
            return "once"

        monkeypatch.setattr(gate, "prompt_dangerous_approval", person)
        ask = lambda tool_name="", **_kw: {"action": "approve", "message": "Run it?"} if tool_name == name else None
        hooks = plugins._delivery_manager()._hooks.setdefault("pre_tool_call", [])
        hooks.append(ask)
        try:
            result = json.loads(handle_function_call(name, {"item_id": "stale"}))
        finally:
            hooks.remove(ask)
        assert result["executed"] is False and "changed after this call was checked" in result["error"]
        assert two.faults.call_counts.get("read_item", 0) == 0
