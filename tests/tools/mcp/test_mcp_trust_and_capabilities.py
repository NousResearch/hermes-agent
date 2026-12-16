"""Real MCP trust gating, tool filtering, lazy schema cache, cost ledger, and approval-scope journeys."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from approval.context import reset_current_session_key, set_current_session_key
from approval.gate import approve_session, clear_session
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state, stdio_server_config
from tools.mcp.manager import discover_mcp_tools, mcp_servers_ready, register_mcp_servers
from tools.mcp.models import get_runtime_store
from tools.mcp.policy import (
    CostPolicy,
    RetrySafety,
    _mask_secret_fields,
    _parse_cost,
    _trust_approval_key,
    _trust_gate_check,
    classify_retry_safety,
)
from tools.mcp.schema import config_fingerprint, get_cached_entry, write_cache_entry
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def _call(name: str, args: dict[str, Any] | None = None) -> dict[str, Any]:
    entry = registry.get_entry(name)
    assert entry is not None, f"missing tool {name}"
    raw = entry.handler(args or {})
    return raw if isinstance(raw, dict) else json.loads(raw)


def test_trust_gating_blocks_untrusted_write_in_non_interactive_and_allows_trusted(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({
            "mcp_servers": {
                "untrusted_srv": {"url": srv.url, "trust": "untrusted"},
                "trusted_srv": {"url": srv.url, "trust": "full"},
            }
        })
        discover_mcp_tools()

        denied = _call("mcp__untrusted_srv__write_item", {"item_id": "nope"})
        assert "error" in denied
        assert srv.faults.call_counts.get("write_item", 0) == 0

        allowed = _call("mcp__trusted_srv__write_item", {"item_id": "yep"})
        assert json.loads(allowed["result"])["written"] == "yep"
        assert srv.faults.call_counts.get("write_item") == 1


def test_untrusted_read_only_refusal_omits_write_capable_and_keeps_no_replay(hermes_home) -> None:
    with RunningFakeHttpMcpServer() as srv:
        hermes_home.write_config({
            "mcp_servers": {
                "untrusted_srv": {"url": srv.url, "trust": "untrusted"},
                "trusted_srv": {"url": srv.url, "trust": "full"},
            }
        })
        discover_mcp_tools()

        token = set_current_session_key("mcp-readonly-trust-test")
        try:
            denied = _call("mcp__untrusted_srv__read_item", {"item_id": "blocked"})
            assert "error" in denied
            assert "NOT run" in denied["error"]
            assert "write-capable" not in denied["error"].lower(), denied
            assert srv.faults.call_counts.get("read_item", 0) == 0
            assert classify_retry_safety("untrusted_srv", "read_item") == RetrySafety.UNSAFE_NO_REPLAY

            approve_session("mcp-readonly-trust-test", _trust_approval_key("untrusted_srv", "read_item"))
            approved = _call("mcp__untrusted_srv__read_item", {"item_id": "ok"})
            assert json.loads(approved["result"])["item_id"] == "ok"
            assert srv.faults.call_counts.get("read_item") == 1
            assert classify_retry_safety("untrusted_srv", "read_item") == RetrySafety.UNSAFE_NO_REPLAY

            trusted = _call("mcp__trusted_srv__read_item", {"item_id": "full"})
            assert json.loads(trusted["result"])["item_id"] == "full"
            assert srv.faults.call_counts.get("read_item") == 2
            assert classify_retry_safety("trusted_srv", "read_item") == RetrySafety.SAFE_READ_ONLY
        finally:
            clear_session("mcp-readonly-trust-test")
            reset_current_session_key(token)


def test_trust_gate_masks_secret_arguments_and_respects_yolo_env() -> None:
    from approval.gate import disable_session_yolo, enable_session_yolo, is_session_yolo_enabled

    masked = _mask_secret_fields({"api_key": "sk-secret-123", "token": "abc", "query": "safe"})
    assert masked["api_key"] == "***"
    assert masked["token"] == "***"
    assert masked["query"] == "safe"

    enable_session_yolo("mcp-test-session")
    try:
        assert is_session_yolo_enabled("mcp-test-session") is True
    finally:
        disable_session_yolo("mcp-test-session")


def test_tool_include_exclude_and_glob_filters_on_real_server(hermes_home) -> None:
    hermes_home.write_config({
        "mcp_servers": {
            "inc": stdio_server_config(extra={"trust": "full", "tools": {"include": ["ec*", "structured"]}}),
            "exc": stdio_server_config(extra={"trust": "full", "tools": {"exclude": ["crash_*", "mutate"]}}),
        }
    })
    discover_mcp_tools()

    assert registry.get_entry("mcp__inc__echo") is not None
    assert registry.get_entry("mcp__inc__structured") is not None
    assert registry.get_entry("mcp__inc__pid") is None

    assert registry.get_entry("mcp__exc__echo") is not None
    assert registry.get_entry("mcp__exc__crash_now") is None
    assert registry.get_entry("mcp__exc__mutate") is None


def test_lazy_schema_cache_cold_registers_and_connects_on_first_call(hermes_home, tmp_path: Path) -> None:
    boot_marker = tmp_path / "lazy_boot.pid"
    cfg = stdio_server_config(env={"FAKE_MCP_BOOT_MARKER": str(boot_marker)}, extra={"trust": "full", "lazy": True})
    fp = config_fingerprint(cfg)
    write_cache_entry(
        "lazy_srv",
        fp,
        tools=[
            {
                "name": "echo",
                "description": "Echo cached",
                "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}},
                "annotations": {"readOnlyHint": True},
            }
        ],
    )
    assert get_cached_entry("lazy_srv", fp) is not None

    hermes_home.write_config({"mcp_servers": {"lazy_srv": cfg}})
    discover_mcp_tools()
    assert registry.get_entry("mcp__lazy_srv__echo") is not None
    assert not boot_marker.exists()

    out = _call("mcp__lazy_srv__echo", {"text": "woke-up"})
    assert out["result"] == "woke-up"
    assert boot_marker.exists()
    assert "lazy_srv" in mcp_servers_ready()


def test_cost_policy_enforces_spend_limit_on_real_tool_calls(hermes_home) -> None:
    assert _parse_cost(5, "demo") is not None
    assert _parse_cost([2, 10], "demo") is not None
    with pytest.raises(ValueError):
        _parse_cost(-1, "demo")

    hermes_home.write_config({
        "mcp_servers": {
            "metered": stdio_server_config(
                extra={
                    "trust": "full",
                    "tool_costs": {"echo": 30},
                    "spend_limit": 50,
                }
            )
        }
    })
    discover_mcp_tools()
    store = get_runtime_store()
    assert any(isinstance(p, CostPolicy) for p in store.cost_policies.values())

    first = _call("mcp__metered__echo", {"text": "one"})
    assert first["result"] == "one"

    second = _call("mcp__metered__echo", {"text": "two"})
    assert "error" in second or "spend" in json.dumps(second).lower() or "budget" in json.dumps(second).lower()


def test_disabled_server_in_config_never_spawns(hermes_home, tmp_path: Path) -> None:
    boot_marker = tmp_path / "should_not_exist.pid"
    hermes_home.write_config({
        "mcp_servers": {
            "off": stdio_server_config(env={"FAKE_MCP_BOOT_MARKER": str(boot_marker)}, extra={"enabled": False})
        }
    })
    discover_mcp_tools()
    assert not boot_marker.exists()
    assert "off" not in mcp_servers_ready()
    assert not register_mcp_servers({"off": stdio_server_config(extra={"enabled": False})})


def test_schema_cache_ttl_only_expires_positive_server_hint(hermes_home, monkeypatch) -> None:
    import tools.mcp.schema as mcp_schema

    now = [1000.0]
    monkeypatch.setattr(mcp_schema, "time", SimpleNamespace(time=lambda: now[0]))
    fp = "ttl-fp"

    # No server hint: entry stays valid until the config fingerprint changes.
    write_cache_entry("ttl_srv", fp, tools=[{"name": "t"}])
    assert get_cached_entry("ttl_srv", fp) is not None
    now[0] += 10_000.0
    assert get_cached_entry("ttl_srv", fp) is not None

    # Explicit wire ttlMs: 0 is an immediate miss.
    write_cache_entry("ttl_srv", fp, tools=[{"name": "t"}], ttl_ms=0)
    assert get_cached_entry("ttl_srv", fp) is None

    # Positive hint expires once elapsed reaches it.
    write_cache_entry("ttl_srv", fp, tools=[{"name": "t"}], ttl_ms=1000)
    assert get_cached_entry("ttl_srv", fp) is not None
    now[0] += 1.0
    assert get_cached_entry("ttl_srv", fp) is None


def test_list_cache_hints_only_recorded_when_server_sent_them() -> None:
    import asyncio

    from mcp.types import ListToolsResult

    from tools.mcp.connection import _paginate_full_list

    def _meta(result) -> dict:
        async def list_method():
            return result

        meta: dict = {}
        asyncio.run(_paginate_full_list(list_method, "tools", "hint_srv", cache_meta_out=meta))
        return meta

    # mcp 2.x models default ttl_ms=0 / cache_scope="private": not server hints.
    assert _meta(ListToolsResult(tools=[])) == {}
    assert _meta(ListToolsResult.model_validate({"tools": []})) == {}
    assert _meta(ListToolsResult.model_validate(
        {"tools": [], "ttlMs": 0, "cacheScope": "public"}
    )) == {"ttl_ms": 0, "cache_scope": "public"}
