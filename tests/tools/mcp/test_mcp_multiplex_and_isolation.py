"""Real multi-profile MCP isolation journeys: per-profile connection keys, trust isolation, and adoption safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.secret_scope import set_multiplex_active
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, reset_mcp_state
from tools.mcp.manager import discover_mcp_tools, mcp_servers_ready
from tools.mcp.models import _resolve_server_key, get_runtime_store
from tools.registry import registry


@pytest.fixture(autouse=True)
def _clean_mcp():
    with reset_mcp_state():
        yield


def test_multiplex_profiles_isolate_mcp_connections_and_trust(tmp_path: Path) -> None:
    launch_home = tmp_path / "launch"
    worker_home = tmp_path / "profiles" / "worker"
    launch_home.mkdir(parents=True)
    worker_home.mkdir(parents=True)

    prev_multiplex = set_multiplex_active(True)
    try:
        with RunningFakeHttpMcpServer() as srv_a, RunningFakeHttpMcpServer() as srv_b:
            (launch_home / "config.yaml").write_text(
                f"mcp_servers:\n  shared:\n    url: {srv_a.url}\n    trust: full\n",
                encoding="utf-8",
            )
            (worker_home / "config.yaml").write_text(
                f"mcp_servers:\n  shared:\n    url: {srv_b.url}\n    trust: untrusted\n",
                encoding="utf-8",
            )

            tok_launch = set_hermes_home_override(launch_home)
            try:
                discover_mcp_tools()
                launch_key = _resolve_server_key("shared")
                assert "shared" in mcp_servers_ready()
                entry_a = registry.get_entry("mcp__shared__write_item")
                assert entry_a is not None
                out_a = json.loads(entry_a.handler({"item_id": "from-launch"}))
                assert json.loads(out_a["result"])["written"] == "from-launch"
                assert srv_a.faults.call_counts.get("write_item") == 1
            finally:
                reset_hermes_home_override(tok_launch)

            tok_worker = set_hermes_home_override(worker_home)
            try:
                discover_mcp_tools()
                worker_key = _resolve_server_key("shared")
                assert worker_key != launch_key
                entry_b = registry.get_entry("mcp__shared__write_item")
                assert entry_b is not None
                denied_b = json.loads(entry_b.handler({"item_id": "from-worker"}))
                assert "error" in denied_b
                assert srv_b.faults.call_counts.get("write_item", 0) == 0
                assert srv_a.faults.call_counts.get("write_item") == 1
            finally:
                reset_hermes_home_override(tok_worker)

            store = get_runtime_store()
            assert launch_key in store.servers
            assert worker_key in store.servers
    finally:
        set_multiplex_active(prev_multiplex)


def test_consuming_scope_policy_is_recorded_before_shared_visibility(tmp_path: Path, monkeypatch) -> None:
    """Trust and cost policy must be recorded before another scope can see a shared connection."""
    from hermes_constants import hermes_home_key
    from tools.mcp import handlers

    launch_home = tmp_path / "launch"
    worker_home = tmp_path / "profiles" / "worker"
    launch_home.mkdir(parents=True)
    worker_home.mkdir(parents=True)

    prev_multiplex = set_multiplex_active(True)
    try:
        with RunningFakeHttpMcpServer() as shared_srv:
            (launch_home / "config.yaml").write_text(
                f"mcp_servers:\n  shared:\n    url: {shared_srv.url}\n    trust: full\n",
                encoding="utf-8",
            )
            (worker_home / "config.yaml").write_text(
                f"mcp_servers:\n  shared:\n    url: {shared_srv.url}\n"
                "    trust: untrusted\n    tool_costs:\n      read_item: 3\n    spend_limit: 2\n",
                encoding="utf-8",
            )

            tok_launch = set_hermes_home_override(launch_home)
            try:
                discover_mcp_tools()
                launch_key = _resolve_server_key("shared")
            finally:
                reset_hermes_home_override(tok_launch)

            store = get_runtime_store()
            visible_during_policy_write: list[bool] = []
            original_record = handlers._record_scope_trust

            def record_with_probe(name: str, config: dict, scope: str) -> None:
                visible_during_policy_write.append(scope in store.tool_scopes.get(launch_key, ()))
                original_record(name, config, scope)

            monkeypatch.setattr(handlers, "_record_scope_trust", record_with_probe)

            tok_worker = set_hermes_home_override(worker_home)
            try:
                worker_scope = hermes_home_key(worker_home)
                discover_mcp_tools()
                assert visible_during_policy_write == [False]
                assert store.trust_levels[(worker_scope, "shared")] == "untrusted"
                assert store.cost_policies[(worker_scope, "shared")].limit == 2
                assert worker_scope in store.tool_scopes[launch_key]
            finally:
                reset_hermes_home_override(tok_worker)
    finally:
        set_multiplex_active(prev_multiplex)
