"""Real multi-profile MCP isolation journeys: per-profile connection keys, trust isolation, and adoption safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.secret_scope import set_multiplex_active
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.tools.mcp.fixtures import RunningFakeHttpMcpServer, multiplex_profiles, reset_mcp_state, scoped_home
from tools.mcp.manager import discover_mcp_tools, mcp_servers_ready
from tools.mcp.models import _resolve_server_key, get_runtime_store
from tools.mcp.schema import config_fingerprint, get_cached_entry, write_cache_entry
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

@pytest.mark.parametrize("stale_cache", [False, True], ids=["missing", "stale"])
def test_adopting_live_mcp_persists_profile_schema_cache(tmp_path: Path, stale_cache: bool) -> None:
    owner, adopter = tmp_path / "owner", tmp_path / "adopter"
    owner.mkdir()
    adopter.mkdir()
    with multiplex_profiles(), RunningFakeHttpMcpServer() as server:
        config = {"url": server.url, "lazy": True, "tools": {"include": ["read_item"]}}
        fingerprint = config_fingerprint(config)
        for home in (owner, adopter):
            (home / "config.yaml").write_text(json.dumps({"mcp_servers": {"shared": config}}), encoding="utf-8")

        with scoped_home(owner):
            discover_mcp_tools()
            owner_key = _resolve_server_key("shared")
            owner_task = get_runtime_store().servers[owner_key]
            # Model a cacheable tools/list manifest; the SDK fixture defaults to TTL zero.
            owner_task._list_cache_meta["ttl_ms"] = 60_000
        owner_cache = owner / "cache" / "mcp_schema_cache.json"
        owner_bytes = owner_cache.read_bytes()

        with scoped_home(adopter):
            if stale_cache:
                write_cache_entry("shared", "stale-fingerprint", tools=[])
            assert get_cached_entry("shared", fingerprint) is None
            discover_mcp_tools()
            assert "mcp__shared__read_item" in registry.get_tool_names_for_toolset("mcp-shared")
            assert list(get_runtime_store().servers) == [owner_key]
            entry = get_cached_entry("shared", fingerprint)
            assert entry is not None, "adopting a live connection must populate this profile's schema cache"
            assert [tool["name"] for tool in entry["tools"]] == ["read_item"]
        assert owner_cache.read_bytes() == owner_bytes
