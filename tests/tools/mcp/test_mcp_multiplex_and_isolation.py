"""Real multi-profile MCP isolation journeys: per-profile connection keys, trust isolation, and adoption safety."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent.secret_scope import set_multiplex_active
from hermes_constants import reset_hermes_home_override, set_hermes_home_override
from tests.tools.mcp.fixtures import (
    RunningFakeHttpMcpServer,
    call_mcp_tool,
    connect_shared_http_server,
    multiplex_profiles,
    reset_mcp_state,
    scoped_home,
)
from tools.mcp import handlers
from tools.mcp.manager import discover_mcp_tools, mcp_servers_ready
from tools.mcp.models import _resolve_server_key, get_runtime_store
from tools.mcp.runtime import reconcile_mcp_servers_with_config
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


def test_trust_edit_reaches_an_owned_and_a_borrowed_connection(tmp_path: Path) -> None:
    """Setting ``trust: untrusted`` applies on the next reconcile, also in a profile that borrows another
    profile's live connection, and leaves the other profile's own policy alone."""
    def config(url: str, trust: str) -> str:
        return f"mcp_servers:\n  shared:\n    url: {url}\n    trust: {trust}\n"

    def write_refused(item: str) -> bool:
        return "error" in call_mcp_tool("mcp__shared__write_item", {"item_id": item})

    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        full = config(srv.url, "full")
        owner, adopter, *_ = connect_shared_http_server(tmp_path, full, full, prefix="trust")
        with scoped_home(adopter):
            assert not write_refused("before")
            (adopter / "config.yaml").write_text(config(srv.url, "untrusted"), encoding="utf-8")
            reconcile_mcp_servers_with_config()
            assert write_refused("borrowed")
        with scoped_home(owner):
            assert not write_refused("owner-still-full")
            (owner / "config.yaml").write_text(config(srv.url, "untrusted"), encoding="utf-8")
            reconcile_mcp_servers_with_config()
            assert write_refused("owned")
        assert srv.faults.call_counts.get("write_item") == 2


def test_reconcile_restores_no_policy_for_a_profile_that_just_detached(tmp_path: Path, monkeypatch) -> None:
    """A profile that stops borrowing a connection while the reconcile runs keeps no trust record of it."""
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        full = f"mcp_servers:\n  shared:\n    url: {srv.url}\n    trust: full\n"
        _, adopter, scope, key, _ = connect_shared_http_server(tmp_path, full, full, prefix="detach")
        config = {"shared": {"url": srv.url, "trust": "full"}}
        enabled = handlers.mcp_server_enabled

        def detach_first(cfg) -> bool:
            handlers._remove_server_scope(key, scope)
            return enabled(cfg)

        monkeypatch.setattr(handlers, "mcp_server_enabled", detach_first)
        with scoped_home(adopter):
            handlers.reconcile_adopter_utilities(config, scope)
        assert (scope, "shared") not in get_runtime_store().trust_levels
