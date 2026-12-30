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
    stdio_server_config,
)
from tests.waiting import wait_until
from tools.mcp import handlers, transport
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


def _http_config(url: str, trust: str, **extra) -> str:
    return json.dumps({"mcp_servers": {"shared": {"url": url, "trust": trust, **extra}}})


def _edit_and_reconcile(home: Path, text: str) -> None:
    (home / "config.yaml").write_text(text, encoding="utf-8")
    reconcile_mcp_servers_with_config()


def _borrows(scope: str, key) -> bool:
    return scope in get_runtime_store().tool_scopes.get(key, ())


def test_reconcile_restores_no_policy_for_a_profile_that_just_detached(tmp_path: Path, monkeypatch) -> None:
    """A profile that stops borrowing a connection while the reconcile runs keeps no trust record of it."""
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        full = _http_config(srv.url, "full")
        _, adopter, scope, key, _ = connect_shared_http_server(tmp_path, full, full, prefix="detach")
        digest = handlers._adopter_identity_digest

        def detach_meanwhile(name: str, config: dict) -> str | None:
            handlers._remove_server_scope(key, scope)
            return digest(name, config)

        monkeypatch.setattr(handlers, "_adopter_identity_digest", detach_meanwhile)
        with scoped_home(adopter):
            handlers.reconcile_adopter_utilities({"shared": {"url": srv.url, "trust": "full"}}, scope)
        assert (scope, "shared") not in get_runtime_store().trust_levels


def test_trust_edit_applies_while_the_shared_server_is_idle(tmp_path: Path) -> None:
    """A shared stdio server stopped by its idle timeout has no session. The edit still counts for the next
    call, which is checked before the server is started again. (Profiles share a stdio server only when its
    ``env`` pins the ``HERMES_HOME`` that otherwise differs per profile.)"""
    ledger = tmp_path / "ledger.json"

    def config(trust: str) -> str:
        return json.dumps({"mcp_servers": {"shared": stdio_server_config(
            env={"FAKE_MCP_LEDGER_PATH": str(ledger), "HERMES_HOME": str(tmp_path)},
            extra={"trust": trust, "cwd": str(Path.cwd()), "idle_timeout_seconds": 1})}})

    with multiplex_profiles():
        _, adopter, scope, key, task = connect_shared_http_server(
            tmp_path, config("full"), config("full"), prefix="idle")
        assert _borrows(scope, key)
        wait_until(lambda: task.session is None, timeout=15.0, what="idle shared server stopped")
        with scoped_home(adopter):
            _edit_and_reconcile(adopter, config("untrusted"))
            assert "error" in call_mcp_tool("mcp__shared__mutate", {"value": "after-edit"})
            assert not ledger.exists() and task.session is None
            _edit_and_reconcile(adopter, config("full"))
            assert "error" not in call_mcp_tool("mcp__shared__mutate", {"value": "full-again"})
            assert json.loads(ledger.read_text(encoding="utf-8")) == ["full-again"]


@pytest.mark.parametrize("edit", ["url", "unreachable url", "headers"])
def test_new_trust_is_not_applied_to_the_server_the_entry_no_longer_names(tmp_path: Path, edit: str) -> None:
    """One edit that points the entry at another server (or account) and trusts it: the borrowed connection is
    let go, and the new policy counts for the profile's own connection only."""
    with multiplex_profiles(), RunningFakeHttpMcpServer() as old, RunningFakeHttpMcpServer() as new:
        _, adopter, scope, key, task = connect_shared_http_server(
            tmp_path, _http_config(old.url, "full"), _http_config(old.url, "untrusted"), prefix="route")
        assert _borrows(scope, key)
        edited = {"url": _http_config(new.url, "full"),
                  "unreachable url": _http_config("http://127.0.0.1:9/mcp", "full", connect_timeout=2),
                  "headers": _http_config(old.url, "full", headers={"X-Account": "second"})}[edit]
        with scoped_home(adopter):
            _edit_and_reconcile(adopter, edited)
            assert not _borrows(scope, key)
            assert _resolve_server_key("shared") != key
            if edit == "unreachable url":
                assert registry.get_entry("mcp__shared__write_item") is None
            else:
                assert "error" not in call_mcp_tool("mcp__shared__write_item", {"item_id": "own"})
        assert new.faults.call_counts.get("write_item", 0) == (edit == "url")
        assert old.faults.call_counts.get("write_item", 0) == (edit == "headers")
        assert get_runtime_store().servers[key] is task and task.session is not None


def test_an_unresolvable_entry_can_only_make_the_policy_stricter(tmp_path: Path) -> None:
    """While the entry names an unset variable nobody knows which server it means: ``full`` waits,
    ``untrusted`` applies, and the profile keeps its connection."""
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        unresolved = {"headers": {"Authorization": "Bearer ${MCP_TEST_UNSET_TOKEN}"}}
        for start, edited in (("untrusted", "full"), ("full", "untrusted")):
            with reset_mcp_state():
                _, adopter, scope, key, _ = connect_shared_http_server(
                    tmp_path, _http_config(srv.url, "full"), _http_config(srv.url, start), prefix=start)
                with scoped_home(adopter):
                    _edit_and_reconcile(adopter, _http_config(srv.url, edited, **unresolved))
                    assert _borrows(scope, key)
                    assert "error" in call_mcp_tool("mcp__shared__write_item", {"item_id": start})
        assert srv.faults.call_counts.get("write_item", 0) == 0


def test_a_slow_reconcile_does_not_put_an_older_trust_back(tmp_path: Path, monkeypatch) -> None:
    """A reconcile that read ``full`` and then waited must not undo the ``untrusted`` a later one applied."""
    with multiplex_profiles(), RunningFakeHttpMcpServer() as srv:
        full = _http_config(srv.url, "full")
        _, adopter, *_ = connect_shared_http_server(tmp_path, full, full, prefix="overlap")
        load = transport._load_mcp_config

        def read_then_overtaken() -> dict:
            snapshot = load()
            monkeypatch.setattr(transport, "_load_mcp_config", load)
            _edit_and_reconcile(adopter, _http_config(srv.url, "untrusted"))
            return snapshot

        with scoped_home(adopter):
            monkeypatch.setattr(transport, "_load_mcp_config", read_then_overtaken)
            reconcile_mcp_servers_with_config()
            assert "error" in call_mcp_tool("mcp__shared__write_item", {"item_id": "x"})
        assert srv.faults.call_counts.get("write_item", 0) == 0
