"""An ACP execution's session tool scope reaches its own profile's config MCP servers (#143502).

An ACP session that borrows editor MCP servers runs each turn under ``session_tool_scope(
'editor-session:<hash>')``. Its profile's config servers (``mcp_servers`` in config.yaml) are keyed
by the serving profile (bare name outside a multiplexer, ``(profile, name)`` under one), so
connection resolution, trust/cost/parallel policy ledgers, visibility/status surfaces, cross-profile
adoption admission, owner secret scope resolution, and lazy first-use wake-up must all map a bound
session tool scope back to the serving profile without relaxing profile (#106005) or sibling-session
isolation.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def ledgers(monkeypatch):
    from tools.mcp import policy as mcp_policy
    from tools.mcp.models import get_runtime_store

    store = get_runtime_store()
    for attr in (
        "servers",
        "lazy_configs",
        "lazy_fingerprints",
        "lazy_tool_names",
        "tool_scopes",
        "scope_keys",
        "adopted_identities",
        "trust_levels",
        "cost_policies",
        "tool_server_names",
        "connect_errors",
        "connect_failures",
        "connect_retry_after",
    ):
        monkeypatch.setattr(store, attr, {})
    for attr in ("connecting", "parallel_safe"):
        monkeypatch.setattr(store, attr, set())
    monkeypatch.setattr(mcp_policy, "_spent", {})
    return store


def _live(name: str, *, identity: str | None = None, tools: list[str] | None = None):
    return SimpleNamespace(
        name=name,
        session=object(),
        _resolved_identity=identity,
        _registered_tool_names=list(tools or []),
        _tools=[],
        _park_reason=None,
        _sampling=None,
        _is_recycled_stdio=lambda: False,
    )


def test_single_profile_session_scope_reaches_bare_connection(ledgers, monkeypatch):
    from agent import secret_scope
    from hermes_platform import declaration
    from tools.mcp.handlers import _make_check_fn
    from tools.mcp.models import _foreign_admission, _resolve_server_key
    from tools.registry import session_tool_scope

    monkeypatch.setattr(secret_scope, "serves_routed_profile", lambda: False)
    monkeypatch.setattr(declaration, "lookup", lambda _name: None)
    server = ledgers.servers["search"] = _live("search")

    with session_tool_scope("editor-session:abc"):
        assert _resolve_server_key("search") == "search"
        assert _foreign_admission("search", server) is None
        assert _make_check_fn("search")() is True
        # A name the profile does not have keeps the session's own (absent) key.
        assert _resolve_server_key("github") == ("editor-session:abc", "github")


def test_multiplexed_session_scope_reaches_serving_profile_only(ledgers, monkeypatch):
    from agent import secret_scope
    from tools.mcp.models import _foreign_admission, _resolve_server_key
    from tools.registry import registry, session_tool_scope

    monkeypatch.setattr(secret_scope, "serves_routed_profile", lambda: True)
    monkeypatch.setattr(registry, "current_scope_key", lambda: "/profiles/alpha")
    mine = ledgers.servers[("/profiles/alpha", "docs")] = _live("docs")
    ledgers.servers[("/profiles/other", "docs")] = _live("docs")
    ledgers.scope_keys[("/profiles/alpha", "docs")] = "/profiles/alpha"
    ledgers.scope_keys[("/profiles/other", "docs")] = "/profiles/other"

    with session_tool_scope("editor-session:abc"):
        assert _resolve_server_key("docs") == ("/profiles/alpha", "docs")
        assert _foreign_admission("docs", mine) is None
        assert _resolve_server_key("github") == ("editor-session:abc", "github")

    # A profile overlay itself (no session scope) never reaches another profile (#106005).
    monkeypatch.setattr(registry, "current_scope_key", lambda: "/profiles/gamma")
    assert _resolve_server_key("docs") == ("/profiles/gamma", "docs")


def test_session_own_connection_wins_and_sibling_sessions_stay_isolated(ledgers, monkeypatch):
    from agent import secret_scope
    from tools.mcp.models import (
        _foreign_admission,
        _key_visible_in_scope,
        _resolve_server_key,
        _server_visible_in_scope,
    )
    from tools.registry import session_tool_scope

    monkeypatch.setattr(secret_scope, "serves_routed_profile", lambda: False)
    ledgers.servers["editor_x"] = _live("editor_x")
    session_a_srv = ledgers.servers[("editor-session:a", "editor_x")] = _live("editor_x")
    # Deliberately omit scope_keys for the sibling tuple key to ensure None == None never matches.
    sibling_only = ledgers.servers[("editor-session:a", "only_a")] = _live("only_a")

    with session_tool_scope("editor-session:a"):
        assert _resolve_server_key("editor_x") == ("editor-session:a", "editor_x")
        assert _foreign_admission("editor_x", session_a_srv) is None

    with session_tool_scope("editor-session:b"):
        assert _resolve_server_key("only_a") == ("editor-session:b", "only_a")
        assert _foreign_admission("only_a", sibling_only) == (("editor-session:a", "only_a"), None)
        assert _server_visible_in_scope(("editor-session:a", "only_a"), "editor-session:b") is False
        assert _key_visible_in_scope(("editor-session:a", "only_a"), "editor-session:b") is False


def test_policy_ledgers_inherit_serving_profile_without_bypassing_consumer_trust(
    ledgers, monkeypatch, tmp_path
):
    from agent import secret_scope
    from approval import context as approval_context
    from tools.mcp.models import _TRUST_FULL, _TRUST_UNTRUSTED
    from tools.mcp.policy import _trust_gate_check, _untrusted, parse_cost_policy
    from tools.registry import registry, session_tool_scope

    monkeypatch.setattr(approval_context, "get_current_session_key", lambda: "acp-chat-1")

    # 1. Single-profile: trust_levels + cost_policies apply inside session_tool_scope.
    monkeypatch.setattr(secret_scope, "serves_routed_profile", lambda: False)
    ledgers.servers["search"] = _live("search")
    ledgers.trust_levels["search"] = _TRUST_FULL
    policy = parse_cost_policy({"query": 1}, spend_limit=5, where="test")
    assert policy is not None
    ledgers.cost_policies["search"] = policy

    # Session-owned editor server with explicit untrusted policy keeps its own key.
    ledgers.servers["editor_srv"] = _live("editor_srv")
    ledgers.trust_levels["editor_srv"] = _TRUST_FULL
    ledgers.servers[("editor-session:abc", "editor_srv")] = _live("editor_srv")
    ledgers.trust_levels[("editor-session:abc", "editor_srv")] = _TRUST_UNTRUSTED

    with session_tool_scope("editor-session:abc"):
        assert _untrusted("search") is False
        booked: list = []
        assert _trust_gate_check("search", "query", booked) is None
        assert len(booked) == 1
        assert _untrusted("editor_srv") is True

    # 2. Multiplexed: routed profile config fallback reads the routed profile's home (not global),
    #    and consuming profile's untrusted policy still overrides an adopted full connection (#133722).
    profile_home = tmp_path / "profile-beta"
    profile_home.mkdir()
    (profile_home / "config.yaml").write_text(
        "mcp_servers:\n  routed_srv:\n    command: echo\n",
        encoding="utf-8",
    )
    beta = str(profile_home)
    monkeypatch.setattr(secret_scope, "serves_routed_profile", lambda: True)
    monkeypatch.setattr(registry, "current_scope_key", lambda: beta)

    ledgers.servers[("/profiles/alpha", "shared")] = _live("shared")
    ledgers.tool_scopes[("/profiles/alpha", "shared")] = {beta}
    ledgers.trust_levels[("/profiles/alpha", "shared")] = _TRUST_FULL
    ledgers.trust_levels[(beta, "shared")] = _TRUST_UNTRUSTED

    with session_tool_scope("editor-session:abc"):
        assert _untrusted("routed_srv") is False
        assert _trust_gate_check("routed_srv", "ping") is None
        assert _untrusted("shared") is True


def test_parallel_safe_uses_caller_policy_key_in_session_scope(ledgers, monkeypatch):
    from agent import secret_scope
    from tools.mcp.manager import is_mcp_tool_parallel_safe
    from tools.mcp.models import _caller_policy_key
    from tools.registry import registry, session_tool_scope

    monkeypatch.setattr(secret_scope, "serves_routed_profile", lambda: False)
    ledgers.servers["search"] = _live("search")
    ledgers.parallel_safe.add("search")
    ledgers.tool_server_names["mcp__search__run"] = "search"
    ledgers.tool_server_names["mcp__editor_only__run"] = "editor_only"

    with session_tool_scope("editor-session:abc"):
        assert is_mcp_tool_parallel_safe("mcp__search__run") is True
        assert _caller_policy_key("search") in ledgers.parallel_safe
        assert is_mcp_tool_parallel_safe("mcp__editor_only__run") is False

    monkeypatch.setattr(secret_scope, "serves_routed_profile", lambda: True)
    monkeypatch.setattr(registry, "current_scope_key", lambda: "/profiles/alpha")
    ledgers.servers[("/profiles/alpha", "docs")] = _live("docs")
    ledgers.parallel_safe.add(("/profiles/alpha", "docs"))
    ledgers.tool_server_names["mcp__docs__get"] = "docs"

    with session_tool_scope("editor-session:abc"):
        assert is_mcp_tool_parallel_safe("mcp__docs__get") is True


def test_visibility_status_and_owner_scope_home_in_session_scope(ledgers, monkeypatch):
    from agent import secret_scope
    from tools.mcp.manager import _owner_scope_home, get_mcp_status
    from tools.registry import registry, session_tool_scope

    monkeypatch.setattr(secret_scope, "serves_routed_profile", lambda: False)
    monkeypatch.setattr(secret_scope, "current_secret_scope_home", lambda: None)
    ledgers.servers["search"] = _live("search", tools=["mcp_search_run"])
    ledgers.lazy_configs["lazy_srv"] = {"command": "echo", "lazy": True}
    ledgers.lazy_tool_names["lazy_srv"] = ["mcp_lazy_srv_ping"]
    ledgers.servers[("editor-session:other", "other_ed")] = _live("other_ed", tools=["mcp_other_ed_x"])
    ledgers.scope_keys[("editor-session:other", "other_ed")] = "editor-session:other"

    configured = {
        "search": {"command": "echo"},
        "lazy_srv": {"command": "echo", "lazy": True},
        "other_ed": {"command": "echo"},
    }
    with session_tool_scope("editor-session:abc"):
        assert _owner_scope_home() is None
        by_name = {entry["name"]: entry for entry in get_mcp_status(configured=configured)}
        assert by_name["search"]["status"] == "connected"
        assert by_name["search"]["connected"] is True
        assert by_name["lazy_srv"]["status"] == "lazy"
        assert by_name["other_ed"]["status"] == "configured"

    monkeypatch.setattr(secret_scope, "serves_routed_profile", lambda: True)
    monkeypatch.setattr(registry, "current_scope_key", lambda: "/profiles/alpha")
    with session_tool_scope("editor-session:abc"):
        assert _owner_scope_home() == Path("/profiles/alpha")


def test_adopted_connection_admission_and_lapsed_detachment_in_session_scope(ledgers, monkeypatch):
    from agent import secret_scope
    from tools.mcp import handlers as mcp_handlers
    from tools.mcp.models import _check_call_admission, _foreign_admission
    from tools.registry import registry, session_tool_scope

    monkeypatch.setattr(secret_scope, "serves_routed_profile", lambda: True)
    monkeypatch.setattr(registry, "current_scope_key", lambda: "/profiles/beta")

    shared_key = ("/profiles/alpha", "shared")
    shared_srv = _live("shared", identity="id-v1")
    ledgers.servers[shared_key] = shared_srv
    ledgers.scope_keys[shared_key] = "/profiles/alpha"
    ledgers.tool_scopes[shared_key] = {"/profiles/beta"}
    ledgers.adopted_identities[shared_key] = {"/profiles/beta": "id-v1"}

    detached_calls: list[tuple] = []

    def fake_remove_server_scope(key, scope):
        detached_calls.append((key, scope))
        ledgers.tool_scopes.get(key, set()).discard(scope)

    monkeypatch.setattr(mcp_handlers, "_remove_server_scope", fake_remove_server_scope)
    monkeypatch.setattr(
        mcp_handlers._loop,
        "_run_on_mcp_loop",
        lambda factory, timeout=None: asyncio.run(factory()),
    )

    with session_tool_scope("editor-session:abc"):
        # Valid adopted identity stays admitted inside the ACP session scope.
        assert _foreign_admission("shared", shared_srv) == (shared_key, "id-v1")

        async def ok_call():
            _check_call_admission(shared_srv)
            return "ok"

        assert mcp_handlers._run_admitted("shared", shared_srv, ok_call, tool_timeout=5.0) == "ok"
        assert detached_calls == []

        # When the shared connection's identity drifts, detachment targets '/profiles/beta'
        # (not the ephemeral 'editor-session:abc' scope).
        shared_srv._resolved_identity = "id-v2"
        refused = mcp_handlers._run_admitted("shared", shared_srv, ok_call, tool_timeout=5.0)
        assert "reconnected with different credentials" in refused
        assert detached_calls == [(shared_key, "/profiles/beta")]
        assert "/profiles/beta" not in ledgers.tool_scopes[shared_key]


def test_lazy_server_wakeup_from_session_scope_binds_to_serving_profile(ledgers, monkeypatch):
    from agent import secret_scope
    from tools.mcp import manager as mcp_manager
    from tools.mcp.models import _mcp_registry_scope
    from tools.registry import current_session_tool_scope, session_tool_scope

    monkeypatch.setattr(secret_scope, "serves_routed_profile", lambda: False)
    ledgers.lazy_configs["lazy_srv"] = {"command": "echo", "lazy": True}
    ledgers.lazy_fingerprints["lazy_srv"] = "fp-1"
    ledgers.lazy_tool_names["lazy_srv"] = ["mcp_lazy_srv_ping"]

    observed_scopes: list[tuple[str | None, str | None]] = []
    deregistered: list[tuple] = []

    async def fake_discover_and_register(name: str, _config: dict):
        observed_scopes.append((_mcp_registry_scope(), current_session_tool_scope()))
        srv = _live(name, tools=["mcp_lazy_srv_ping"])
        mcp_manager._adopt_server(name, srv)
        return ["mcp_lazy_srv_ping"]

    monkeypatch.setattr(mcp_manager._loop, "_ensure_mcp_loop", lambda: None)
    monkeypatch.setattr(
        mcp_manager._loop,
        "_run_on_mcp_loop",
        lambda factory, timeout=None: asyncio.run(factory()),
    )
    monkeypatch.setattr(mcp_manager, "_discover_and_register_server", fake_discover_and_register)
    monkeypatch.setattr(
        mcp_manager._registration,
        "_deregister_mcp_tool_all_scopes",
        lambda key, tool_name: deregistered.append((key, tool_name)),
    )

    with session_tool_scope("editor-session:abc"):
        assert mcp_manager._ensure_lazy_server_connected("lazy_srv") is True
        # Outer session scope is cleanly restored after wake-up.
        assert current_session_tool_scope() == "editor-session:abc"

    # Discovery ran under the profile scope (None), publishing under bare 'lazy_srv'.
    assert observed_scopes == [(None, None)]
    assert "lazy_srv" in ledgers.servers
    assert ("editor-session:abc", "lazy_srv") not in ledgers.servers
    assert "lazy_srv" not in ledgers.connecting
    assert "lazy_srv" not in ledgers.lazy_configs
    assert deregistered == []
