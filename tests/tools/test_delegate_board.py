"""Tests for the delegate_board tool (tools/delegate_board_tool.py)."""

from __future__ import annotations

import builtins
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from tools.delegate_board_tool import _handle_delegate_board

BATCH = "dlg-batch-0001"


@pytest.fixture(autouse=True)
def _board_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    return tmp_path


def _child(subagent_id: str, batch_id: str = BATCH) -> SimpleNamespace:
    return SimpleNamespace(_subagent_id=subagent_id, _delegation_id=batch_id, session_id="sess-1")


def _call(agent, **args) -> dict:
    return json.loads(_handle_delegate_board(args, parent_agent=agent))


def test_handler_is_registered_under_the_children_only_board_toolset():
    from tools.registry import registry

    entry = registry.get_entry("delegate_board")
    assert entry is not None
    assert entry.toolset == "delegation_board"


def test_outside_a_delegation_the_handler_returns_a_tool_error():
    for agent in (None, SimpleNamespace(session_id="parent-session")):
        out = _call(agent, action="list")
        assert "error" in out
        assert "children only" in out["error"]


def test_siblings_of_one_batch_post_list_search_and_see_each_other():
    alpha, beta = _child("sa-0-aaaa1111"), _child("sa-1-bbbb2222")
    posted = _call(alpha, action="post", text="North slope leak near the drain", kind="finding")
    assert posted["ok"] is True
    assert posted["entry"]["id"] == "G1"
    assert posted["entry"]["author"] == "sa-0-aaaa1111"
    assert posted["entry"]["kind"] == "finding"
    assert _call(beta, action="post", text="Gutter note")["entry"]["id"] == "G2"

    listed = _call(beta, action="list")
    assert listed["count"] == 2
    assert [entry["id"] for entry in listed["entries"]] == ["G1", "G2"]
    assert [entry["text"] for entry in listed["entries"]] == [
        "North slope leak near the drain",
        "Gutter note",
    ]

    found = _call(beta, action="search", query="LEAK north")
    assert found["count"] == 1 and found["entries"][0]["id"] == "G1"
    assert _call(beta, action="search", query="leak missingterm")["entries"] == []
    assert _call(beta, action="list", limit=1)["entries"][0]["id"] == "G2"


def test_identical_posts_dedupe_on_the_batch_board_only():
    alpha, beta = _child("sa-0-aaaa1111"), _child("sa-1-bbbb2222", batch_id="other-batch")
    first = _call(alpha, action="post", text="same finding", kind="finding")
    again = _call(alpha, action="post", text="same finding", kind="finding")
    assert first["entry"]["n"] == again["entry"]["n"] == 1
    other_batch = _call(beta, action="post", text="same finding", kind="finding")
    assert other_batch["entry"]["n"] == 1
    assert _call(beta, action="list")["count"] == 1


def test_claim_reports_conflicts_with_siblings_and_defaults_ttl():
    alpha, beta = _child("sa-0-aaaa1111"), _child("sa-1-bbbb2222")
    mine = _call(alpha, action="claim", subject="north slope leak")
    assert mine["ok"] is True and mine["conflict"] is False and mine["conflicts"] == []
    assert mine["entry"]["kind"] == "claim" and mine["entry"]["ttl_minutes"] == 30

    refreshed = _call(alpha, action="claim", subject="north slope leak", ttl_minutes=10)
    assert refreshed["conflicts"] == []

    theirs = _call(beta, action="claim", subject="North Slope Leak", ttl_minutes="45")
    assert theirs["conflict"] is True
    assert [claim["author"] for claim in theirs["conflicts"]] == ["sa-0-aaaa1111"]
    assert theirs["conflicts"][0]["subject"] == "north slope leak"

    # Now both siblings hold the subject, so either one sees the other as a conflict.
    seen_by_alpha = _call(alpha, action="claim", subject="north slope leak")
    assert [claim["author"] for claim in seen_by_alpha["conflicts"]] == ["sa-1-bbbb2222"]


def test_invalid_arguments_become_tool_errors_without_writing_the_board():
    child = _child("sa-0-aaaa1111")
    assert "action must be one of" in _call(child, action="shout")["error"]
    assert "text is required" in _call(child, action="post", text="   ")["error"]
    assert "kind for action='post'" in _call(child, action="post", text="x", kind="claim")["error"]
    assert "ttl_minutes must be a positive integer" in _call(
        child, action="claim", subject="s", ttl_minutes=0
    )["error"]
    assert "limit must be a positive integer" in _call(child, action="list", limit="many")["error"]
    assert "subject is required" in _call(child, action="claim", subject=" ")["error"]
    assert _call(child, action="list")["count"] == 0


def test_the_board_is_off_by_default_and_granted_only_when_opted_in(monkeypatch):
    from agent.delegation_context import delegated_child_context
    from agent.subagents import toolsets as subagent_toolsets
    from agent.subagents.toolsets import _resolve_child_toolsets
    from tools import schemas
    from tools.toolsets import _get_platform_tools, _select_tool_names

    parent = SimpleNamespace(enabled_toolsets=["hermes-cli"], disabled_toolsets=[])
    # Opt-in default false: child toolsets are exactly what they were before the board existed.
    enabled, disabled = _resolve_child_toolsets(parent, None, "leaf")
    assert "delegation_board" not in enabled and "delegation" not in enabled

    monkeypatch.setattr(subagent_toolsets, "_get_shared_board", lambda: True)
    enabled, disabled = _resolve_child_toolsets(parent, None, "leaf")
    assert "delegation_board" in enabled and "delegation" not in enabled
    # A child builds its tool list inside delegated child context (agent/subagents/spawn.py).
    with delegated_child_context():
        definitions = schemas.get_tool_definitions(
            enabled, disabled_toolsets=disabled, quiet_mode=True, skip_tool_search_assembly=True
        )
    names = {item["function"]["name"] for item in definitions}
    assert "delegate_board" in names
    assert "delegate_task" not in names

    # The parent's own session never selects the board toolset.
    assert "delegate_board" not in _select_tool_names(["hermes-cli"], None, quiet_mode=True)
    platform_toolsets = _get_platform_tools(
        {"platform_toolsets": {"cli": ["hermes-cli"]}}, "cli", include_default_mcp_servers=False
    )
    assert "delegation_board" not in platform_toolsets


def test_the_board_is_admitted_only_with_an_explicit_opt_in_and_no_disable(monkeypatch):
    from agent.subagents import toolsets as subagent_toolsets
    from agent.subagents.toolsets import ProfileToolLimits, _resolve_child_toolsets

    parent = SimpleNamespace(enabled_toolsets=["hermes-cli"], disabled_toolsets=[])
    monkeypatch.setattr(subagent_toolsets, "_get_shared_board", lambda: True)

    # A routed profile's saved tool list is a hard cap: the board is granted only when the cap
    # names the delegation_board toolset itself, not merely because the cap allows delegating.
    capped, _ = _resolve_child_toolsets(
        parent, ["web", "spotify"], "leaf", ProfileToolLimits(["web", "spotify"], [])
    )
    assert "delegation_board" not in capped
    capped_del, _ = _resolve_child_toolsets(
        parent, ["web", "delegation"], "orchestrator", ProfileToolLimits(["web", "delegation"], [])
    )
    assert "delegation" in capped_del and "delegation_board" not in capped_del
    capped_board, _ = _resolve_child_toolsets(
        parent, ["web", "delegation", "delegation_board"], "orchestrator",
        ProfileToolLimits(["web", "delegation", "delegation_board"], []),
    )
    assert "delegation_board" in capped_board

    # A profile that saved no tool list has no cap beyond the parent's: the opt-in is enough.
    uncapped, _ = _resolve_child_toolsets(parent, None, "leaf", ProfileToolLimits(None, []))
    assert "delegation_board" in uncapped
    # The profile's own disabled list blocks the board like the parent's does.
    disabled_profile, _ = _resolve_child_toolsets(
        parent, None, "leaf", ProfileToolLimits(None, ["delegation_board"])
    )
    assert "delegation_board" not in disabled_profile

    # An inherited disable is respected, never stripped, and stays in the child's disabled list.
    disabled_parent = SimpleNamespace(
        enabled_toolsets=["hermes-cli"], disabled_toolsets=["delegation_board"]
    )
    enabled, disabled = _resolve_child_toolsets(disabled_parent, None, "leaf")
    assert "delegation_board" not in enabled
    assert "delegation_board" in disabled


def test_a_board_listed_by_the_parent_is_dropped_when_the_opt_in_is_off(monkeypatch):
    from agent.subagents import toolsets as subagent_toolsets
    from agent.subagents.toolsets import _resolve_child_toolsets

    monkeypatch.setattr(subagent_toolsets, "_get_shared_board", lambda: False)
    parent = SimpleNamespace(
        enabled_toolsets=["hermes-cli", "delegation_board"], disabled_toolsets=[]
    )
    enabled, _ = _resolve_child_toolsets(parent, None, "leaf")
    assert "delegation_board" not in enabled


def test_parent_wildcard_implicit_and_explicit_selection_never_exposes_the_board():
    """UNLISTED_TOOLSETS hides the toggle; the selection gates enforce child-only exposure:
    all/*, an implicit all-tools session (no enabled list), and a parent naming the toolset
    itself do not select delegate_board; a delegated child only gets it from the explicit
    grant its resolver appends, never through a wildcard, and a disable still wins."""
    from agent.delegation_context import delegated_child_context
    from tools.toolsets import _select_tool_names, resolve_toolset

    assert "delegate_board" not in resolve_toolset("all")
    assert "delegate_board" not in resolve_toolset("*")
    for enabled in (["all"], ["*"], None, ["hermes-cli", "delegation_board"]):
        assert "delegate_board" not in _select_tool_names(enabled, None, quiet_mode=True), enabled
    with delegated_child_context():
        assert "delegate_board" not in _select_tool_names(["all"], None, quiet_mode=True)
        assert "delegate_board" not in _select_tool_names(["*"], None, quiet_mode=True)
        assert "delegate_board" not in _select_tool_names(None, None, quiet_mode=True)
        assert "delegate_board" in _select_tool_names(
            ["hermes-cli", "delegation_board"], None, quiet_mode=True
        )
        assert "delegate_board" not in _select_tool_names(
            ["hermes-cli", "delegation_board"], ["delegation_board"], quiet_mode=True
        )


def test_a_child_without_a_dispatch_stamped_batch_id_fails_closed():
    """The ambient delegation ContextVar carries a per-child kernel owner id, not the batch:
    it must never be read as the board id."""
    from agent.delegation_context import delegated_child_context

    bare = SimpleNamespace(_subagent_id="sa-0-aaaa1111", session_id="sess-1")
    with delegated_child_context("sess-1", delegation_id="per-child-kernel-owner"):
        out = _call(bare, action="list")
    assert "error" in out and "children only" in out["error"]


def test_the_dispatch_board_home_wins_over_the_child_ambient_home(tmp_path, monkeypatch):
    """A profile-routed child has its own HERMES_HOME; the pinned dispatch home keeps one board."""
    shared = tmp_path / "parent-profile"
    alpha = SimpleNamespace(
        _subagent_id="sa-0-aaaa1111", _delegation_board_id=BATCH,
        _delegation_board_home=str(shared), session_id="sess-a",
    )
    beta = SimpleNamespace(
        _subagent_id="sa-1-bbbb2222", _delegation_board_id=BATCH,
        _delegation_board_home=str(shared), session_id="sess-b",
    )
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "child-profile"))
    assert _call(alpha, action="post", text="parent-home finding")["ok"] is True
    listed = _call(beta, action="list")
    assert listed["count"] == 1 and listed["entries"][0]["text"] == "parent-home finding"


def test_an_unreadable_claim_register_returns_a_tool_error(monkeypatch):
    """The tool boundary turns a failed register read into an explicit error, not an
    empty conflict list that would overwrite the live lease."""
    from agent import delegation_board as board

    alpha, beta = _child("sa-0-aaaa1111"), _child("sa-1-bbbb2222")
    assert _call(alpha, action="claim", subject="sub", ttl_minutes=1440)["ok"] is True
    register = board._claims_path(BATCH)
    real_open = builtins.open

    def deny_register_read(path, *args, **kwargs):
        if Path(path) == register and (not args or args[0] == "r"):
            raise PermissionError(13, "Permission denied", str(path))
        return real_open(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(builtins, "open", deny_register_read)
        out = _call(beta, action="claim", subject="sub")
    assert "error" in out and "unreadable" in out["error"]
    listed = _call(beta, action="claim", subject="sub")
    assert [claim["author"] for claim in listed["conflicts"]] == ["sa-0-aaaa1111"]


def _dispatched(agent, **args) -> dict:
    """Call the tool the way the agent loop does: through handle_function_call, no parent kwarg."""
    from tools.calls import handle_function_call

    return json.loads(
        handle_function_call(
            "delegate_board", args, task_id=f"task-{agent.session_id}", session_id=agent.session_id
        )
    )


def test_a_bound_child_reaches_the_board_through_production_dispatch():
    """The executor binds the child it is dispatching for; the registry forwards no agent."""
    from agent import delegation_board as board

    alpha, beta = _child("sa-0-aaaa1111"), _child("sa-1-bbbb2222")
    with board.calling_child(alpha):
        posted = _dispatched(alpha, action="post", text="North slope leak", kind="finding")
    assert posted["ok"] is True and posted["entry"]["author"] == "sa-0-aaaa1111"
    with board.calling_child(beta):
        listed = _dispatched(beta, action="list")
    assert [entry["text"] for entry in listed["entries"]] == ["North slope leak"]


def test_production_dispatch_refuses_an_unbound_or_parent_caller():
    from agent import delegation_board as board
    from tools.calls import handle_function_call

    plain = json.loads(handle_function_call("delegate_board", {"action": "list"}, task_id="t", session_id="parent"))
    assert "error" in plain and "children only" in plain["error"]
    parent = SimpleNamespace(session_id="parent-session")
    with board.calling_child(parent):
        bound_parent = json.loads(
            handle_function_call("delegate_board", {"action": "list"}, task_id="t", session_id="parent-session")
        )
    assert "error" in bound_parent and "children only" in bound_parent["error"]
