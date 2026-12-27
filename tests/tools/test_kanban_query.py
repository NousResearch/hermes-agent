"""Frozen contract for the ``kanban_query`` tool surface (SPEC.md §2.1, G01-G05).

Surface tests: the tool is exercised through the real registry and the real
toolset resolution, never through a private import of a handler.
"""
from __future__ import annotations

import json
from pathlib import Path

import pytest


@pytest.fixture
def bare_env(tmp_path, monkeypatch):
    """Isolated profile home with the kanban toolset NOT opted in and no worker env."""
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("HERMES_KANBAN_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    for var in ("HERMES_KANBAN_TASK", "HERMES_KANBAN_BOARD", "HERMES_KANBAN_DB",
                "HERMES_DELEGATED_CHILD_CONTEXT"):
        monkeypatch.delenv(var, raising=False)
    from tools.registry import invalidate_check_fn_cache
    invalidate_check_fn_cache()
    yield home
    invalidate_check_fn_cache()


def _opt_in_kanban():
    from hermes_cli.config import save_config
    save_config({"toolsets": ["kanban"]})
    from tools.registry import invalidate_check_fn_cache
    invalidate_check_fn_cache()


def _definitions(names):
    from tools.registry import registry
    return {
        row["function"]["name"]: row["function"]
        for row in registry.get_definitions(set(names), quiet=True)
    }


def test_query_tool_visible_with_schema_exposed(bare_env):
    """G01: a kanban-opted-in profile sees kanban_query with 14 params and no 'board'."""
    from tools import kanban_tools  # registers the real kanban handlers
    from tools.toolsets import resolve_toolset
    _opt_in_kanban()
    definitions = _definitions(resolve_toolset("kanban"))
    assert "kanban_query" in definitions, (
        f"kanban_query missing from the kanban surface: {sorted(definitions)}")
    schema = definitions["kanban_query"]
    props = schema["parameters"]["properties"]
    assert len(props) == 14, f"schema must expose exactly 14 parameters, got {sorted(props)}"
    assert "board" not in props, "KANBAN_QUERY_SCHEMA must not declare a 'board' property (D-03)"
    assert "boards" in props, f"schema must expose boards, got {sorted(props)}"
    assert schema["parameters"].get("required", []) == [], schema["parameters"]


def test_query_tool_visible_to_dispatched_worker(bare_env, monkeypatch):
    """G02: a dispatched worker sees kanban_query on the kanban_show gate, not kanban_list."""
    from tools import kanban_tools  # registers the real kanban handlers
    from tools.registry import invalidate_check_fn_cache
    names = {"kanban_show", "kanban_list", "kanban_query"}
    monkeypatch.setenv("HERMES_KANBAN_TASK", "t_0000abcd")
    monkeypatch.setenv("HERMES_KANBAN_BOARD", "beta")
    invalidate_check_fn_cache()
    visible = set(_definitions(names))
    assert "kanban_query" in visible, f"dispatched worker must see kanban_query: {sorted(visible)}"
    assert "kanban_show" in visible, f"kanban_show must stay visible to a worker: {sorted(visible)}"
    assert "kanban_list" not in visible, f"kanban_list stays orchestrator-only: {sorted(visible)}"
    monkeypatch.delenv("HERMES_KANBAN_TASK", raising=False)
    invalidate_check_fn_cache()
    hidden = set(_definitions(names))
    assert "kanban_query" not in hidden, f"without the opt-in no kanban tool is visible: {sorted(hidden)}"
    assert "kanban_show" not in hidden, f"same gate as kanban_show: {sorted(hidden)}"


def test_query_tool_is_core_and_not_deferred(bare_env):
    """G04: kanban_query is core, in the kanban toolset, and never deferred."""
    from tools import kanban_tools  # registers the real kanban handlers
    from tools.deferral import is_deferrable_tool_name
    from tools.registry import registry
    from tools.toolsets import TOOLSETS, _HERMES_CORE_TOOLS, resolve_toolset
    assert "kanban_query" in _HERMES_CORE_TOOLS, "kanban_query must be in _HERMES_CORE_TOOLS"
    assert "kanban_query" in TOOLSETS["kanban"]["tools"], "the kanban toolset must list kanban_query"
    assert "kanban_query" in resolve_toolset("kanban"), "resolve_toolset('kanban') misses kanban_query"
    assert is_deferrable_tool_name("kanban_query") is False, (
        "kanban_query must never be deferrable by tool_search")
    assert registry.get_toolset_for_tool("kanban_query") == "kanban", (
        f"kanban_query must register into the kanban toolset, got "
        f"{registry.get_toolset_for_tool('kanban_query')!r}")


def test_query_tool_rejects_board_parameter(bare_env):
    """G05: the handler refuses the unknown 'board' parameter before doing any work."""
    from tools import kanban_tools  # registers the real kanban handlers
    from tools.registry import registry
    result = json.loads(registry.dispatch("kanban_query", {"board": "x"}))
    error = result.get("error", "")
    assert error.startswith("kanban_query: unknown parameter(s): board"), result
    schema = registry.get_schema("kanban_query")
    assert schema is not None, "kanban_query must be registered in the real registry"
    valid = ", ".join(sorted(schema["parameters"]["properties"]))
    assert error == (
        f"kanban_query: unknown parameter(s): board. Valid parameters: {valid}. Nothing changed."
    ), result
