"""``terminal`` tells the model to call ``process_manage`` by name. Under the default
Tool Search config that call has to be a declared tool, or a server that only
accepts declared tools returns it as text and the turn ends. Regression for #160749.
"""
import json

from hermes_cli.config_defaults import DEFAULT_CONFIG
from tools.deferral import ToolSearchConfig, assemble_tool_defs
from tools.registry import discover_builtin_tools, registry


def _incoming():
    discover_builtin_tools()
    defs = [registry.definition_for(name) for name in ("terminal", "process_manage", "todo_list")]
    assert all(defs), defs
    return defs


def _names(tool_defs):
    return {td["function"]["name"] for td in tool_defs}


def test_default_tool_search_declares_process_manage_beside_terminal():
    """The default defer list hides other cold tools and still sends process_manage."""
    config = ToolSearchConfig.from_raw(DEFAULT_CONFIG["tools"]["tool_search"])
    assembled = assemble_tool_defs(_incoming(), config=config)
    visible = _names(assembled.tool_defs)

    assert assembled.activated
    assert {"terminal", "process_manage", "tool_search"} <= visible
    assert "todo_list" not in visible
    terminal = next(td for td in assembled.tool_defs if td["function"]["name"] == "terminal")
    assert "process_manage" in json.dumps(terminal)


def test_an_explicit_defer_list_can_still_hide_process_manage():
    """A user ``defer`` list replaces the default. Naming process_manage still hides it."""
    raw = dict(DEFAULT_CONFIG["tools"]["tool_search"])
    raw["defer"] = ["process_manage", "todo_list"]
    assembled = assemble_tool_defs(_incoming(), config=ToolSearchConfig.from_raw(raw))
    visible = _names(assembled.tool_defs)

    assert "process_manage" not in visible
    assert "todo_list" not in visible
    assert "terminal" in visible
