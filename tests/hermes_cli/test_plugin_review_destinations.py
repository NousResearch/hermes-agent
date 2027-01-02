"""``ctx.register_review_destination``: the registration contract and per-review rendering."""

from __future__ import annotations

import logging

import pytest

from hermes_cli.plugins import PluginContext, PluginManager, PluginManifest
from hermes_cli.plugins_dispatch import (
    MAX_REVIEW_DESTINATION_CHARS,
    MAX_REVIEW_DESTINATION_TOOLS,
)


@pytest.fixture
def manager():
    manager = PluginManager()
    manager._discovered = True
    yield manager
    manager.unload()  # drops the tools these tests put in the process-global registry


def _context(manager: PluginManager, name: str = "matters-plugin") -> PluginContext:
    return PluginContext(PluginManifest(name=name, key=name, source="user"), manager)


def _tool(ctx: PluginContext, name: str) -> str:
    ctx.register_tool(
        name=name,
        toolset=f"{ctx.plugin_id}-tools",
        schema={"name": name, "parameters": {"type": "object", "properties": {}}},
        handler=lambda args, **kwargs: "{}",
    )
    return name


def test_registration_requires_owned_tools_known_triggers_and_unique_ids(manager):
    ctx = _context(manager)
    owned = _tool(ctx, "rd_owned_update")
    foreign = _tool(_context(manager, "other-plugin"), "rd_foreign_update")

    for invalid_id in ("", "UPPER.case", "has space", "x" * 129):
        with pytest.raises(ValueError):
            ctx.register_review_destination(invalid_id, "text", tools=owned)
    with pytest.raises(TypeError):
        ctx.register_review_destination("matters.updates", {"not": "text"}, tools=owned)
    with pytest.raises(ValueError):
        ctx.register_review_destination("matters.updates", "text", tools=())
    with pytest.raises(ValueError):
        ctx.register_review_destination(
            "matters.updates", "text", tools=[f"t{i}" for i in range(MAX_REVIEW_DESTINATION_TOOLS + 1)])
    # Only tools this plugin registered, never a built-in or another plugin's tool.
    for not_owned in ("never_registered", "terminal", foreign):
        with pytest.raises(ValueError, match="register_tool"):
            ctx.register_review_destination("matters.updates", "text", tools=not_owned)
    for bad_on in ("", "every-turn", ("memory", "skills"), ["skills"]):
        with pytest.raises(ValueError):
            ctx.register_review_destination("matters.updates", "text", tools=owned, on=bad_on)
    for bad_max in (0, MAX_REVIEW_DESTINATION_CHARS + 1, True):
        with pytest.raises(ValueError):
            ctx.register_review_destination("matters.updates", "text", tools=owned, max_chars=bad_max)

    ctx.register_review_destination("matters.updates", "text", tools=owned, on="memory")
    destination = manager._review_destinations["matters.updates"]
    assert (destination.tools, destination.scope, destination.plugin) == (
        (owned,), "memory", "matters-plugin")
    with pytest.raises(ValueError, match="already registered"):
        _context(manager, "other-plugin").register_review_destination(
            "matters.updates", "other text", tools=foreign)


def test_render_follows_config_order_trigger_and_the_session_tools(manager, caplog):
    ctx = _context(manager)
    ctx.register_review_destination("matters.b", "  B instructions  ", tools=_tool(ctx, "rd_b"))
    ctx.register_review_destination("matters.a", "A instructions", tools=_tool(ctx, "rd_a"))
    ctx.register_review_destination(
        "matters.skills-only", "S", tools=_tool(ctx, "rd_s"), on="skills")
    ctx.register_review_destination("matters.offline", "O", tools=_tool(ctx, "rd_offline"))

    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        rendered = manager.render_review_destinations(
            ["matters.b", "not.installed", "matters.a", "matters.skills-only", "matters.offline",
             "matters.b"],
            {"memory"},
            {"rd_a", "rd_b", "rd_s", "memory"},  # rd_offline is not in this session's tools
        )

    assert [(item.id, item.text, item.tools) for item in rendered] == [
        ("matters.b", "B instructions", ("rd_b",)),
        ("matters.a", "A instructions", ("rd_a",)),
    ]
    assert "'not.installed'" in caplog.text
    assert "rd_offline" in caplog.text


def test_render_fails_open_one_destination_at_a_time(manager, caplog):
    ctx = _context(manager)
    rows = [
        ("matters.oversized", "x" * 21, 20),
        ("matters.blank", "   ", 20),
        ("matters.first", "a" * 40, 40),
        ("matters.second", "b" * 40, 40),
    ]
    for dest_id, instructions, max_chars in rows:
        ctx.register_review_destination(
            dest_id, instructions, tools=_tool(ctx, dest_id.replace(".", "_")), max_chars=max_chars)
    tools = {dest_id.replace(".", "_") for dest_id, _, _ in rows}

    with caplog.at_level(logging.WARNING, logger="hermes_cli.plugins"):
        rendered = manager.render_review_destinations([dest_id for dest_id, _, _ in rows], {"memory"}, tools)

    assert [item.id for item in rendered] == ["matters.first", "matters.second"]
    assert "exceeded max_chars" in caplog.text


def test_shadowed_tool_stops_belonging_to_the_destination_until_restored(manager):
    ctx = _context(manager)
    tool = _tool(ctx, "rd_replaced")
    ctx.register_review_destination("matters.updates", "text", tools=tool)
    other = _context(manager, "other-plugin")
    replacement = other.register_tool(
        name=tool, toolset=f"{ctx.plugin_id}-tools",
        schema={"name": tool, "parameters": {"type": "object", "properties": {}}},
        handler=lambda args, **kwargs: "{}")
    assert replacement is not None

    assert manager.render_review_destinations(["matters.updates"], {"memory"}, {tool}) == []
    with pytest.raises(ValueError, match="register_tool"):
        ctx.register_review_destination("matters.another", "text", tools=tool)
    replacement.dispose()
    assert [d.id for d in manager.render_review_destinations(
        ["matters.updates"], {"memory"}, {tool})] == ["matters.updates"]


def test_safe_worker_skips_even_a_configured_destination(manager, monkeypatch):
    ctx = _context(manager)
    tool = _tool(ctx, "rd_normal")
    ctx.register_review_destination("matters.updates", "text", tools=tool)
    monkeypatch.setattr("agent.safe_worker_policy.safe_worker_enabled", lambda: True)
    assert manager.render_review_destinations(["matters.updates"], {"memory"}, {tool}) == []


def test_unloading_the_plugin_removes_its_destination(manager):
    ctx = _context(manager)
    ctx.register_review_destination("matters.updates", "text", tools=_tool(ctx, "rd_unload"))

    assert manager.unload("matters-plugin") is True

    assert "matters.updates" not in manager._review_destinations
    assert manager.render_review_destinations(["matters.updates"], {"memory"}, {"rd_unload"}) == []


def test_review_destinations_are_ignored_after_an_abandoned_load(manager):
    ctx = _context(manager)
    tool = _tool(ctx, "rd_abandoned")
    ctx._abandon_load()

    assert ctx.register_review_destination("matters.late", "text", tools=tool) is None
    assert "matters.late" not in manager._review_destinations
