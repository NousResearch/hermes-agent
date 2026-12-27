"""Tools one turn sends directly because of the surface it was submitted from.

A Desktop HUD message is usually about the app under the HUD, so that turn's requests carry the full
``computer_use`` definition instead of leaving it behind Tool Search. The addition is request-only:
``agent.tools``, ``agent.valid_tool_names`` and the session's saved tool pin never hold it, so an app
window turn in the same chat sends exactly what it sent before. It goes last, after the session's own
tools, and is rebuilt to the same bytes on every HUD turn.

``mark_hud_turn`` is set from the submitted turn, before ``run_conversation``; ``bind_turn_tools``
consumes it in the turn prologue, so a wake or any other unmarked run starts without the addition. It
stays readable after the turn for forks that replay the turn's prefix (background review, side questions).
"""
from __future__ import annotations

import logging
from typing import Any

from session_rules.tool_call_entries import TOOL_CALL_NAME

logger = logging.getLogger(__name__)

_HUD_TOOL = "computer_use"


def _name(tool: Any) -> Any:
    return (tool.get("function") or {}).get("name") if isinstance(tool, dict) else None


def _hud_definitions(agent: Any) -> tuple:
    """The deferred ``computer_use`` definition this session can already reach through ``tool_call``,
    shaped as the session would carry it; empty when it is direct, disabled or unavailable."""
    direct = getattr(agent, "valid_tool_names", None) or ()
    if _HUD_TOOL in direct or TOOL_CALL_NAME not in direct:
        return ()
    try:
        from tools.deferral import scoped_deferrable_names
        from tools.schemas import get_tool_definitions
        from tools.toolsets import agent_tool_surface
        found = [tool for tool in get_tool_definitions(
            enabled_toolsets=getattr(agent, "enabled_toolsets", None),
            disabled_toolsets=getattr(agent, "disabled_toolsets", None),
            quiet_mode=True, skip_tool_search_assembly=True) if _name(tool) == _HUD_TOOL]
        return tuple(agent_tool_surface(agent, found)) if scoped_deferrable_names(found) else ()
    except Exception:
        logger.debug("HUD turn keeps computer_use behind tool search", exc_info=True)
        return ()


def mark_hud_turn(agent: Any, hud: bool) -> None:
    """Say whether the NEXT turn was submitted from the HUD. Called for every submitted turn."""
    agent._hud_turn_pending = hud


def pending_turn_tool_names(agent: Any) -> set:
    """Names the marked turn will send directly on top of the session's own tools."""
    return {_name(tool) for tool in _hud_definitions(agent)} if getattr(agent, "_hud_turn_pending", False) is True else set()


def bind_turn_tools(agent: Any) -> None:
    """Turn prologue, once the session's tools are settled: consume the mark."""
    hud = getattr(agent, "_hud_turn_pending", False) is True
    agent._hud_turn_pending, agent._hud_turn = False, hud
    agent._turn_surface_tools = _hud_definitions(agent) if hud else ()


def rebind_turn_tools(agent: Any) -> None:
    """After compaction rebuilt the session's tools mid-turn: follow its current selection."""
    if getattr(agent, "_hud_turn", False) is True:
        agent._turn_surface_tools = _hud_definitions(agent)


def _added(agent: Any) -> tuple:
    added = getattr(agent, "_turn_surface_tools", ())
    return added if isinstance(added, tuple) else ()


def request_tools(agent: Any) -> Any:
    """The tools this turn's requests send: ``agent.tools`` itself unless the turn adds one."""
    tools = getattr(agent, "tools", None)
    added = _added(agent)
    if not added:
        return tools
    present = {_name(tool) for tool in tools or ()}
    return [*(tools or ()), *(tool for tool in added if _name(tool) not in present)]


def request_tool_names(agent: Any) -> set:
    """Names the model may call directly this turn."""
    return {*(getattr(agent, "valid_tool_names", None) or ()), *(_name(tool) for tool in _added(agent))}
