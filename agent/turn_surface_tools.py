"""Tools one turn sends directly because of the surface it was submitted from.

A Desktop HUD message is usually about the app under the HUD, so that turn's requests carry the full
``computer_use`` definition instead of leaving it behind Tool Search. The addition is request-only:
``agent.tools``, ``agent.valid_tool_names`` and the session's saved tool pin never hold it, so an app
window turn in the same chat sends exactly what it sent before. It goes last, after the session's own
tools, and is rebuilt to the same bytes on every HUD turn.

``mark_hud_turn`` is set from the submitted turn, before ``run_conversation``; ``bind_turn_tools``
consumes it in the turn prologue, so a wake or any other unmarked run starts without the addition. It
stays readable after the turn for forks that replay the turn's prefix (background review, side questions).

``TurnSurfaceToolsMixin`` declares the per-turn state on ``AIAgent``. A smaller host that does not inherit
it has no HUD turn: every function here hands back the tools its caller passed.
"""
from __future__ import annotations

import logging
from typing import Any

from session_rules.tool_call_entries import TOOL_CALL_NAME

logger = logging.getLogger(__name__)

_HUD_TOOL = "computer_use"


class TurnSurfaceToolsMixin:
    """The surface-tool state of one agent; class defaults mean "no HUD turn"."""

    # Set by agent.agent_init before the first turn.
    valid_tool_names: set[str]
    enabled_toolsets: list[str] | None
    disabled_toolsets: list[str] | None

    _hud_turn_pending: bool = False  # the NEXT turn was submitted from the HUD
    _hud_turn: bool = False  # the current turn was
    _turn_surface_tools: tuple[dict[str, Any], ...] = ()  # definitions this turn's requests add
    _swarm_turn_snapshot: Any = None  # frozen SwarmTurnSnapshot for the current turn
    _swarm_pending_turn_kind: str = "user"  # turn kind for the next bind_turn_swarm_state call


def _name(tool: Any) -> Any:
    return (tool.get("function") or {}).get("name") if isinstance(tool, dict) else None


def _hud_definitions(agent: TurnSurfaceToolsMixin) -> tuple[dict[str, Any], ...]:
    """The deferred ``computer_use`` definition this session can already reach through ``tool_call``,
    shaped as the session would carry it; empty when it is direct, disabled or unavailable."""
    direct = agent.valid_tool_names
    if _HUD_TOOL in direct or TOOL_CALL_NAME not in direct:
        return ()
    try:
        from tools.deferral import scoped_deferrable_names
        from tools.schemas import get_tool_definitions
        from tools.toolsets import agent_tool_surface
        found = [tool for tool in get_tool_definitions(
            enabled_toolsets=agent.enabled_toolsets, disabled_toolsets=agent.disabled_toolsets,
            quiet_mode=True, skip_tool_search_assembly=True) if _name(tool) == _HUD_TOOL]
        return tuple(agent_tool_surface(agent, found)) if scoped_deferrable_names(found) else ()
    except Exception:
        logger.debug("HUD turn keeps computer_use behind tool search", exc_info=True)
        return ()


def mark_hud_turn(agent: Any, hud: bool) -> None:
    """Say whether the NEXT turn was submitted from the HUD. Called for every submitted turn."""
    if isinstance(agent, TurnSurfaceToolsMixin):
        agent._hud_turn_pending = hud


def pending_turn_tool_names(agent: Any) -> set[str]:
    """Names the marked turn will send directly on top of the session's own tools."""
    if not isinstance(agent, TurnSurfaceToolsMixin) or not agent._hud_turn_pending:
        return set()
    return {_name(tool) for tool in _hud_definitions(agent)}


def bind_turn_tools(agent: Any) -> None:
    """Turn prologue, once the session's tools are settled: consume the mark."""
    if isinstance(agent, TurnSurfaceToolsMixin):
        agent._hud_turn, agent._hud_turn_pending = agent._hud_turn_pending, False
        agent._turn_surface_tools = _hud_definitions(agent) if agent._hud_turn else ()


def rebind_turn_tools(agent: Any) -> None:
    """After compaction rebuilt the session's tools mid-turn: follow its current selection."""
    if isinstance(agent, TurnSurfaceToolsMixin) and agent._hud_turn:
        agent._turn_surface_tools = _hud_definitions(agent)


def _added(agent: Any) -> tuple[dict[str, Any], ...]:
    return agent._turn_surface_tools if isinstance(agent, TurnSurfaceToolsMixin) else ()


def request_tools(agent: Any, own: Any) -> Any:
    """The tools this turn's requests send: ``own`` (the session's) plus any surface addition,
    filtered through the active swarm turn snapshot without mutating the session ceiling."""
    from agent.swarm_mode import active_turn_snapshot
    from session_rules.swarm_mode import filter_coordinator_tool_defs

    if not (added := _added(agent)):
        tools = own
    else:
        present = {_name(tool) for tool in own or ()}
        tools = [*(own or ()), *(tool for tool in added if _name(tool) not in present)]
    return filter_coordinator_tool_defs(active_turn_snapshot(agent), tools)


def request_tool_names(agent: Any, own: Any) -> Any:
    """Names the model may call directly this turn: ``own`` plus any surface addition,
    filtered through the active swarm turn snapshot without mutating ``agent.valid_tool_names``."""
    from agent.swarm_mode import active_turn_snapshot
    from session_rules.swarm_mode import filter_coordinator_tool_names

    names = {*(own or ()), *map(_name, added)} if (added := _added(agent)) else own
    return filter_coordinator_tool_names(active_turn_snapshot(agent), names)
