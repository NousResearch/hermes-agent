"""Per-session Swarm Mode runtime facade (strict AI-lint package)."""

from agent.swarm.commands import handle_swarm_command
from agent.swarm.runtime import (
    SWARM_COORDINATOR_BRIEF,
    SWARM_NUDGE_PROMPT,
    SWARM_TURN_REMINDER,
    active_turn_snapshot,
    bind_turn_swarm_state,
    finish_turn_swarm_state,
    is_swarm_session_active,
    is_swarm_turn,
    load_state,
    set_pending_turn_kind,
    settle_conversation_turn,
    swarm_tool_block_reason,
    swarm_user_context_note,
    toggle_session,
)

__all__ = [
    "SWARM_COORDINATOR_BRIEF",
    "SWARM_NUDGE_PROMPT",
    "SWARM_TURN_REMINDER",
    "active_turn_snapshot",
    "bind_turn_swarm_state",
    "finish_turn_swarm_state",
    "handle_swarm_command",
    "is_swarm_session_active",
    "is_swarm_turn",
    "load_state",
    "set_pending_turn_kind",
    "settle_conversation_turn",
    "swarm_tool_block_reason",
    "swarm_user_context_note",
    "toggle_session",
]
