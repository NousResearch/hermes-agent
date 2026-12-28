"""Per-turn reply-text ownership, separate from a profile's security hold."""
from contextvars import ContextVar
from typing import Any

# Bound by the admitted execution, not inferred from prompt text or user-row boundaries.
reply_admission: ContextVar[str | None] = ContextVar('reply_admission', default=None)


def reply_held(agent: Any) -> bool:
    """Neither a security hold nor a pending silence decision has previewed the reply."""
    return getattr(agent, '_hold_stream', False) is True or getattr(agent, '_hold_silence_reply', False) is True


def export_pending_reply(agent: Any, result: Any) -> None:
    """Export the hold's turn identity even when resume rewrote the user boundary."""
    if getattr(agent, '_hold_silence_reply', False) is True and isinstance(result, dict):
        result['silence_turn_id'] = agent._current_turn_id
        result.setdefault('session_id', agent.session_id)
