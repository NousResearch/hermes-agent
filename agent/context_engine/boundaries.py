"""Invalidate read caches and loop evidence after the active context changes."""

import contextlib
from typing import Any

from agent.tool_guardrails import _reset_read_dedup_caches


def reset_after_context_boundary(agent: Any) -> None:
    """``ToolCallGuardrailController.reset_after_context_boundary`` for the agent's live controller
    (no-op when the agent has none, e.g. a minimal test engine). Call it beside every repeat-read
    dedup reset: both describe the window a committed compaction/prune just rewrote."""
    controller = getattr(agent, "_tool_guardrails", None)
    if controller is not None:
        controller.reset_after_context_boundary()


def note_context_boundary(agent: Any, task_id: str, *, messages: list | None = None) -> None:
    """Reset loop counts before validating result references against the retained window."""
    reset_after_context_boundary(agent)
    _reset_read_dedup_caches(
        task_id, session_id=getattr(agent, "session_id", None) or "", agent=agent, messages=messages,
    )
    if messages is not None:
        with contextlib.suppress(Exception):
            from tools.vision_tools_history_budget import forget_compacted_attachments
            forget_compacted_attachments(messages)
