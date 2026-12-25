"""Invalidate read caches and loop evidence after the active context changes."""

from typing import Any


def reset_after_context_boundary(agent: Any) -> None:
    """``ToolCallGuardrailController.reset_after_context_boundary`` for the agent's live controller
    (no-op when the agent has none, e.g. a minimal test engine). Call it beside every repeat-read
    dedup reset: both describe the window a committed compaction/prune just rewrote."""
    controller = getattr(agent, "_tool_guardrails", None)
    if controller is not None:
        controller.reset_after_context_boundary()
