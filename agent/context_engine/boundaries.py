"""Invalidate read caches and loop evidence after the active context changes."""

import contextlib
from typing import Any


def _reset_read_dedup_caches(task_id: str, *, session_id: str = "") -> None:
    """Advance the file-read and skill_view repeat-read dedup to a fresh generation after a boundary.
    The mtime map is kept: the first read of each unchanged key returns full content compaction may have
    omitted; later reads return stubs, and stub-hit counters restart at the same boundary (#84857).
    The computer_use screenshot dedup is session-keyed and forgets its last frame for the same reason.
    """
    with contextlib.suppress(Exception):
        from tools.builtin.files.tracking import reset_file_dedup
        reset_file_dedup(task_id)
    if session_id:
        with contextlib.suppress(Exception):
            from tools.computer_use.tool import reset_screenshot_dedup
            reset_screenshot_dedup(session_id)
    with contextlib.suppress(Exception):
        from tools.skills_tool import reset_skill_view_dedup
        reset_skill_view_dedup(task_id)


def reset_after_context_boundary(agent: Any) -> None:
    """``ToolCallGuardrailController.reset_after_context_boundary`` for the agent's live controller
    (no-op when the agent has none, e.g. a minimal test engine). Call it beside every repeat-read
    dedup reset: both describe the window a committed compaction/prune just rewrote."""
    controller = getattr(agent, "_tool_guardrails", None)
    if controller is not None:
        controller.reset_after_context_boundary()
