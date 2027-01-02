"""A background command that failed right after its start is told to the turn that started it.

The start call answers "started" at once, so the failure reaches the model as a user row after the next tool results,
or, when the model is already answering, at the stop gate, before the turn can end claiming it runs. A turn that has
ended leaves it to the ordinary completion notice. ``ProcessLingerMixin.watch_start`` marks the failed starts.
"""

from __future__ import annotations

import sys
from typing import Any, Optional


def start_failure_row(agent: Any, owner: Optional[str]) -> dict[str, Any] | None:
    """One durable row with every failed start of this turn not yet read, or None (the usual case: no store or
    config is touched). Only this turn's: a later turn may have been opened by the notice itself."""
    registry = getattr(sys.modules.get("terminal_backends.process_registry"), "process_registry", None)
    since = getattr(agent, "_current_turn_began_at", None)
    if registry is None or not owner or not isinstance(since, float):
        return None
    failed = registry.unread_start_failures(owner, since)
    if not failed:
        return None
    from agent.turn_finite_completions import _can_continue_turn
    if not _can_continue_turn(agent):
        return None  # no model call would read it: leave it for the notice
    from agent.completion_notices.rendering import (
        PROCESS_COMPLETE_DISPLAY_KIND, format_process_notification, process_completion_display_text)
    events = [registry.take_start_failure(session) for session in failed]
    return {"role": "user", "content": "\n\n".join(format_process_notification(event) or "" for event in events),
            "display_kind": PROCESS_COMPLETE_DISPLAY_KIND,
            "display_metadata": {"display_text": process_completion_display_text(events)}}
