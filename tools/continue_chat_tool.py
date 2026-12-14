#!/usr/bin/env python3
"""Continue this Desktop chat in a fresh context segment, on the agent's own initiative.

The same fenced rollover as the user's ``/continue`` (``session.mutate(compress, {'rollover': True})``):
the tool only asks for it, and the GUI gateway commits it at the turn boundary, after this reply is
stored, so the running turn keeps its own context. The handoff checkpoint, title and pin carry
automatically (gateway/local_desktop_ui.py, gateway/session_mutation_compress.py).
"""

import json
import logging
from typing import Callable, Optional

from tools.registry import registry, tool_error

logger = logging.getLogger(__name__)

_UNAVAILABLE = "Continuing a chat is only available in the Hermes desktop app."

# Set by the GUI gateway: ``(task_id) -> "pending" | False | None``. ``"pending"`` when the rollover is
# committed at the end of the calling turn; False/None when *task_id* is no local Desktop chat's own turn.
_rollover_callback: Optional[Callable[[str], object]] = None


def set_rollover_callback(fn: Optional[Callable[[str], object]]) -> None:
    global _rollover_callback
    _rollover_callback = fn


def get_rollover_callback() -> Optional[Callable[[str], object]]:
    """The installed callback, so a second GUI host can wrap it (``gateway/local_desktop_ui.py``)."""
    return _rollover_callback


def continue_chat_tool(task_id: Optional[str] = None) -> str:
    cb = _rollover_callback
    if cb is None or not task_id:
        return tool_error(_UNAVAILABLE)
    try:
        verdict = cb(task_id)
    except Exception as exc:  # health: allow BLE001 -- reported to the model, the turn keeps running
        logger.warning("continue_chat callback failed for %s", task_id, exc_info=True)
        return tool_error(f"Could not continue this chat: {exc}")
    if verdict != "pending":
        return tool_error(_UNAVAILABLE)
    return json.dumps({"success": True, "rollover": "pending",
                       "note": "This chat continues in a fresh context after this reply; title and pin stay."})


registry.register(
    name="continue_chat",
    toolset="desktop_ui",
    schema={
        "name": "continue_chat",
        "description": (
            "Continue this chat in a fresh context once your current reply is done. Use when the context "
            "is getting long or the user asks to continue in a fresh session. Finish your reply normally "
            "after calling it. A handoff checkpoint (open work, the user's exact words, helper and Kanban "
            "card IDs, file paths) is written automatically; the chat keeps its title and pin."
        ),
        "parameters": {"type": "object", "properties": {}, "required": []},
    },
    handler=lambda args, **kw: continue_chat_tool(task_id=kw.get("task_id")),
    emoji="↪️",
)
