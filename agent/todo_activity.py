"""Per-turn todo activity: how the agent used its ``todo_list`` during one turn.

Counts todo_list calls and the state-changing tool calls made since the list
was last touched, and reads the open items left on the list. Nothing here
talks to the model: the counts feed the turn-end log line and the todo
reminders (``agent/todo_reminders.py``), which decide what, if anything, the
model is told.

The state lives on the agent (``agent._todo_activity``) and is reset at the
start of every user turn, like the file-mutation verifier state.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Optional

from tools.todo_tool import is_todo_tool_name

logger = logging.getLogger(__name__)

# Tools whose successful result means the agent changed something: shell and
# code execution and file writes. Reads, searches and web lookups do not
# count — a long run of reads is investigation, not unrecorded progress.
STATE_CHANGING_TOOLS = frozenset({"terminal", "execute_code", "patch", "write_file"})

OPEN_STATUSES = ("pending", "in_progress")


class TodoTurnActivity:
    """Counters for one user turn. Cheap, thread-safe enough for += on ints."""

    __slots__ = (
        "mid_run_nudges",
        "state_changes",
        "state_changes_since_todo",
        "todo_calls",
        "todo_writes",
        "tool_progress_since_reminder",
    )

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.todo_calls = 0
        self.todo_writes = 0
        self.state_changes = 0
        self.state_changes_since_todo = 0
        # Any non-todo tool call since the last stop-time reminder. A reply to
        # a reminder that only says "ok" does no work, so the next stop must
        # not remind again (see todo_reminders.build_stop_reminder).
        self.tool_progress_since_reminder = False
        # Mid-run nudges sent since the list was last written.
        self.mid_run_nudges = 0

    def record(self, tool_name: str, args: Optional[dict[str, Any]], is_error: bool) -> None:
        """Record one finished tool call (blocked calls are never recorded)."""
        if is_todo_tool_name(tool_name):
            self.todo_calls += 1
            if not is_error and is_todo_write(args):
                self.todo_writes += 1
                self.state_changes_since_todo = 0
                self.mid_run_nudges = 0
            return
        self.tool_progress_since_reminder = True
        if not is_error and tool_name in STATE_CHANGING_TOOLS:
            self.state_changes += 1
            self.state_changes_since_todo += 1


def is_todo_write(args: Optional[dict[str, Any]]) -> bool:
    """Whether a todo call's arguments change the list (a bare call only reads)."""
    if not isinstance(args, dict):
        return False
    op = args.get("op")
    if isinstance(op, str) and op.strip():
        return op.strip().lower() != "view"
    return args.get("todos") is not None


def open_items(store: Any) -> list[dict[str, str]]:
    """Pending and in-progress items on the agent's todo list, in list order."""
    if store is None:
        return []
    try:
        items = store.read()
    except Exception:
        return []
    return [item for item in items if item.get("status") in OPEN_STATUSES]


def get_activity(agent: Any) -> TodoTurnActivity:
    """Return the agent's per-turn counters, creating them on first use."""
    activity = getattr(agent, "_todo_activity", None)
    if not isinstance(activity, TodoTurnActivity):
        activity = TodoTurnActivity()
        try:
            agent._todo_activity = activity
        except Exception:
            pass
    return activity


def record_tool_result(agent: Any, tool_name: str, args: Any, result: Any, is_error: bool) -> None:
    """Tool-executor hook: count one finished tool call for this turn."""
    if is_todo_tool_name(tool_name) and not is_error:
        is_error = _todo_result_is_error(result)
    get_activity(agent).record(tool_name, args if isinstance(args, dict) else None, is_error)


def _todo_result_is_error(result: Any) -> bool:
    if not isinstance(result, str) or '"error"' not in result:
        return False
    try:
        data = json.loads(result)
    except (TypeError, ValueError):
        return False
    return isinstance(data, dict) and bool(data.get("error"))


def log_turn_summary(agent: Any) -> None:
    """One agent.log line per turn on how the task list was used.

    Only logged when the list or a todo call was involved, so ordinary chat
    turns add nothing to the log.
    """
    activity = get_activity(agent)
    store = getattr(agent, "_todo_store", None)
    try:
        has_items = bool(store and store.has_items())
    except Exception:
        has_items = False
    if not has_items and activity.todo_calls == 0:
        return
    still_open = len(open_items(store))
    logger.info(
        "Todo turn summary: open=%d todo_calls=%d todo_writes=%d state_changes=%d "
        "state_changes_since_todo=%d session=%s",
        still_open,
        activity.todo_calls,
        activity.todo_writes,
        activity.state_changes,
        activity.state_changes_since_todo,
        getattr(agent, "session_id", None) or "none",
    )
