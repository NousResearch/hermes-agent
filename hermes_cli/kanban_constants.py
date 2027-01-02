"""Pure data constants shared by ``kanban_parser`` and the Kanban DB stack.

Kept stdlib-only so building the ``hermes kanban`` CLI parser (including
``hermes --help``) never imports ``kanban_db``, SQLite, ``hermes_cli.config``,
or ``tools.toolsets``.
"""

from __future__ import annotations

import re

from hermes_cli.kanban_workflow import DEFAULT_STATUSES as VALID_STATUSES

VALID_INITIAL_STATUSES = {"running", "blocked"}

# Same-reason block -> unblock -> re-block cycles before routing to ``triage``.
# Counts unblock recurrences, NOT dispatcher failures (``DEFAULT_FAILURE_LIMIT``).
BLOCK_RECURRENCE_LIMIT = 2
# Typed block reasons (routing in ``kanban_triage.hold.route_block``); ``None`` = legacy un-typed.
VALID_BLOCK_KINDS = {"dependency", "needs_input", "capability", "transient"}

# Claim window before the next tick reclaims a running task; long workers
# ``heartbeat_claim`` or raise it via HERMES_KANBAN_CLAIM_TTL_SECONDS.
DEFAULT_CLAIM_TTL_SECONDS = 15 * 60

# After this many consecutive non-success attempts on a task/profile the
# dispatcher parks the task in ``blocked`` with a reason — prevents retry storms.
DEFAULT_FAILURE_LIMIT = 2

# Canonical sort-order mappings for ``hermes kanban list --sort``.
# Each value is a raw SQL fragment appended after ``ORDER BY``.
VALID_SORT_ORDERS: dict[str, str] = {
    "created": "created_at ASC, id ASC",
    "created-desc": "created_at DESC, id DESC",
    "priority": "priority DESC, created_at ASC",
    "priority-desc": "priority ASC, created_at ASC",
    "status": "status ASC, created_at ASC",
    "assignee": "assignee ASC, created_at ASC",
    "title": "title ASC, id ASC",
    "updated": "started_at DESC NULLS LAST, created_at DESC",
    "completed-desc": "completed_at DESC NULLS LAST, id DESC",
}

# Notifier reaction to a terminal event: "notify" = passive adapter.send only
# (default); "notify+wake" = send AND wake the destination agent; "wake" = wake only.
NOTIFY_DELIVERY_MODES = ("notify", "notify+wake", "wake")

# Single plain path segment used whenever a task id is joined onto a filesystem root.
_TASK_PATH_SEGMENT_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,127}")


def task_path_segment(task_id: str) -> str:
    """Return ``task_id`` if it is a single plain path component, else raise ``ValueError``."""
    if not isinstance(task_id, str) or not _TASK_PATH_SEGMENT_RE.fullmatch(task_id):
        raise ValueError(f"invalid task id {task_id!r}: must be a single path component")
    return task_id


__all__ = [
    "BLOCK_RECURRENCE_LIMIT",
    "DEFAULT_CLAIM_TTL_SECONDS",
    "DEFAULT_FAILURE_LIMIT",
    "NOTIFY_DELIVERY_MODES",
    "VALID_BLOCK_KINDS",
    "VALID_INITIAL_STATUSES",
    "VALID_SORT_ORDERS",
    "VALID_STATUSES",
    "task_path_segment",
]
