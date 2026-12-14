"""kanban-guards: ``pre_tool_call`` argument checks for the agent-facing Kanban tools.

These checks used to live inside ``tools/kanban_tools.py``. They are pure functions of the tool call's
arguments, so they belong in a hook: the tool stays a thin handler, and a fleet that wants stricter or
different rules edits this file instead of carrying a patch to the tool.

What the hook refuses (all before the tool runs, so nothing is written):

* ``kanban_create`` / ``kanban_reassign``: ``assignee`` must name an installed profile. The dispatcher
  would otherwise bucket the card as ``skipped_nonspawnable`` forever.
* ``kanban_request_review``: a caller-supplied ``reviewer`` must name an installed profile. (Whether it
  carries the review skill is the DB kernel's check, which also knows about a card's saved reviewer.)
* ``kanban_archive``: ``reason`` must be a non-blank string.

What it deliberately does not check, because the DB kernel already refuses it for every surface (CLI,
dashboard, tools): forced skills, reviewer skill, review-policy conflicts, reassign gates, the
decompose graph. Duplicating those here would only make two copies to keep in step.

Wording comes from ``hermes_cli.kanban_validation`` so the refusal text is identical to the CLI's.
A Python plugin ``pre_tool_call`` hook that raises or times out blocks the call (fail closed).
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def _blank(value: Any) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def _require_profile(what: str, value: Any) -> Optional[str]:
    """Message when ``value`` is a supplied-but-unknown profile name; ``None`` to let the call through.

    A missing/blank value is the tool's own "is required" error, so it is not this hook's to word."""
    if _blank(value):
        return None
    from hermes_cli.kanban_validation import require_profile

    try:
        require_profile(what, value)
    except ValueError as exc:
        return str(exc)
    return None


def _check_assignee(args: dict) -> Optional[str]:
    return _require_profile("assignee", args.get("assignee"))


def _check_reviewer(args: dict) -> Optional[str]:
    return _require_profile("reviewer", args.get("reviewer"))


def _check_archive_reason(args: dict) -> Optional[str]:
    reason = args.get("reason")
    if reason is None:
        return ("reason is required — say why this task is being archived; it is "
                "recorded on the archive event. Nothing changed.")
    if not isinstance(reason, str):
        return f"reason must be a string, got {type(reason).__name__}. Nothing changed."
    if not reason.strip():
        return ("reason must not be empty or whitespace-only — say why this task is "
                "being archived. Nothing changed.")
    return None


_CHECKS: dict[str, Callable[[dict], Optional[str]]] = {
    "kanban_create": _check_assignee,
    "kanban_reassign": _check_assignee,
    "kanban_request_review": _check_reviewer,
    "kanban_archive": _check_archive_reason,
}


def check(tool_name: str, args: Any) -> Optional[str]:
    """The refusal message for this call, or ``None`` when it may proceed."""
    fn = _CHECKS.get(tool_name)
    if fn is None or not isinstance(args, dict):
        return None
    return fn(args)


def _on_pre_tool_call(tool_name: str = "", args: Any = None, **_: Any) -> Optional[dict[str, str]]:
    message = check(tool_name, args)
    if message is None:
        return None
    return {"action": "block", "message": f"{tool_name} refused. {message}"}


def register(ctx) -> None:
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
