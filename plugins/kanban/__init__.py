"""Bundled Kanban plugin: the ``pre_tool_call`` argument checks for the Kanban tools.

Loads by default (a bundled ``kind: backend`` plugin needs no ``hermes plugins enable``). The checks
are policy on a call's arguments; a refused call never reaches the tool, so nothing is written:

* ``kanban_create`` / ``kanban_reassign``: ``assignee`` must name an installed profile, or the
  dispatcher would leave the card ``skipped_nonspawnable`` forever.
* ``kanban_request_review``: a supplied ``reviewer`` must name an installed profile.
* ``kanban_archive``: ``reason`` must be a non-blank string.
* ``kanban_unlink``: a task cannot be unlinked from itself.

Required arguments, caller permissions and board-state rules stay in the tools and the database,
which the CLI and dashboard share.

The hook sees the model's arguments before type coercion. Every field judged here is declared
``string`` in its tool schema, which coercion leaves alone, so the tool receives the same value;
non-strings are judged on ``str(value)``, as the tool would read them. A hook that raises or times
out blocks the call.
"""

from __future__ import annotations

import os
from typing import Any, Callable, Optional


def _unknown_profile(what: str, name: str) -> Optional[str]:
    from hermes_cli.kanban_validation import require_profile

    try:
        require_profile(what, name)
    except ValueError as exc:
        return str(exc)
    return None


# An empty value, and for reassign a blank one, is left to the tool's own "is required" error.
def _check_create(args: dict) -> Optional[str]:
    assignee = args.get("assignee")
    return _unknown_profile("assignee", str(assignee)) if assignee else None


def _check_reassign(args: dict) -> Optional[str]:
    assignee = args.get("assignee")
    if not assignee or not str(assignee).strip():
        return None
    return _unknown_profile("assignee", str(assignee))


def _check_request_review(args: dict) -> Optional[str]:
    reviewer = args.get("reviewer")
    if not reviewer:
        return None
    from agent.redact import redact_sensitive_text

    # The reviewer is model-supplied free text, and the refusal quotes it back.
    return _unknown_profile("reviewer", redact_sensitive_text(str(reviewer), force=True))


def _check_archive(args: dict) -> Optional[str]:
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


def _check_unlink(args: dict) -> Optional[str]:
    parent_id, child_id = args.get("parent_id"), args.get("child_id")
    if parent_id and child_id and str(parent_id) == str(child_id):
        return "a task cannot depend on itself"
    return None


_CHECKS: dict[str, Callable[[dict], Optional[str]]] = {
    "kanban_create": _check_create,
    "kanban_reassign": _check_reassign,
    "kanban_request_review": _check_request_review,
    "kanban_archive": _check_archive,
    "kanban_unlink": _check_unlink,
}

# Some calls are left to the tool, so that its own "is required" or permission error still comes first.
_REQUIRED_TEXT = {"kanban_create": "title", "kanban_request_review": "summary"}
_ORCHESTRATOR_ONLY = frozenset({"kanban_reassign", "kanban_archive"})


def _tool_answers_first(tool_name: str, args: dict) -> bool:
    if tool_name in _ORCHESTRATOR_ONLY:
        # A dispatcher-spawned worker is told the tool is not for it, whatever it sent.
        if os.environ.get("HERMES_KANBAN_TASK"):
            return True
        return not args.get("task_id")
    key = _REQUIRED_TEXT.get(tool_name)
    return key is not None and not str(args.get(key) or "").strip()


def _on_pre_tool_call(tool_name: str = "", args: Any = None, **_: Any) -> Optional[dict[str, str]]:
    check = _CHECKS.get(tool_name)
    if check is None or not isinstance(args, dict) or _tool_answers_first(tool_name, args):
        return None
    message = check(args)
    return None if message is None else {"action": "block", "message": message}


def register(ctx) -> None:
    ctx.register_hook("pre_tool_call", _on_pre_tool_call)
