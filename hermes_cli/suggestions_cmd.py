"""Shared ``/suggestions`` command logic for CLI and gateway.

Both surfaces call ``handle_suggestions_command(args, origin=...)`` and present the returned text,
so the two surfaces can never drift. Subcommands are listed in ``_USAGE``.
"""

from __future__ import annotations

import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def _fmt_pending(pending: list) -> str:
    if not pending:
        return ("No suggestions right now.\n"
                "Try `/suggestions catalog` to see the curated starter set, or "
                "install a blueprint skill to get one.")
    lines = ["Suggestions — `/suggestions accept N` or `dismiss N`:\n"]
    for i, s in enumerate(pending, 1):
        if s.get("kind") == "step":
            tag = "one-off step, opens a draft"
        else:
            tag = (s.get("job_spec", {}) or {}).get("schedule", "?")
        lines.append(f"  {i}. {s.get('title', '(untitled)')}  [{tag}]  ({s.get('source', '?')})")
        desc = s.get("description", "").strip()
        if desc:
            lines.append(f"     {desc}")
        goal = (s.get("goal") or {}).get("title")
        if goal:
            lines.append(f"     For your goal: {goal}")
    return "\n".join(lines)


def _resolve_origin() -> Optional[dict[str, Any]]:
    """Best-effort current-chat origin from session env (cron's ``_origin_from_env``, which also
    withholds non-push surfaces such as api_server) so an accepted job delivers back to the
    accepting chat; None lets create_job use the home channel."""
    try:
        from cron.job_args import _origin_from_env
        return _origin_from_env()
    except Exception:
        pass
    return None


def _open_draft(store, rest: str, on_draft: Optional[Callable[[str], None]]) -> str:
    """A step never becomes a job: hand its draft to the surface's input line when it has one,
    else show it to copy. Nothing runs until the user sends it."""
    result = store.open_step_draft(rest)
    if result is None:
        return f"No pending suggestion matches '{rest}'. Run /suggestions to list them."
    if not result["opened"]:
        return "That draft is already open. Nothing was sent."
    if on_draft is not None:
        on_draft(result["draft"])
        return ("Draft is in your input line. Edit it and press Enter to send, "
                "or clear it to cancel. Nothing has run.")
    return ("Here's the draft. Edit it and send it as your next message, "
            "or ignore it to cancel. Nothing has run.\n\n" + result["draft"])


def _accept(store, rest: str, origin, surface: str, on_draft=None) -> str:
    if not rest:
        return "Usage: /suggestions accept <number|id>"
    record = store.get_suggestion(rest)
    if record is not None and store.suggestion_kind(record) == store.KIND_STEP:
        return _open_draft(store, rest, on_draft)
    from cron.scheduler import CronSchedulerRegistrationError
    try:
        job = store.accept_suggestion(rest, origin=origin)
    except CronSchedulerRegistrationError as e:
        return e.user_message()
    if job is None:
        return f"No pending suggestion matches '{rest}'. Run /suggestions to list them."
    sched = job.get("schedule_display") or (job.get("job_spec", {}) or {}).get("schedule", "")
    name = job.get("name", "automation")
    manage = ("Manage it with /cron." if surface == "cli"
              else "Ask me to list, pause, or remove it any time.")
    return f"Scheduled '{name}'" + (f" ({sched})" if sched else "") + f". {manage}"


def _dismiss(store, rest: str, origin, surface: str, on_draft=None) -> str:
    if not rest:
        return "Usage: /suggestions dismiss <number|id>"
    if store.dismiss_suggestion(rest):
        return "Dismissed. Won't suggest that again."
    return f"No pending suggestion matches '{rest}'."


def _catalog(store, rest: str, origin, surface: str, on_draft=None) -> str:
    try:
        from cron.suggestion_catalog import seed_catalog_suggestions
        created = seed_catalog_suggestions()
    except Exception as e:
        logger.debug("catalog seed failed: %s", e)
        return "Couldn't load the catalog."
    if not created:
        return ("No new catalog automations to add (already offered, dismissed, "
                "or your suggestion list is full). Run /suggestions to see pending.")
    added = ", ".join(c.get("title", "?") for c in created)
    return f"Added {len(created)} suggestion(s): {added}.\nRun /suggestions to review."


def _clear(store, rest: str, origin, surface: str, on_draft=None) -> str:
    return f"Cleared {store.clear_resolved()} resolved suggestion record(s)."


_SUBCOMMANDS = {
    "": lambda store, rest, origin, surface, on_draft=None: _fmt_pending(store.list_pending()),
    "accept": _accept, "add": _accept, "schedule": _accept,
    "dismiss": _dismiss, "no": _dismiss, "reject": _dismiss,
    "catalog": _catalog, "clear": _clear}

_USAGE = (
    "Usage:\n"
    "  /suggestions              list pending\n"
    "  /suggestions accept N     schedule suggestion N, or open a step's draft\n"
    "  /suggestions dismiss N    dismiss suggestion N\n"
    "  /suggestions catalog      add curated starter automations\n"
    "  /suggestions clear        housekeeping")


def handle_suggestions_command(
    args: str, *, origin: Optional[dict[str, Any]] = None, surface: str = "cli",
    on_draft: Optional[Callable[[str], None]] = None) -> str:
    """Dispatch a ``/suggestions`` invocation (``args`` = text after the command word); returns
    text to show the user. ``origin`` defaults to the session environment's chat. ``on_draft`` puts
    an accepted step's draft in the surface's input line (editable, unsent); without it the draft
    is shown in the reply."""
    if origin is None:
        origin = _resolve_origin()
    try:
        from cron import suggestions as store
    except Exception as e:  # pragma: no cover - import guard
        logger.debug("suggestions store import failed: %s", e)
        return "Suggestions are unavailable in this build."
    parts = (args or "").strip().split()
    handler = _SUBCOMMANDS.get(parts[0].lower() if parts else "")
    if handler is None:
        return _USAGE
    return handler(store, " ".join(parts[1:]).strip(), origin, surface, on_draft)
