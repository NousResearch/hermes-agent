"""Shared ``/suggestions`` command logic for CLI and gateway.

Both surfaces call ``handle_suggestions_command(args, origin=...)`` and present the returned text,
so the two surfaces can never drift. Subcommands are listed in ``_USAGE``.
"""

from __future__ import annotations

import hmac
import logging
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


_ACTIONS_HINT = "`/suggestions accept <id>` or `/suggestions dismiss <id>`"


def _fmt_pending(pending: list, origin=None) -> str:
    if not pending:
        return ("No suggestions right now.\n"
                "Try `/suggestions catalog` to see the curated starter set, or "
                "install a blueprint skill to get one.")
    # Ids, not positions: a list number points at a different suggestion once one is decided or
    # a new one arrives, so repeating "accept 1" would act on whatever moved into that slot.
    lines = [f"Suggestions — {_ACTIONS_HINT}:\n"]
    for s in pending:
        if s.get("kind") == "step":
            tag = "one-off step, opens a draft"
        else:
            tag = (s.get("job_spec", {}) or {}).get("schedule", "?")
        lines.append(f"  • {s.get('title', '(untitled)')}  [{tag}]  ({s.get('source', '?')})  id: {s.get('id')}")
        desc = s.get("description", "").strip()
        if desc:
            lines.append(f"     {desc}")
        if s.get("kind") != "step":
            lines.append(f"     Delivers to: {_destination(s.get('job_spec') or {}, origin)}")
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


def _destination(spec: dict, origin) -> str:
    """Where an accepted job's reports go, mirroring ``accept_suggestion`` (a spec's own origin
    wins) and ``create_job`` (no ``deliver`` = origin when there is one, else local)."""
    current = origin
    origin = spec.get("origin", origin)
    deliver = spec.get("deliver") or ("origin" if origin else "local")
    if deliver == "local":
        return "nowhere — saved on this machine only, no message is sent"
    if deliver != "origin":
        return str(deliver)
    if not origin:
        return "your home channel (this surface has no chat to reply to)"
    if origin != current:
        return f"saved origin ({origin.get('platform')}: {origin.get('chat_id')})"
    where = origin.get("chat_name") or origin.get("chat_id")
    return f"this chat ({origin.get('platform')}: {where})"


def _find(store, ref: str) -> Optional[dict]:
    """Actions take a suggestion's id only: a number or title could name a different record."""
    record = store.get_suggestion(ref) if ref else None
    return record if record is not None and record.get("id") == ref else None


def _unknown(ref: str) -> str:
    if ref.isdigit():
        return (f"'{ref}' is a list position, and positions shift as suggestions come and go. "
                "Use the id shown by /suggestions. Nothing was changed.")
    return f"No suggestion has the id '{ref}'. Run /suggestions to list them. Nothing was changed."


_PLACED = ("Draft is in your input line. Edit it and press Enter to send, "
           "or clear it to cancel. Nothing has run.")
_SHOWN = {
    "occupied": "Your input line already has unsent text, so I left it as it is. ",
    "unavailable": "",
}


def _open_draft(store, ref: str, on_draft: Optional[Callable[[str], str]]) -> str:
    """A step never becomes a job: hand its draft to the surface's input line when it has a free
    one (``on_draft`` returns ``placed``), else show it to copy, so neither the user's unsent text
    nor the draft is lost. Nothing runs until the user sends it."""
    result = store.open_step_draft(ref)
    if result is None:
        return _unknown(ref)
    if not result["opened"]:
        return "That draft is already open. Nothing was sent."
    placed = on_draft(result["draft"]) if on_draft is not None else "unavailable"
    if placed == "placed":
        return _PLACED
    return (_SHOWN.get(placed, "") + "Here's the draft. Edit it and send it as your next message, "
            "or ignore it to cancel. Nothing has run.\n\n" + result["draft"])


def _review_code(store, record: dict, origin) -> str:
    """Short code for exactly what a preview showed: the spec plus where it resolves to from THIS chat
    (``store.job_review``). Confirm must echo it, so a confirm never skips the preview, and a changed
    spec, home channel or accepting chat makes it stale instead of scheduling something unseen."""
    return store.job_review(record, origin=origin)["spec_digest"][:_CODE_LEN]


_CODE_LEN = 8


def _preview(store, record: dict, origin) -> str:
    """Everything the job will do, shown before it exists: the exact instructions and where its
    reports go. The confirm line carries this preview's code, so it schedules exactly what was shown."""
    spec = record.get("job_spec") or {}
    lines = [f"Before I schedule '{record.get('title', '(untitled)')}':",
             f"  Schedule: {spec.get('schedule', '?')}",
             f"  Delivers to: {_destination(spec, origin)}"]
    for label, key in (("Skills", "skills"), ("Script", "script"), ("Model", "model"),
                       ("Toolsets", "enabled_toolsets"), ("Working directory", "workdir")):
        value = spec.get(key)
        if value:
            lines.append(f"  {label}: {', '.join(value) if isinstance(value, list) else value}")
    if spec.get("no_agent"):
        lines.append("  Runs the script only; no agent turn.")
    prompt = str(spec.get("prompt") or "").strip()
    lines.append("  Instructions it runs with, every time:" if prompt else "  Instructions: none")
    lines += [f"    {line}" for line in prompt.splitlines()]
    review = store.job_review(record, origin=origin)
    targets = review["targets"]
    if targets is None or (not targets and review["deliver"] != "local"):
        lines.append("  No recipient could be resolved right now.")
    for target in targets or []:
        thread = target.get("thread_id")
        suffix = f" (thread {thread})" if thread is not None else ""
        lines.append(f"  Recipient: {target['platform']}:{target['chat_id']}{suffix}")
    code = review["spec_digest"][:_CODE_LEN]
    lines.append(f"\nTo schedule it: /suggestions accept {record['id']} confirm {code}\nNothing is scheduled yet.")
    return "\n".join(lines)


_BUSY = ("Suggestions are busy in another Hermes process, so nothing was changed. "
         "Try again in a moment.")


def _accept(store, rest: str, origin, surface: str, on_draft=None) -> str:
    parts = rest.split()
    if not parts or len(parts) > 3 or (len(parts) >= 2 and parts[1].lower() != "confirm"):
        return "Usage: /suggestions accept <id> [confirm <code>]"
    ref = parts[0]
    record = _find(store, ref)
    if record is None:
        return _unknown(ref)
    if record.get("status") == "dismissed":
        return f"'{record.get('title')}' was dismissed. Nothing was changed."
    if store.suggestion_kind(record) == store.KIND_STEP:
        return _open_draft(store, ref, on_draft)
    if record.get("status") != "pending":
        return f"'{record.get('title')}' was already {record.get('status')}. Nothing was changed."
    if len(parts) < 3:
        # A bare confirm never schedules: it has not seen a preview, so show one.
        return _preview(store, record, origin)
    code = parts[2].lower()

    def reviewed(locked: dict) -> None:  # runs under the store lock, right before create_job
        if not code.isascii() or not hmac.compare_digest(code, _review_code(store, locked, origin)):
            raise store.SuggestionChanged(locked.get("title") or ref)

    from cron.scheduler import CronSchedulerRegistrationError
    try:
        job = store.accept_suggestion(ref, origin=origin, guard=reviewed)
    except store.SuggestionClaimAmbiguous as exc:
        return f"Nothing was changed: {exc}"
    except store.SuggestionChanged:
        current = _find(store, ref)
        if current is None or current.get("status") != "pending":
            return _unknown(ref)
        return ("That confirm code does not match this suggestion as it stands now: its instructions, "
                "schedule or destination changed, or you confirmed from a different chat than the preview. "
                "Nothing was scheduled.\n\n" + _preview(store, current, origin))
    except CronSchedulerRegistrationError as e:
        return e.user_message()
    if job is None:
        return _unknown(ref)
    sched = job.get("schedule_display") or (job.get("job_spec", {}) or {}).get("schedule", "")
    name = job.get("name", "automation")
    manage = ("Manage it with /cron." if surface == "cli"
              else "Ask me to list, pause, or remove it any time.")
    return f"Scheduled '{name}'" + (f" ({sched})" if sched else "") + f". {manage}"


def _dismiss(store, rest: str, origin, surface: str, on_draft=None) -> str:
    if not rest or len(rest.split()) != 1:
        return "Usage: /suggestions dismiss <id>"
    record = _find(store, rest)
    if record is None:
        return _unknown(rest)
    if store.dismiss_suggestion(rest):
        return f"Dismissed '{record.get('title')}'. Won't suggest that again."
    now = _find(store, rest) or record
    return f"'{now.get('title')}' was already {now.get('status')}. Nothing was changed."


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
    "": lambda store, rest, origin, surface, on_draft=None: _fmt_pending(store.list_pending(), origin),
    "accept": _accept, "add": _accept, "schedule": _accept,
    "dismiss": _dismiss, "no": _dismiss, "reject": _dismiss,
    "catalog": _catalog, "clear": _clear}

_USAGE = (
    "Usage:\n"
    "  /suggestions                     list pending, each with its id\n"
    "  /suggestions accept <id>         show what it would schedule, or open a step's draft\n"
    "  /suggestions accept <id> confirm <code>  schedule exactly what that preview showed\n"
    "  /suggestions dismiss <id>        dismiss it\n"
    "  /suggestions catalog             add curated starter automations\n"
    "  /suggestions clear               housekeeping")


def handle_suggestions_command(
    args: str, *, origin: Optional[dict[str, Any]] = None, surface: str = "cli",
    on_draft: Optional[Callable[[str], str]] = None) -> str:
    """Dispatch a ``/suggestions`` invocation (``args`` = text after the command word); returns
    text to show the user. ``origin`` defaults to the session environment's chat. ``on_draft`` offers
    an accepted step's draft to the surface's input line and returns ``placed`` (editable, unsent),
    ``occupied`` (unsent text is there; left untouched) or ``unavailable``; anything but ``placed``
    shows the draft in the reply. Actions take a suggestion's id; accepting a job first shows its
    instructions and destination, and ``accept <id> confirm <code>`` (the preview's code) schedules it.
    A store held by a wedged process answers that nothing changed."""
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
    try:
        return handler(store, " ".join(parts[1:]).strip(), origin, surface, on_draft)
    except store.SuggestionStoreBusy:
        return _BUSY