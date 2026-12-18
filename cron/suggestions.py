"""Suggested cron jobs — proposed automations the user accepts with one tap.

A suggestion is a ready-to-run cron job spec the user accepts (creates the real job) or dismisses
(latched by ``dedup_key`` so it is never re-offered). Every proposal flows through here regardless
of source: ``catalog`` (curated starters), ``blueprint`` (skill ``blueprint:`` blocks, see
``cron/skill_blueprints.py``), ``usage`` (self-improvement review), ``integration`` (connected account),
``trigger`` (run an idle polling job on a connected event instead).
Accepting calls ``cron.jobs.create_job`` with the stored ``job_spec`` — no second job engine;
nothing auto-creates (consent-first). Storage mirrors ``cron/jobs.py`` (atomic replace, 0600).

A ``trigger`` suggestion carries ``replace_poll`` instead of a new job. Accepting it subscribes the
event through the MCP server's own approval prompt (no new account access) on a route that fires the
SAME job; the job keeps its schedule until the first event arrives, which pauses the schedule in the
same step that runs the job, so the two never both fire. A refused subscription leaves the job as it
was; a subscription the server later ends, or the user removes, resumes the schedule.
"""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from hermes_constants import get_hermes_home
from hermes_time import now as _hermes_now
from utils import atomic_json_write

logger = logging.getLogger(__name__)

# Per-profile by design (anchored on get_hermes_home(), see cron/jobs.py). Optional test override;
# production resolves the path at CALL time so multiplexed profile ticks (set_hermes_home_override)
# cannot leak one profile's suggestions into the import-time home.
# Per-profile by design (issue #4707): suggestions live alongside the active profile's cron store. Anchor on
# get_hermes_home() (profile home), not the shared default root. Same pattern as cron/executions.py.
SUGGESTIONS_FILE: Optional[Path] = None

# Protects load->modify->save cycles (the background review fork and the main agent can both write).
_suggestions_lock = threading.Lock()

# Cap pending suggestions so the list never becomes a nag wall; when full, new ones are dropped.
MAX_PENDING = 5

VALID_SOURCES = frozenset({"catalog", "blueprint", "usage", "integration", "trigger"})

# A poll is "idle" when at least this many of its recent finished runs, out of at least
# MIN_POLL_RUNS, ended silent (monitor no_change or a [SILENT] answer: nothing was delivered).
MIN_POLL_RUNS = 12
MIN_NO_CHANGE_RATIO = 0.9
_SILENT_OUTCOMES = ("suppressed", "suppressed_acked")
_MAIL_JOB = re.compile(r"\b(e-?mails?|inbox|mailbox)\b", re.IGNORECASE)
_ADDRESS = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_STATUS_PENDING = "pending"
_STATUS_ACCEPTED = "accepted"
_STATUS_DISMISSED = "dismissed"


def _current_suggestions_file() -> Path:
    return SUGGESTIONS_FILE or (get_hermes_home().resolve() / "cron" / "suggestions.json")


def _ensure_dir() -> None:
    from cron.jobs import _ensure_cron_dir

    _ensure_cron_dir(_current_suggestions_file().parent)


def _load_raw() -> dict[str, Any]:
    suggestions_file = _current_suggestions_file()
    if not suggestions_file.exists():
        return {"suggestions": []}
    try:
        with open(suggestions_file, "r", encoding="utf-8-sig") as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("suggestions.json unreadable (%s); starting empty", e)
        return {"suggestions": []}
    if isinstance(data, dict) and isinstance(data.get("suggestions"), list):
        return data
    if isinstance(data, list):
        return {"suggestions": data}
    logger.warning("suggestions.json malformed; starting empty")
    return {"suggestions": []}


def _save_raw(suggestions: list[dict[str, Any]]) -> None:
    _ensure_dir()
    payload = {"suggestions": suggestions, "updated_at": _hermes_now().isoformat()}
    atomic_json_write(_current_suggestions_file(), payload, mode=0o600)


def load_suggestions() -> list[dict[str, Any]]:
    """Return all suggestion records (any status)."""
    return _load_raw().get("suggestions", [])


def _pending(suggestions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s for s in suggestions if s.get("status") == _STATUS_PENDING]


def list_pending() -> list[dict[str, Any]]:
    """Return pending suggestions in creation order (oldest first)."""
    return _pending(load_suggestions())


def add_suggestion(
    *, title: str, description: str, source: str, job_spec: dict[str, Any], dedup_key: str,
    replace_poll: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Register a pending suggestion. Returns the record, or None when skipped: the same
    ``dedup_key`` was already decided on or is still pending (never re-offer, never duplicate), or
    the pending list is full (``MAX_PENDING``). ``job_spec`` is passed straight to
    ``cron.jobs.create_job`` on accept."""
    if source not in VALID_SOURCES:
        raise ValueError(f"unknown suggestion source: {source!r}")
    if not title.strip() or not dedup_key.strip():
        raise ValueError("title and dedup_key are required")

    with _suggestions_lock:
        suggestions = _load_raw().get("suggestions", [])
        if any(
            existing.get("dedup_key") == dedup_key
            and existing.get("status") in (_STATUS_DISMISSED, _STATUS_ACCEPTED, _STATUS_PENDING)
            for existing in suggestions
        ):
            return None
        if len(_pending(suggestions)) >= MAX_PENDING:
            logger.info("Suggestion backlog full (%d); dropping %r", MAX_PENDING, title)
            return None

        record = {
            "id": uuid.uuid4().hex[:12],
            "title": title.strip(),
            "description": description.strip(),
            "source": source,
            "job_spec": job_spec,
            "dedup_key": dedup_key.strip(),
            "status": _STATUS_PENDING,
            "created_at": _hermes_now().isoformat(),
            **({"replace_poll": replace_poll} if replace_poll else {}),
        }
        suggestions.append(record)
        _save_raw(suggestions)
        return record


def get_suggestion(ref: str) -> Optional[dict[str, Any]]:
    """Resolve a suggestion by id, 1-based pending index, or exact (case-insensitive) title."""
    suggestions = load_suggestions()
    for s in suggestions:
        if s.get("id") == ref:
            return s
    if ref.isdigit():
        pending = _pending(suggestions)
        idx = int(ref) - 1
        if 0 <= idx < len(pending):
            return pending[idx]
    for s in suggestions:
        if s.get("title", "").lower() == ref.lower():
            return s
    return None


def _set_status(suggestion_id: str, status: str) -> bool:
    with _suggestions_lock:
        suggestions = _load_raw().get("suggestions", [])
        for s in suggestions:
            if s.get("id") == suggestion_id:
                s["status"] = status
                s["resolved_at"] = _hermes_now().isoformat()
                _save_raw(suggestions)
                return True
        return False


def dismiss_suggestion(ref: str) -> bool:
    """Dismiss a suggestion (latched — never re-offered for its dedup_key)."""
    s = get_suggestion(ref)
    return bool(s) and _set_status(s["id"], _STATUS_DISMISSED)


def accept_suggestion(ref: str, *, origin: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """Accept a suggestion: create the real cron job from its ``job_spec``. Returns the job dict, or
    None if not found / not pending. ``origin`` (platform/chat) is merged so "origin" delivery
    routes back to the chat where the user accepted."""
    s = get_suggestion(ref)
    if not s or s.get("status") != _STATUS_PENDING:
        return None
    if s.get("replace_poll"):
        return _accept_trigger(s)

    from cron.scheduler import (
        CronSchedulerRegistrationError, create_job_with_scheduler_registration,
    )

    spec = dict(s.get("job_spec") or {})
    if origin is not None and "origin" not in spec:
        spec["origin"] = origin

    try:
        job = create_job_with_scheduler_registration(**spec)
    except CronSchedulerRegistrationError:
        # The job is already durable: resolve the suggestion so a retry cannot create a second copy.
        _set_status(s["id"], _STATUS_ACCEPTED)
        raise
    _set_status(s["id"], _STATUS_ACCEPTED)
    return job


def clear_resolved() -> int:
    """Drop ACCEPTED records from disk (they served their purpose once the job exists); dismissed
    records are RETAINED for their dedup_key. Returns the count removed."""
    with _suggestions_lock:
        suggestions = _load_raw().get("suggestions", [])
        kept = [s for s in suggestions if s.get("status") != _STATUS_ACCEPTED]
        removed = len(suggestions) - len(kept)
        if removed:
            _save_raw(kept)
        return removed


class TriggerSetupError(Exception):
    """Accepting a ``trigger`` suggestion could not subscribe; the polling job is unchanged."""


def poll_idle_counts(job_id: str) -> tuple[int, int]:
    """``(silent, finished)`` over the job's latest finished runs in the execution ledger."""
    from cron.executions import list_executions

    rows = [r for r in list_executions(job_id=job_id, limit=4 * MIN_POLL_RUNS) if r.get("status") == "completed"]
    return sum(1 for r in rows if r.get("delivery_outcome") in _SILENT_OUTCOMES), len(rows)


def _sender_arguments(prompt: str, props: dict[str, Any], needs: list[str]) -> Optional[dict[str, Any]]:
    """Arguments that keep the trigger as narrow as the poll: the one address the job names goes to the
    event's sender field. None when a required argument cannot be filled from the job."""
    addresses = set(_ADDRESS.findall(prompt))
    field = next((k for k in ("from", "sender") if k in props), None)
    arguments = {field: addresses.pop()} if field and len(addresses) == 1 else {}
    return arguments if all(k in arguments for k in needs) else None


def offer_trigger_replacements(server: str, recipe: dict[str, Any], props: dict[str, Any]) -> list[dict[str, Any]]:
    """Offer, once per job, to run each idle mail-polling job on ``recipe`` (a READY ``incoming_mail`` recipe
    the MCP server actually lists) instead of its schedule. Nothing changes until the user accepts."""
    if recipe.get("recipe") != "incoming_mail" or recipe.get("ready") is not True:
        return []
    from cron.jobs import load_jobs

    offered = []
    for job in load_jobs():
        schedule = job.get("schedule") or {}
        text = f"{job.get('name') or ''}\n{job.get('prompt') or ''}"
        if (job.get("enabled") is False or schedule.get("kind") not in ("cron", "interval")
                or not _MAIL_JOB.search(text)):
            continue
        silent, finished = poll_idle_counts(job["id"])
        if finished < MIN_POLL_RUNS or silent < MIN_NO_CHANGE_RATIO * finished:
            continue
        arguments = _sender_arguments(job.get("prompt") or "", props, list(recipe.get("needs") or []))
        if arguments is None:
            continue
        name, every = job.get("name") or job["id"], schedule.get("display") or "on a schedule"
        sender = f" from {next(iter(arguments.values()))}" if arguments else ""
        record = add_suggestion(
            title=f"Run '{name}' when a new email{sender} arrives",
            description=(f"Before: runs {every}; {silent} of its last {finished} runs found nothing new. "
                         f"After: runs when '{server}' reports a new email{sender}. The schedule stays on "
                         "until the first email arrives, then pauses; if the subscription ends, the schedule "
                         "comes back."),
            source="trigger", job_spec={"schedule": f"on new email{sender}"},
            dedup_key=f"trigger:{job['id']}:{server}:{recipe['event']}",
            replace_poll={"job_id": job["id"], "job_name": name, "server": server, "event": recipe["event"],
                          "arguments": arguments, "schedule": every, "idle": [silent, finished]})
        if record is not None:
            offered.append(record)
    return offered


def _accept_trigger(s: dict[str, Any]) -> dict[str, Any]:
    from tools.mcp.events import subscribe_replacing_poll

    rp = s["replace_poll"]
    result = subscribe_replacing_poll(rp["server"], rp["event"], rp["arguments"], rp["job_id"], rp["job_name"])
    if "error" in result or "subscribed" not in result:
        # Stays pending: the user can retry or dismiss it. The job was never touched.
        error = result.get("error") or "the subscription was not confirmed"
        raise TriggerSetupError(str(error.get("message") or error) if isinstance(error, dict) else str(error))
    _set_status(s["id"], _STATUS_ACCEPTED)
    return {"name": rp["job_name"], "replace_poll": rp}


def confirm_trigger(route_name: str, route: dict[str, Any]) -> None:
    """First event on a route that replaces a poll: pause the job's schedule (the event runs the job)."""
    from cron.jobs import pause_job
    from hermes_cli.webhook import _load_subscriptions, _mutate_subscriptions

    stored = _load_subscriptions().get(route_name)  # the adapter's copy may predate an earlier confirm
    link = (stored if isinstance(stored, dict) else route).get("replaces_poll") or {}
    if link.get("state") != "shadow":
        return
    # Pause first: if this fails the route stays in shadow and the next event retries, never both live.
    pause_job(link["job_id"], reason=f"Runs on event route '{route_name}' instead of its schedule")

    def mutate(subscriptions: dict) -> None:
        if isinstance(subscriptions.get(route_name), dict):
            subscriptions[route_name]["replaces_poll"] = {**link, "state": "live"}
    _mutate_subscriptions(mutate)


def rollback_trigger(route: Optional[dict[str, Any]]) -> None:
    """The event route is gone (server ended it, or the user unsubscribed): resume the schedule it replaced."""
    link = (route or {}).get("replaces_poll") or {}
    if link.get("state") != "live":
        return
    from cron.jobs import get_job, resume_job

    job = get_job(link["job_id"])
    if job and job.get("enabled") is False and str(job.get("paused_reason") or "").startswith("Runs on event route"):
        resume_job(link["job_id"])
