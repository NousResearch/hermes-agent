"""Suggestions: proposed automations and one-off next steps the user accepts with one tap.

Two kinds share one store (``kind`` on each record; records written before kinds existed are jobs):

- ``job``: a ready-to-run cron job spec. Accepting calls ``cron.jobs.create_job`` with the stored
  ``job_spec`` (no second job engine).
- ``step``: a one-off next step, stored as an editable ``draft`` the user sends themselves. Opening it
  marks it accepted and hands back the draft text; it never reaches ``create_job`` and nothing runs
  until the user sends the (edited) draft as an ordinary message. ``goal`` optionally names the goal
  the step came from (``{"title", "session_id"}``) so a surface can open the draft in that chat.

Either kind is dismissed (latched by ``dedup_key`` so it is never re-offered). Every proposal flows
through here regardless of source: ``catalog`` (curated starters), ``blueprint`` (skill ``blueprint:``
blocks, see ``cron/skill_blueprints.py``), ``usage`` (self-improvement review), ``integration``
(connected account). Nothing auto-creates (consent-first). Storage mirrors ``cron/jobs.py`` (atomic
replace, 0600).
"""

from __future__ import annotations

import json
import logging
import threading
import uuid
from pathlib import Path
from typing import Any, Optional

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

VALID_SOURCES = frozenset({"catalog", "blueprint", "usage", "integration"})
KIND_JOB = "job"
KIND_STEP = "step"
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


def suggestion_kind(record: dict[str, Any]) -> str:
    """``job`` or ``step``; records saved before kinds existed are jobs."""
    return KIND_STEP if record.get("kind") == KIND_STEP else KIND_JOB


def _pending(suggestions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [s for s in suggestions if s.get("status") == _STATUS_PENDING]


def list_pending() -> list[dict[str, Any]]:
    """Return pending suggestions in creation order (oldest first)."""
    return _pending(load_suggestions())


def pending_snapshot() -> dict[str, Any]:
    """Pending suggestions plus the store's ``revision`` (its last write time), read in one load so
    a client can tell a stale list from a newer one."""
    data = _load_raw()
    return {
        "revision": str(data.get("updated_at") or ""),
        "suggestions": _pending(data.get("suggestions", [])),
    }


def _validated(title: str, source: str, dedup_key: str) -> None:
    if source not in VALID_SOURCES:
        raise ValueError(f"unknown suggestion source: {source!r}")
    if not title.strip() or not dedup_key.strip():
        raise ValueError("title and dedup_key are required")


def _add_record(fields: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Append one pending record unless its ``dedup_key`` was already offered or the backlog is full."""
    dedup_key = fields["dedup_key"]
    with _suggestions_lock:
        suggestions = _load_raw().get("suggestions", [])
        if any(
            existing.get("dedup_key") == dedup_key
            and existing.get("status") in (_STATUS_DISMISSED, _STATUS_ACCEPTED, _STATUS_PENDING)
            for existing in suggestions
        ):
            return None
        if len(_pending(suggestions)) >= MAX_PENDING:
            logger.info("Suggestion backlog full (%d); dropping %r", MAX_PENDING, fields["title"])
            return None

        record = {
            "id": uuid.uuid4().hex[:12],
            **fields,
            "status": _STATUS_PENDING,
            "created_at": _hermes_now().isoformat(),
        }
        suggestions.append(record)
        _save_raw(suggestions)
        return record


def add_suggestion(
    *, title: str, description: str, source: str, job_spec: dict[str, Any], dedup_key: str,
) -> Optional[dict[str, Any]]:
    """Register a pending job suggestion. Returns the record, or None when skipped: the same
    ``dedup_key`` was already decided on or is still pending (never re-offer, never duplicate), or
    the pending list is full (``MAX_PENDING``). ``job_spec`` is passed straight to
    ``cron.jobs.create_job`` on accept."""
    _validated(title, source, dedup_key)
    return _add_record({
        "kind": KIND_JOB,
        "title": title.strip(),
        "description": description.strip(),
        "source": source,
        "job_spec": job_spec,
        "dedup_key": dedup_key.strip(),
    })


def add_step_suggestion(
    *, title: str, description: str, source: str, draft: str, dedup_key: str,
    goal: Optional[dict[str, Any]] = None,
) -> Optional[dict[str, Any]]:
    """Register a pending one-off next step. ``draft`` is the message the user edits and sends;
    ``goal`` (``{"title", "session_id"}``, both optional) ties it to the goal it serves. Skips
    exactly like :func:`add_suggestion`."""
    _validated(title, source, dedup_key)
    if not draft.strip():
        raise ValueError("a step suggestion needs a draft")
    record: dict[str, Any] = {
        "kind": KIND_STEP,
        "title": title.strip(),
        "description": description.strip(),
        "source": source,
        "draft": draft.strip(),
        "dedup_key": dedup_key.strip(),
    }
    tie = {k: str(v).strip() for k, v in (goal or {}).items() if k in ("title", "session_id") and str(v or "").strip()}
    if tie:
        record["goal"] = tie
    return _add_record(record)


def _resolve(suggestions: list[dict[str, Any]], ref: str) -> Optional[dict[str, Any]]:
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


def get_suggestion(ref: str) -> Optional[dict[str, Any]]:
    """Resolve a suggestion by id, 1-based pending index, or exact (case-insensitive) title."""
    return _resolve(load_suggestions(), ref)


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


def open_step_draft(ref: str) -> Optional[dict[str, Any]]:
    """Open a step suggestion's draft: the pending -> accepted move happens once, under the lock.

    Returns ``{"suggestion": record, "draft": text, "opened": bool}``: ``opened`` is True only for the
    call that accepted it, so a repeated open (a double click, a second surface) learns a draft is
    already out and must not open another. None when ``ref`` is unknown, a job, or dismissed. Nothing
    is scheduled or run here."""
    with _suggestions_lock:
        suggestions = _load_raw().get("suggestions", [])
        s = _resolve(suggestions, ref)
        if not s or suggestion_kind(s) != KIND_STEP or s.get("status") == _STATUS_DISMISSED:
            return None
        opened = s.get("status") == _STATUS_PENDING
        if opened:
            s["status"] = _STATUS_ACCEPTED
            s["resolved_at"] = _hermes_now().isoformat()
            _save_raw(suggestions)
        return {"suggestion": dict(s), "draft": str(s.get("draft") or ""), "opened": opened}


def accept_suggestion(ref: str, *, origin: Optional[dict[str, Any]] = None) -> Optional[dict[str, Any]]:
    """Accept a job suggestion: create the real cron job from its ``job_spec``. Returns the job dict,
    or None if not found / not pending / a step (steps open a draft via :func:`open_step_draft` and
    never become jobs). ``origin`` (platform/chat) is merged so "origin" delivery routes back to the
    chat where the user accepted."""
    s = get_suggestion(ref)
    if not s or s.get("status") != _STATUS_PENDING or suggestion_kind(s) != KIND_JOB:
        return None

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
    """Drop ACCEPTED job records from disk (they served their purpose once the job exists); dismissed
    records and accepted steps (no job carries their latch) are RETAINED for their dedup_key.
    Returns the count removed."""
    with _suggestions_lock:
        suggestions = _load_raw().get("suggestions", [])
        kept = [
            s for s in suggestions
            if s.get("status") != _STATUS_ACCEPTED or suggestion_kind(s) == KIND_STEP
        ]
        removed = len(suggestions) - len(kept)
        if removed:
            _save_raw(kept)
        return removed
