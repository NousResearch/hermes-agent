"""Job-definition schema shared by importers of a foreign cron store.

Cron owns which persisted fields are *authored* (create_job) versus *advanced by the
scheduler* (next_run_at, state, run counters...). Callers merging an authored store
into a live one (profile distributions) import this rather than duplicating the list.
"""
import hashlib
import json
from pathlib import Path
from typing import Any, Collection, Dict

from cron.jobs import (
    _apply_schedule_update, _current_cron_store, _fire_job_lock, _jobs_lock, create_job, is_job_runnable,
    load_jobs, parse_schedule, save_jobs,
)
from cron.jobs_normalize import TOOLSETS_DEFAULTED, _normalize_forbidden_final_responses
from cron.jobs_time import normalize_timezone, prune_inherited_knobs
from cron.quota_hold import clear_state as _clear_quota_hold
from hermes_time import now as _hermes_now
from utils import atomic_write_text

JOB_DEFINITION_FIELDS = frozenset({
    "name", "prompt", "skills", "skill", "model", "provider", "base_url",
    "script", "no_agent", "monitor_script", "monitor_url", "context_from",
    "schedule", "schedule_display", "deliver", "origin", "enabled_toolsets", TOOLSETS_DEFAULTED,
    "workdir", "attach_to_session", "reasoning_effort", "failure_deliver",
    "timezone", "grace_minutes", "jitter_seconds", "catch_up", "wrap_response",
    "forbidden_final_responses",
})


class PausedDraftConflict(ValueError):
    """A previous attempt already committed this draft, but it no longer matches."""


def _retired_draft(draft_id: str) -> Path:
    # Only a hash of the random key. Never use a field from imported JSON as a path component.
    key = hashlib.sha256(draft_id.encode()).hexdigest()
    return _current_cron_store().cron_dir / f".retired-draft-{key}"


def retire_paused_drafts(jobs: list[dict] | None, removed_ids: Collection[str]) -> None:
    """Before deleting under the store lock, spend the key permanently, including on expiry.

    An interrupted delete leaves the live job authoritative. Without it, the durable empty
    marker prevents replay, even across restarts. A failed marker write aborts the deletion.
    """
    if jobs is None:
        raise RuntimeError("Cannot verify deleted draft keys in a corrupt cron store.")
    for job in jobs:
        if not isinstance(job, dict) or job.get("id") not in removed_ids:
            continue
        receipt = job.get("paused_draft")
        if isinstance(receipt, dict) and isinstance(receipt.get("id"), str):
            atomic_write_text(_retired_draft(receipt["id"]), "", mode=0o600, fsync_dir=True)


def create_paused_draft(draft_id: str, **fields: Any) -> dict[str, Any]:
    """Replay the original paused create, never update or re-register a job on retry.

    Compare the request, not the parsed schedule: a relative time resolves differently on
    each attempt. Look up the receipt before parsing even an already elapsed one-shot.
    The fire fence fails closed if the store would fall back to process-local locking;
    one fence per store avoids leaving a lock file behind for every draft.
    """
    if fields.get("paused") is not True:
        raise ValueError("Paused creation requires paused=true.")
    digest = hashlib.sha256(json.dumps(fields, sort_keys=True).encode()).hexdigest()
    receipt = {"id": draft_id, "digest": digest}
    with _fire_job_lock("paused-drafts") as locked:
        if not locked:
            raise ValueError("Could not lock the routine store. Retry saving paused.")
        with _jobs_lock():
            for job in load_jobs():
                saved = job.get("paused_draft")
                if not isinstance(saved, dict) or saved.get("id") != draft_id:
                    continue
                if saved != receipt or job.get("enabled") or job.get("state") != "paused" or job.get("next_run_at"):
                    raise PausedDraftConflict("This routine was already saved. Open it in Routines to review or edit it.")
                return job
            try:
                _retired_draft(draft_id).lstat()
            except FileNotFoundError:
                return create_job(**fields, _paused_draft=receipt)
            raise PausedDraftConflict("This routine was deleted. Start a new draft to create another routine.")


def merge_job_definition(local: dict[str, Any], authored: dict[str, Any]) -> dict[str, Any]:
    """Refresh authored fields while preserving this store's scheduler-owned state.

    Raises ValueError when the authored schedule cannot be scheduled (unparseable string,
    past one-shot for a live job)."""
    merged = {key: value for key, value in local.items() if key not in JOB_DEFINITION_FIELDS}
    merged.update((key, authored[key]) for key in JOB_DEFINITION_FIELDS if key in authored)
    merged["repeat"] = {
        "completed": (local.get("repeat") or {}).get("completed", 0),
        "times": (authored.get("repeat") or {}).get("times"),
    }
    # The zone gate create_job/update_job apply: a typo'd shipped zone would otherwise be stored
    # and every installer's job would silently fall back to that user's own profile zone.
    if "timezone" in merged:
        merged["timezone"] = normalize_timezone(merged["timezone"])
        prune_inherited_knobs(merged)
    if "forbidden_final_responses" in merged:
        tokens = _normalize_forbidden_final_responses(merged["forbidden_final_responses"])
        if tokens is None:
            del merged["forbidden_final_responses"]
        else:
            merged["forbidden_final_responses"] = tokens

    if isinstance(merged.get("schedule"), str):
        merged["schedule"] = parse_schedule(merged["schedule"], timezone=merged)

    # A zone change moves every wall-clock occurrence exactly like an expr change: the instant on
    # file belongs to the old zone and the next scan would re-anchor past it without firing.
    if (local.get("schedule") != merged.get("schedule")
            or local.get("timezone") != merged.get("timezone")):
        merged.pop("pending_slot", None)
        _clear_quota_hold(merged)
        if is_job_runnable(merged):
            updates = {"schedule": merged["schedule"]}
            if "schedule_display" in authored:
                updates["schedule_display"] = authored["schedule_display"]
            _apply_schedule_update(merged, updates, str(merged.get("id") or "imported job"))
        else:
            merged["next_run_at"] = None
    return merged


def import_job_definitions(shipped: dict[str, dict[str, Any]], *, paused_reason: str) -> None:
    """Merge *shipped* (job id -> authored record) into the active store under its lock.

    Unknown ids arrive with the marker set ``create_job(paused=True)`` writes; known ids keep
    their scheduler state. Nothing is written when a record cannot be merged: the ValueError
    is re-raised naming the job."""
    now = _hermes_now().isoformat()
    seed = {
        "enabled": False,
        "state": "paused",
        "paused_at": now,
        "paused_reason": paused_reason,
        "created_at": now,
        "next_run_at": None,
    }
    pending = dict(shipped)
    with _jobs_lock():
        merged = []
        for local in load_jobs():
            incoming = pending.pop(local.get("id"), None)
            merged.append(local if incoming is None else _merge_or_name(local, incoming))
        merged.extend(_merge_or_name({"id": job_id, **seed}, incoming) for job_id, incoming in pending.items())
        save_jobs(merged)


def _merge_or_name(local: dict[str, Any], authored: dict[str, Any]) -> dict[str, Any]:
    try:
        return merge_job_definition(local, authored)
    except ValueError as exc:
        raise ValueError(f"cron job {authored.get('name') or local.get('id')!r}: {exc}") from exc
