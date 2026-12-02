"""Exact-ID inspect/control operations for authenticated scheduler owners.

The receipt ledger shares ``jobs.json`` with the mutated job so one atomic replace commits both.
All reads, expected-state checks, mutations, and replay decisions run under the store's existing
cross-process jobs lock.
"""
from __future__ import annotations

import hashlib
import json
import uuid
from typing import Any, Literal

from cron import jobs as _jobs

ControlAction = Literal["pause", "resume"]
ControlState = Literal["active", "paused"]
CONTROL_RECEIPT_VERSION = "1"


class JobControlNotFound(LookupError):
    """The exact job ID is absent from this profile's store."""


class JobControlConflict(RuntimeError):
    """Base class for control requests rejected without mutation."""


class OccurrenceConflict(JobControlConflict):
    """An occurrence ID is already bound to another immutable request fingerprint."""


class ExpectedStateConflict(JobControlConflict):
    """The job no longer has the caller's expected state."""

    def __init__(self, actual_state: ControlState):
        self.actual_state = actual_state
        super().__init__(f"Expected job state does not match current state {actual_state!r}")


class InvalidControlTransition(ValueError):
    """A closed action/expected-state pair cannot describe a state transition."""


def _state(job: dict[str, Any]) -> ControlState:
    return "active" if job.get("enabled", True) and job.get("state") != "paused" else "paused"


def _validate_job_id(job_id: str) -> None:
    if (
        not isinstance(job_id, str)
        or len(job_id) != 12
        or any(character not in "0123456789abcdef" for character in job_id)
    ):
        raise ValueError("job_id must be an exact 12-character lowercase hexadecimal ID")


def _validate_occurrence_id(occurrence_id: str) -> None:
    try:
        parsed = uuid.UUID(occurrence_id)
    except (ValueError, AttributeError, TypeError) as exc:
        raise ValueError("occurrence_id must be a canonical UUID") from exc
    if str(parsed) != occurrence_id.lower():
        raise ValueError("occurrence_id must be a canonical UUID")


def _fingerprint(
    *, job_id: str, occurrence_id: str, action: ControlAction, expected_state: ControlState,
) -> str:
    request = {
        "action": action,
        "expectedState": expected_state,
        "jobId": job_id,
        "occurrenceId": occurrence_id,
        "version": CONTROL_RECEIPT_VERSION,
    }
    encoded = json.dumps(request, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def inspect_job_exact(job_id: str) -> dict[str, str]:
    """Return the control state of exactly ``job_id``; names are never resolved."""
    _validate_job_id(job_id)
    with _jobs._jobs_lock():
        job = next((item for item in _jobs.load_jobs() if item.get("id") == job_id), None)
        if job is None:
            raise JobControlNotFound(job_id)
        return {
            "version": CONTROL_RECEIPT_VERSION,
            "jobId": job_id,
            "state": _state(job),
        }


def _paused_job(job: dict[str, Any], committed_at: str) -> dict[str, Any]:
    if _jobs.is_terminal_job(job) and not _jobs._is_recoverable_error_job(job):
        raise InvalidControlTransition("A completed job has no scheduled runs to pause")
    updated = {
        **job,
        "enabled": False,
        "state": "paused",
        "paused_at": committed_at,
        "paused_reason": "exact-ID API control",
    }
    updated.pop("pending_slot", None)
    return updated


def _resumed_job(job: dict[str, Any], now) -> dict[str, Any]:
    if _jobs.is_terminal_job(job) and not _jobs._is_recoverable_error_job(job):
        raise InvalidControlTransition("A completed job cannot be resumed")
    stored_next = job.get("next_run_at")
    stored_dt = _jobs._parse_aware(stored_next) if stored_next else None
    if (
        (job.get("schedule") or {}).get("kind") in {"cron", "interval"}
        and stored_dt is not None
        and _jobs._instant_at_or_before(stored_dt, now)
    ):
        next_run_at = stored_next
    else:
        next_run_at = _jobs.compute_next_run(
            job["schedule"], timezone=job.get("timezone"))
    if next_run_at is None and (job.get("schedule") or {}).get("kind") == "once":
        raise InvalidControlTransition("A one-shot job whose scheduled time passed cannot be resumed")
    updated = {
        **job,
        "enabled": True,
        "state": "scheduled",
        "paused_at": None,
        "paused_reason": None,
        "next_run_at": next_run_at,
    }
    updated.pop("pending_slot", None)
    return updated


def control_job_exact(
    *,
    job_id: str,
    occurrence_id: str,
    action: ControlAction,
    expected_state: ControlState,
) -> dict[str, Any]:
    """Commit one guarded state transition and its immutable replay receipt atomically."""
    _validate_job_id(job_id)
    _validate_occurrence_id(occurrence_id)
    if action not in {"pause", "resume"}:
        raise InvalidControlTransition("action must be 'pause' or 'resume'")
    if expected_state not in {"active", "paused"}:
        raise InvalidControlTransition("expected_state must be 'active' or 'paused'")
    required_expected: ControlState = "active" if action == "pause" else "paused"
    if expected_state != required_expected:
        raise InvalidControlTransition(
            f"Action {action!r} requires expectedState {required_expected!r}")
    fingerprint = _fingerprint(
        job_id=job_id,
        occurrence_id=occurrence_id,
        action=action,
        expected_state=expected_state,
    )

    with _jobs._jobs_lock():
        ledger = [
            entry for entry in _jobs._load_control_ledger_unlocked()
            if isinstance(entry, dict)
        ]
        prior = next(
            (entry for entry in ledger if entry.get("occurrence_id") == occurrence_id), None)
        if prior is not None:
            if prior.get("fingerprint") != fingerprint:
                raise OccurrenceConflict(occurrence_id)
            receipt = dict(prior["receipt"])
            receipt["replay"] = True
            return receipt

        stored_jobs = _jobs.load_jobs()
        index = next(
            (i for i, item in enumerate(stored_jobs) if item.get("id") == job_id), None)
        if index is None:
            raise JobControlNotFound(job_id)
        job = stored_jobs[index]
        previous_state = _state(job)
        if previous_state != expected_state:
            raise ExpectedStateConflict(previous_state)

        now = _jobs._hermes_now()
        committed_at = now.isoformat()
        updated = (
            _paused_job(job, committed_at)
            if action == "pause"
            else _resumed_job(job, now)
        )
        current_state = _state(updated)
        receipt = {
            "version": CONTROL_RECEIPT_VERSION,
            "occurrenceId": occurrence_id,
            "jobId": job_id,
            "previousState": previous_state,
            "currentState": current_state,
            "action": action,
            "replay": False,
            "committedAt": committed_at,
        }
        ledger.append({
            "occurrence_id": occurrence_id,
            "fingerprint": fingerprint,
            "receipt": receipt,
        })
        stored_jobs[index] = updated
        _jobs._save_jobs_unlocked(stored_jobs, control_ledger=ledger)
        return receipt
