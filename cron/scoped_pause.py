"""Narrow, operator-delegated compare-and-pause for trusted cron plugins.

Lets a runtime-authenticated cron execution pause an explicitly allowed distinct target job ID in
the same profile without granting ``cron.allow_agent_scheduling`` or broad job-management rights.
All authorization is derived strictly from the runtime-bound :class:`CronExecution` and the
profile's ``cron.scoped_pause_targets`` config mapping — never from caller-supplied identity,
job names, wildcards, prefixes, labels, or environment fallbacks.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping, Optional

_logger = logging.getLogger(__name__)

# Exact cron job IDs only: rejects empty strings, whitespace, wildcards (*, ?, []),
# label/prefix/name selectors (:, =), dots, and path separators.
_EXACT_JOB_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,127}$")
_MAX_REASON_CHARS = 240

_KNOWN_STATES = frozenset({"scheduled", "paused", "completed", "error"})
_KNOWN_LAST_STATUSES = frozenset({
    "ok",
    "error",
    "delivery_failed",
    "delivery_queued",
    "blocked_config",
    "cancelled",
    "interrupted",
    "skipped",
    "unknown",
})


class ScopedPauseDeniedError(PermissionError):
    """Caller, profile, target, or operator policy does not permit scoped pause."""

    def __init__(self, message: str, *, reason: str = "denied") -> None:
        super().__init__(message)
        self.reason = reason


class ScopedPauseConflictError(RuntimeError):
    """Authorized target cannot be paused safely right now (changed, active, ambiguous, or corrupt)."""

    def __init__(self, message: str, *, reason: str = "conflict") -> None:
        super().__init__(message)
        self.reason = reason


@dataclass(frozen=True)
class ScopedPauseTargetSnapshot:
    """Minimal, secret-free snapshot of an authorized pause target for compare-and-pause."""

    job_id: str
    revision: str
    state: str
    enabled: bool
    created_at: Optional[str]
    next_run_at: Optional[str]
    last_run_at: Optional[str]
    last_status: Optional[str]
    last_delivery_unverified: bool
    repeat_completed: int
    repeat_times: Optional[int]
    paused_at: Optional[str]
    active: bool


@dataclass(frozen=True)
class ScopedPauseResult:
    """Secret-free result of an authorized compare-and-pause operation."""

    job_id: str
    paused: bool
    already_paused: bool
    previous_revision: str
    revision: str
    state: str
    enabled: bool
    paused_at: Optional[str]


def _is_exact_job_id(value: Any) -> bool:
    return type(value) is str and bool(_EXACT_JOB_ID_RE.fullmatch(value))


def _sanitize_iso_timestamp(value: Any) -> Optional[str]:
    if not isinstance(value, str) or not value:
        return None
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return None
    return value


def _sanitize_state(job: Mapping[str, Any]) -> str:
    from cron.jobs import effective_job_state

    state = effective_job_state(dict(job))
    return state if state in _KNOWN_STATES else "unknown"


def _sanitize_last_status(value: Any) -> Optional[str]:
    if isinstance(value, str) and value in _KNOWN_LAST_STATUSES:
        return value
    return None


def _sanitize_reason(reason: Optional[str], caller_job_id: str) -> str:
    prefix = f"Paused by authorized cron job {caller_job_id}"
    if reason is None:
        return prefix
    if not isinstance(reason, str):
        raise ValueError("reason must be a string or None")
    printable = "".join(ch if ch.isprintable() else " " for ch in reason)
    cleaned = " ".join(printable.split())[:_MAX_REASON_CHARS]
    return f"{prefix}: {cleaned}" if cleaned else prefix


def _compute_job_revision(job: Mapping[str, Any]) -> str:
    try:
        canonical = json.dumps(
            job,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ScopedPauseConflictError(
            "Cron job record is malformed and cannot be hashed.", reason="store_corrupt"
        ) from exc
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _parse_policy_mapping(cfg: Any) -> tuple[dict[str, tuple[str, ...]], Optional[str]]:
    """Validate ``cron.scoped_pause_targets`` strictly; any malformed entry fails the whole block."""
    if not isinstance(cfg, dict):
        return {}, "policy_malformed"
    if "cron" not in cfg:
        return {}, None
    cron_cfg = cfg["cron"]
    if not isinstance(cron_cfg, dict):
        return {}, "policy_malformed"
    if "scoped_pause_targets" not in cron_cfg:
        return {}, None
    raw = cron_cfg["scoped_pause_targets"]
    if not isinstance(raw, dict):
        return {}, "policy_malformed"

    policy: dict[str, tuple[str, ...]] = {}
    for caller_id, targets in raw.items():
        if not _is_exact_job_id(caller_id) or not isinstance(targets, list):
            return {}, "policy_malformed"
        seen: set[str] = set()
        ordered: list[str] = []
        for target_id in targets:
            if not _is_exact_job_id(target_id) or target_id == caller_id or target_id in seen:
                return {}, "policy_malformed"
            seen.add(target_id)
            ordered.append(target_id)
        policy[caller_id] = tuple(ordered)
    return policy, None


def _load_profile_policy(bound_home: Path) -> tuple[dict[str, tuple[str, ...]], Optional[str]]:
    """Load and validate ``cron.scoped_pause_targets`` strictly for *bound_home* (fail closed).

    Validates the unexpanded raw user/snapshot layer first so ``${VAR}`` environment substitution
    cannot smuggle target IDs into the allowlist, then validates the effective (managed-overlaid)
    layer as well.
    """
    from agent.safe_worker_policy import worker_config_snapshot
    from hermes_cli import managed_scope
    from hermes_cli.config_backend import ConfigBackendUnavailable, config_exists, read_config_doc, user_config_ignored
    from hermes_cli.config_effective import load_user_config_effective
    from hermes_constants import get_hermes_home

    try:
        snapshot = worker_config_snapshot()
        if bound_home.resolve() != get_hermes_home().resolve():
            return {}, "profile_mismatch"
        cfg_path = bound_home / "config.yaml"
        if snapshot is not None:
            raw_doc: Any = snapshot
        else:
            if not config_exists(str(cfg_path)):
                return {}, "policy_unavailable"
            raw_doc = {} if user_config_ignored() else read_config_doc(cfg_path)
            if raw_doc is not None and not isinstance(raw_doc, dict):
                return {}, "policy_unavailable"
            raw_doc = raw_doc or {}
        _, raw_err = _parse_policy_mapping(raw_doc)
        if raw_err is not None:
            return {}, raw_err
        managed_doc = managed_scope.load_managed_config()
        if managed_doc:
            _, managed_err = _parse_policy_mapping(managed_doc)
            if managed_err is not None:
                return {}, managed_err
        cfg = load_user_config_effective(cfg_path, fail_closed=True, backup=False)
    except (Exception, ConfigBackendUnavailable):  # health: allow BLE001 -- fail closed on any config read/parse failure
        _logger.debug("cron.scoped_pause_targets unreadable for bound profile", exc_info=True)
        return {}, "policy_unavailable"
    return _parse_policy_mapping(cfg)


def _require_authenticated_caller(
    expected_home: Optional[Path] = None,
) -> tuple[str, Path]:
    """Return ``(caller_job_id, bound_home)`` strictly from the runtime-bound CronExecution."""
    from cron.execution_identity import _current_cron_execution_state
    from cron.jobs import _cron_store_override
    from hermes_constants import hermes_home_key

    bound, denial = _current_cron_execution_state(include_subprocesses=True)
    if bound is None:
        reason = denial or "not_in_cron"
        raise ScopedPauseDeniedError(
            "Scoped cron pause requires an authenticated active cron execution.",
            reason=reason,
        )
    if expected_home is not None and hermes_home_key(expected_home) != bound.home_key:
        raise ScopedPauseDeniedError(
            "Plugin profile does not match the firing cron execution's profile.",
            reason="profile_mismatch",
        )
    if not bound.home.is_dir():
        raise ScopedPauseDeniedError(
            "Firing cron profile home directory does not exist.",
            reason="profile_mismatch",
        )
    store_override = _cron_store_override.get()
    if store_override is not None:
        try:
            expected_cron_dir = (bound.home / "cron").resolve()
            actual_cron_dir = store_override.cron_dir.resolve()
        except OSError as exc:
            raise ScopedPauseDeniedError(
                "Unable to verify active cron store scope.",
                reason="profile_mismatch",
            ) from exc
        if actual_cron_dir != expected_cron_dir:
            raise ScopedPauseDeniedError(
                "Active cron store does not match the firing cron execution's profile.",
                reason="profile_mismatch",
            )
    caller_job_id = bound.execution.job_id
    if not _is_exact_job_id(caller_job_id):
        raise ScopedPauseDeniedError(
            "Authenticated cron caller has an invalid job ID.",
            reason="invalid_caller_id",
        )
    return caller_job_id, bound.home


def _require_authorized_target(
    target_job_id: Any,
    *,
    expected_home: Optional[Path] = None,
) -> tuple[str, Path, str]:
    """Authenticate caller, validate exact distinct target ID, and enforce operator policy."""
    caller_job_id, bound_home = _require_authenticated_caller(expected_home=expected_home)
    if not _is_exact_job_id(target_job_id):
        raise ScopedPauseDeniedError(
            "Target job ID must be an exact cron job identifier.",
            reason="invalid_target_id",
        )
    if target_job_id == caller_job_id:
        raise ScopedPauseDeniedError(
            "A cron job cannot pause itself via scoped pause.",
            reason="self_target",
        )
    policy, policy_error = _load_profile_policy(bound_home)
    if policy_error is not None:
        raise ScopedPauseDeniedError(
            "Scoped cron pause policy is unavailable or malformed.",
            reason=policy_error,
        )
    allowed = policy.get(caller_job_id, ())
    if target_job_id not in allowed:
        raise ScopedPauseDeniedError(
            f"Target cron job '{target_job_id}' is not authorized for scoped pause.",
            reason="target_not_allowed",
        )
    return caller_job_id, bound_home, target_job_id


def _peek_exact_target_locked(target_job_id: str) -> tuple[list[dict[str, Any]], Optional[int]]:
    """Repair-free exact-ID lookup under ``_jobs_lock()``. Rejects corrupt stores and duplicate IDs."""
    from cron.jobs import _peek_jobs_unlocked

    raw_jobs = _peek_jobs_unlocked()
    if raw_jobs is None or any(not isinstance(entry, dict) for entry in raw_jobs):
        raise ScopedPauseConflictError(
            "Cron job store is unreadable or corrupt.", reason="store_corrupt"
        )
    matches = [idx for idx, entry in enumerate(raw_jobs) if entry.get("id") == target_job_id]
    if len(matches) > 1:
        raise ScopedPauseConflictError(
            f"Target cron job ID '{target_job_id}' is ambiguous in the job store.",
            reason="ambiguous_target",
        )
    return raw_jobs, (matches[0] if matches else None)


def _target_active_reason(job: Mapping[str, Any], target_job_id: str, bound_home: Path) -> Optional[str]:
    """Return ``'target_running'`` or ``'target_claimed'`` when *target_job_id* is active/claimed."""
    from cron.constants import FIRE_CLAIM_TTL_SECONDS
    from cron.executions import has_active_execution
    from cron.jobs import _claim_is_live, _oneshot_run_claim_ttl_seconds
    from cron.scheduler import is_job_running
    from hermes_time import now as hermes_now

    try:
        if is_job_running(target_job_id, home=bound_home):
            return "target_running"
    except Exception:  # health: allow BLE001 -- fail closed if liveness probe breaks
        _logger.debug("Running-job liveness probe failed for %s; treating as active", target_job_id, exc_info=True)
        return "target_running"

    now_dt = hermes_now()
    if _claim_is_live(job.get("fire_claim"), now_dt, FIRE_CLAIM_TTL_SECONDS):
        return "target_claimed"
    if _claim_is_live(job.get("run_claim"), now_dt, _oneshot_run_claim_ttl_seconds()):
        return "target_claimed"
    if _claim_is_live(job.get("pending_slot"), now_dt, FIRE_CLAIM_TTL_SECONDS):
        return "target_claimed"

    try:
        if has_active_execution(target_job_id, home=bound_home):
            return "target_claimed"
    except Exception as exc:  # health: allow BLE001 -- fail closed when ledger exists but cannot be read
        _logger.debug("Active-execution ledger check failed for %s", target_job_id, exc_info=True)
        raise ScopedPauseConflictError(
            "Cron execution ledger is unreadable; refusing to pause target.",
            reason="store_corrupt",
        ) from exc
    return None


def _build_snapshot(
    job: Mapping[str, Any],
    *,
    target_job_id: str,
    bound_home: Path,
) -> ScopedPauseTargetSnapshot:
    revision = _compute_job_revision(job)
    active = _target_active_reason(job, target_job_id, bound_home) is not None
    raw_repeat = job.get("repeat")
    repeat = raw_repeat if isinstance(raw_repeat, Mapping) else {}
    raw_completed = repeat.get("completed", 0)
    repeat_completed = raw_completed if type(raw_completed) is int and raw_completed >= 0 else 0
    raw_times = repeat.get("times")
    repeat_times = raw_times if type(raw_times) is int and raw_times >= 0 else None
    return ScopedPauseTargetSnapshot(
        job_id=target_job_id,
        revision=revision,
        state=_sanitize_state(job),
        enabled=bool(job.get("enabled", True)),
        created_at=_sanitize_iso_timestamp(job.get("created_at")),
        next_run_at=_sanitize_iso_timestamp(job.get("next_run_at")),
        last_run_at=_sanitize_iso_timestamp(job.get("last_run_at")),
        last_status=_sanitize_last_status(job.get("last_status")),
        last_delivery_unverified=bool(job.get("last_delivery_unverified")),
        repeat_completed=repeat_completed,
        repeat_times=repeat_times,
        paused_at=_sanitize_iso_timestamp(job.get("paused_at")),
        active=active,
    )


def _scoped_pause_targets_for_scope(*, expected_home: Optional[Path] = None) -> tuple[str, ...]:
    try:
        caller_job_id, bound_home = _require_authenticated_caller(expected_home=expected_home)
    except ScopedPauseDeniedError:
        return ()
    policy, policy_error = _load_profile_policy(bound_home)
    if policy_error is not None:
        return ()
    return policy.get(caller_job_id, ())


def scoped_pause_targets() -> tuple[str, ...]:
    """Exact target job IDs the currently firing cron job may pause, or ``()`` when unauthorized."""
    return _scoped_pause_targets_for_scope()


def _inspect_scoped_pause_target_for_scope(
    target_job_id: str,
    *,
    expected_home: Optional[Path] = None,
) -> Optional[ScopedPauseTargetSnapshot]:
    from cron.jobs import _jobs_lock, use_cron_store

    _, bound_home, exact_id = _require_authorized_target(target_job_id, expected_home=expected_home)
    with use_cron_store(bound_home), _jobs_lock():
        raw_jobs, match_idx = _peek_exact_target_locked(exact_id)
        if match_idx is None:
            return None
        return _build_snapshot(raw_jobs[match_idx], target_job_id=exact_id, bound_home=bound_home)


def inspect_scoped_pause_target(target_job_id: str) -> Optional[ScopedPauseTargetSnapshot]:
    """Return a secret-free snapshot (with ``revision``) for one explicitly authorized target ID."""
    return _inspect_scoped_pause_target_for_scope(target_job_id)


def _pause_scoped_cron_target_for_scope(
    target_job_id: str,
    *,
    expected_revision: str,
    reason: Optional[str] = None,
    expected_home: Optional[Path] = None,
) -> ScopedPauseResult:
    from cron.jobs import (
        _fire_job_lock,
        _is_recoverable_error_job,
        _jobs_lock,
        _jobs_lock_state,
        is_terminal_job,
        merge_job_update,
        save_jobs,
        use_cron_store,
    )
    from cron.scheduler import _notify_provider_jobs_changed
    from hermes_time import now as hermes_now

    caller_job_id, bound_home, exact_id = _require_authorized_target(
        target_job_id, expected_home=expected_home
    )
    if not isinstance(expected_revision, str) or not expected_revision.strip():
        raise ScopedPauseConflictError(
            "expected_revision is required to pause a cron target.",
            reason="invalid_revision",
        )
    pause_reason = _sanitize_reason(reason, caller_job_id)

    mutated = False
    with use_cron_store(bound_home), _fire_job_lock(exact_id) as fence_acquired:
        if not fence_acquired:
            raise ScopedPauseConflictError(
                f"Could not acquire cron lock for target '{exact_id}'.",
                reason="lock_unavailable",
            )
        with _jobs_lock():
            if not getattr(_jobs_lock_state, "cross_process", False):
                raise ScopedPauseConflictError(
                    f"Could not acquire cross-process cron store lock for target '{exact_id}'.",
                    reason="lock_unavailable",
                )
            raw_jobs, match_idx = _peek_exact_target_locked(exact_id)
            if match_idx is None:
                raise ScopedPauseConflictError(
                    f"Target cron job '{exact_id}' no longer exists.",
                    reason="missing_target",
                )
            job = raw_jobs[match_idx]
            active_reason = _target_active_reason(job, exact_id, bound_home)
            if active_reason is not None:
                raise ScopedPauseConflictError(
                    f"Target cron job '{exact_id}' is currently running or claimed and cannot be paused.",
                    reason=active_reason,
                )
            current_revision = _compute_job_revision(job)
            if not hmac.compare_digest(current_revision.encode("utf-8"), expected_revision.encode("utf-8")):
                raise ScopedPauseConflictError(
                    f"Target cron job '{exact_id}' changed since it was inspected.",
                    reason="revision_mismatch",
                )
            if is_terminal_job(job) and not _is_recoverable_error_job(job):
                raise ScopedPauseConflictError(
                    f"Target cron job '{exact_id}' is in a terminal state and cannot be paused.",
                    reason="target_terminal",
                )
            current_state = _sanitize_state(job)
            paused_at = _sanitize_iso_timestamp(job.get("paused_at"))
            if not job.get("enabled", True) and current_state == "paused" and paused_at is not None:
                return ScopedPauseResult(
                    job_id=exact_id,
                    paused=False,
                    already_paused=True,
                    previous_revision=current_revision,
                    revision=current_revision,
                    state="paused",
                    enabled=False,
                    paused_at=paused_at,
                )

            # Re-authorize immediately before writing: the caller's execution may have ended (or policy
            # changed) while waiting on the locks, e.g. a timed-out hook worker holding a copied context.
            _require_authorized_target(exact_id, expected_home=expected_home)
            now_iso = hermes_now().isoformat()
            try:
                updated = merge_job_update(
                    job,
                    {
                        "enabled": False,
                        "state": "paused",
                        "paused_at": now_iso,
                        "paused_reason": pause_reason,
                    },
                )
                raw_jobs[match_idx] = updated
                save_jobs(raw_jobs)
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                raise ScopedPauseConflictError(
                    f"Failed to persist scoped pause for target '{exact_id}'.",
                    reason="store_write_failed",
                ) from exc
            new_revision = _compute_job_revision(updated)
            mutated = True

    if mutated:
        _notify_provider_jobs_changed()
        _logger.info(
            "Scoped cron pause succeeded: caller=%s target=%s",
            caller_job_id,
            exact_id,
        )
    return ScopedPauseResult(
        job_id=exact_id,
        paused=True,
        already_paused=False,
        previous_revision=current_revision,
        revision=new_revision,
        state="paused",
        enabled=False,
        paused_at=now_iso,
    )


def pause_scoped_cron_target(
    target_job_id: str,
    *,
    expected_revision: str,
    reason: Optional[str] = None,
) -> ScopedPauseResult:
    """Atomically pause one authorized target cron job iff its stored revision is unchanged and idle."""
    return _pause_scoped_cron_target_for_scope(
        target_job_id,
        expected_revision=expected_revision,
        reason=reason,
    )
