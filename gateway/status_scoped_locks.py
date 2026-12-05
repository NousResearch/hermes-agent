"""Scoped-lock ownership and release, split from :mod:`gateway.status` (acquire stays there).

Helpers read status through the module at call time, preserving its patch seams.
The acquire path imports the ownership check lazily to avoid an import cycle.
"""
from __future__ import annotations

import contextlib
import os
from pathlib import Path
from typing import Any, Optional

from gateway import status as _status


def scoped_lock_pid_is_ours(record: dict[str, Any]) -> bool:
    """Whether the record's ``pid`` names a process in THIS PID namespace, so a local probe of
    it is evidence. A gateway in a container or under systemd ``PrivatePIDs=`` records its own
    namespace's PID (often 1): from outside, that number is init or nothing, and the live owner
    reads as dead (#123081). A stamp from another namespace is never probed; a record with no
    stamp (written before it existed, or on a platform without namespaces) keeps the pid probe."""
    from process_identity import persistent_record_pidns_checkable
    return persistent_record_pidns_checkable(record.get("pidns"))


def scoped_lock_record_is_own_home(record: Optional[dict[str, Any]]) -> bool:
    """Whether a live scoped-lock holder's record was written by a process launched on THIS home.

    Writer and reader stamp the same launch home (``_build_pid_record``), so under multiplex a
    secondary profile's token record carries the host gateway's home on both sides. One gateway
    runs per home (``gateway.lock``), so a live same-home holder seen at startup is usually the
    draining predecessor of a supervised restart, or a same-home helper (dashboard WhatsApp
    pairing). Neither needs the operator to stop a gateway (#131875). This is only a home match:
    a holder that never exits keeps the platform retrying at the reconnect backoff cap. A record
    without a usable home stamp (older writer, or a path that cannot be resolved) reads as foreign."""
    if not isinstance(record, dict):
        return False
    home = record.get("hermes_home")
    if not isinstance(home, str) or not home.strip():
        return False
    try:
        return _status._same_hermes_home(home, _status._get_process_hermes_home())
    except (OSError, RuntimeError, ValueError):  # symlink loop, NUL byte: proves nothing, so foreign
        return False


def scoped_lock_conflict(existing: Optional[dict[str, Any]], resource_desc: str) -> tuple[str, bool]:
    """``(message, own_home)`` for a live holder of a scoped lock. A holder on this home gets no
    stop remedy: ``gateway stop`` for this profile would stop the gateway that is retrying."""
    owner_pid = existing.get("pid") if isinstance(existing, dict) else None
    pid_part = f" (PID {owner_pid})" if owner_pid else ""
    if scoped_lock_record_is_own_home(existing):
        return (f"{resource_desc} is still held by another process of this Hermes home{pid_part}, "
                "usually the previous gateway shutting down; retrying until it is released."), True
    owner_profile = _status.scoped_lock_owner_label(existing)  # machine-global lock: name WHICH gateway
    holder = f" by the '{owner_profile}' profile gateway{pid_part}" if owner_profile else pid_part
    remedy = (f" Stop that gateway first (hermes --profile {owner_profile} gateway stop)."
              if owner_profile else " Stop the other gateway first.")
    return f"{resource_desc} already in use{holder}.{remedy}", False


def _same_owner(existing: dict[str, Any], holder: Any) -> bool:
    """Whether the home's ``gateway.lock`` record names the process that wrote *existing*: same pid in
    the same namespace, and the same start time when both carry one."""
    if not isinstance(holder, dict) or not holder.get("pid"):
        return True  # unpublished or torn (flock taken, record not yet written): unknown is not dead
    if (_status._pid_from_record(holder), holder.get("pidns")) != (_status._pid_from_record(existing),
                                                                    existing.get("pidns")):
        return False
    return not _status._start_times_conflict(existing.get("start_time"), holder.get("start_time"))


def _foreign_owner_is_live(existing: dict[str, Any]) -> bool:
    """A gateway in another PID namespace holds its home's ``gateway.lock`` flock for as long as it
    lives, and that flock answers from here where its PID cannot. A held flock proves only that SOME
    gateway runs on that home: the record it published must name this lock's owner, or a successor on
    the same home kept a dead predecessor's token reserved for its whole life. No home, or a
    process-kind owner (setup worker, dashboard) that never takes that flock, stays live: unknown is
    not dead."""
    from gateway.runtime_ownership import runtime_lock_held_elsewhere
    home, metadata = existing.get("hermes_home"), existing.get("metadata")
    if not isinstance(home, str) or not home.strip():
        return True
    if isinstance(metadata, dict) and metadata.get("owner_kind") == "process":
        return True
    if not runtime_lock_held_elsewhere(Path(home)):
        return False
    return _same_owner(existing, _status._read_gateway_lock_record(Path(home) / "gateway.lock"))


def _scoped_lock_record_is_stale(existing: dict[str, Any], existing_pid: Optional[int]) -> bool:
    """Recover dead/reused/stopped owners. Gateway locks also validate gateway argv.

    An explicitly process-owned reservation can belong to a dashboard or setup
    worker. Unknown identity stays reserved instead of guessing that it is dead.
    An owner in another PID namespace is judged by its home's runtime flock, never its PID.
    """
    if existing_pid is not None and not scoped_lock_pid_is_ours(existing):
        if not _foreign_owner_is_live(existing):
            return True  # its gateway.lock is free: that gateway is gone (SIGKILL, OOM, container kill)
        _status.logger.warning(
            "Scoped lock for %s is held by PID %s in another PID namespace (%s), whose gateway.lock "
            "in %s is held or cannot be checked; treating it as live.", existing.get("scope") or "?",
            existing_pid, existing.get("pidns"), existing.get("hermes_home") or "an unrecorded home")
        return False
    if existing_pid is None or not _status._pid_exists(existing_pid):
        return True
    recorded_start = existing.get("start_time")
    current_start = _status._get_process_start_time(existing_pid)
    if _status._start_times_conflict(recorded_start, current_start):
        return True
    if _holder_predates_boot(existing, existing_pid):
        _status.logger.warning(
            "Reclaiming %s lock: its holder cannot be identified and its record predates this "
            "boot (pid=%s, start_time=%s, updated_at=%s)",
            existing.get("scope") or "scoped", existing_pid, recorded_start,
            existing.get("updated_at"))
        return True
    metadata = existing.get("metadata")
    process_owner = isinstance(metadata, dict) and metadata.get("owner_kind") == "process"
    if not process_owner and not _status._looks_like_gateway_process(existing_pid):
        if _status._read_process_cmdline(existing_pid) is not None:
            return True
        if None in (recorded_start, current_start) and not _status._record_looks_like_gateway(existing):
            return True
    return _status._process_is_stopped(existing_pid)


def _holder_predates_boot(existing: dict[str, Any], existing_pid: int) -> bool:
    """True when the lock names a PID from a previous boot, so it cannot be held.

    PIDs do not survive a reboot, but the number can be handed to a protected process that the
    liveness probe calls alive while every identity probe comes back empty. Judging the record by
    its own timestamps is the only honest reading: otherwise the Telegram token lock stays "in
    use" by a gateway that no longer exists, and every start exits 78 with no retry.
    """
    from gateway.status_boot_epoch import pid_identity_unreadable, record_predates_boot

    return pid_identity_unreadable(existing_pid) and record_predates_boot(existing)


def release_scoped_lock(scope: str, identity: str) -> None:
    """Release a scope lock owned by this PID. No start_time equality check: on-disk null vs a live
    fingerprint would wedge reconnects."""
    lock_path = _status._get_scope_lock_path(scope, identity)
    record = _status._read_json_file(lock_path) or {}
    if record.get("pid") == os.getpid() and scoped_lock_pid_is_ours(record):
        _status._unlink_quietly(lock_path)


def release_all_scoped_locks(
    *, owner_pid: Optional[int] = None, owner_start_time: Optional[int] = None
) -> int:
    """Remove scoped lock files (--replace cleanup); returns the count removed. With ``owner_pid``
    only that gateway's records go (``owner_start_time`` narrows against PID reuse)."""
    lock_dir = _status._get_lock_dir()
    if not lock_dir.exists():
        return 0
    removed = 0
    for lock_file in lock_dir.glob("*.lock"):
        if owner_pid is not None:
            record = _status._read_json_file(lock_file) or {}
            if _status._pid_from_record(record) != owner_pid or not scoped_lock_pid_is_ours(record) or (
                owner_start_time is not None and record.get("start_time") != owner_start_time
            ):
                continue
        with contextlib.suppress(OSError):
            lock_file.unlink(missing_ok=True)
            removed += 1
    return removed
