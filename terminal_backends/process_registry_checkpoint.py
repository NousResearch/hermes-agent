"""Running-process checkpoint persistence and PID-safe recovery."""

from contextlib import nullcontext
import json
import logging
import os
from pathlib import Path
import threading
import time
from typing import Any, Optional

from agent.redact import redact_sensitive_text
from agent.runtime_scope import bind_profile_scope
from agent.runtime_session_store import is_worker_process
from gateway.systemd_scope import _stop_systemd_unit
from hermes_cli.active_sessions import _FileLock
from hermes_cli.profiles import get_profile_dir
from hermes_constants import get_hermes_home_override
from session_keys import profile_from_session_key
from terminal_backends.hosted_scope import hosted_scope
import utils

logger = logging.getLogger("terminal_backends.process_registry")


def session_checkpoint(current: Path, session_key: str) -> Path:
    """Capture the bound home, including for cron and CLI jobs without a gateway key.
    Outside a turn, only an existing gateway profile can supply a more specific home.
    """
    if get_hermes_home_override() is None and (profile := profile_from_session_key(session_key)):
        try:
            home = get_profile_dir(profile)
        except ValueError:
            return current
        if home.is_dir():
            return home / current.name
    return current


class ProcessCheckpointMixin:
    _lock: threading.Lock
    _running: dict
    _finished: dict
    _checkpoint_lock: threading.Lock
    _checkpoint_scopes: dict[Path, list[dict[str, Any]]]

    @staticmethod
    def _safe_host_start_time(pid: Optional[int]) -> Optional[int]:
        raise NotImplementedError

    def _detached_host_fate(self, pid: Optional[int], expected_start: Optional[int]) -> str:
        """Subclass supplies the live PID decision. See ProcessRegistry."""
        raise NotImplementedError

    # ----- Checkpoint (crash recovery) -----

    def _write_checkpoint(self, extra_entries: Optional[list[dict[str, Any]]] = None):
        """Serialize snapshots through publication without holding the registry lock over I/O."""
        from terminal_backends.process_registry import _checkpoint_path, _CHECKPOINT_FIELDS

        if hosted_scope() is not None:
            return
        with self._checkpoint_lock:
            self._write_profile_checkpoints(_checkpoint_path(), _CHECKPOINT_FIELDS, extra_entries)

    def _write_profile_checkpoints(self, current, fields, extra_entries):
        # A managed worker's jobs belong to the gateway for ``hermes update --force``.
        owner_pid = os.getppid() if is_worker_process() else os.getpid()  # windows-footgun: ok — getppid exists on Windows
        # An owner stays in this map until its last job exits and its empty snapshot succeeds.
        # Only recovery of that file can replace scopes whose stop failed on the last attempt.
        if extra_entries is not None:
            self._checkpoint_scopes[current] = extra_entries
        groups: dict[Path, list[dict[str, Any]]] = {path: [] for path in self._checkpoint_scopes}
        with self._lock:
            for s in self._running.values():
                if s.exited or s.sandbox_key:
                    continue
                if s.host_start_time is None and s.pid_scope == "host" and s.pid:
                    s.host_start_time = self._safe_host_start_time(s.pid)
                entry = {"session_id": s.id, **{f: getattr(s, f) for f in fields}}
                entry["owner_task_id"] = s.owner_task_id or s.task_id
                entry["owner_pid"] = owner_pid
                groups.setdefault(s._checkpoint, []).append(entry)
            known = {*self._running, *self._finished}
        for path, entries in (groups or {current: []}).items():
            pending = [item for item in self._checkpoint_scopes.get(path, ()) if item.get("session_id") not in known]
            try:
                # Both command redaction and worker log validation consult the bound profile.
                with nullcontext() if path == current else bind_profile_scope(
                        path.parent, hydrate_secrets=False, defer_terminal=True):
                    self._save_checkpoint(path, entries, pending, known)
            except Exception as e:
                logger.debug("Failed to write checkpoint %s: %s", path, e, exc_info=True)
                continue
            if entries or pending:
                self._checkpoint_scopes[path] = pending
            else:
                self._checkpoint_scopes.pop(path, None)

    def _save_checkpoint(self, path, entries, pending, known):
        for entry in entries:
            # Recovery never re-runs the command. Mask inline credentials before persisting (#77484).
            entry["command"] = redact_sensitive_text(entry["command"], code_file=True)
        # A worker's output-log handoff is its only path to the next interpreter.
        with _FileLock(path.with_name(path.name + ".lock")):
            utils.atomic_json_write(path, entries + pending + self._foreign_handoffs(path, known))

    def _foreign_handoffs(self, path, known) -> list[dict[str, Any]]:
        """On-disk worker handoffs this registry never tracked whose log still decides an outcome:
        the process is alive (same start time) or its recorded exit is waiting to be read."""
        from terminal_backends.process_registry_output_log import _exit_path, adoptable_log
        try:
            on_disk = json.loads(path.read_text(encoding="utf-8-sig"))
        except (OSError, ValueError):
            return []
        return [entry for entry in on_disk if isinstance(entry, dict) and entry.get("session_id") not in known
                and (log := adoptable_log(entry.get("output_log"))) and Path(log).exists()
                and (_exit_path(log).exists() or self._detached_host_fate(
                    entry.get("pid"), entry.get("host_start_time")) == "running")]

    def recover_from_checkpoint(self) -> int:
        """On gateway startup, probe PIDs from the checkpoint file; returns how many
        were recovered as detached sessions."""
        from terminal_backends.process_registry import (
            ProcessSession, _CHECKPOINT_FIELDS, _checkpoint_path,
            _CHECKPOINT_DEFAULTS, _WATCHER_ROUTE_KEYS,
        )
        from terminal_backends.process_registry_output_log import adoptable_log

        # This host adopts what a crashed predecessor left running, so the jobs it starts must
        # survive its own crash for the next one: they stay out of the owner-death supervisor.
        self._jobs_outlive_host = True
        checkpoint_path = _checkpoint_path()
        if not checkpoint_path.exists():
            return 0
        try:
            entries = json.loads(checkpoint_path.read_text(encoding="utf-8-sig"))
        except Exception:
            return 0
        recovered = 0
        unresolved_scope_entries: list[dict[str, Any]] = []
        for entry in entries:
            pid, pid_scope = entry.get("pid"), entry.get("pid_scope", "host")
            if not pid:
                continue
            # Older gateways could duplicate the same job across several profiles.
            with self._lock:
                already_tracked = entry.get("session_id") in self._running
            if already_tracked:
                continue
            if pid_scope != "host":  # in-sandbox PIDs mean nothing once the env handle is gone
                logger.info(
                    "Skipping recovery for non-host process: %s (pid=%s, scope=%s)",
                    entry.get("command", "unknown")[:60], pid, pid_scope)
                continue
            # Alive and still ours: re-attach. A start-time probe that cannot
            # be read is not proof the PID was reused — dropping it would leave
            # a live child unsupervised, and marking it exited would invent a
            # completion. A positive mismatch means the number was recycled:
            # do not adopt it and do not signal it.
            fate = self._detached_host_fate(pid, entry.get("host_start_time"))
            # A worker spawn's output log and recorded exit outlive both the spawner and the PID,
            # so its reader decides the outcome (a recycled PID is never signalled: fate != running).
            log = adoptable_log(entry.get("output_log"))
            if log:
                fate = "running"
            if fate == "reused":
                logger.info(
                    "Not recovering session %s: pid %d is alive but its "
                    "start time no longer matches — PID was recycled onto "
                    "an unrelated process; refusing to adopt or signal it.",
                    entry.get("session_id", "?"), pid)
                continue
            if fate != "running":
                systemd_unit = entry.get("systemd_unit", "")
                if systemd_unit and not _stop_systemd_unit(systemd_unit):
                    logger.warning(
                        "Could not reap persisted scope %s for dead wrapper pid %s; "
                        "retaining checkpoint entry for the next startup",
                        systemd_unit, pid)
                    unresolved_scope_entries.append(entry)
                continue
            fields = {f: entry.get(f, _CHECKPOINT_DEFAULTS[f]) for f in _CHECKPOINT_FIELDS}
            fields.update(
                command=entry.get("command", "unknown"),
                owner_task_id=entry.get("owner_task_id", "") or entry.get("task_id", ""),
                started_at=entry.get("started_at", time.time()), sandbox_key=entry.get("sandbox_key", ""))
            # detached: no Popen handle, but can report status + kill; a worker spawn's output log
            # (and recorded exit) outlives its spawner, so tail it from the start.
            fields["output_log"] = log
            session = ProcessSession(id=entry["session_id"], detached=True, _checkpoint=checkpoint_path, **fields)
            if session.output_log:
                self._track_started(session, self._log_reader_loop, f"proc-log-reader-{session.id}")
            else:
                with self._lock:
                    self._running[session.id] = session
            recovered += 1
            logger.info("Recovered detached process: %s (pid=%d)", session.command[:60], pid)
            # Re-enqueue watcher so gateway can resume notifications
            if session.watcher_interval > 0:
                self.pending_watchers.append({
                    "session_id": session.id,
                    "check_interval": session.watcher_interval,
                    "session_key": session.session_key,
                    **{key: getattr(session, f"watcher_{key}") for key in _WATCHER_ROUTE_KEYS},
                    "notify_on_complete": session.notify_on_complete,
                    "parent_session_id": session.parent_session_id,
                })
        self._write_checkpoint(extra_entries=unresolved_scope_entries)
        return recovered
