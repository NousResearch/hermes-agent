"""Periodic orphan-process and ended-session process-group reaper for gateway housekeeping.

Runs inside the 60-second gateway housekeeping loop (``gateway/run.py``) with two passes:
  1. **Tracked process pass**: non-persistent processes in ``process_registry`` whose owning
     session has disappeared from the runner's live session authorities/maps for at least
     ``ended_session_grace_seconds`` have their process group terminated.
  2. **Untracked worktree orphan pass**: current-OS-user processes reparented to init/launchd
     (``ppid <= 1`` or confirmed-dead parent) whose ``cwd`` is inside a Hermes git worktree
     with no active session and age >= ``orphan_grace_seconds`` (default 600s) are terminated.

Safety invariants:
  * Fail-closed on unknown session state: if the runner does not expose a live session map
    or authority, tracked processes are NEVER reaped.
  * Exact incarnation (``pid``, ``create_time``) is re-verified immediately before ``SIGTERM``
    and again immediately before ``SIGKILL`` (prevents PID-recycling mis-kills).
  * Process-group kill (``os.killpg``) is ONLY used when the orphan is the group leader
    (``pgid == pid``) AND every live member of ``pgid`` belongs to our UID and is non-protected.
  * Hard protection allowlist: gateway, profile gateways, dashboard/serve, mobile-push, live
    host-rendezvous owners, ``persist_on_release`` jobs, and our own ancestor chain / PGID.
"""

from __future__ import annotations

import contextlib
import logging
import os
import signal
import sys
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

from hermes_constants import get_hermes_home

logger = logging.getLogger(__name__)

DEFAULT_ORPHAN_GRACE_SECONDS = 600.0
DEFAULT_TERM_GRACE_SECONDS = 5.0
DEFAULT_ENDED_SESSION_GRACE_SECONDS = 30.0
_CREATE_TIME_TOLERANCE_S = 0.25

# Tracks when each tracked process's owning session was first observed absent from live sessions.
_SESSION_ABSENT_SINCE: dict[str, float] = {}


@dataclass(frozen=True)
class ReapedProcess:
    """Audit record for one reaped process/process-group."""

    pid: int
    pgid: Optional[int]
    reason: str
    cwd: str
    age_seconds: float
    escalated_sigkill: bool
    session_key: str = ""


@dataclass
class ReapReport:
    """Summary returned by :func:`reap_orphaned_processes`."""

    tracked_reaped: list[ReapedProcess] = field(default_factory=list)
    untracked_reaped: list[ReapedProcess] = field(default_factory=list)
    skipped_protected: int = 0
    failed_or_survived: int = 0

    @property
    def total_reaped(self) -> int:
        return len(self.tracked_reaped) + len(self.untracked_reaped)


def reset_session_absence_tracker() -> None:
    """Clear tracked session-absence timestamps (used in tests)."""
    _SESSION_ABSENT_SINCE.clear()


def detect_worktree_root(cwd: str, *, hermes_home: Optional[Path] = None) -> str:
    """Return the enclosing Hermes worktree root for *cwd*, or ``""`` when not inside one.

    Recognizes:
      * ``<hermes_home>/worktrees/<name>`` (and any subdirectory inside it).
      * ``<repo>/.worktrees/<name>`` (Hermes's native repo worktree layout) with a ``.git`` marker.
      * ``wt-hermes-*`` or ``hermes-agent-*`` directories carrying a ``.git`` worktree marker.
    """
    if not cwd:
        return ""
    try:
        resolved = Path(cwd).resolve()
    except OSError:
        return ""

    home = (hermes_home or get_hermes_home()).resolve()
    worktrees_dir = home / "worktrees"
    try:
        rel = resolved.relative_to(worktrees_dir)
        if rel.parts:
            return str(worktrees_dir / rel.parts[0])
    except ValueError:
        pass

    for candidate in (resolved, *resolved.parents):
        parent = candidate.parent
        name = candidate.name
        has_git_marker = (candidate / ".git").exists()
        if parent.name == ".worktrees" and has_git_marker:
            return str(candidate)
        if name.startswith("wt-hermes-") and has_git_marker:
            return str(candidate)
        if name.startswith("hermes-agent-") and (candidate / ".git").is_file():
            return str(candidate)
    return ""


def _ancestor_pids(pid: int) -> set[int]:
    """PIDs from *pid* up to PID 1, so we never kill our own supervision chain."""
    ancestors: set[int] = {pid}
    try:
        import psutil
    except ImportError:
        return ancestors
    cur = pid
    for _ in range(32):
        try:
            parent_pid = psutil.Process(cur).ppid()
        except (psutil.Error, OSError):
            break
        if parent_pid <= 1 or parent_pid in ancestors:
            break
        ancestors.add(parent_pid)
        cur = parent_pid
    return ancestors


def _host_rendezvous_pids() -> set[int]:
    """Live PIDs published in host rendezvous records (gateway, serve, desktop-serve)."""
    pids: set[int] = set()
    try:
        from gateway import host_rendezvous as hr
    except ImportError:
        return pids
    for role in (hr.ROLE_GATEWAY, hr.ROLE_SERVE, hr.ROLE_DESKTOP_SERVE):
        with contextlib.suppress(OSError, ValueError, TypeError):
            rec = hr.read_record(role)
            if rec is not None and rec.pid > 0:
                pids.add(rec.pid)
    return pids


def _is_protected_cmdline(cmdline: Iterable[str]) -> bool:
    """True for Hermes core/infrastructure processes that must NEVER be reaped."""
    if not cmdline:
        return False
    args = [str(a) for a in cmdline if a]
    if not args:
        return False
    joined = " ".join(args)
    try:
        from gateway.status import looks_like_gateway_command_line

        if looks_like_gateway_command_line(joined):
            return True
    except (ImportError, OSError, ValueError):
        logger.debug("looks_like_gateway_command_line unavailable during orphan check", exc_info=True)
    try:
        from hermes_cli.update_cmd import _hermes_holder_subcommand

        sub = _hermes_holder_subcommand(joined)
        if sub in ("gateway", "dashboard", "serve", "update"):
            return True
    except (ImportError, OSError, ValueError):
        logger.debug("_hermes_holder_subcommand unavailable during orphan check", exc_info=True)
    for token in args:
        norm = token.replace("\\", "/")
        if norm.endswith("/hermes-mobile/dashboard/service.py") or norm.endswith("ai.hermes.mobile-push"):
            return True
    return False


def is_protected_process(
    pid: int,
    cmdline: list[str] | tuple[str, ...],
    *,
    protected_pids: set[int],
    protected_pgids: set[int],
    pgid: Optional[int] = None,
) -> bool:
    """True when *pid* is tabu (gateway, dashboard, mobile-push, profile gateway, ancestor)."""
    if pid <= 1 or pid in protected_pids:
        return True
    if pgid is not None and pgid in protected_pgids:
        return True
    return _is_protected_cmdline(cmdline)


def _safe_pgid(pid: int) -> Optional[int]:
    if sys.platform == "win32":
        return None
    try:
        return os.getpgid(pid)  # windows-footgun: ok — guarded above
    except OSError:
        return None


def _parent_is_confirmed_dead_or_init(ppid: int) -> bool:
    """True ONLY if *ppid* is <= 1 (init/launchd) or definitively absent from the process table.

    Fail-closed: if parent status cannot be read (e.g. AccessDenied), returns False.
    """
    if ppid <= 1:
        return True
    try:
        import psutil
    except ImportError:
        return False
    try:
        if not psutil.pid_exists(ppid):
            return True
        proc = psutil.Process(ppid)
        return proc.status() == psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return True
    except (psutil.AccessDenied, psutil.Error, OSError):
        return False


def _incarnation_matches(pid: int, expected_create_time: Optional[float]) -> bool:
    """Verify *pid* is still alive, non-zombie, owned by our UID, and matches *expected_create_time*."""
    try:
        import psutil
    except ImportError:
        return False
    try:
        proc = psutil.Process(pid)
        if not proc.is_running() or proc.status() == psutil.STATUS_ZOMBIE:
            return False
        if sys.platform != "win32":
            if proc.uids().real != os.getuid():  # windows-footgun: ok — guarded above
                return False
        if expected_create_time is not None:
            actual = float(proc.create_time())
            if abs(actual - float(expected_create_time)) > _CREATE_TIME_TOLERANCE_S:
                return False
        return True
    except (psutil.Error, OSError, ValueError):
        return False


def _pgid_safe_to_signal(
    pgid: int,
    leader_pid: int,
    *,
    protected_pids: set[int],
    protected_pgids: set[int],
) -> bool:
    """True only when *pgid* is led by *leader_pid* and contains zero protected/foreign processes."""
    if sys.platform == "win32" or pgid <= 1 or pgid != leader_pid or pgid in protected_pgids:
        return False
    try:
        import psutil
    except ImportError:
        return False
    my_uid = os.getuid()  # windows-footgun: ok — guarded above
    for proc in psutil.process_iter(["pid", "uids", "cmdline", "status"]):
        try:
            p = int(proc.info.get("pid") or 0)
            if p <= 1 or proc.info.get("status") == psutil.STATUS_ZOMBIE:
                continue
            if _safe_pgid(p) != pgid:
                continue
            uids = proc.info.get("uids")
            if uids is None or getattr(uids, "real", -1) != my_uid:
                return False
            if is_protected_process(
                p, proc.info.get("cmdline") or [], protected_pids=protected_pids, protected_pgids=protected_pgids
            ):
                return False
        except (psutil.NoSuchProcess, OSError):
            continue
        except psutil.AccessDenied:
            if _safe_pgid(int(proc.pid)) == pgid:
                return False
    return True


def _terminate_verified_orphan(
    pid: int,
    pgid: Optional[int],
    expected_create_time: Optional[float],
    *,
    protected_pids: set[int],
    protected_pgids: set[int],
    term_grace_seconds: float = DEFAULT_TERM_GRACE_SECONDS,
) -> tuple[str, bool]:
    """Terminate verified orphan with re-checks before TERM and before KILL.

    Returns ``(outcome, escalated_sigkill)`` where ``outcome`` is one of:
    ``"terminated"``, ``"skipped"``, ``"failed"``, or ``"survived"``.
    """
    if not _incarnation_matches(pid, expected_create_time):
        return "skipped", False

    use_pgid = (
        pgid is not None
        and _pgid_safe_to_signal(pgid, pid, protected_pids=protected_pids, protected_pgids=protected_pgids)
    )
    try:
        if use_pgid and pgid is not None:
            os.killpg(pgid, signal.SIGTERM)  # windows-footgun: ok — _pgid_safe_to_signal guards win32
        else:
            os.kill(pid, signal.SIGTERM)
    except ProcessLookupError:
        return "terminated", False
    except OSError:
        return "failed", False

    deadline = time.monotonic() + max(0.0, term_grace_seconds)
    while time.monotonic() < deadline:
        if not _incarnation_matches(pid, expected_create_time):
            return "terminated", False
        time.sleep(0.05)

    if not _incarnation_matches(pid, expected_create_time):
        return "terminated", False

    if sys.platform != "win32":
        use_pgid_kill = (
            pgid is not None
            and _pgid_safe_to_signal(pgid, pid, protected_pids=protected_pids, protected_pgids=protected_pgids)
        )
        try:
            if use_pgid_kill and pgid is not None:
                os.killpg(pgid, signal.SIGKILL)  # windows-footgun: ok — guarded above
            else:
                os.kill(pid, signal.SIGKILL)  # windows-footgun: ok — guarded above
        except ProcessLookupError:
            return "terminated", True
        except OSError:
            return "failed", True

        kill_deadline = time.monotonic() + 2.0
        while time.monotonic() < kill_deadline:
            if not _incarnation_matches(pid, expected_create_time):
                return "terminated", True
            time.sleep(0.05)

    return ("terminated", True) if not _incarnation_matches(pid, expected_create_time) else ("survived", True)


def _collect_authority_sessions(authority: Any, active_keys: set[str], active_worktrees: set[str]) -> bool:
    """Collect active keys/worktrees from one session authority. Returns True if authority was readable."""
    if authority is None:
        return False
    sessions = getattr(authority, "sessions", None)
    if not isinstance(sessions, Mapping):
        sessions = getattr(authority, "_sessions", None)
    if not isinstance(sessions, Mapping):
        return False
    for sid, live in list(sessions.items()):
        has_subs = bool(getattr(live, "subscribers", None))
        is_running = bool(getattr(live, "running", False) or getattr(live, "active", False))
        if has_subs or is_running:
            active_keys.add(str(sid))
            route = getattr(live, "route", None)
            if route:
                active_keys.add(str(route))
            for attr in ("cwd", "workspace", "worktree", "working_dir"):
                val = getattr(live, attr, None)
                if val:
                    wt = detect_worktree_root(str(val))
                    if wt:
                        active_worktrees.add(wt)
    return True


def _active_session_identifiers(runner: Any) -> tuple[set[str], set[str], bool]:
    """Return ``(active_session_keys, active_worktrees, source_available)`` owned by *runner*."""
    active_keys: set[str] = set()
    active_worktrees: set[str] = set()
    if runner is None:
        return active_keys, active_worktrees, False

    source_available = False
    running_agents = getattr(runner, "_running_agents", None)
    if isinstance(running_agents, Mapping):
        source_available = True
        active_keys.update(str(k) for k in list(running_agents.keys()) if k)

    session_agents = getattr(runner, "_session_agents", None)
    if isinstance(session_agents, Mapping):
        source_available = True
        active_keys.update(str(k) for k in list(session_agents.keys()) if k)

    authorities = getattr(runner, "session_authorities", None)
    if isinstance(authorities, Mapping):
        for auth in list(authorities.values()):
            if _collect_authority_sessions(auth, active_keys, active_worktrees):
                source_available = True

    single_auth = getattr(runner, "_session_authority", None)
    if _collect_authority_sessions(single_auth, active_keys, active_worktrees):
        source_available = True

    return active_keys, active_worktrees, source_available


def _reap_tracked_ended_sessions(
    runner: Any,
    *,
    registry: Any,
    active_keys: set[str],
    source_available: bool,
    now: float,
    ended_grace_seconds: float,
    report: ReapReport,
) -> set[int]:
    """Reap tracked non-persistent processes whose owning session ended. Returns live persistent PIDs."""
    protected_from_registry: set[int] = set()
    with registry._lock:
        running_snapshot = list(registry._running.values())

    live_ids = {s.id for s in running_snapshot}
    for stale_id in list(_SESSION_ABSENT_SINCE):
        if stale_id not in live_ids:
            _SESSION_ABSENT_SINCE.pop(stale_id, None)

    for session in running_snapshot:
        if session.exited:
            _SESSION_ABSENT_SINCE.pop(session.id, None)
            continue
        if session.persist_on_release:
            _SESSION_ABSENT_SINCE.pop(session.id, None)
            if session.pid:
                protected_from_registry.add(session.pid)
            continue
        if runner is None or not source_available:
            continue
        owner_keys = {k for k in (session.session_key, session.owner_task_id, session.task_id) if k}
        if not owner_keys:
            continue
        if owner_keys & active_keys:
            _SESSION_ABSENT_SINCE.pop(session.id, None)
            continue

        absent_since = _SESSION_ABSENT_SINCE.setdefault(session.id, now)
        absent_duration = max(0.0, now - absent_since)
        if absent_duration < ended_grace_seconds:
            continue

        age_s = max(0.0, now - float(session.started_at or now))
        pgid = getattr(session, "pgid", None) or (_safe_pgid(session.pid) if session.pid else None)
        res = registry.kill_process(session.id, source="gateway_orphan_reaper", consume_output=True)
        if res.get("status") in {"killed", "already_exited"}:
            _SESSION_ABSENT_SINCE.pop(session.id, None)
            entry = ReapedProcess(
                pid=int(session.pid or 0),
                pgid=pgid,
                reason="ended_session_child",
                cwd=str(session.cwd or ""),
                age_seconds=age_s,
                escalated_sigkill=False,
                session_key=str(session.session_key or session.owner_task_id or ""),
            )
            report.tracked_reaped.append(entry)
            logger.warning(
                "Orphan reaper: terminated tracked process pid=%s pgid=%s session=%s cwd=%s age=%.0fs",
                entry.pid, entry.pgid, entry.session_key, entry.cwd, entry.age_seconds,
            )
        else:
            report.failed_or_survived += 1
    return protected_from_registry


def _reap_untracked_worktree_orphans(
    *,
    active_worktrees: set[str],
    protected_pids: set[int],
    protected_pgids: set[int],
    now: float,
    orphan_grace_seconds: float,
    term_grace_seconds: float,
    hermes_home: Optional[Path],
    report: ReapReport,
    process_iter_fn: Optional[Any] = None,
) -> None:
    """Scan current-user processes for PPID=1 (or dead parent) worktree orphans past grace."""
    if sys.platform == "win32":
        return
    try:
        import psutil
    except ImportError:
        return

    my_uid = os.getuid()  # windows-footgun: ok — guarded above
    iterator = (
        process_iter_fn()
        if process_iter_fn is not None
        else psutil.process_iter(["pid", "ppid", "uids", "create_time", "cwd", "cmdline", "status"])
    )

    candidates: list[tuple[int, Optional[int], Optional[float], str, float]] = []
    pgids_with_protected = set(protected_pgids)

    for proc in iterator:
        try:
            info = proc.info if hasattr(proc, "info") else proc
            pid = int(info.get("pid") or 0)
            if pid <= 1:
                continue
            uids = info.get("uids")
            if uids is not None and getattr(uids, "real", my_uid) != my_uid:
                continue
            if info.get("status") == psutil.STATUS_ZOMBIE:
                continue
            cmdline = info.get("cmdline") or []
            pgid = info.get("pgid") if "pgid" in info else _safe_pgid(pid)
            if is_protected_process(
                pid, cmdline, protected_pids=protected_pids, protected_pgids=protected_pgids, pgid=pgid
            ):
                report.skipped_protected += 1
                if pgid is not None and pgid > 1:
                    pgids_with_protected.add(pgid)
                continue

            ppid = int(info.get("ppid") or 0)
            if not _parent_is_confirmed_dead_or_init(ppid):
                continue

            cwd = str(info.get("cwd") or "")
            worktree = detect_worktree_root(cwd, hermes_home=hermes_home)
            if not worktree or worktree in active_worktrees:
                continue

            raw_ct = info.get("create_time")
            if not isinstance(raw_ct, (int, float)):
                continue
            create_time = float(raw_ct)
            age_s = max(0.0, now - create_time)
            if age_s < orphan_grace_seconds:
                continue
            verify_ct = None if process_iter_fn is not None else create_time
            candidates.append((pid, pgid, verify_ct, cwd, age_s))
        except (psutil.NoSuchProcess, psutil.AccessDenied, OSError, ValueError):
            continue

    reaped_pgids: set[int] = set()
    for pid, pgid, verify_ct, cwd, age_s in candidates:
        if pgid is not None and pgid in reaped_pgids:
            continue
        outcome, escalated = _terminate_verified_orphan(
            pid,
            pgid,
            verify_ct,
            protected_pids=protected_pids,
            protected_pgids=pgids_with_protected,
            term_grace_seconds=term_grace_seconds,
        )
        if outcome == "terminated":
            if pgid is not None and pgid == pid and pgid not in pgids_with_protected:
                reaped_pgids.add(pgid)
            entry = ReapedProcess(
                pid=pid,
                pgid=pgid,
                reason="orphaned_worktree_process",
                cwd=cwd,
                age_seconds=age_s,
                escalated_sigkill=escalated,
            )
            report.untracked_reaped.append(entry)
            logger.warning(
                "Orphan reaper: terminated untracked worktree orphan pid=%d pgid=%s cwd=%s age=%.0fs sigkill=%s",
                pid, pgid, cwd, age_s, escalated,
            )
        elif outcome in {"failed", "survived"}:
            report.failed_or_survived += 1
            logger.warning(
                "Orphan reaper: could not terminate untracked worktree orphan pid=%d (outcome=%s)",
                pid, outcome,
            )


def reap_orphaned_processes(
    runner: Any = None,
    *,
    orphan_grace_seconds: float = DEFAULT_ORPHAN_GRACE_SECONDS,
    ended_session_grace_seconds: float = DEFAULT_ENDED_SESSION_GRACE_SECONDS,
    term_grace_seconds: float = DEFAULT_TERM_GRACE_SECONDS,
    registry: Any = None,
    hermes_home: Optional[Path] = None,
    process_iter_fn: Optional[Any] = None,
    now: Optional[float] = None,
) -> ReapReport:
    """Run one gateway housekeeping orphan-reap pass (tracked ended sessions + untracked worktree orphans)."""
    report = ReapReport()
    ts = time.time() if now is None else now
    active_keys, active_worktrees, source_available = _active_session_identifiers(runner)

    if registry is None:
        from terminal_backends.process_registry import process_registry as default_registry

        registry = default_registry

    persistent_pids = _reap_tracked_ended_sessions(
        runner,
        registry=registry,
        active_keys=active_keys,
        source_available=source_available,
        now=ts,
        ended_grace_seconds=ended_session_grace_seconds,
        report=report,
    )

    with registry._lock:
        for session in registry._running.values():
            if not session.exited:
                wt = getattr(session, "worktree", "") or detect_worktree_root(
                    str(session.cwd or ""), hermes_home=hermes_home
                )
                if wt:
                    active_worktrees.add(wt)
                if session.pid:
                    persistent_pids.add(session.pid)

    my_pid = os.getpid()
    protected_pids = _ancestor_pids(my_pid) | _host_rendezvous_pids() | persistent_pids
    protected_pgids: set[int] = set()
    if sys.platform != "win32":
        with contextlib.suppress(OSError):
            protected_pgids.add(os.getpgrp())  # windows-footgun: ok — guarded above
        for p in protected_pids:
            pg = _safe_pgid(p)
            if pg is not None and pg > 1:
                protected_pgids.add(pg)

    _reap_untracked_worktree_orphans(
        active_worktrees=active_worktrees,
        protected_pids=protected_pids,
        protected_pgids=protected_pgids,
        now=ts,
        orphan_grace_seconds=orphan_grace_seconds,
        term_grace_seconds=term_grace_seconds,
        hermes_home=hermes_home,
        report=report,
        process_iter_fn=process_iter_fn,
    )
    return report
