"""Dispatcher: crash/stale/orphan detection, failure accounting and the respawn circuit breaker, memory-aware concurrency caps, the one-shot ``dispatch_once`` pass, worker spawning (``_default_spawn``), worker-log rotation and the long-lived ``run_daemon`` loop.

Split out of ``hermes_cli.kanban_db``; origin-resident helpers are reached
late-bound via ``_kb`` (import-cycle breaking) so monkeypatching
``kanban_db.<name>`` keeps working.
"""

from __future__ import annotations

import contextlib
import os
import re
import signal
import sqlite3
import subprocess
import sys
import time
from dataclasses import dataclass
from dataclasses import field
from pathlib import Path
from typing import Any
from typing import Callable
from typing import Iterable
from typing import Mapping
from typing import Optional
from typing import TYPE_CHECKING

from agent.deadline import poll_until
from hermes_cli import kanban_card_runtime as _kcr
from hermes_cli import kanban_checkpoint as _kcp
from hermes_cli.kanban_card_preflight import parse_contract
from hermes_cli.kanban_card_preflight import preflight_check as _preflight_check
from hermes_cli.kanban_profile_availability import (
    PROFILE_UNAVAILABLE_EVENT as _PROFILE_UNAVAILABLE_EVENT,
)
from hermes_cli.kanban_profile_availability import (
    availability_resolver as _availability_resolver,
)
from hermes_cli.kanban_profile_availability import hold_payload as _hold_payload
from hermes_cli.quiet_single_query import KANBAN_WORKER_EXIT_TRAILER
from hermes_cli._startup_fast import project_root_str
from hermes_cli.kanban_worker_log import open_task_worker_log as _open_worker_log

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Task


# After this many consecutive non-success attempts on a task/profile the
# dispatcher parks the task in ``blocked`` with a reason — prevents retry storms.
DEFAULT_FAILURE_LIMIT = 2

# Keep a little wall-clock budget for the worker to observe a terminal timeout
# and make a terminal board call (kanban_block/kanban_complete/kanban_request_review)
# before max_runtime_seconds kills it.
KANBAN_TERMINAL_TIMEOUT_GRACE_SECONDS = 30

# A healthy worker is still alive for a while after kanban_complete /
# kanban_request_review returns (final assistant turn, session persistence), so
# a run's retained worker is only reaped once ended_at is at least this old
# (two default dispatch ticks).
TERMINAL_WORKER_REAP_GRACE_SECONDS = 120

# Cooldown after a rate-limited (quota-wall) requeue before re-spawning. Without
# it the task would re-spawn on the very next tick and bounce off the same quota
# wall, burning a worker slot every tick for hours. Overridable via
# ``HERMES_KANBAN_RATE_LIMIT_COOLDOWN_SECONDS``.
DEFAULT_RATE_LIMIT_COOLDOWN_SECONDS = 300  # 5 minutes


@dataclass
class DispatchResult:
    """Outcome of a single ``dispatch`` pass.

    ``kanban.default_assignee`` applied this tick before spawning (#27145). Surfaces the auto-assignment to
    telemetry / CLI / dashboard so the operator can see when the dispatcher is acting on the fallback rule
    ``kanban.max_in_progress_per_profile`` (#21582). Each entry is ``(task_id, assignee,
    current_running_count)``. NOT an operator-actionable failure — the task will be picked up on a
    subsequent tick when the assignee has capacity. Separate bucket so telemetry / dashboards can show "this
    profile is busy" vs
    the board's dispatch lock (issue #35240). A losing dispatcher does no DB writes this tick — the lock
    holder is making progress on the same board. This is the steady-state signal that a single-writer guard
    is
    """

    reclaimed: int = 0
    promoted: int = 0
    reconciled_orphans: list[str] = field(default_factory=list)
    """``running`` cards requeued by :func:`reconcile_orphaned_running` (broken
    claim bookkeeping, dead/gone worker)."""
    reaped_terminal_workers: list[str] = field(default_factory=list)
    """Task ids whose worker outlived its closed run and was terminated by
    :func:`reap_terminal_workers`."""
    spawned: list[tuple[str, str, str]] = field(default_factory=list)
    """``(task_id, assignee, workspace_path)`` triples."""
    skipped_unassigned: list[str] = field(default_factory=list)
    """Ready task ids with no assignee at all — operator-actionable (usually a
    misfiled task waiting for routing)."""
    auto_assigned_default: list[str] = field(default_factory=list)
    """Unassigned task ids that had ``kanban.default_assignee`` applied this
    tick before spawning, so telemetry/CLI/dashboard can show the dispatcher
    acting on the fallback rule rather than explicit assignments."""
    skipped_nonspawnable: list[str] = field(default_factory=list)
    """Ready task ids whose assignee resolves to no live profile here (or is not
    in ``kanban.dispatch_profiles``), so the dispatcher must not spawn it.

    Kept under the historical name for telemetry/JSON stability; the board
    event is ``unknown_assignee`` (:func:`_skip_unknown_assignee`), which is
    what ``show``/``tail`` and ``hermes kanban doctor`` surface. A missing
    profile is a capability wall, not a decision for Ro — never
    ``needs_input`` — except when the assignee is a live profile this home is
    not allowed to claim, which is an operator config decision
    (:func:`unknown_assignee_classification`)."""
    # Non-profile assignees (control-plane lanes that pull via ``claim_task``)
    # would fail ``hermes -p <assignee>`` at startup and loop ready→crash→ready
    # forever. Bucketed apart from skipped_unassigned: the operator cannot fix
    # it by assigning a profile, and health telemetry suppresses "stuck" for it.
    skipped_per_profile_capped: list[tuple[str, str, int]] = field(default_factory=list)
    """``(task_id, assignee, current_running_count)`` deferred because the
    assignee is at ``kanban.max_in_progress_per_profile``. The count is
    HOST-wide (S1): this board's running workers plus every other board's,
    recounted per assignee by
    :func:`_host_running_for_profile` inside the profile's reservation lock.
    Picked up on a later tick; separate bucket so dashboards show "profile
    busy" vs "stuck"."""
    skipped_cap_lock: list[str] = field(default_factory=list)
    """Ready/review task ids deferred because another process held the
    profile's reservation lock past the deadline. Transient — NOT
    operator-actionable: the lock is only held across one recount + claim, so
    the row is claimed on the next tick. Deferring is the safe alternative to
    spawning on a stale host-wide count (which is how the cap was overshot)."""
    crashed: list[str] = field(default_factory=list)
    """Task ids reclaimed because their worker PID disappeared."""
    auto_blocked: list[str] = field(default_factory=list)
    """Task ids auto-blocked by the spawn-failure circuit breaker."""
    timed_out: list[str] = field(default_factory=list)
    """Task ids whose workers exceeded ``max_runtime_seconds``."""
    stale: list[str] = field(default_factory=list)
    """Task ids reclaimed for no heartbeat within ``dispatch_stale_timeout_seconds``."""
    respawn_guarded: list[tuple[str, str]] = field(default_factory=list)
    """``(task_id, reason)`` skipped by the respawn guard: ``"blocker_auth"``
    (quota/auth error — also auto-blocked), ``"recent_success"`` (completed run
    within guard window), ``"active_pr"`` (GitHub PR URL in a recent comment)."""
    rate_limited: list[str] = field(default_factory=list)
    """Task ids whose workers bailed on a provider rate-limit / quota wall
    (EX_TEMPFAIL sentinel exit) and were released to ``ready`` WITHOUT counting
    a failure — a long quota window must never trip the circuit breaker."""
    preflight_blocked: list[tuple[str, str]] = field(default_factory=list)
    """``(task_id, refusal_code)`` refused by the K-A1 card-contract preflight
    BEFORE the claim/spawn: a declared dir workspace that does not exist
    (``workspace_missing``), or a ``Preflight: code`` card with no test command
    (``no_test_command``). The card keeps its lane (nothing claimed, no worker
    spawned) and a structured ``preflight_refused`` task event carries the
    reason; fixing the card (path / test command) makes the next tick spawn
    it. Operator-actionable, so it is its own bucket in
    :func:`describe_suppression`."""
    runtime_blocked: list[tuple[str, str]] = field(default_factory=list)
    """``(task_id, file)`` refused by the K-O2 importability smoke BEFORE the
    claim: the Python the card would work on does not compile, so no worker,
    no claim and no run were created and the retry budget is untouched. The
    structured ``runtime_not_importable`` event carries the file and the first
    error; fixing the tree makes the next tick spawn it normally.
    Separate bucket so dashboards show a broken checkout vs a busy profile."""
    availability_deferred: list[tuple[str, str, int, str]] = field(default_factory=list)
    """``(task_id, assignee, unavailable_until_epoch, reason)`` held because the
    assignee declared a ``kanban.availability`` cooldown (K-A4): unavailable
    until an instant, with a short reason. No claim, no spawn, no worker, no
    failure counted — the card keeps its lane and a deduplicated
    ``profile_unavailable`` task event carries the reason; a tick after the
    instant spawns it normally. Separate bucket so dashboards can show "profile
    cooling down" vs "stuck"; never counted as a failure."""
    writer_deferred: list[tuple[str, str, str]] = field(default_factory=list)
    """``(task_id, repo_root, blocking_task_id)`` held because another code
    card of the same shared Git repo is ``running`` (K-O1, one writer per
    repo): no claim, no spawn, no failure counted — the card keeps its lane
    and a deduplicated ``writer_busy`` task event names the blocker; a tick
    after the running writer finishes spawns it. Review/read-only lanes are
    never gated, and different repos lock different keys, so they spawn in
    parallel. Separate bucket so dashboards show "repo busy" vs "stuck"."""
    skipped_writer_lock: list[str] = field(default_factory=list)
    """Ready code cards deferred because another process held the repo's
    writer reservation lock past the deadline. Transient — NOT
    operator-actionable: the lock spans one recount + claim, so the row is
    claimed on the next tick. Same contract as ``skipped_cap_lock``."""
    skipped_locked: bool = False
    """True when another process held the board's dispatch lock: this tick did
    no DB writes; the lock holder is making progress on the same board."""
    memory_pressure: Optional[str] = None
    """Memory pressure that restricted this tick: ``"critical"`` (no new
    workers), ``"elevated"`` (at most one), ``None`` (no restriction).
    Reclaim/promotion bookkeeping still ran; deferred tasks stay queued."""


def describe_suppression(results: Iterable[Optional[DispatchResult]]) -> str:
    """One line naming why the tick(s) held ready work back, or ``""``.

    ``active_pr=1, recent_success=2, rate_limited=1, skipped_locked=1,
    per_profile_capped=1, cap_lock=1, writer_busy=1,
    preflight_workspace_missing=1, memory_pressure=critical`` — the
    respawn-guard reasons counted per task plus the tick-level holds. Feeds the
    "dispatcher stuck" warnings of the CLI daemon and the embedded gateway
    dispatcher, which otherwise report a bare zero-spawn count while
    ``hermes kanban tail`` is the only place the guard reason is written
    (#111910).
    """
    counts: dict[str, int] = {}
    pressure: Optional[str] = None
    for res in results:
        if res is None:
            continue
        for _task_id, reason in res.respawn_guarded:
            counts[reason] = counts.get(reason, 0) + 1
        if res.rate_limited:
            counts["rate_limited"] = counts.get("rate_limited", 0) + len(res.rate_limited)
        for _task_id, code in res.preflight_blocked:
            counts[f"preflight_{code}"] = counts.get(f"preflight_{code}", 0) + 1
        for _task_id, _file in res.runtime_blocked:
            counts["runtime_not_importable"] = counts.get("runtime_not_importable", 0) + 1
        if res.skipped_locked:
            counts["skipped_locked"] = counts.get("skipped_locked", 0) + 1
        if res.memory_pressure:
            pressure = res.memory_pressure
        for _tid, _assignee, _count in res.skipped_per_profile_capped:
            counts["per_profile_capped"] = counts.get("per_profile_capped", 0) + 1
        if res.skipped_cap_lock:
            counts["cap_lock"] = counts.get("cap_lock", 0) + len(res.skipped_cap_lock)
        if res.writer_deferred:
            counts["writer_busy"] = counts.get("writer_busy", 0) + len(res.writer_deferred)
        if res.skipped_writer_lock:
            counts["writer_lock"] = counts.get("writer_lock", 0) + len(res.skipped_writer_lock)
        if res.availability_deferred:
            counts["availability_deferred"] = counts.get("availability_deferred", 0) + len(res.availability_deferred)
    parts = [f"{k}={v}" for k, v in sorted(counts.items())]
    if pressure:
        parts.append(f"memory_pressure={pressure}")
    return ", ".join(parts)


# Bounded registry of recently-reaped worker exits, filled by the reap loop in
# ``dispatch_once`` and read by ``detect_crashed_workers`` to classify a dead-pid
# task. Entry: ``pid -> (raw_wait_status, reaped_at_epoch)``; raw status kept so
# both WIFEXITED/WEXITSTATUS and WIFSIGNALED can be consulted. Trimmed by age
# plus a total size cap. Process-local by nature (``waitpid`` only reaps our own
# children): a per-tick ``hermes kanban dispatch`` process finds it empty, so
# ``_classify_dead_worker_exit`` falls back to the exit trailer the worker
# leaves in its own log (``KANBAN_WORKER_EXIT_TRAILER``).
_RECENT_WORKER_EXIT_TTL_SECONDS = 600
_RECENT_WORKER_EXITS_MAX = 4096
_recent_worker_exits: dict[int, tuple[int, float]] = {}

# Windows has no ``waitpid(-1)``: a child's exit code is only recoverable
# through a live handle, so ``_default_spawn`` parks each worker's ``Popen``
# here (Windows only) and ``reap_worker_zombies`` polls it. Entry: ``pid -> Popen``.
_live_worker_procs: dict[int, subprocess.Popen] = {}


def _wait_status_from_returncode(returncode: int) -> int:
    """Encode a ``Popen.returncode`` in the wait-status layout the registry stores."""
    return (int(returncode) & 0xFF) << 8


def _record_worker_exit(pid: int, raw_status: int) -> None:
    """Record a reaped child's exit status; duplicate pids overwrite (latest wins)."""
    if not pid or pid <= 0:
        return
    now = time.time()
    _recent_worker_exits[int(pid)] = (int(raw_status), now)
    if len(_recent_worker_exits) > _RECENT_WORKER_EXITS_MAX // 2:
        cutoff = now - _RECENT_WORKER_EXIT_TTL_SECONDS
        for _pid in [p for p, (_s, t) in _recent_worker_exits.items() if t < cutoff]:
            _recent_worker_exits.pop(_pid, None)
    if len(_recent_worker_exits) > _RECENT_WORKER_EXITS_MAX:
        # Drop oldest half.
        ordered = sorted(_recent_worker_exits.items(), key=lambda kv: kv[1][1])
        for _pid, _ in ordered[: len(ordered) // 2]:
            _recent_worker_exits.pop(_pid, None)


def _classify_worker_exit(pid: int) -> tuple[str, Optional[int]]:
    """``(kind, code)`` for a reaped worker PID: ``clean_exit`` (rc 0 while
    still ``running`` = protocol violation), ``rate_limited``
    (``KANBAN_RATE_LIMIT_EXIT_CODE``, never counts as a failure),
    ``nonzero_exit``, ``signaled`` (``code`` is the signal), ``unknown`` (pid
    not in the reap registry; ``code`` None)."""
    entry = _recent_worker_exits.get(int(pid))
    if entry is None:
        return ("unknown", None)
    raw, _ = entry
    # Bit-level POSIX wait-status decode instead of os.WIFEXITED/WEXITSTATUS/
    # WIFSIGNALED/WTERMSIG: those helpers do not exist on Windows, where the
    # registry is fed by reap_worker_zombies' Popen poll. Low 7 bits = signal
    # (0 = normal exit, 0x7F = stopped), bits 8-15 = exit code.
    raw = int(raw)
    signal_number = raw & 0x7F
    if signal_number == 0:
        return _exit_code_kind((raw >> 8) & 0xFF)
    if signal_number != 0x7F:
        return ("signaled", signal_number)
    return ("unknown", None)


def _exit_code_kind(code: int) -> tuple[str, int]:
    """``(kind, code)`` for a worker's exit code, however it was observed."""
    if code == 0:
        return ("clean_exit", 0)
    if code == _kb.KANBAN_RATE_LIMIT_EXIT_CODE:
        return ("rate_limited", code)
    if code == _kb.KANBAN_TERMINAL_PROVIDER_EXIT_CODE:
        return ("terminal_provider", code)
    return ("nonzero_exit", code)


_EXIT_TRAILER_RE = re.compile(
    r"^" + re.escape(KANBAN_WORKER_EXIT_TRAILER) + r"(\d+)\s*$", re.MULTILINE,
)


def _worker_log_exit_code(task_id: str, board: Optional[str] = None) -> Optional[int]:
    """Exit code from the trailer the worker CLI wrote to its own log; None when absent.

    The durable twin of ``_recent_worker_exits``: written by the worker itself
    (``hermes_cli.quiet_single_query.exit_single_query``), so it is there whether
    or not the process running this sweep ever reaped the worker. Last trailer
    wins — the log is append-mode across re-runs.
    """
    try:
        raw = _kb.read_worker_log(task_id, tail_bytes=4000, board=board)
    except Exception:
        return None
    matches = _EXIT_TRAILER_RE.findall(raw or "")
    return int(matches[-1]) if matches else None


def reap_worker_zombies() -> list[int]:
    """Reap exited workers without blocking; returns reaped PIDs. POSIX reaps
    every child via ``waitpid(-1)``; Windows polls the ``Popen`` handles
    parked by ``_default_spawn`` (the only way to learn a child's exit code
    there), so the rate-limit sentinel exit is classified on both hosts."""
    reaped: list[int] = []
    if _kb._IS_WINDOWS:
        for pid, proc in list(_live_worker_procs.items()):
            returncode = proc.poll()
            if returncode is None:
                continue
            _record_worker_exit(pid, _wait_status_from_returncode(returncode))
            _live_worker_procs.pop(pid, None)
            reaped.append(pid)
        return reaped
    try:
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                break
            if pid == 0:
                break
            _record_worker_exit(pid, status)
            reaped.append(pid)
    except Exception:
        pass
    return reaped


def _pid_alive(pid: Optional[int]) -> bool:
    """Return True if ``pid`` is still running on this host.

    Uses ``gateway.status._pid_exists`` (OpenProcess on Windows, ``os.kill(pid, 0)``
    on POSIX). **DO NOT** call ``os.kill(pid, 0)`` directly on Windows — there
    ``sig=0`` is ``CTRL_C_EVENT`` broadcast to the console group, potentially
    killing unrelated processes.

    Zombies (exited, not yet reaped) still pass the existence check, so a
    worker would look "alive" forever between exit and reap. Linux: peek at
    ``/proc/<pid>/status`` and treat ``State: Z`` as dead; macOS: ask ``ps``
    for the BSD ``stat`` field and treat ``Z`` as dead.
    """
    if not pid or pid <= 0:
        return False
    from gateway.status import _pid_exists
    if not _pid_exists(int(pid)):
        return False
    if sys.platform == "linux":
        try:
            with open(f"/proc/{int(pid)}/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("State:"):
                        # "State:\tZ (zombie)" → dead
                        if "Z" in line.split(":", 1)[1]:
                            return False
                        break
        except (FileNotFoundError, PermissionError, OSError):
            # proc entry gone → already reaped; treat as dead.
            pass
    elif sys.platform == "darwin":
        try:
            proc = subprocess.run(
                ["ps", "-o", "stat=", "-p", str(int(pid))],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True, encoding='utf-8', errors='replace',
                timeout=1,
                check=False,
            )
            if proc.returncode != 0:
                return False
            if "Z" in (proc.stdout or "").strip():
                return False
        except (OSError, subprocess.SubprocessError, TimeoutError):
            # If the secondary probe fails, keep the kill(0) answer.
            pass
    return True


# ``worker_started_at`` value for a spawn whose fingerprint could not be captured. Distinct from the
# NULL legacy row (pre-fingerprint spawn): such a worker is held (its claim is never released beside
# the live PID) but NEVER signalled — missing process identity is refusal, not permission (#99558).
UNVERIFIED_WORKER_FINGERPRINT = "unverified"


def _process_fingerprint(pid: int) -> Optional[str]:
    """Restart-stable identity of a live process: ``"<instantiation epoch>|<start time>"``. The start
    time alone (``/proc/<pid>/stat`` field 22 on Linux) is clock ticks since THIS boot, so a row that
    survives a reboot could match an unrelated process with the same PID and the same tick value;
    ``gateway.drain_control.current_instantiation_epoch`` (``boot_id`` + PID-1 start) changes on every
    reboot / container recreate, so the composed value never survives one. ``None`` when unreadable."""
    from gateway.drain_control import current_instantiation_epoch
    from gateway.status import get_process_start_time
    start = get_process_start_time(int(pid))
    if start is None:
        return None
    return f"{current_instantiation_epoch()}|{start}"


def _worker_alive(pid: Optional[int], started_at) -> bool:
    """True when ``pid`` is live AND is still the worker we spawned. ``started_at`` is the fingerprint
    recorded by ``_set_worker_pid``; after a reboot (or any PID recycle) an unrelated process can own
    the number, so bare existence is never enough to extend a claim or to signal. A legacy row without
    a fingerprint keeps the existence answer: killing it is the pre-fingerprint behaviour and the row is
    rewritten with a fingerprint on its next spawn. An UNVERIFIED spawn also keeps the existence answer
    (a claim is never released beside a possibly-live worker) but ``_terminate_reclaimed_worker``
    refuses to signal it."""
    if not _kb._pid_alive(pid):
        return False
    if started_at == UNVERIFIED_WORKER_FINGERPRINT:
        return True
    return not _pid_recycled(pid, started_at)


def _pid_recycled(pid: Optional[int], started_at) -> bool:
    """True when a live ``pid`` is NOT the process fingerprinted at spawn (or the fingerprint can no
    longer be read). Signalling it would hit a stranger. ``None`` fingerprint = legacy row, never
    recycled; the UNVERIFIED marker is always foreign. An integer fingerprint (rows written before the
    boot witness was added) compares the start time only."""
    if started_at is None or not pid:
        return False
    if started_at == UNVERIFIED_WORKER_FINGERPRINT:
        return True
    if isinstance(started_at, str) and "|" in started_at:
        return _process_fingerprint(int(pid)) != started_at
    from gateway.status import _start_times_agree, get_process_start_time
    current = get_process_start_time(int(pid))
    if current is None:
        return True
    try:
        return not _start_times_agree(current, started_at)
    except (TypeError, ValueError):
        return True


def _kill_fn(signal_fn) -> Optional[Callable[[int, int], None]]:
    """``signal_fn`` test hook, else ``os.kill`` when the platform has one."""
    if signal_fn is not None:
        return signal_fn
    return os.kill if hasattr(os, "kill") else None


def _poll_worker_exit(pid: int, started_at: Optional[int] = None) -> bool:
    """Poll ~5 s (10 x 0.5 s) for ``pid`` to die; True once it is gone."""
    for _ in range(10):
        if not _worker_alive(pid, started_at):
            return True
        time.sleep(0.5)
    return False


def _sigkill(kill, pid: int) -> bool:
    """Best-effort SIGKILL; True when the signal was delivered."""
    try:
        # signal.SIGKILL doesn't exist on Windows; SIGTERM maps to TerminateProcess.
        kill(int(pid), getattr(signal, "SIGKILL", signal.SIGTERM))
        return True
    except (ProcessLookupError, OSError):
        return False


def _terminate_reclaimed_worker(
    pid: Optional[int],
    claim_lock: Optional[str],
    *,
    signal_fn=None,
    started_at=None,
) -> dict[str, Any]:
    """Best-effort host-local worker termination for reclaim paths. ``started_at`` is the spawn-time
    fingerprint: when the live process no longer matches it, the PID was recycled and nothing is
    signalled — the worker is gone, which is what the reclaim wanted (``terminated`` = True). An
    UNVERIFIED spawn (fingerprint capture failed) that is still live is never signalled either, but
    it is reported as surviving (``signal_refused``) so the reclaim holds the claim instead of
    spawning a duplicate beside it."""
    info: dict[str, Any] = {
        "prev_pid": int(pid) if pid else None,
        "host_local": False,
        "termination_attempted": False,
        "terminated": False,
        "sigkill": False,
    }
    if not pid or pid <= 0 or not claim_lock:
        return info
    if not str(claim_lock).startswith(_kb._host_prefix()):
        return info
    info["host_local"] = True

    kill = _kill_fn(signal_fn)
    if kill is None:
        return info
    if started_at == UNVERIFIED_WORKER_FINGERPRINT:
        # Never signal by bare number: a dead PID is "gone" (reclaim proceeds), a live one is held.
        info["signal_refused"] = True
        info["terminated"] = not _kb._pid_alive(pid)
        return info
    if _kb._pid_alive(pid) and _pid_recycled(pid, started_at):
        info["terminated"] = True
        info["pid_recycled"] = True
        return info

    info["termination_attempted"] = True
    try:
        kill(int(pid), signal.SIGTERM)
    except OSError:
        # Already gone = successful termination (Windows reports an absent pid as a bare OSError, not
        # ProcessLookupError). Leaving terminated=False would make the reclaim defer forever.
        info["terminated"] = not _worker_alive(pid, started_at)
        return info

    if _poll_worker_exit(pid, started_at):
        info["terminated"] = True
        return info
    if _worker_alive(pid, started_at):
        if not _sigkill(kill, pid):
            return info
        info["sigkill"] = True
    info["terminated"] = not _worker_alive(pid, started_at)
    return info


def reap_terminal_workers(conn: sqlite3.Connection, *, signal_fn=None) -> list[str]:
    """End host-local workers that outlived their run (issue #111791) — a worker
    that called ``kanban_complete`` and then hung keeps its ``state.db`` sidecar
    fds open and no ``running``-only sweep can see it once ``tasks.worker_pid`` is
    cleared. Keys on the closed ``task_runs`` row's retained pid + spawn
    fingerprint: a legacy row (NULL fingerprint) or a recycled PID is never
    signalled; a pid that is simply gone just has its evidence cleared. A run
    that ended less than ``TERMINAL_WORKER_REAP_GRACE_SECONDS`` ago is left
    alone so a worker still finalising after its own transition is not killed.
    One row's failure (signal, /proc probe) is logged and skips only that row.
    Returns the task ids whose worker was terminated."""
    rows = conn.execute(
        "SELECT id, task_id, worker_pid, worker_started_at, claim_lock FROM task_runs "
        "WHERE ended_at IS NOT NULL AND ended_at <= ? "
        "AND worker_pid IS NOT NULL AND worker_started_at IS NOT NULL",
        (int(time.time()) - TERMINAL_WORKER_REAP_GRACE_SECONDS,),
    ).fetchall()
    host_prefix = _kb._host_prefix()
    reaped: list[str] = []
    for row in rows:
        try:
            _reap_terminal_worker_row(conn, row, host_prefix, signal_fn, reaped)
        except Exception:
            _kb._log.debug(
                "kanban dispatch: terminal worker reap failed for run %s (task %s)",
                row["id"], row["task_id"], exc_info=True,
            )
    return reaped


def _reap_terminal_worker_row(conn, row, host_prefix: str, signal_fn, reaped: list[str]) -> None:
    pid, fingerprint = int(row["worker_pid"]), row["worker_started_at"]
    if pid == os.getpid() or not str(row["claim_lock"] or "").startswith(host_prefix):
        return
    if fingerprint == UNVERIFIED_WORKER_FINGERPRINT and _kb._pid_alive(pid):
        return  # unproven identity: never signalled; its evidence is cleared once the pid is gone
    alive = _worker_alive(pid, fingerprint)
    termination = None
    if alive:
        termination = _terminate_reclaimed_worker(
            pid, row["claim_lock"], signal_fn=signal_fn, started_at=fingerprint)
        if not termination["terminated"]:
            return  # still alive: try again next tick
    with _kb.write_txn(conn):
        conn.execute(
            "UPDATE task_runs SET worker_pid = NULL, worker_started_at = NULL "
            "WHERE id = ? AND worker_pid = ? AND worker_started_at = ?",
            (row["id"], pid, fingerprint),
        )
        if alive:
            _kb._append_event(
                conn, row["task_id"], "terminal_worker_reaped",
                {"pid": pid, "worker_started_at": fingerprint, **termination}, run_id=row["id"],
            )
    if alive:
        reaped.append(row["task_id"])


def _worker_survived_termination(termination: dict) -> bool:
    """True when we tried to kill our own host-local worker and it is still alive.

    Reclaiming then would release the claim and spawn a second worker while the
    first still runs — the duplication loop. Only host-local workers we actually
    signalled count; a non-local lock or no-op attempt (no ``os.kill``) must fall
    through to the normal release path since we cannot manage that worker anyway.
    """
    return bool(
        termination.get("host_local")
        and (termination.get("termination_attempted") or termination.get("signal_refused"))
        and not termination.get("terminated")
    )


def _defer_reclaim_for_live_worker(
    conn: sqlite3.Connection,
    task_id: str,
    claim_lock: Optional[str],
    now: int,
    termination: dict,
    *,
    reason: str,
) -> None:
    """Hold a claim whose worker survived termination instead of releasing it.

    Extends ``claim_expires`` by ``RECLAIM_DEFER_GRACE_SECONDS`` so the task
    stays ``running`` (no duplicate spawn) and records ``reclaim_deferred``.
    The next tick retries the kill; not spawning a duplicate is what lets the
    throttled worker finally die.
    """
    grace = now + _kb.RECLAIM_DEFER_GRACE_SECONDS
    with _kb.write_txn(conn):
        cur = conn.execute(
            "UPDATE tasks SET claim_expires = ? "
            "WHERE id = ? AND status = 'running' AND claim_lock IS ?",
            (grace, task_id, claim_lock),
        )
        if cur.rowcount != 1:
            return
        run_id = _kb._current_run_id(conn, task_id)
        if run_id is not None:
            conn.execute("UPDATE task_runs SET claim_expires = ? WHERE id = ?", (grace, run_id))
        payload = {"reason": reason, "claim_lock": claim_lock, "claim_expires_now": grace}
        payload.update(termination)
        _kb._append_event(conn, task_id, "reclaim_deferred", payload, run_id=run_id)


def heartbeat_worker(
    conn: sqlite3.Connection,
    task_id: str,
    *,
    note: Optional[str] = None,
    expected_run_id: Optional[int] = None,
) -> bool:
    """Record a ``heartbeat`` event + touch ``last_heartbeat_at``.

    Liveness signal orthogonal to the PID check: a worker whose forked child
    (train loop, crawl) is stuck can still have a live Python process.
    Returns False if the task is not running or its claim expired.
    """
    now = int(time.time())
    with _kb.write_txn(conn):
        sql = "UPDATE tasks SET last_heartbeat_at = ? WHERE id = ? AND status = 'running'"
        params: tuple = (now, task_id)
        if expected_run_id is not None:
            sql += " AND current_run_id = ?"
            params += (int(expected_run_id),)
        cur = conn.execute(sql, params)
        if cur.rowcount != 1:
            return False
        run_id = (
            int(expected_run_id)
            if expected_run_id is not None
            else _kb._current_run_id(conn, task_id)
        )
        if run_id is not None:
            conn.execute("UPDATE task_runs SET last_heartbeat_at = ? WHERE id = ?", (now, run_id))
        _kb._append_event(
            conn, task_id, "heartbeat",
            {"note": note} if note else None,
            run_id=run_id,
        )
    return True


def enforce_max_runtime(conn: sqlite3.Connection, *, signal_fn=None) -> list[str]:
    """Terminate workers whose per-task ``max_runtime_seconds`` has elapsed.

    SIGTERM, short grace, then SIGKILL. Emits ``timed_out`` and restores the
    task's source phase so the next tick re-spawns the same kind of worker —
    unless the circuit breaker already gave up, leaving it blocked. Host-local
    only (same reasoning as ``detect_crashed_workers``). ``signal_fn`` is a test hook.
    """
    timed_out: list[str] = []
    now = int(time.time())
    host_prefix = _kb._host_prefix()

    rows = conn.execute(
        "SELECT t.id, t.worker_pid, t.worker_started_at, "
        "       COALESCE(r.started_at, t.started_at) AS active_started_at, "
        "       t.max_runtime_seconds, t.claim_lock "
        "FROM tasks t "
        "LEFT JOIN task_runs r ON r.id = t.current_run_id "
        "WHERE t.status = 'running' AND t.max_runtime_seconds IS NOT NULL "
        "  AND COALESCE(r.started_at, t.started_at) IS NOT NULL "
        "  AND t.worker_pid IS NOT NULL"
    ).fetchall()
    from hermes_cli.kanban_owner_recovery import owner_reclaim_blocked, owner_reclaim_blocked_after_kill
    for row in rows:
        if owner_reclaim_blocked(conn, row["id"]):
            continue
        lock = row["claim_lock"] or ""
        if not lock.startswith(host_prefix):
            continue
        # Runtime is per attempt: ``tasks.started_at`` records the FIRST start,
        # so retries must be measured from the active task_runs row.
        elapsed = now - (_kb._to_epoch(row["active_started_at"]) or now)  # unreadable clock: never kill
        limit = int(row["max_runtime_seconds"])
        if elapsed < limit:
            continue

        pid = int(row["worker_pid"])
        tid = row["id"]
        started_at = _kb._row_get(row, "worker_started_at")
        if started_at == UNVERIFIED_WORKER_FINGERPRINT and _kb._pid_alive(pid):
            # Fingerprint capture failed at spawn: we cannot prove this live PID is our worker, so
            # it is neither signalled nor released beside (duplicate). It is reclaimed once it exits.
            _kb._log.warning("kanban: task %s worker pid %s exceeded max runtime but has no verified "
                             "identity; not signalled", tid, pid)
            continue
        # SIGTERM then SIGKILL after 5 s grace; workers wanting a cleaner
        # shutdown install their own SIGTERM handler. A recycled PID (fingerprint
        # mismatch) is never signalled: the worker is already gone.
        killed = False
        kill = _kill_fn(signal_fn)
        if kill is not None and not (_kb._pid_alive(pid) and _pid_recycled(pid, started_at)):
            with contextlib.suppress(ProcessLookupError, OSError):
                kill(pid, signal.SIGTERM)
            # Short polling wait — no time.sleep on the write txn.
            _poll_worker_exit(pid, started_at)
            if _worker_alive(pid, started_at):
                killed = _sigkill(kill, pid)

        error = f"elapsed {int(elapsed)}s > limit {limit}s"
        with _kb.write_txn(conn):
            # Again under the write lock, after the kill wait: an interpreter that bound
            # meanwhile is invisible to the pid/claim CAS below. Host-local by the filter above.
            if owner_reclaim_blocked_after_kill(conn, tid, signalled=True):
                continue
            retry_status = _kb._retry_status_for_run(conn, tid)
            cur = conn.execute(
                "UPDATE tasks SET status = ?, claim_lock = NULL, "
                "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
                "last_heartbeat_at = NULL "
                "WHERE id = ? AND status = 'running' "
                "  AND worker_pid = ? AND claim_lock IS ?",
                (retry_status, tid, pid, row["claim_lock"]),
            )
            if cur.rowcount == 1:
                payload = {
                    "pid": pid,
                    "elapsed_seconds": int(elapsed),
                    "limit_seconds": limit,
                    "sigkill": killed,
                    "retry_status": retry_status,
                }
                run_id = _kb._end_run(
                    conn, tid, outcome="timed_out", status="timed_out",
                    error=error, metadata=payload,
                )
                _kb._append_event(conn, tid, "timed_out", payload, run_id=run_id)
                timed_out.append(tid)
        # Outside the write_txn above because ``_record_task_failure`` opens its
        # own. If the breaker trips this flips the task to ``blocked`` and emits
        # ``gave_up`` on top of the ``timed_out`` already emitted.
        if cur.rowcount == 1:
            _record_task_failure(
                conn, tid,
                error=error,
                outcome="timed_out",
                release_claim=False,
                end_run=False,
                event_payload_extra={"pid": pid, "sigkill": killed, "retry_status": retry_status},
            )
            # O4: a structured checkpoint turns the timeout into a typed, sticky
            # block (the worker left a trace — resume it deliberately, never
            # blind). Without one the card goes back to its lane and the resume
            # brief mandates a disk inventory before any edit.
            #
            # The tick scopes checkpoints to the current attempt; the timeout
            # branch falls back to the latest checkpoint overall (documented
            # latest-any) so a previous attempt's trace still prevents a blind
            # retry, and labels the provenance in the block.
            run_started_epoch = _kb._to_epoch(row["active_started_at"])
            run_started = int(run_started_epoch) if run_started_epoch is not None else now
            checkpoint = _kcp.current_run_checkpoint(conn, tid, run_id, run_started)
            checkpoint_current = checkpoint is not None
            if checkpoint is None:
                checkpoint = _kcp.latest_checkpoint(conn, tid)
            if checkpoint is not None:
                _kcp.block_after_timeout_with_checkpoint(
                    conn, tid, run_id, checkpoint,
                    elapsed_seconds=int(elapsed), limit_seconds=limit,
                    checkpoint_from_current_run=checkpoint_current,
                )
    return timed_out


# A running task with no heartbeat for this long is inactive regardless of
# ``dispatch_stale_timeout_seconds`` (spec: ">4h started + no commits in 1h").
_STALE_HEARTBEAT_GAP_SECONDS = 3600


def detect_stale_running(
    conn: sqlite3.Connection,
    *,
    stale_timeout_seconds: int = 0,
    signal_fn=None,
) -> list[str]:
    """Reclaim ``running`` tasks with no heartbeat progress; returns their ids.

    Stale = running longer than ``stale_timeout_seconds`` (active run's
    ``started_at``, else ``tasks.started_at``) AND ``last_heartbeat_at`` NULL or
    older than ``_STALE_HEARTBEAT_GAP_SECONDS``. Task returns to its source
    phase, run closes ``outcome='stale'``, a live host-local worker is killed.
    ``0`` disables the check; ``signal_fn`` is a test hook. Deliberately NOT
    counted via ``_record_task_failure``: an absent heartbeat is not a worker
    failure, and counting it would let long-running tasks trip the breaker.
    """
    if stale_timeout_seconds <= 0:
        return []

    now = int(time.time())
    reclaimed: list[str] = []

    rows = conn.execute(
        "SELECT t.id, t.worker_pid, t.worker_started_at, t.last_heartbeat_at, t.claim_lock, "
        "       COALESCE(r.started_at, t.started_at) AS active_started_at "
        "FROM tasks t "
        "LEFT JOIN task_runs r ON r.id = t.current_run_id "
        "WHERE t.status = 'running'"
    ).fetchall()

    from hermes_cli.kanban_owner_recovery import owner_reclaim_blocked, owner_reclaim_blocked_after_kill
    for row in rows:
        if owner_reclaim_blocked(conn, row["id"]):
            continue
        if row["active_started_at"] is None:
            continue
        elapsed = now - (_kb._to_epoch(row["active_started_at"]) or now)  # unreadable clock: never reclaim
        if elapsed < stale_timeout_seconds:
            continue

        last_hb = _kb._to_epoch(row["last_heartbeat_at"])
        hb_age = (now - last_hb) if last_hb is not None else None
        if hb_age is not None and hb_age < _STALE_HEARTBEAT_GAP_SECONDS:
            continue

        pid = row["worker_pid"]
        tid = row["id"]
        lock = row["claim_lock"] or ""

        termination = _kb._terminate_reclaimed_worker(
            pid, lock, signal_fn=signal_fn, started_at=_kb._row_get(row, "worker_started_at"))

        # Never release a claim while our own worker is still alive: that would
        # spawn a duplicate beside it. Hold the claim and retry next tick.
        if _worker_survived_termination(termination):
            _defer_reclaim_for_live_worker(
                conn, tid, lock, now, termination,
                reason="heartbeat_stale_worker_alive",
            )
            continue

        with _kb.write_txn(conn):
            # Again under the write lock, after the termination wait (see enforce_max_runtime).
            if owner_reclaim_blocked_after_kill(conn, tid, signalled=bool(termination.get("termination_attempted"))):
                continue
            retry_status = _kb._retry_status_for_run(conn, tid)
            cur = conn.execute(
                "UPDATE tasks SET status = ?, claim_lock = NULL, "
                "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
                "last_heartbeat_at = NULL "
                "WHERE id = ? AND status = 'running' "
                "  AND claim_lock IS ?",
                (retry_status, tid, row["claim_lock"]),
            )
            if cur.rowcount != 1:
                continue

            payload = {
                "elapsed_seconds": int(elapsed),
                "last_heartbeat_at": _kb._opt_int(last_hb),
                "heartbeat_age_seconds": _kb._opt_int(hb_age),
                "timeout_seconds": stale_timeout_seconds,
                "pid": int(pid) if pid else None,
                "retry_status": retry_status,
            }
            payload.update(termination)

            run_id = _kb._end_run(
                conn, tid,
                outcome="stale", status="stale",
                error=(
                    f"no heartbeat for {int(hb_age)}s "
                    if hb_age is not None
                    else "no heartbeat ever"
                ) + f" after {int(elapsed)}s running",
                metadata=payload,
            )
            _kb._append_event(conn, tid, "stale", payload, run_id=run_id)
            reclaimed.append(tid)

    return reclaimed


def reconcile_orphaned_running(conn: sqlite3.Connection) -> list[str]:
    """Requeue ``running`` cards with broken claim bookkeeping; returns their ids.

    A task ``running`` with NULL ``claim_lock``/``claim_expires`` (crash
    mid-claim, manual SQL, DB restore) is a zombie forever: ``release_stale_claims``
    needs ``claim_expires``, ``detect_crashed_workers`` needs a host-local lock +
    pid, ``detect_stale_running`` is off by default. Orphans go back to ``ready``
    with a comment, leaked run closed, ``reconciled`` event; a row with a live
    host-local PID is deferred so no duplicate spawns beside it.
    """
    now = int(time.time())
    reconciled: list[str] = []
    rows = conn.execute(
        "SELECT id, claim_lock, claim_expires, worker_pid, worker_started_at FROM tasks "
        "WHERE status = 'running' "
        "  AND (claim_lock IS NULL OR claim_expires IS NULL)"
    ).fetchall()
    from hermes_cli.kanban_owner_recovery import owner_reclaim_blocked
    for row in rows:
        if owner_reclaim_blocked(conn, row["id"]):
            continue
        tid = row["id"]
        pid = row["worker_pid"]
        if pid and _worker_alive(pid, _kb._row_get(row, "worker_started_at")):
            # Never requeue beside a live process. Retry next tick.
            _kb._log.debug(
                "kanban reconcile: task %s has broken claim bookkeeping but "
                "pid %s is alive on this host — deferring", tid, pid,
            )
            continue
        with _kb.write_txn(conn):
            if owner_reclaim_blocked(conn, tid):
                continue
            cur = conn.execute(
                "UPDATE tasks SET status = 'ready', claim_lock = NULL, "
                "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
                "last_heartbeat_at = NULL "
                "WHERE id = ? AND status = 'running' "
                "  AND claim_lock IS ? AND claim_expires IS ?",
                (tid, row["claim_lock"], row["claim_expires"]),
            )
            if cur.rowcount != 1:
                continue
            payload = {
                "reason": "orphaned_running",
                "claim_lock": row["claim_lock"],
                "claim_expires": _kb._to_epoch(row["claim_expires"]),
                "worker_pid": int(pid) if pid else None,
                "now": now,
            }
            run_id = _kb._end_run(
                conn, tid,
                outcome="reclaimed", status="reclaimed",
                error="orphaned running card (broken claim bookkeeping)",
                metadata=payload,
            )
            _kb._insert_comment(
                conn, tid, "dispatcher",
                "reconciliation: card was 'running' with no valid claim "
                "(dead/gone worker) — requeued to ready",
                now,
            )
            _kb._append_event(conn, tid, "reconciled", payload, run_id=run_id)
            reconciled.append(tid)
        _kb._log.info(
            "kanban reconcile: requeued orphaned running task %s "
            "(claim_lock=%r, worker_pid=%r)", tid, row["claim_lock"], pid,
        )
    return reconciled


def _error_fingerprint(error_text: str) -> str:
    """Normalize an error message (strip PIDs, timestamps) so same-root-cause errors group."""
    fp = re.sub(r'\bpid \d+\b', 'pid N', error_text[:80])
    fp = re.sub(r'\b\d{10,}\b', '<TS>', fp)
    return fp.lower().strip()


# ~96% of "clean exit without a terminal tool call" tasks complete on a later
# run, so a protocol violation gets a bounded retry before the breaker trips.
# The budget is a violation-only STREAK (``_protocol_violation_streak``),
# independent of ``consecutive_failures``: other failure kinds neither consume
# nor extend it. Per-task ``max_retries`` overrides it.
_PROTOCOL_VIOLATION_FAILURE_LIMIT = 3

# Closed runs to walk when counting the streak; it trips at a handful anyway.
_PROTOCOL_VIOLATION_SCAN_LIMIT = 50


def _protocol_violation_streak(conn: sqlite3.Connection, task_id: str) -> int:
    """Count the task's trailing run of clean-exit protocol violations.

    Walks closed runs newest-first (including the one ``detect_crashed_workers``
    just closed). ``rate_limited`` runs are neutral and skipped (a quota wall
    says nothing about the task); any other closed run breaks the streak, so
    the budget counts ONLY protocol violations. Violations are recognized by the
    ``protocol_violation`` run-metadata marker, with the error text as fallback
    for runs recorded before the marker existed.
    """
    streak = 0
    rows = conn.execute(
        "SELECT outcome, error, metadata FROM task_runs "
        "WHERE task_id = ? AND ended_at IS NOT NULL "
        "ORDER BY id DESC LIMIT ?",
        (task_id, _PROTOCOL_VIOLATION_SCAN_LIMIT),
    ).fetchall()
    for row in rows:
        outcome = row["outcome"] or ""
        if outcome == "rate_limited":
            continue
        head = (row["error"] or "").partition(WORKER_OUTPUT_SEP)[0]  # never the worker's own words
        if outcome == "crashed" and (
                _kb._json_dict(row["metadata"]).get("protocol_violation") or "protocol violation" in head):
            streak += 1
            continue
        break
    return streak


WORKER_OUTPUT_SEP = " Worker's last output: "  # dead-worker error text: our words, then the worker's
_PROTOCOL_VIOLATION_ERROR = (
    # Worker subprocess returned 0 but its task is still ``running`` in the DB — it exited without calling
    # ``kanban_complete`` / ``kanban_block`` / ``kanban_request_review``. Overwhelmingly the work itself succeeded and only the
    # paperwork was skipped, so a retry usually completes; the corrective sentence below is surfaced to the
    # retry worker via the prior-attempt error in ``build_worker_context`` (guidance approach from #61817).
    # Keep this short: ``_record_task_failure`` caps the stored error at 500 chars and the worker's own
    # last output (``_worker_final_output``, up to 400 chars) is appended after it — a longer preamble
    # truncates away the worker's explanation, which is the part the board and the retry worker need.
    "worker exited cleanly (rc=0) without kanban_complete, kanban_block "
    "or kanban_request_review — protocol violation. "
    "If the prior run already did the work, verify it and "
    "report it via kanban_complete (or kanban_request_review); "
    "a run without a terminal kanban call counts as failed no "
    "matter what it did."
)


# Rich panel/rule chrome around the rendered response, and the CLI's own preamble lines.
_LOG_CHROME = re.compile(r"[─━═╭╮╰╯│┃┌┐└┘]+|☤\s*Hermes")


def _exit_summary_marker() -> str:
    """The CLI exit-summary header (``cli_session_mixin.show_exit_summary``), in the active language."""
    from agent.i18n import t
    return t("cli.session.exit_resume_hint")


def _log_noise_prefixes() -> tuple[str, ...]:
    from agent.i18n import t
    return ("session_id:", "Query:", t("cli.chat.initializing_agent"))


def _worker_final_output(task_id: str, board: Optional[str] = None) -> str:
    """Best-effort read of a dead worker's last printed text, for the board diagnostic.

    A ``chat -q`` worker's stdout/stderr are redirected to its per-task log
    (``_default_spawn``), so when it exits without a terminal board call the
    reason is usually sitting there: the model's own explanation of why it could
    not comply (#88603), or the rendered provider error (#46593). The reap used to
    discard it in favour of a canned message on every retry. Trims the CLI exit
    summary, rule lines and the ``session_id:`` trailer; returns "" (never raises)
    on a missing/empty log.

    ``board`` must come from the dispatching tick: ambient current-board resolution
    is wrong for every board but the one the dispatcher thread happens to call
    "current", so the log would silently not be found.
    """
    try:
        raw = _kb.read_worker_log(task_id, tail_bytes=4000, board=board)
    except Exception:
        return ""
    if not raw:
        return ""
    raw = _EXIT_TRAILER_RE.sub("", raw)
    cut = raw.rfind(_exit_summary_marker())
    if cut != -1:
        raw = raw[:cut]
    lines = []
    for ln in raw.splitlines():
        ln = _LOG_CHROME.sub("", ln).strip()
        if ln and not ln.startswith(_log_noise_prefixes()):
            lines.append(ln)
    return " ".join(lines)[-400:]


@dataclass
class _DeadWorker:
    """How ``detect_crashed_workers`` should book one dead worker."""

    kind: str
    code: Optional[int]
    error_text: str
    event_kind: str
    event_payload: dict
    protocol_violation: bool = False
    rate_limited: bool = False
    terminal_provider: bool = False
    """``KANBAN_TERMINAL_PROVIDER_EXIT_CODE``: the provider rejected the worker's
    credential/model — trips the breaker on this first occurrence."""

    @property
    def run_outcome(self) -> str:
        # A rate-limited requeue is recorded as ``rate_limited`` so board history
        # doesn't show a phantom crash for a quota wall.
        return "rate_limited" if self.rate_limited else "crashed"


def _classify_dead_worker(
    pid: int, claimer: Optional[str], exit_code=None, *, task_id: Optional[str] = None,
    board: Optional[str] = None,
) -> _DeadWorker:
    """Map a dead worker's reaped exit status to its reclaim bookkeeping.

    A clean exit or a crash carries the worker's own last output (``worker_output``
    in the event payload, appended to the error text) so the board and the retry
    worker see WHY instead of a bare label; a rate-limited requeue does not need it.
    """
    dead = _classify_dead_worker_exit(pid, claimer, exit_code, task_id=task_id, board=board)
    if task_id and not dead.rate_limited:
        worker_output = _worker_final_output(task_id, board=board)
        if worker_output:
            dead.error_text += f"{WORKER_OUTPUT_SEP}{worker_output!r}"
            dead.event_payload["worker_output"] = worker_output
    return dead


def _classify_dead_worker_exit(
    pid: int,
    claimer: Optional[str],
    exit_code=None,
    *,
    task_id: Optional[str] = None,
    board: Optional[str] = None,
) -> _DeadWorker:
    """Exit status -> reclaim bookkeeping, before the worker's own words are folded in.

    ``exit_code`` is the authority's exact-run result for a managed worker (a child of the
    profile owner, never of this dispatcher, so it cannot be reaped here). Otherwise the reap
    registry only knows children of THIS process; a per-tick dispatcher reads the exit trailer
    the worker left in its log instead, so the same death gets the same booking (protocol
    violation / rate-limit requeue / crash) as under the gateway-embedded dispatcher. A worker
    that never reached its exit epilogue (killed, OOM) leaves no trailer and stays a plain crash.
    """
    kind, code = _classify_worker_exit(pid)
    if exit_code is not None:
        kind, code = _exit_code_kind(int(exit_code))
    elif kind == "unknown" and task_id:
        logged = _worker_log_exit_code(task_id, board=board)
        if logged is not None:
            kind, code = _exit_code_kind(logged)
    if kind == "clean_exit":
        # rc=0 while still ``running``: usually the work succeeded and only the
        # paperwork was skipped; the corrective sentence reaches the retry
        # worker via ``build_worker_context``.
        return _DeadWorker(
            kind, code, _PROTOCOL_VIOLATION_ERROR, "protocol_violation",
            # ``protocol_violation`` is the durable marker for
            # _protocol_violation_streak: _end_run copies this payload into the
            # run metadata.
            {"pid": pid, "claimer": claimer, "exit_code": code, "protocol_violation": True},
            protocol_violation=True,
        )
    if kind == "rate_limited":
        # Quota wall — NOT a task failure. Release to the source phase and do
        # NOT count a failure so a long quota window can't trip the breaker.
        return _DeadWorker(
            kind, code,
            f"pid {pid} exited rate-limited (quota wall) — requeued without counting a failure",
            "rate_limited",
            {"pid": pid, "claimer": claimer, "exit_code": code},
            rate_limited=True,
        )
    if kind == "terminal_provider":
        # The worker classified its own provider failure as unhealable (credential
        # revoked, model gone): every further spawn would hit the same wall, so
        # ``_account_crashes`` trips the breaker now instead of after ``failure_limit``.
        return _DeadWorker(
            kind, code,
            f"pid {pid} exited on a terminal provider error (exit {code}): the provider rejected "
            "this profile's credential or model — fix the configuration, then unblock.",
            "crashed",
            {"pid": pid, "claimer": claimer, "exit_kind": kind, "exit_code": code, "terminal_provider": True},
            terminal_provider=True,
        )
    if kind == "nonzero_exit":
        error_text = f"pid {pid} exited with code {code}"
    elif kind == "signaled":
        error_text = f"pid {pid} killed by signal {code}"
    else:
        error_text = f"pid {pid} not alive"
    event_payload = {"pid": pid, "claimer": claimer}
    if code is not None and kind != "unknown":
        event_payload["exit_kind"] = kind
        event_payload["exit_code"] = code
    return _DeadWorker(kind, code, error_text, "crashed", event_payload)


@dataclass
class _CrashSweep:
    """Everything ``detect_crashed_workers`` collects inside its reclaim txn."""

    crashed: list[str] = field(default_factory=list)
    rate_limited: list[str] = field(default_factory=list)
    # ``(task_id, pid, claimer, dead_worker)``: accounted after the txn via
    # ``_record_task_failure`` (needs its own write_txn).
    crash_details: list[tuple[str, int, str, _DeadWorker]] = field(default_factory=list)
    # Worker-exit observer payloads, fired only after every reclaim/accounting
    # txn has committed.
    exited_hook_payloads: list[dict] = field(default_factory=list)


def _reclaim_dead_workers(conn: sqlite3.Connection, board: Optional[str] = None) -> _CrashSweep:
    """Release every host-local ``running`` task whose worker PID is dead."""
    sweep = _CrashSweep()
    with _kb.write_txn(conn):
        rows = conn.execute(
            "SELECT id, worker_pid, worker_started_at, claim_lock, started_at, assignee "
            "FROM tasks "
            "WHERE status = 'running' AND worker_pid IS NOT NULL"
        ).fetchall()
        host_prefix = _kb._host_prefix()
        from hermes_cli.kanban_owner_recovery import apply_attempt_note, managed_run_exit_code, owner_reclaim_blocked
        for row in rows:
            lock = row["claim_lock"] or ""
            if not lock.startswith(host_prefix):
                continue
            # Launch-window grace so a freshly-spawned worker isn't reclaimed
            # before its PID is visible on /proc.
            started_at = _kb._to_epoch(_kb._row_get(row, "started_at"))
            if started_at is not None and time.time() - started_at < _kb._resolve_crash_grace_seconds():
                continue
            if _worker_alive(row["worker_pid"], _kb._row_get(row, "worker_started_at")):
                continue
            # An ambiguous receipt holds the card while the attempt may still run; once nothing
            # can be executing it (a dead bound interpreter, or a run that never bound one): crash.
            if owner_reclaim_blocked(conn, row["id"], crash_sweep=True):
                continue

            pid = int(row["worker_pid"])
            # A managed run's authority-recorded exit (its bound interpreter's, under this claim).
            exit_code = managed_run_exit_code(conn, row["id"], pid, row["claim_lock"])
            dead = _classify_dead_worker(pid, row["claim_lock"], exit_code, task_id=row["id"], board=board)
            apply_attempt_note(conn, row["id"], pid, dead)
            retry_status = _kb._retry_status_for_run(conn, row["id"])
            dead.event_payload["retry_status"] = retry_status
            cur = conn.execute(
                "UPDATE tasks SET status = ?, claim_lock = NULL, "
                "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL "
                "WHERE id = ? AND status = 'running' "
                "  AND worker_pid = ? AND claim_lock IS ?",
                (retry_status, row["id"], pid, row["claim_lock"]),
            )
            if cur.rowcount != 1:
                continue
            run_id = _kb._end_run(
                conn, row["id"],
                outcome=dead.run_outcome, status=dead.run_outcome,
                error=dead.error_text,
                metadata=dict(dead.event_payload),
            )
            _kb._append_event(conn, row["id"], dead.event_kind, dead.event_payload, run_id=run_id)
            sweep.exited_hook_payloads.append({
                "task_id": row["id"],
                "assignee": row["assignee"],
                "run_id": run_id,
                "worker_pid": pid,
                "exit_kind": dead.kind,
                "exit_code": dead.code,
                "outcome": dead.run_outcome,
                "retry_status": retry_status,
            })
            if dead.rate_limited or dead.protocol_violation:
                # Stamp last_failure_error WITHOUT touching ``consecutive_failures``
                # for the board UI and the retry worker (``check_respawn_guard``
                # judges a rate-limited run by its outcome, not this text); a
                # below-budget protocol violation never reaches
                # ``_record_task_failure``, which stamps this column otherwise.
                conn.execute(
                    "UPDATE tasks SET last_failure_error = ? WHERE id = ?",
                    (dead.error_text[:500], row["id"]),
                )
            if dead.rate_limited:
                sweep.rate_limited.append(row["id"])
            else:
                sweep.crashed.append(row["id"])
                sweep.crash_details.append((row["id"], pid, row["claim_lock"], dead))
    return sweep


def _account_crashes(conn: sqlite3.Connection, crash_details: list) -> list[str]:
    """Count each crash against the breaker; returns the task ids it tripped.

    Protocol violations get a BOUNDED violation-only budget independent of
    ``consecutive_failures`` (per-task ``max_retries`` takes precedence);
    systemic same-error crashes (>= 3 identical fingerprints this tick) and
    terminal provider errors (credential revoked, model gone — a retry cannot
    heal them) trip immediately.
    """
    auto_blocked: list[str] = []
    fp_counts: dict[str, int] = {}
    for _, _, _, dead in crash_details:
        fp = _error_fingerprint(dead.error_text)
        fp_counts[fp] = fp_counts.get(fp, 0) + 1
    for tid, pid, claimer, dead in crash_details:
        error_text = dead.error_text
        if dead.protocol_violation:
            streak = _protocol_violation_streak(conn, tid)
            trow = conn.execute("SELECT max_retries FROM tasks WHERE id = ?", (tid,)).fetchone()
            if trow is None:
                continue  # task deleted mid-loop
            task_override = _kb._row_get(trow, "max_retries")
            violation_limit = (
                int(task_override) if task_override is not None else _PROTOCOL_VIOLATION_FAILURE_LIMIT
            )
            if streak < violation_limit:
                # Below budget: already back at ``ready`` with the error stamped.
                # No ``_record_task_failure`` — must not consume the unified budget.
                continue
            # ``force_trip``: the decision (incl. per-task ``max_retries``) was
            # already made against the violation streak above.
            tripped = _record_task_failure(
                conn, tid,
                error=error_text,
                outcome="crashed",
                failure_limit=violation_limit,
                force_trip=True,
                release_claim=False,
                end_run=False,
                event_payload_extra={
                    "pid": pid,
                    "claimer": claimer,
                    "protocol_violations": streak,
                    "protocol_violation_limit": violation_limit,
                },
            )
        elif dead.terminal_provider:
            # A retry cannot heal a revoked credential or a missing model, so
            # the whole ``failure_limit`` budget would be spent on identical
            # failures. ``force_trip`` blocks now, sticky: ``recompute_ready``
            # must not auto-resume it before the operator fixes the provider.
            tripped = _record_task_failure(
                conn, tid,
                error=error_text,
                outcome="crashed",
                force_trip=True,
                release_claim=False,
                end_run=False,
                event_payload_extra={"pid": pid, "claimer": claimer, "terminal_provider": True},
            )
        else:
            is_systemic = fp_counts.get(_error_fingerprint(error_text), 0) >= 3
            extra = {"pid": pid, "claimer": claimer}
            if is_systemic:
                # Trips at 1, below any ``failure_limit``: hold it for an operator.
                extra["sticky"] = True
            tripped = _record_task_failure(
                conn, tid,
                error=error_text,
                outcome="crashed",
                failure_limit=1 if is_systemic else None,
                release_claim=False,
                end_run=False,
                event_payload_extra=extra,
            )
        if tripped:
            auto_blocked.append(tid)
    return auto_blocked


def detect_crashed_workers(conn: sqlite3.Connection, board: Optional[str] = None) -> list[str]:
    """Reclaim ``running`` tasks whose worker PID is no longer alive.

    Restores the source phase immediately (no waiting for the claim TTL), for
    tasks claimed by *this host* only — other hosts' PIDs are meaningless.
    Clean exit while ``running`` is a protocol violation with a bounded
    violation-only retry budget; ``KANBAN_RATE_LIMIT_EXIT_CODE`` is a quota
    wall, released WITHOUT counting a failure and surfaced via the
    ``_last_rate_limited`` attribute (the return stays crashed-only).
    """
    sweep = _reclaim_dead_workers(conn, board=board)
    # Outside the main txn: account each crash and maybe trip the breaker.
    auto_blocked = _account_crashes(conn, sweep.crash_details) if sweep.crash_details else []
    # Side-channel attributes keep the public ``list[str]`` return stable;
    # ``dispatch_once`` reads them to populate ``DispatchResult``. Rate-limited
    # requeues did NOT count a failure and are NOT crashes.
    detect_crashed_workers._last_auto_blocked = auto_blocked  # type: ignore[attr-defined]
    detect_crashed_workers._last_rate_limited = sweep.rate_limited  # type: ignore[attr-defined]
    # Fired only now, after the reclaim txn AND breaker accounting have
    # committed, so subscribers always observe fully durable board state.
    if sweep.exited_hook_payloads and _kb._kanban_observer_consumed("on_kanban_worker_exited"):
        _board = _kb.get_current_board()
        for hook_fields in sweep.exited_hook_payloads:
            hook_fields = dict(hook_fields)
            _kb._fire_kanban_lifecycle_hook(
                # Kanban worker-lifecycle, task-mutation, and dispatcher-tick observers (RFC #58548,
                # accepted as the design basis in the #64231 batch disposition; on_kanban_dispatch_tick is
                # the re-port of PR #56066). All five are observers only: return values are ignored, and
                # every fire site is fully best-effort, so a broken callback can never break dispatch or a
                # task mutation. Cost rule: every call site short-circuits on has_hook(), so when nothing
                # subscribes no payload is built and the hot paths (each dispatcher tick, each task write)
                # pay one dict probe. WHICH PROCESS: worker spawn/exit/stale-claim and the dispatch tick
                # fire in the DISPATCHER process (gateway-embedded dispatcher or ``hermes kanban
                # dispatch``); on_kanban_task_updated fires in whichever process committed the mutation
                # (CLI, worker, or the gateway-embedded dashboard API). Common kwargs (task-scoped hooks):
                # task_id: str, profile_name: str, board: str | None, assignee: str | None, run_id: int |
                # None. on_kanban_worker_spawned fires after ``spawn_fn`` returns AND the worker PID (when
                # one was reported) is durably persisted, per the RFC timing contract; like
                # kanban_task_claimed it runs inside the board's dispatch lock, so callbacks must stay fast.
                # Adds: worker_pid: int | None, workspace_path: str. Privacy: workspace_path is a filesystem
                # path and may reveal project layout or usernames.
                "on_kanban_worker_exited",
                hook_fields.pop("task_id"),
                board=_board,
                **hook_fields,
            )
    return sweep.crashed


def deduce_trip_block_kind(
    *, outcome: str, error: str, force_trip: bool,
    event_payload_extra: Optional[dict] = None,
) -> str:
    """O3 (kanban optimisation D4): a breaker trip is a SYSTEM block and must
    land typed — an untyped park left the board with silent blocks the
    orchestrator had to guess at. The deduction is deterministic, by signal:
    a terminal-provider crash (revoked credential / missing model) is a
    capability wall no retry or agent can clear; a force_trip (the caller
    already applied its own bounded policy: the protocol-violation budget, a
    systemic crash wave) asks an operator decision; every other exhausted
    unified-budget trip is transient — unblock + retry may clear it.
    """
    if (event_payload_extra or {}).get("terminal_provider"):
        return "capability"
    if force_trip:
        return "needs_input"
    return "transient"


def _record_task_failure(
    conn: sqlite3.Connection,
    task_id: str,
    error: str,
    *,
    outcome: str,
    failure_limit: int | None = None,
    force_trip: bool = False,
    release_claim: bool = False,
    end_run: bool = False,
    event_payload_extra: Optional[dict] = None,
    infrastructure: bool = False,
) -> bool:
    """Record a non-success outcome and maybe trip the circuit breaker; every
    non-success path funnels through here so ``consecutive_failures`` stays
    consistent. Returns True when the task was auto-blocked.

    ``release_claim=True, end_run=True``: spawn-failure path (task still
    running with an open run — restore source phase or ``blocked``, release
    claim, close run). Both False: timeout/crash path (caller already restored
    the phase and closed the run; only the counter moves, a trip flips to
    ``blocked`` + ``gave_up``). Threshold: per-task ``max_retries`` >
    ``failure_limit`` > ``DEFAULT_FAILURE_LIMIT``. ``force_trip`` trips
    unconditionally (caller applied its own bounded-retry policy).

    ``infrastructure=True``: the host refused the spawn (no restart-safe scope,
    #114720) — nothing about the card ran, so the run and event are recorded
    with ``infrastructure: true`` but ``consecutive_failures`` is left alone and
    the breaker never trips; the card stays retryable and
    :func:`check_respawn_guard` spaces the retries.
    """
    if failure_limit is None:
        failure_limit = DEFAULT_FAILURE_LIMIT
    error = error[:500]
    with _kb.write_txn(conn):
        row = conn.execute(
            "SELECT consecutive_failures, status, max_retries, current_run_id "
            "FROM tasks WHERE id = ?", (task_id,),
        ).fetchone()
        if row is None:
            return False
        retry_status = (
            _kb._retry_status_for_run(conn, task_id, row["current_run_id"])
            if release_claim
            else ("review" if row["status"] == "review" else "ready")
        )
        failures = int(row["consecutive_failures"]) + (0 if infrastructure else 1)

        # Per-task override wins over caller-supplied and default thresholds.
        task_override = _kb._row_get(row, "max_retries")
        if task_override is not None:
            effective_limit, limit_source = int(task_override), "task"
        else:
            effective_limit, limit_source = int(failure_limit), "dispatcher"

        if infrastructure or not (force_trip or failures >= effective_limit):
            if release_claim:
                # Spawn path: restore the claimed source phase + clear claim.
                conn.execute(
                    "UPDATE tasks SET status = ?, claim_lock = NULL, "
                    "claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
                    "consecutive_failures = ?, last_failure_error = ? "
                    "WHERE id = ? AND status = 'running'",
                    (retry_status, failures, error, task_id),
                )
            else:
                conn.execute(
                    "UPDATE tasks SET consecutive_failures = ?, "
                    "last_failure_error = ? WHERE id = ?",
                    (failures, error, task_id),
                )
            # Timeout/crash path's caller already emitted its own event.
            if end_run:
                detail = {"failures": failures, "retry_status": retry_status}
                if infrastructure:
                    detail["infrastructure"] = True
                run_id = _kb._end_run(
                    conn, task_id, outcome=outcome, status=outcome, error=error, metadata=detail,
                )
                _kb._append_event(conn, task_id, outcome, {"error": error, **detail}, run_id=run_id)
            return False

        # O3: a trip is a SYSTEM block — it must never park the card untyped.
        # The deduced kind (:func:`deduce_trip_block_kind`) is written to
        # ``block_kind`` so the card carries its type and the orchestrator's
        # queue never meets a silent block.
        trip_kind = deduce_trip_block_kind(
            outcome=outcome, error=error, force_trip=force_trip,
            event_payload_extra=event_payload_extra,
        )
        # Spawn path (release_claim) is still running and also clears claim
        # state; the timeout/crash path already did.
        conn.execute(
            "UPDATE tasks SET status = 'blocked', "
            + ("claim_lock = NULL, claim_expires = NULL, worker_pid = NULL, worker_started_at = NULL, "
               if release_claim else "")
            + "consecutive_failures = ?, last_failure_error = ?, block_kind = ? "
            "WHERE id = ? AND status IN ('running', 'ready', 'review')",
            (failures, error, trip_kind, task_id),
        )
        payload = {
            "failures": failures,
            "effective_limit": effective_limit,
            "limit_source": limit_source,
            "error": error,
            "trigger_outcome": outcome,
            "retry_status": retry_status,
            "block_kind": trip_kind,
        }
        run_id = None
        if end_run:
            # Only the spawn path has an open run to close.
            run_id = _kb._end_run(
                conn, task_id, outcome="gave_up", status="gave_up", error=error,
                metadata={
                    "failures": failures,
                    "trigger_outcome": outcome,
                    "effective_limit": effective_limit,
                    "limit_source": limit_source,
                    "retry_status": retry_status,
                    "block_kind": trip_kind,
                },
            )
        if force_trip:
            # The caller applied its own bounded policy, so the counter cannot
            # judge this block: ``recompute_ready`` holds it for an operator.
            payload["sticky"] = True
        if event_payload_extra:
            payload.update(event_payload_extra)
        # O3: human-trip kinds carry the structured Ro action (no secrets);
        # transient trips stay out of the Ro queue and are diagnostics-only.
        if trip_kind in _kb.RO_ACTION_KINDS:
            payload.update(_kb.ro_action_payload(trip_kind, error))
        _kb._append_event(conn, task_id, "gave_up", payload, run_id=run_id)
        return True


def _set_worker_pid(conn: sqlite3.Connection, task_id: str, pid: int, *, run_id=None, claim_lock=None) -> None:
    """Publish the launcher only while this claim has no executing worker yet, together with its
    restart-stable fingerprint (``_process_fingerprint``); the ``spawned`` event carries both. The
    fingerprint is what lets every later liveness/kill decision tell OUR worker from a process that
    recycled the PID after a reboot. A failed capture is persisted as ``UNVERIFIED_WORKER_FINGERPRINT``,
    never NULL: NULL is the legacy pre-fingerprint row whose bare-PID kill authority a new spawn must
    not inherit."""
    started_at = _process_fingerprint(int(pid)) or UNVERIFIED_WORKER_FINGERPRINT
    with _kb.write_txn(conn):
        if run_id is None:
            run_id = _kb._current_run_id(conn, task_id)
        cur = conn.execute(
            "UPDATE tasks SET worker_pid = ?, worker_started_at = ? WHERE id = ? AND status = 'running' "
            "AND current_run_id IS ? AND worker_pid IS NULL "
            "AND (? IS NULL OR claim_lock = ?)",
            (int(pid), started_at, task_id, run_id, claim_lock, claim_lock))
        if cur.rowcount:
            conn.execute("UPDATE task_runs SET worker_pid = ?, worker_started_at = ? WHERE id = ?",
                         (int(pid), started_at, run_id))
        _kb._append_event(conn, task_id, "spawned", {"pid": int(pid), "started_at": started_at}, run_id=run_id)


def adopt_worker_pid(conn: sqlite3.Connection, task_id: str, run_id: int, pid: int, *, claim_lock: Optional[str] = None) -> bool:
    """Worker-side half of ``_set_worker_pid``: fill a missing pid on a live run, or return False if reclaimed."""
    sel = "SELECT status, current_run_id, worker_pid, claim_lock FROM tasks WHERE id = ?"
    def _live(r) -> bool:
        return (r is not None and r["status"] == "running" and r["current_run_id"] == int(run_id)
                and (claim_lock is None or r["claim_lock"] == claim_lock))
    row = conn.execute(sel, (task_id,)).fetchone()
    if not _live(row):
        return False
    host = _kb._host_prefix()
    if row["worker_pid"] is not None or not (row["claim_lock"] or "").startswith(host):
        return True
    started_at = _process_fingerprint(int(pid)) or UNVERIFIED_WORKER_FINGERPRINT
    with _kb.write_txn(conn):
        row = conn.execute(sel, (task_id,)).fetchone()
        if not _live(row):
            return False
        if row["worker_pid"] is None and (row["claim_lock"] or "").startswith(host):
            conn.execute("UPDATE tasks SET worker_pid = ?, worker_started_at = ? WHERE id = ?", (int(pid), started_at, task_id))
            conn.execute("UPDATE task_runs SET worker_pid = ?, worker_started_at = ? WHERE id = ?", (int(pid), started_at, int(run_id)))
            _kb._append_event(conn, task_id, "worker_registered", {"pid": int(pid), "started_at": started_at}, run_id=int(run_id))
    return True


def _clear_failure_counter(conn: sqlite3.Connection, task_id: str) -> None:
    """Reset the unified consecutive-failures counter.

    Called from ``complete_task`` on success. NOT called on spawn success: a
    spawn proves the worker could start, not that the run will succeed, so
    timeouts and crashes must accumulate across spawn boundaries.
    """
    with _kb.write_txn(conn):
        conn.execute(
            "UPDATE tasks SET consecutive_failures = 0, "
            "last_failure_error = NULL WHERE id = ?",
            (task_id,),
        )


def _profile_exists_fn() -> Optional[Callable[[str], bool]]:
    """``profile_exists_here``; ``None`` when unimportable and no allowlist is set (callers then trust the assignee).

    With ``kanban.dispatch_profiles`` set (#110995) the predicate also requires the
    assignee to be listed, fail-closed: a ``default`` card is only claimable by homes that
    opted in, and a set allowlist whose gate cannot be built claims nothing (#147531)."""
    try:
        from hermes_cli.profiles import normalize_profile_name
        from hermes_cli.profiles_run_elsewhere import profile_exists_here as profile_exists
    except Exception:
        if _dispatch_profile_allowlist(str) is None:
            return None
        _kb._log.warning("kanban: hermes_cli.profiles unimportable — claiming no cards", exc_info=True)
        return lambda _name: False
    allowlist = _dispatch_profile_allowlist(normalize_profile_name)
    if allowlist is None:
        return profile_exists

    def _gated(name: str) -> bool:
        try:
            canon = normalize_profile_name(name)
        except ValueError:
            return False
        return canon in allowlist and bool(profile_exists(name))

    return _gated


def _dispatch_profile_allowlist(normalize_profile_name) -> Optional[frozenset]:
    """Per-home claim allowlist ``kanban.dispatch_profiles`` (#110995).

    On a shared board (one ``kanban.db`` mounted across several Hermes homes),
    every home's ``profile_exists`` returns True for ``default`` — the root
    profile every home has — so a card assigned to ``default`` is claimable by
    every home's dispatcher. A home opts out of foreign claims by declaring
    which assignees it may claim::

        kanban:
          dispatch_profiles: ["sage", "researcher"]   # or "sage,researcher"

    Returns ``None`` only when the key is absent from the user config (upstream
    behavior: any existing profile is claimable). A present value is fail-closed:
    an empty list, ``null`` or a bare ``dispatch_profiles:`` claims nothing, and
    so does a non-mapping ``kanban`` section (a bare ``kanban:`` is absent) or an
    unreadable config (#113620, #147532) — the user layer is read without the
    ``DEFAULT_CONFIG`` merge, whose ``None`` placeholder fakes the key's presence.
    """
    try:
        from hermes_cli.config_effective import load_user_config_effective
        kanban = (load_user_config_effective(fail_closed=True) or {}).get("kanban")
        if kanban is not None and not isinstance(kanban, Mapping):
            raise TypeError(f"the `kanban` section is {type(kanban).__name__}, not a mapping")
    except Exception as exc:
        _kb._log.warning(
            "kanban: kanban.dispatch_profiles cannot be resolved (%s: %s) — this home claims no cards",
            type(exc).__name__, exc,
        )
        return frozenset()
    if not isinstance(kanban, dict) or "dispatch_profiles" not in kanban:
        return None
    raw = kanban["dispatch_profiles"]
    if raw is None or (isinstance(raw, str) and not raw.strip()):
        _kb._log.warning(
            "kanban: kanban.dispatch_profiles is present but empty — this home "
            "claims no cards; omit the key to allow any existing profile"
        )
        return frozenset()
    names = [str(n) for n in raw] if isinstance(raw, (list, tuple)) else str(raw).split(",")
    allowed = set()
    for n in names:
        try:
            allowed.add(normalize_profile_name(n))
        except ValueError:
            continue
    return frozenset(allowed)


def dispatch_profile_allowlist_summary() -> str:
    """What this home may claim, for ``hermes kanban diagnostics`` (#113620): ``any``
    (key absent; also when profiles cannot import, as the gate then stays open too),
    the sorted allowed names, or ``none (fail-closed: ...)``, as `_profile_exists_fn`."""
    try:
        from hermes_cli.profiles import normalize_profile_name
    except Exception as exc:
        if _dispatch_profile_allowlist(str) is None:
            return "any"
        return f"none (fail-closed: profiles unavailable: {exc})"
    allowlist = _dispatch_profile_allowlist(normalize_profile_name)
    if allowlist is None:
        return "any"
    if allowlist:
        return ", ".join(sorted(allowlist))
    return ("none (fail-closed: kanban.dispatch_profiles is present but names no valid "
            "profile, or the config could not be read — omit the key to allow any)")


def _has_spawnable(conn: sqlite3.Connection, status: str) -> bool:
    rows = conn.execute(
        "SELECT DISTINCT assignee FROM tasks "
        "WHERE status = ? AND assignee IS NOT NULL AND claim_lock IS NULL",
        (status,),
    ).fetchall()
    if not rows:
        return False
    profile_exists = _profile_exists_fn()
    if profile_exists is None:
        # Can't introspect — assume spawnable, preserve legacy behavior.
        return True
    return any(profile_exists(row["assignee"]) for row in rows)


def has_spawnable_ready(conn: sqlite3.Connection) -> bool:
    """True iff a ready+assigned+unclaimed task maps to a real Hermes profile.

    Lets health telemetry tell "stuck" (``0 spawned`` with spawnable work) from
    "correctly idle" (only control-plane lanes waiting on ``claim_task``). Falls
    back to "any assigned" when profiles cannot import and no allowlist is set.
    """
    return _has_spawnable(conn, "ready")


def has_spawnable_review(conn: sqlite3.Connection) -> bool:
    """:func:`has_spawnable_ready` for the review column."""
    return _has_spawnable(conn, "review")


def review_dispatch_enabled() -> bool:
    """Whether review tasks dispatch automatically. Default true (Hermes ships
    ``sdlc-review``); operators disable it for human-only review boards.
    """
    try:
        from hermes_cli.config import load_config
        return bool((load_config() or {}).get("kanban", {}).get("review_dispatch", True))
    except Exception:
        return True


# Memory-aware dispatch guard: an uncapped board once OOM'd a 1 GiB host. Two
# safeguards — a memory-DERIVED default cap when none is configured
# (``resolve_max_in_progress``) and a live memory-PRESSURE guard inside the
# tick (``_memory_pressure_level``) because a static cap can't see other
# tenants. Both fail open: non-Linux / read error → no cap / "unknown".

# Assumed per-worker footprint for the derived cap; deliberately conservative
# so the cap errs toward fewer workers on small VMs.
MEMORY_GUARD_MB_PER_WORKER = 512

# Derived default bounds: never below 2 (smallest VM must still progress),
# never above 8 (more fan-out must be explicit in config).
DERIVED_MAX_IN_PROGRESS_FLOOR = 2
DERIVED_MAX_IN_PROGRESS_CEILING = 8


def _system_memory_sample() -> dict:
    """Best-effort system memory snapshot (KiB values), ``{}`` when unknown.

    Local import keeps ``kanban_db`` importable without the gateway package.
    Module-level indirection is also the test seam — conftest patches this to
    ``{}`` so results don't depend on the CI runner's live memory.
    """
    try:
        from gateway.lifecycle_ledger import sample_memory
        return sample_memory() or {}
    except Exception:
        return {}


def derive_default_max_in_progress(sample: Optional[Mapping[str, Any]] = None) -> Optional[int]:
    """Memory-derived default for ``kanban.max_in_progress`` when unset:
    ``clamp(MemTotal / MEMORY_GUARD_MB_PER_WORKER, FLOOR, CEILING)``. Returns
    ``None`` (no cap) when total memory is unknown, so macOS/Windows dev
    machines are unaffected.
    """
    if sample is None:
        sample = _system_memory_sample()
    total_kib = sample.get("mem_total_kib")
    if isinstance(total_kib, bool) or not isinstance(total_kib, int) or total_kib <= 0:
        return None
    workers = (total_kib // 1024) // MEMORY_GUARD_MB_PER_WORKER
    return max(DERIVED_MAX_IN_PROGRESS_FLOOR, min(workers, DERIVED_MAX_IN_PROGRESS_CEILING))


def resolve_max_in_progress(configured: Optional[int]) -> Optional[int]:
    """Effective global concurrency cap: explicit config wins, else the
    memory-derived default. All config-parsing callers route through this so
    both paths agree.
    """
    if configured is not None:
        return configured
    return derive_default_max_in_progress()


def _kanban_config() -> dict:
    try:
        from hermes_cli.config import load_config
        section = (load_config() or {}).get("kanban")
    except Exception:  # health: allow BLE001 -- an unreadable config must not stop a dispatch tick
        return {}
    return section if isinstance(section, dict) else {}


def resolve_dispatch_caps(max_spawn: Optional[int] = None) -> dict:
    """Configured ``dispatch_once`` caps (``None`` = uncapped) for every manual entry point (#143222)."""
    cfg = _kanban_config()  # explicit max_spawn (--max / ?max=) replaces kanban.max_spawn only
    if max_spawn is None and type(raw_spawn := cfg.get("max_spawn")) is int:
        max_spawn = raw_spawn  # 0 pauses spawning, as the gateway reads it; a bool is a typo, not a cap
    return {"max_spawn": max_spawn,
            "max_in_progress": resolve_max_in_progress(_positive_int(cfg.get("max_in_progress"), 0) or None),
            "max_in_progress_per_profile": _positive_int(cfg.get("max_in_progress_per_profile"), 0) or None,
            "default_assignee": a.strip() or None if isinstance(a := cfg.get("default_assignee"), str) else None}


def count_running_tasks(conn: sqlite3.Connection) -> int:
    """Number of tasks in ``status='running'``.

    Used by the multi-board sweep to count OTHER boards' workers against the
    host-level budget — the memory-derived cap bounds the machine, not the
    board. Fails open to 0 so a broken board doesn't brick dispatch on healthy ones.
    """
    try:
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM tasks WHERE status = 'running'"
            ).fetchone()[0]
        )
    except Exception:
        return 0


def count_running_tasks_other_boards(board: Optional[str] = None) -> int:
    """Total ``running`` tasks across every board EXCEPT ``board``.

    Caps bound the HOST, but each board's tick only sees its own DB; without
    this a derived cap of N gets multiplied by the number of active boards.
    Boards are matched by resolved DB path, so ``HERMES_KANBAN_DB`` (pins every
    board to one file) yields 0. Fails open per board.
    """
    try:
        current_path = str(_kb.kanban_db_path(board=board).expanduser().resolve())
    except Exception:
        current_path = None
    try:
        boards = _kb.list_boards(include_archived=False)
    except Exception:
        return 0
    total = 0
    for meta in boards:
        slug = meta.get("slug") or _kb.DEFAULT_BOARD
        try:
            path = _kb.kanban_db_path(board=slug).expanduser()
            resolved = str(path.resolve())
            if current_path is not None and resolved == current_path:
                continue
            if not path.exists():
                continue
            other = _kbc.connect(board=slug)
            try:
                total += count_running_tasks(other)
            finally:
                with contextlib.suppress(Exception):
                    other.close()
        except Exception:
            continue
    return total


def count_running_tasks_by_profile_other_boards(
    board: Optional[str] = None, assignee: Optional[str] = None,
) -> dict[str, int]:
    """Running-task counts per assignee across every board EXCEPT ``board``.

    The per-profile cap bounds ONE profile on the whole HOST (#21582), exactly
    like ``max_in_progress`` bounds the machine: each board's tick only sees
    its own DB, so counting locally multiplied the cap by the number of
    active boards and let one profile run N workers across N boards (S1).
    Same enumeration as :func:`count_running_tasks_other_boards` — boards
    matched by resolved DB path, ``HERMES_KANBAN_DB`` pins collapse to zero,
    and a broken/failed board fails open (its workers simply don't count)
    rather than bricking dispatch on healthy boards.

    ``assignee`` narrows the per-board query to one profile; the reservation
    path (:func:`_host_running_for_profile`) uses it to recount a single
    profile inside the cap lock instead of paying for every assignee.
    """
    try:
        current_path = str(_kb.kanban_db_path(board=board).expanduser().resolve())
    except Exception:
        current_path = None
    try:
        boards = _kb.list_boards(include_archived=False)
    except Exception:
        return {}
    counts: dict[str, int] = {}
    for meta in boards:
        slug = meta.get("slug") or _kb.DEFAULT_BOARD
        try:
            path = _kb.kanban_db_path(board=slug).expanduser()
            resolved = str(path.resolve())
            if current_path is not None and resolved == current_path:
                continue
            if not path.exists():
                continue
            other = _kbc.connect(board=slug)
            try:
                query = (
                    "SELECT assignee, COUNT(*) AS n FROM tasks "
                    "WHERE status = 'running' AND assignee IS NOT NULL"
                )
                params: tuple = ()
                if assignee is not None:
                    query += " AND assignee IS ?"
                    params = (assignee,)
                query += " GROUP BY assignee"
                for prow in other.execute(query, params):
                    row_assignee = prow["assignee"]
                    counts[row_assignee] = counts.get(row_assignee, 0) + int(prow["n"])
            finally:
                with contextlib.suppress(Exception):
                    other.close()
        except Exception:
            continue
    return counts


def _host_running_for_profile(
    conn: sqlite3.Connection, board: Optional[str], assignee: str,
) -> int:
    """FRESH host-wide ``running`` count for one assignee, for the cap reservation.

    Read inside :func:`_kbc._profile_cap_lock` and therefore AFTER any claim
    another board committed: the tick's pre-computed ``per_profile_running``
    snapshot is taken before those claims, so trusting it here is exactly the
    TOCTOU the reservation closes. Local count first (cheap, this board), then
    the other boards' enumeration, which fails open per board.
    """
    try:
        local = int(
            conn.execute(
                "SELECT COUNT(*) FROM tasks "
                "WHERE status = 'running' AND assignee IS ?",
                (assignee,),
            ).fetchone()[0]
        )
    except Exception:
        local = 0
    return local + count_running_tasks_by_profile_other_boards(board, assignee=assignee).get(assignee, 0)


def _memory_pressure_level(sample: Optional[Mapping[str, Any]] = None) -> str:
    """Classify system memory pressure: ok/elevated/critical/unknown.

    Reuses :func:`gateway.memory_status.classify_pressure` so "critical" matches
    the dashboard banner and lifecycle-ledger OOM heuristics. ``unknown``
    (non-Linux, read failure) imposes no restriction — never brick dispatch
    where /proc is unavailable.
    """
    if sample is None:
        sample = _system_memory_sample()
    if not sample:
        return "unknown"
    try:
        from gateway.memory_status import classify_pressure
        return classify_pressure(sample.get("mem_available_kib"), sample.get("mem_total_kib"))
    except Exception:
        return "unknown"


def dispatch_once(
    conn: sqlite3.Connection,
    *,
    spawn_fn=None,
    ttl_seconds: Optional[int] = None,
    dry_run: bool = False,
    max_spawn: Optional[int] = None,
    max_in_progress: Optional[int] = None,
    failure_limit: int = DEFAULT_FAILURE_LIMIT,
    stale_timeout_seconds: int = 0,
    board: Optional[str] = None,
    default_assignee: Optional[str] = None,
    max_in_progress_per_profile: Optional[int] = None,
    reconcile_orphans: bool = True,
    profile_availability: Optional[Mapping[str, Any]] = None,
    ) -> DispatchResult:
    """Run one dispatcher tick under the board's single-writer lock.

    Wraps :func:`_dispatch_once_locked` in the non-blocking :func:`_dispatch_tick_lock`
    so two dispatchers on one ``kanban.db`` never race a write tick on WAL
    frames. The loser returns an empty ``DispatchResult`` with
    ``skipped_locked=True`` and writes nothing; the lock is keyed on the
    resolved DB path so unrelated boards tick in parallel.

    ``max_in_progress_per_profile`` is the operator-wide DEFAULT per-profile
    cap; each assignee's own ``kanban.max_in_progress_per_profile`` overrides
    it (S1) and the counting is host-wide across every board — no profile may
    ever hold more workers than its cap, however many boards are active.

    ``profile_availability`` is the raw ``kanban.availability`` mapping
    (K-A4): profiles declaring an ``unavailable_until`` instant are not spawned
    until it passes. Parsed once per tick; fail-safe (an unparsable entry is
    dropped, never a board-wide hold).
    """
    def _locked_tick() -> DispatchResult:
        return _dispatch_once_locked(
            conn,
            spawn_fn=spawn_fn,
            ttl_seconds=ttl_seconds,
            dry_run=dry_run,
            max_spawn=max_spawn,
            max_in_progress=max_in_progress,
            failure_limit=failure_limit,
            stale_timeout_seconds=stale_timeout_seconds,
            board=board,
            default_assignee=default_assignee,
            max_in_progress_per_profile=max_in_progress_per_profile,
            reconcile_orphans=reconcile_orphans,
            profile_availability=profile_availability,
        )

    try:
        db_path = _kb.kanban_db_path(board=board)
    except Exception:
        # Must not lose the tick — fall through to an unguarded dispatch.
        result = _locked_tick()
        _kb._fire_dispatch_tick_hook(result, board=board, dry_run=dry_run)
        return result
    with _kbc._dispatch_tick_lock(db_path) as held:
        if not held:
            result = DispatchResult(skipped_locked=True)
        else:
            result = _locked_tick()
            # Still under the dispatch lock: periodic PASSIVE WAL checkpoint.
            _kbc._maybe_checkpoint_wal(conn, db_path)
    # Lock released. Fire the tick observer strictly OUTSIDE the critical
    # section: a slow subscriber must never stall a sibling dispatcher's tick.
    _kb._fire_dispatch_tick_hook(result, board=board, dry_run=dry_run)
    return result


def _call_spawn_fn(spawn_fn, task: Task, workspace: str, board: Optional[str]) -> Optional[int]:
    """Back-compat: older spawn_fn signatures (and test stubs) accept only
    ``(task, workspace)``; pass ``board`` only when the callable supports it."""
    import inspect
    try:
        sig = inspect.signature(spawn_fn)
        if "board" in sig.parameters:
            return spawn_fn(task, workspace, board=board)
        return spawn_fn(task, workspace)
    except (TypeError, ValueError):
        return spawn_fn(task, workspace)


def _bump_profile_running(
    per_profile_running: dict[str, int],
    per_profile_cap_for: Optional[Callable[[Optional[str]], Optional[int]]],
    name: Optional[str],
) -> None:
    """Track one more worker for an assignee inside this tick's running counts.

    Later rows in the same tick must respect the cap on top of what this tick
    already spawned (subsequent ticks recount from the DB). Only tracked when
    the profile HAS a cap, so an uncapped board grows no shadow counter.
    """
    if per_profile_cap_for is None or not name:
        return
    if per_profile_cap_for(name) is None:
        return
    per_profile_running[name] = per_profile_running.get(name, 0) + 1


def _claim_and_spawn_lane_row(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    assignee: str,
    result: DispatchResult,
    *,
    lane: str,
    ttl_seconds: Optional[int],
    board: Optional[str],
    failure_limit: int,
    spawn_fn,
    per_profile_cap_for: Optional[Callable[[Optional[str]], Optional[int]]],
    per_profile_running: dict[str, int],
) -> bool:
    """Claim one row (CAS) and spawn its worker; False when the claim was lost.

    Split out of :func:`_dispatch_lane_task` so a caller can hold the profile's
    reservation lock across BOTH the claim and the cap check that preceded it:
    the reservation is only sound if nothing claims in between. The claim itself
    stays the existing CAS (``claim_task`` / ``claim_review_task``); losing it
    means another dispatcher committed first, which the recount inside the lock
    has already priced in.
    """
    task_id = row["id"]
    claim = _kb.claim_review_task if lane == "review" else _kb.claim_task  # reassigned since the gates: CAS loses (#147534)
    claimed = claim(conn, task_id, ttl_seconds=ttl_seconds, expect_assignee=assignee)
    if claimed is None:
        return False
    # O4: a card without an explicit cap gets its type default now (45 min code,
    # 20 min review/audit, 45 min research), persisted once so the worker prompt, the
    # terminal timeout and enforce_max_runtime all agree. The type comes from the
    # DISPATCH LANE — the claimed row is already 'running' post-claim, so its
    # status must never drive the cap — and an audit-labelled card resolves to the
    # 20-minute review cap. An explicit max_runtime_seconds is kept verbatim.
    limit, source = _kcp.runtime_limit(
        claimed.max_runtime_seconds, lane, claimed.body
    )
    if claimed.max_runtime_seconds != limit:
        with _kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET max_runtime_seconds = ? "
                "WHERE id = ? AND max_runtime_seconds IS NULL",
                (limit, task_id),
            )
            _kb._append_event(
                conn, task_id, "runtime_default_applied",
                {"limit_seconds": limit, "source": source},
            )
        claimed.max_runtime_seconds = limit
    isolated_event: Optional[dict] = None
    isolated_base: Optional[str] = None
    try:
        resolved_branch_name = None
        if claimed.workspace_kind == "worktree":
            workspace, resolved_branch_name = _kbw._resolve_worktree_workspace(claimed, board=board)
        else:
            workspace = _kbw.resolve_workspace(claimed, board=board)
        # K-A3: a code card whose declared workspace identifies a git repo runs
        # in its own <repo>/.worktrees/<id> worktree with the explicit base
        # recorded, not in the shared checkout. None keeps the workspace
        # resolved above (no repo identifiable, not a code card, no path
        # declared); a declared snapshot is overlaid into the worktree. Raises
        # when the base turned dirty between the preflight and this claim.
        isolation = _kci.resolve_isolation(
            claimed, workspace,
            contract=parse_contract(claimed.body),
            board_default=_board_default_workdir(board),
            resolved_branch=resolved_branch_name,
        )
        if isolation is not None:
            workspace = isolation.worktree
            resolved_branch_name = isolation.branch or resolved_branch_name
            isolated_base = isolation.base or None
            isolated_event = {
                "repo_root": str(isolation.repo_root),
                "worktree": str(isolation.worktree),
                "branch": isolation.branch,
                "base": isolation.base,
                "mode": isolation.mode,
                "snapshot": [dict(entry) for entry in isolation.snapshot],
            }
    except Exception as exc:
        if _record_task_failure(
            conn, claimed.id, f"workspace: {exc}",
            outcome="spawn_failed", failure_limit=failure_limit, release_claim=True, end_run=True,
        ):
            result.auto_blocked.append(claimed.id)
        return False
    _kbw.set_workspace_path(conn, claimed.id, str(workspace))
    if claimed.workspace_kind == "worktree" or isolated_event is not None:
        _kbw.set_branch_name(conn, claimed.id, resolved_branch_name or (claimed.branch_name or "").strip() or f"wt/{claimed.id}")
        if claimed.workspace_kind != "worktree":
            # The card now lives in a linked worktree, so completion's cleanup
            # reaps it as one instead of preserving a shared dir forever.
            _kbw.set_workspace_kind(conn, claimed.id, "worktree")
    if isolated_event is not None:
        if isolated_base:
            _kbw.set_worktree_base(conn, claimed.id, isolated_base)
        with _kb.write_txn(conn):
            _kb._append_event(conn, claimed.id, "worktree_isolated", isolated_event)
    _kbw._maybe_emit_scratch_tip(conn, claimed.id, claimed.workspace_kind)
    # K-O2: the isolated worktree the worker is about to receive must compile.
    # The pre-claim gate checked the declared tree; this re-checks the final
    # path (a snapshot overlay may have just changed it). If it still does not
    # compile, release the claim through the host-level spawn-refusal path:
    # no failure counter, no gave_up, the run is closed, the card goes back to
    # its lane and the next tick re-checks it - no worker was spawned.
    runtime_refusal = _kcr.runtime_refusal(
        claimed.body, claimed.workspace_kind, workspace,
        board_default=_board_default_workdir(board),
    )
    if runtime_refusal is not None:
        _record_task_failure(
            conn, claimed.id,
            runtime_refusal["error"],
            outcome=_kcr.RUNTIME_NOT_IMPORTABLE,
            release_claim=True, end_run=True, infrastructure=True,
        )
        result.runtime_blocked.append((claimed.id, str(runtime_refusal.get("file") or "")))
        return False
    if lane == "review":
        # Force-load sdlc-review; the kanban lifecycle is already in every
        # worker's system prompt via KANBAN_GUIDANCE.
        claimed.skills = list(dict.fromkeys([*(claimed.skills or []), "sdlc-review"]))
    try:
        pid = (spawn_fn if spawn_fn is not None else _default_spawn)(claimed, str(workspace), board=board)
        if pid:
            _set_worker_pid(conn, claimed.id, int(pid), run_id=claimed.current_run_id, claim_lock=claimed.claim_lock)
        # Fires AFTER the PID (when reported) is durably persisted. Best-effort.
        _kb._fire_worker_spawned_hook(conn, claimed, str(workspace), pid, board=board)
        # consecutive_failures is deliberately NOT reset here: resetting on
        # spawn would let a task that keeps timing out loop forever. Cleared
        # only on successful completion (complete_task).
        result.spawned.append((claimed.id, claimed.assignee or "", str(workspace)))
        _bump_profile_running(per_profile_running, per_profile_cap_for, claimed.assignee)
        return True
    except Exception as exc:
        from hermes_cli.kanban_worker_preflight import ProfileConfigUnavailable
        from gateway.systemd_scope import RestartSafeScopeUnavailable

        # The host refused the spawn (no restart-safe scope) or the config backend could not serve
        # the profile: nothing about the card ran, so it must not spend its retry budget (#114720).
        infrastructure = isinstance(exc, (RestartSafeScopeUnavailable, ProfileConfigUnavailable))
        if infrastructure:
            _kb._log.warning("kanban dispatcher: spawn of %s deferred, host cannot place the worker: %s", claimed.id, exc)
        if _record_task_failure(
            conn, claimed.id, str(exc),
            outcome="spawn_failed", failure_limit=failure_limit, release_claim=True, end_run=True,
            infrastructure=infrastructure,
        ):
            result.auto_blocked.append(claimed.id)
        return False


def _record_respawn_guarded(
    conn: sqlite3.Connection, task_id: str, guard_reason: str, *, dry_run: bool,
) -> None:
    """Deduplicated ``respawn_guarded`` task event.

    Both the direct spawn path and the reserved (per-profile-cap) path defer a
    respawn-guarded task; the event names the reason so ``hermes kanban tail``
    explains the stall in place. The write dedups on the last
    ``respawn_guarded`` event (payload-equality, this file's convention): a
    stable reason is not re-appended every tick, a changed reason re-arms.
    Dry-run ticks report on ``result`` only and write nothing.
    """
    if dry_run:
        return
    with _kb.write_txn(conn):
        payload = {"reason": guard_reason}
        last = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'respawn_guarded' "
            "ORDER BY created_at DESC, id DESC LIMIT 1", (task_id,)).fetchone()
        if not (last is not None and last["payload"] == _kb._json_or_null(payload)):
            _kb._append_event(conn, task_id, "respawn_guarded", payload)


def _dispatch_lane_task_reserved(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    assignee: str,
    result: DispatchResult,
    *,
    lane: str,
    ttl_seconds: Optional[int],
    board: Optional[str],
    failure_limit: int,
    spawn_fn,
    cap: int,
    per_profile_cap_for: Optional[Callable[[Optional[str]], Optional[int]]],
    per_profile_running: dict[str, int],
) -> bool:
    """Reserve the per-profile slot, then claim and spawn — as ONE step (S1).

    ``per_profile_running`` is a HOST-wide snapshot read at tick start, so a
    check against it followed by a claim left a window: any dispatcher on any
    other board (its own dispatch lock, its own tick) could claim a worker for
    the same assignee in between, and with ``cap=1`` both ticks then claimed —
    the profile ran two workers (the S1 TOCTOU). Here the whole read-decide-claim
    sequence runs inside ``_kbc._profile_cap_lock(assignee)``, the one lock
    shared by every board for that assignee, so the recount sees whatever the
    winner committed and this row is deferred instead of overshooting.

    Losing the lock (another process holding it past the deadline) defers the
    row: spawning on a count that cannot be trusted is what the reservation
    exists to prevent, and a next tick costs one dispatch interval.
    """
    task_id = row["id"]
    with _kbc._profile_cap_lock(assignee) as cap_lock_held:
        if not cap_lock_held:
            result.skipped_cap_lock.append(task_id)
            return False
        current = _host_running_for_profile(conn, board, assignee)
        if current >= cap:
            per_profile_running[assignee] = current
            result.skipped_per_profile_capped.append((task_id, assignee, current))
            return False
        per_profile_running[assignee] = current
        # Respawn guard (bounded successor of the K-A1 review finding
        # t_0b0c0173): this path used to claim+spawn a task the respawn guard
        # has put in cooldown, because it only ever priced the cap. With a
        # cap configured, a cooled-down task re-spawned on the very next tick
        # through the reservation while the direct path deferred it. The check
        # runs under the cap lock, AFTER the under-cap recount: a task at cap
        # still buckets skipped_per_profile_capped (cap precedence kept), and
        # an under-cap but guarded task is deferred here — no claim, no spawn,
        # no slot consumed.
        guard_reason = check_respawn_guard(conn, task_id, lane=lane)
        if guard_reason is not None:
            result.respawn_guarded.append((task_id, guard_reason))
            _record_respawn_guarded(conn, task_id, guard_reason, dry_run=False)
            return False
        return _claim_and_spawn_lane_row(
            conn, row, assignee, result,
            lane=lane, ttl_seconds=ttl_seconds, board=board, failure_limit=failure_limit,
            spawn_fn=spawn_fn, per_profile_cap_for=per_profile_cap_for,
            per_profile_running=per_profile_running,
        )


def _board_default_workdir(board: Optional[str]) -> str:
    """The board's ``default_workdir`` (a git repo for K-A3 isolation), or ""."""
    try:
        slug = board or _kb.get_current_board()
        return (_kb.read_board_metadata(slug).get("default_workdir") or "").strip()
    except Exception:
        return ""


def _preflight_gate(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    result: DispatchResult,
    *,
    dry_run: bool,
    board: Optional[str] = None,
) -> bool:
    """K-A1/K-A3/O2: refuse to claim a card whose contract or tree is broken.

    Read-only checks, run BEFORE the claim (no claim, no spawn, no worker, no
    directory created): a declared ``dir`` workspace that does not exist on
    this host, a ``Preflight: code`` card with no ``Test command:`` line, a
    code card whose declared workspace identifies a git repo carrying
    uncommitted diffs that would be silently dropped from the base of its
    isolated worktree (K-A3 ``dirty_base`` - refused unless the card declares a
    snapshot), and - K-O2 - a card whose declared Python does not compile, so
    a worker is never spawned on a broken tree and no retry budget is spent.

    The refusal is structured - a deduplicated task event (``preflight_refused``
    for the contract, ``runtime_not_importable`` with file + first error for
    the tree) plus the matching ``result`` bucket - so ``tail``/diagnostics
    name the fix while the card waits in its lane; fixing the tree/card makes
    the next tick spawn it. Dry-run ticks report on ``result`` without writing
    the event. Returns True when the caller must skip the lane task.
    """
    refusal = _preflight_check(row["body"], row["workspace_kind"], row["workspace_path"])
    if refusal is None:
        refusal = _kci.isolation_preflight(
            row["body"], row["workspace_kind"], row["workspace_path"],
            board_default=_board_default_workdir(board),
        )
    if refusal is None:
        # K-O2: the Python the card would work on does not compile. Refuse
        # before the claim: no claim, no run row, no worker, no failure.
        refusal = _kcr.runtime_refusal(
            row["body"], row["workspace_kind"], row["workspace_path"],
            board_default=_board_default_workdir(board),
        )
    if refusal is None:
        return False
    if refusal.get("code") == _kcr.RUNTIME_NOT_IMPORTABLE:
        result.runtime_blocked.append((row["id"], str(refusal.get("file") or "")))
        kind = _kcr.RUNTIME_NOT_IMPORTABLE
    else:
        result.preflight_blocked.append((row["id"], str(refusal.get("code") or "")))
        kind = "preflight_refused"
    _record_refusal_once(conn, row["id"], kind, refusal, dry_run=dry_run)
    return True


def _record_refusal_once(
    conn: sqlite3.Connection,
    task_id: str,
    kind: str,
    refusal: dict,
    *,
    dry_run: bool,
) -> None:
    """Deduplicated refusal event: one row per distinct refusal payload.

    Compared against the last event of *kind*, not the absolute last event, so
    an unrelated comment/manual unblock in between does not re-arm a duplicate
    row; a dry run reports on ``result`` without writing anything.
    """
    if dry_run:
        return
    with _kb.write_txn(conn):
        last = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? "
            "AND kind = ? ORDER BY created_at DESC, id DESC LIMIT 1",
            (task_id, kind),
        ).fetchone()
        if not (last is not None and last["payload"] == _kb._json_or_null(refusal)):
            _kb._append_event(conn, task_id, kind, refusal)


# ---------------------------------------------------------------------------
# K-O1 — one writer at a time per shared Git repo (plan Phase 1, Task 3)
# ---------------------------------------------------------------------------

WRITER_BUSY_EVENT = "writer_busy"

# K-O6 — a ready card whose assignee is not a live profile of this home. The
# dispatcher never spawns it; the board event names the missing assignee so
# ``show``/``tail`` and ``hermes kanban doctor`` explain the card in place
# (#122422, renamed from the historical ``skipped_nonspawnable`` event).
UNKNOWN_ASSIGNEE_EVENT = "unknown_assignee"

# Host-wide reservation lock per canonical repo root. Bounded acquire on
# purpose, exactly like ``_kbc._profile_cap_lock``: the critical section is
# one bounded DB recount plus one claim+spawn, so a healthy holder is back
# within seconds while a wedged one must not stall sibling writers forever.
_REPO_WRITER_LOCK_TIMEOUT_SECONDS = 5.0
_REPO_WRITER_LOCK_POLL_SECONDS = 0.02
_REPO_WRITER_LOCK_DIRNAME = "writers"


def _repo_lock_key(repo_root: str) -> str:
    """Normalized, case-insensitive key for one canonical repo root.

    Git prints Windows paths with forward slashes and either drive case;
    the lock file and the blocker comparison must treat all spellings of
    the same checkout as one repo, or the gate forks into per-spelling
    locks that no longer serialize.
    """
    try:
        return os.path.normcase(str(Path(repo_root).resolve()))
    except OSError:
        return os.path.normcase(repo_root)


@contextlib.contextmanager
def _repo_writer_lock(repo_key: str):
    """Host-wide single-writer reservation lock for ONE canonical Git repo.

    Same two layers and rationale as :func:`_kbc._profile_cap_lock` (whose
    sanitizing/gate/file-lock primitives are reused): a process-wide
    reentrant thread gate, then the advisory file lock under the shared
    kanban home (``<kanban home>/kanban/writers/``) for the cross-process
    half — a gateway dispatcher on one board and ``hermes kanban dispatch``
    on another share the repo, so they must share the lock. Holding it
    across the busy recount AND the claim makes the pair atomic: the loser
    re-reads the running-writer set, sees the winner's committed ``running``
    row, and defers. Losing either layer past the deadline yields ``False``
    and the caller defers without consuming the retry budget. Degrades to a
    held no-op when the lock file cannot be created (read-only FS) — a probe
    failure must never brick dispatch.

    Acquired INSIDE the board's dispatch lock, and only ever WRAPS the
    per-profile cap lock (writer -> cap), so the order has no cycle.
    """
    try:
        writers_dir = _kb.kanban_home() / "kanban" / _REPO_WRITER_LOCK_DIRNAME
    except Exception:
        # No resolvable home: nothing to key a host-wide lock on.
        yield True
        return
    key = _kbc._profile_cap_lock_key(repo_key)
    gate = _kbc._profile_cap_thread_lock(f"writer:{key}")
    gate_acquired, reentrant = gate.acquire(_REPO_WRITER_LOCK_TIMEOUT_SECONDS)
    if not gate_acquired:
        yield False
        return
    if reentrant:
        # Same thread, nested use (two same-repo rows in one tick): this
        # thread already holds the lock, and a second handle on the lock
        # file would conflict with itself (Windows byte-range locks
        # conflict across handles inside one process; POSIX flock is per
        # open-file description). The outer frame releases both.
        try:
            yield True
        finally:
            gate.release()
        return
    handle = None
    acquired = False
    try:
        try:
            lock_path = writers_dir / f"writer-{key}.lock"
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            handle = lock_path.open("a+b")

            def _try_lock() -> bool:
                try:
                    return _kbc._try_lock_nb(handle)
                except (OSError, AttributeError):
                    # POSIX reports contention as BlockingIOError, Windows
                    # (msvcrt) as EACCES — both are "held elsewhere", neither
                    # is a reason to give up the reservation outright.
                    return False

            acquired = poll_until(
                _try_lock, _REPO_WRITER_LOCK_TIMEOUT_SECONDS, _REPO_WRITER_LOCK_POLL_SECONDS,
            )
        except OSError:
            # Can't even open the lock file (permissions, read-only FS):
            # degrade to a no-op so a probe failure never blocks dispatch.
            acquired = True
            handle = None
        try:
            yield acquired
        finally:
            if handle is not None:
                try:
                    if acquired:
                        _kbc._unlock(handle)
                except (OSError, AttributeError):
                    pass
                finally:
                    handle.close()
    finally:
        gate.release()


def _memoized_repo_root(memo: dict, path: str) -> Optional[str]:
    """Cached ``_kci.repo_root_for`` — one git probe per distinct path per
    tick (the memo lives for one ``dispatch_once`` pass only, so a path that
    gains or loses its repo mid-process is re-probed on the next tick)."""
    if path in memo:
        return memo[path]
    try:
        root = _kci.repo_root_for(path)
    except Exception:
        root = None
    memo[path] = str(root) if root is not None else None
    return memo[path]


def _writer_repo_key(
    row: sqlite3.Row,
    board: Optional[str],
    memo: Optional[dict],
) -> Optional[tuple[str, str]]:
    """``(lock_key, repo_root)`` for a ready card that would WRITE to a shared
    Git repo, else ``None``.

    A card is a writer only when its contract declares ``Preflight: code``
    (K-A1's marker — the deterministic writer signal; legacy marker-less
    cards keep today's behaviour). The repo resolves through K-A3's probe —
    the declared workspace, else the board's ``default_workdir``, mirroring
    :func:`_kci.resolve_isolation` — so the key is the canonical MAIN root,
    identical for the source checkout and every linked worktree under it.
    ``None`` = not a writer, or no repo identifiable: today's behaviour, no
    gate.
    """
    if parse_contract(row["body"]).get("mode") != "code":
        return None
    kind = str(row["workspace_kind"] or "scratch")
    declared = (row["workspace_path"] or "").strip()
    if kind != "worktree" and not declared:
        return None  # scratch: generated at claim time, nothing shared
    path = declared or _board_default_workdir(board)
    if not path:
        return None
    root = _memoized_repo_root(memo if memo is not None else {}, path)
    if root is None:
        return None
    return _repo_lock_key(root), root


def _running_writer_blocker(
    conn: sqlite3.Connection,
    lock_key: str,
    memo: Optional[dict],
    *,
    board: Optional[str] = None,
) -> Optional[dict]:
    """The running code card writing to ``lock_key``, or ``None``.

    One bounded DB query over running rows (the tick's reclaim phase has
    already requeued crashed/stale ones before the spawn loop), each resolved
    through the same per-tick probe memo: a code card claimed into a K-A3
    worktree resolves to the same main root as its source checkout, which is
    what makes the lock per repo rather than per checkout. A running card
    that does not declare ``Preflight: code`` (review, readonly) never
    blocks — reads stay parallel.

    The repo is shared HOST-wide, so the sweep then covers every OTHER
    board's running rows — the same host-wide shape and fail-open-per-board
    policy as the per-profile cap's recount. A stale row on another board is
    released by THAT board's reclaim phase, exactly like the cap.
    """
    mem = memo if memo is not None else {}
    rows = conn.execute(
        "SELECT id, current_run_id, body, workspace_path FROM tasks "
        "WHERE status = 'running' AND workspace_path IS NOT NULL"
    ).fetchall()
    for r in rows:
        if parse_contract(r["body"]).get("mode") != "code":
            continue
        path = (r["workspace_path"] or "").strip()
        if not path:
            continue
        root = _memoized_repo_root(mem, path)
        if root is not None and _repo_lock_key(root) == lock_key:
            return {"task_id": r["id"], "run_id": r["current_run_id"]}
    for other_id, other_run, other_body, other_path in _other_board_running_rows(board):
        if parse_contract(other_body).get("mode") != "code":
            continue
        path = (other_path or "").strip()
        if not path:
            continue
        root = _memoized_repo_root(mem, path)
        if root is not None and _repo_lock_key(root) == lock_key:
            return {"task_id": other_id, "run_id": other_run}
    return None


def _other_board_running_rows(
    board: Optional[str],
) -> Iterable[tuple[str, Optional[int], Optional[str], Optional[str]]]:
    """Running rows on every board except *board*, fail-open per board.

    Same enumeration as :func:`count_running_tasks_by_profile_other_boards`
    (boards matched by resolved DB path, a broken board skipped, the pin case
    collapsing to the current path). This tick never writes other boards, so
    the sweep is stable for the tick's duration.
    """
    try:
        current_path = str(_kb.kanban_db_path(board=board).expanduser().resolve())
    except Exception:
        current_path = None
    try:
        boards = _kb.list_boards(include_archived=False)
    except Exception:
        return
    for meta in boards:
        slug = meta.get("slug") or _kb.DEFAULT_BOARD
        try:
            path = _kb.kanban_db_path(board=slug).expanduser()
            if current_path is not None and str(path.resolve()) == current_path:
                continue
            if not path.exists():
                continue
            other = _kbc.connect(board=slug)
            try:
                for r in other.execute(
                    "SELECT id, current_run_id, body, workspace_path FROM tasks "
                    "WHERE status = 'running' AND workspace_path IS NOT NULL"
                ):
                    yield (r["id"], r["current_run_id"], r["body"], r["workspace_path"])
            finally:
                with contextlib.suppress(Exception):
                    other.close()
        except Exception:
            continue


def _record_writer_busy_event(
    conn: sqlite3.Connection, task_id: str, repo_root: str, blocker: dict,
) -> None:
    """Deduplicated ``writer_busy`` event (payload-equality dedup, like the
    preflight/availability gates): a repeat only when the blocker changes."""
    payload = {
        "repo_root": repo_root,
        "blocking_task_id": blocker["task_id"],
        "blocking_run_id": blocker["run_id"],
    }
    with _kb.write_txn(conn):
        last = conn.execute(
            "SELECT payload FROM task_events WHERE task_id = ? "
            "AND kind = ? ORDER BY created_at DESC, id DESC LIMIT 1",
            (task_id, WRITER_BUSY_EVENT)).fetchone()
        if not (last is not None and last["payload"] == _kb._json_or_null(payload)):
            _kb._append_event(conn, task_id, WRITER_BUSY_EVENT, payload)


def _record_unknown_assignee(
    conn: sqlite3.Connection, task_id: str, assignee: str,
) -> None:
    """Append the one-shot ``unknown_assignee`` event for a non-spawnable card.

    The condition never expires on its own, so it is written once per card: a
    repeat only when something else happened on the card since (reassign,
    comment) — not one row per tick forever, and not one row per foreign home
    per tick on a shared board (#122422, #101015). The dedupe keys on the event
    kind AND the payload, so reassigning to a different missing profile still
    rewrites it; a dry-run tick writes nothing.

    The event classifies the card ``capability`` (a missing profile or
    registration, not a decision for Ro — see
    :func:`kanban_diagnostics._rule_unknown_assignee`), so the classification
    travels with the payload and ``block_review(kind="capability")`` agrees on
    both the review and ready lanes.
    """
    payload = _kb._json_or_null({"assignee": assignee, "classification": "capability"})
    last = conn.execute(
        "SELECT kind, payload FROM task_events WHERE task_id = ? "
        "ORDER BY created_at DESC, id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    if last is not None and last["kind"] == UNKNOWN_ASSIGNEE_EVENT and last["payload"] == payload:
        return
    _kb._append_event(
        conn, task_id, UNKNOWN_ASSIGNEE_EVENT,
        {"assignee": assignee, "classification": "capability"},
    )


def _dispatch_lane_task(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    assignee: str,
    result: DispatchResult,
    *,
    lane: str,
    dry_run: bool,
    ttl_seconds: Optional[int],
    board: Optional[str],
    failure_limit: int,
    spawn_fn,
    per_profile_cap_for: Optional[Callable[[Optional[str]], Optional[int]]],
    per_profile_running: dict[str, int],
    availability_for: Optional[Callable[[Optional[str]], Optional[Any]]] = None,
    writer_probe_memo: Optional[dict] = None,
    ) -> bool:
    """Guard, claim, resolve the workspace and spawn one ready/review row.
    Returns True when a spawn slot was consumed (real or ``dry_run``); every
    skip is recorded on ``result``.
    """
    task_id = row["id"]
    # Non-profile assignees (control-plane lanes that pull via ``claim_task``)
    # would fail ``hermes -p <assignee>`` at startup and loop ready→crash→ready
    # forever. Bucketed apart from skipped_unassigned: the operator cannot fix
    # it by assigning a profile, and health telemetry suppresses "stuck" for it.
    profile_exists = _profile_exists_fn()
    if profile_exists is not None and not profile_exists(assignee):
        result.skipped_nonspawnable.append(task_id)
        # Per-task diagnostic so ``show``/``tail`` name the missing profile
        # instead of leaving the card in ``ready`` with zero board evidence
        # (#122422). Unlike a respawn guard the condition never expires on its
        # own, so write it once — see :func:`_record_unknown_assignee`.
        if not dry_run:
            with _kb.write_txn(conn):
                _record_unknown_assignee(conn, task_id, assignee)
        return False
    # K-A4 availability cooldown: a profile that declared itself unavailable
    # until an instant (``kanban.availability`` in the dispatching home's config) is
    # NOT spawned this tick. No claim, no spawn, no worker, no failure counted -
    # the card keeps its lane, a deduplicated ``profile_unavailable`` event names
    # the instant/reason, and a tick after the instant spawns it normally.
    # ``availability_for`` is None whenever the config parsed to no active hold,
    # so profiles without availability behave exactly as before (absent key,
    # unknown profile, all instants expired = today's behaviour).
    hold = availability_for(assignee) if availability_for is not None else None
    if hold is not None:
        result.availability_deferred.append(
            (task_id, assignee, int(hold.unavailable_until), hold.reason))
        if not dry_run:
            with _kb.write_txn(conn):
                last = conn.execute(
                    "SELECT payload FROM task_events WHERE task_id = ? "
                    "AND kind = ? ORDER BY created_at DESC, id DESC LIMIT 1",
                    (task_id, _PROFILE_UNAVAILABLE_EVENT)).fetchone()
                payload = _hold_payload(hold, assignee)
                if last is None or last["payload"] != _kb._json_or_null(payload):
                    _kb._append_event(
                        conn, task_id, _PROFILE_UNAVAILABLE_EVENT, payload)
        return False
    # K-A1 card-contract preflight: refuse a broken contract BEFORE anything
    # that can claim — including the reserved per-profile-cap branch below,
    # which claims inside its own lock. A capped assignee must not become the
    # bypass around the gate: on refusal the structured reason lands on the
    # task event, the card keeps its lane, and no claim/spawn happens
    # (dry-run included — it never claims but still reports the refusal).
    if _preflight_gate(conn, row, result, dry_run=dry_run, board=board):
            return False

    # K-O1 single-writer-per-repo gate: a READY code card whose declared
    # workspace resolves to a shared Git repo is a WRITER of that repo. While
    # another code card of the same repo is running, it defers with a
    # deduplicated ``writer_busy`` event — no claim, no spawn, no failure, no
    # ``blocked`` status. The busy recount runs INSIDE the repo's host-wide
    # writer lock together with the claim (``_dispatch_lane_task_claim``
    # below), so two boards sharing the repo cannot both win the
    # count-then-claim window — the same reservation shape as the per-profile
    # cap. Reviews and readonly cards never reach this gate (reads stay
    # parallel), and different repos take different locks.
    writer_key = (
        _writer_repo_key(row, board, writer_probe_memo) if lane == "ready" else None
    )
    if writer_key is not None:
        if dry_run:
            # Dry-run only reports what the next real tick would do; nothing
            # is claimed, so the unlocked recount stands alone.
            blocker = _running_writer_blocker(
                conn, writer_key[0], writer_probe_memo, board=board)
            if blocker is not None:
                result.writer_deferred.append(
                    (task_id, writer_key[1], blocker["task_id"]))
                return False
        else:
            with _repo_writer_lock(writer_key[0]) as writer_lock_held:
                if not writer_lock_held:
                    # Losing the lock defers WITHOUT a claim, a failure or a
                    # retry: the recount+claim it protects is one tick wide.
                    result.skipped_writer_lock.append(task_id)
                    return False
                blocker = _running_writer_blocker(
                    conn, writer_key[0], writer_probe_memo, board=board)
                if blocker is not None:
                    result.writer_deferred.append(
                        (task_id, writer_key[1], blocker["task_id"]))
                    _record_writer_busy_event(conn, task_id, writer_key[1], blocker)
                    return False
                return _dispatch_lane_task_claim(
                    conn, row, assignee, result,
                    lane=lane, dry_run=dry_run, ttl_seconds=ttl_seconds,
                    board=board, failure_limit=failure_limit, spawn_fn=spawn_fn,
                    per_profile_cap_for=per_profile_cap_for,
                    per_profile_running=per_profile_running,
                )
    return _dispatch_lane_task_claim(
        conn, row, assignee, result,
        lane=lane, dry_run=dry_run, ttl_seconds=ttl_seconds,
        board=board, failure_limit=failure_limit, spawn_fn=spawn_fn,
        per_profile_cap_for=per_profile_cap_for,
        per_profile_running=per_profile_running,
    )


def _dispatch_lane_task_claim(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    assignee: str,
    result: DispatchResult,
    *,
    lane: str,
    dry_run: bool,
    ttl_seconds: Optional[int],
    board: Optional[str],
    failure_limit: int,
    spawn_fn,
    per_profile_cap_for: Optional[Callable[[Optional[str]], Optional[int]]],
    per_profile_running: dict[str, int],
) -> bool:
    """Cap-reserve, guard, claim and spawn one row — the post-preflight tail
    of :func:`_dispatch_lane_task`, also the code path the K-O1 writer gate
    runs INSIDE its repo's writer lock (writer -> cap, no lock-order cycle).
    Returns True when a spawn slot was consumed; every skip lands on
    ``result``.
    """
    task_id = row["id"]
    # Per-profile cap: one profile's local model / API quota / browser pool
    # must not be overwhelmed by a fan-out even with global headroom. The cap
    # is host-wide (S1): ``per_profile_running`` counts this board's running
    # workers PLUS every other board's
    # (``count_running_tasks_by_profile_other_boards``).
    cap = per_profile_cap_for(assignee) if per_profile_cap_for is not None else None
    if cap is not None and not dry_run:
        # A pre-tick snapshot checked before the claim leaves a window another
        # board's tick can claim through, so recount and claim as one step.
        return _dispatch_lane_task_reserved(
            conn, row, assignee, result,
            lane=lane, ttl_seconds=ttl_seconds, board=board, failure_limit=failure_limit,
            spawn_fn=spawn_fn, cap=cap, per_profile_cap_for=per_profile_cap_for,
            per_profile_running=per_profile_running,
        )
    if cap is not None:
        # dry_run only reports; nothing is claimed, so the snapshot stands alone.
        current = per_profile_running.get(assignee, 0)
        if current >= cap:
            result.skipped_per_profile_capped.append((task_id, assignee, current))
            return False
    guard_reason = check_respawn_guard(conn, task_id, lane=lane)
    if guard_reason is not None:
        result.respawn_guarded.append((task_id, guard_reason))
        # Event so ``hermes kanban tail`` shows why the task looks stuck.
        # Honour kanban.default_assignee: when the dispatcher hits an unassigned ready task and an
        # operator-configured fallback exists, persist the assignment and proceed. This removes the
        # dashboard footgun where a task created without an assignee parks in 'ready' forever even though
        # the operator's intent ("default") was perfectly clear (#27145). Mutating the row (not just the
        # in-memory view) keeps diagnostics and the board state consistent: the task is now legitimately
        # owned by ``kanban.default_assignee``, not "unassigned but secretly routed".
        _record_respawn_guarded(conn, task_id, guard_reason, dry_run=dry_run)
        return False

    def _count_spawn(name: str) -> None:
        # Later rows in this tick respect the per-profile cap; subsequent
        # ticks re-query from the DB.
        _bump_profile_running(per_profile_running, per_profile_cap_for, name)

    if dry_run:
        result.spawned.append((task_id, assignee, ""))
        _count_spawn(assignee)
        return True
    return _claim_and_spawn_lane_row(
        conn, row, assignee, result,
        lane=lane, ttl_seconds=ttl_seconds, board=board, failure_limit=failure_limit,
        spawn_fn=spawn_fn, per_profile_cap_for=per_profile_cap_for,
        per_profile_running=per_profile_running,
    )


def _checkpoint_tick(conn: sqlite3.Connection) -> None:
    """Emit checkpoint_due/overdue/seen for every running task that has a cap.

    Runs after the timeout sweep so a task killed in this tick is not reported
    twice, and before the promotion pass so a card parked by a checkpoint
    timeout is not re-spawned in the same tick. Blocked/other statuses are
    excluded by the query; a valid checkpoint suppresses the thresholds.
    """
    now = int(time.time())
    rows = conn.execute(
        "SELECT t.id, t.current_run_id, t.max_runtime_seconds, "
        "       COALESCE(r.started_at, t.started_at) AS active_started_at "
        "FROM tasks t LEFT JOIN task_runs r ON r.id = t.current_run_id "
        "WHERE t.status = 'running' AND t.current_run_id IS NOT NULL "
        "  AND t.max_runtime_seconds IS NOT NULL"
    ).fetchall()
    for row in rows:
        run_id = int(row["current_run_id"])
        limit = int(row["max_runtime_seconds"] or 0)
        started = _kb._to_epoch(row["active_started_at"]) or now
        for kind, payload in _kcp.evaluate(
            conn, row["id"], run_id, limit, now, started_at=started
        ):
            _kb._append_event(conn, row["id"], kind, payload, run_id=run_id)


def _run_reclaim_phase(
    conn: sqlite3.Connection,
    result: DispatchResult,
    *,
    stale_timeout_seconds: int,
    failure_limit: int,
    reconcile_orphans: bool,
    board: Optional[str] = None,
) -> None:
    """Reclaim stale/orphaned/crashed/timed-out running tasks, then promote."""
    reap_worker_zombies()
    result.reaped_terminal_workers = reap_terminal_workers(conn)
    result.reclaimed = _kb.release_stale_claims(conn, failure_limit=failure_limit)
    if reconcile_orphans:
        result.reconciled_orphans = reconcile_orphaned_running(conn)
    result.stale = detect_stale_running(conn, stale_timeout_seconds=stale_timeout_seconds)
    result.crashed = detect_crashed_workers(conn, board=board)
    # Side-channel attributes (see detect_crashed_workers); rate-limited tasks
    # went back to ``ready`` and the respawn guard defers them until quota clears.
    result.auto_blocked.extend(getattr(detect_crashed_workers, "_last_auto_blocked", []))
    result.rate_limited.extend(getattr(detect_crashed_workers, "_last_rate_limited", []))
    result.timed_out = enforce_max_runtime(conn)
    _checkpoint_tick(conn)
    result.promoted = _kb.recompute_ready(conn, failure_limit=failure_limit)


def _tick_spawn_budget(
    conn: sqlite3.Connection,
    result: DispatchResult,
    *,
    max_spawn: Optional[int],
    max_in_progress: Optional[int],
    board: Optional[str],
) -> tuple[bool, Optional[int]]:
    """``(may_spawn, spawn_budget)`` for this tick; ``budget None`` = uncapped.

    ``max_spawn`` is a live per-board concurrency cap (running + this tick's
    spawns), not a per-tick budget — a per-tick reading would grow concurrency
    by N every tick. ``max_in_progress`` is a HOST-level cap: running workers on
    every other board count against the same budget, else N boards multiply the
    cap by N — exactly the fan-out the memory-derived default exists to prevent.
    """
    # Count already-running tasks so max_spawn enforces concurrency, not a
    # per-tick budget: "running" tasks stay running until the worker makes a terminal
    # board call (kanban_complete/kanban_block/kanban_request_review) or the TTL reclaims them.
    running_count = 0
    spawn_budget: Optional[int] = None
    if max_spawn is not None or max_in_progress is not None:
        running_count = count_running_tasks(conn)

    # Both ready and review loops consume from the same budget.
    if max_spawn is not None:
        if running_count >= max_spawn:
            return False, None
        spawn_budget = max_spawn - running_count

    if max_in_progress is not None:
        total_running = running_count + count_running_tasks_other_boards(board)
        if total_running >= max_in_progress:
            return False, None
        remaining = max_in_progress - total_running
        if spawn_budget is None or spawn_budget > remaining:
            spawn_budget = remaining

    # Memory-pressure guard: a static cap can't see the host's actual state.
    # critical -> spawn nothing this tick; elevated -> at most one new worker.
    # Reclaim/promotion already ran, so bookkeeping stays live; deferred tasks
    # wait for a later tick. "unknown" imposes no restriction.
    pressure = _memory_pressure_level()
    if pressure == "critical":
        result.memory_pressure = pressure
        _kb._log.warning(
            "kanban dispatch: system memory pressure is critical; "
            "spawning no new workers this tick (deferred, not dropped)"
        )
        return False, None
    if pressure == "elevated":
        result.memory_pressure = pressure
        if spawn_budget is None or spawn_budget > 1:
            _kb._log.warning(
                "kanban dispatch: system memory pressure is elevated; "
                "limiting to at most 1 new worker this tick"
            )
            spawn_budget = 1
    return True, spawn_budget


def _lane_rows(conn: sqlite3.Connection, status: str) -> list[sqlite3.Row]:
    """Unclaimed rows of one lane in dispatch order; the K-A1 contract preflight
    reads the card's body + workspace fields off the same row (no second query)."""
    return conn.execute(
        "SELECT id, assignee, body, workspace_kind, workspace_path FROM tasks "
        f"WHERE status = '{status}' AND claim_lock IS NULL "
        "ORDER BY priority DESC, created_at ASC"
    ).fetchall()


def _any_spawnable_review(
    conn: sqlite3.Connection,
    review_rows: list[sqlite3.Row],
    *,
    per_profile_cap_for: Optional[Callable[[Optional[str]], Optional[int]]] = None,
    per_profile_running: Optional[dict[str, int]] = None,
    availability_for: Optional[Callable[[Optional[str]], Optional[Any]]] = None,
) -> bool:
    """Mirror review dispatch gates before reserving ready-lane capacity.

    Unimportable profiles fail open only when no allowlist is set. A
    review row that :func:`_dispatch_lane_task` would refuse this tick — its
    assignee already at the per-profile cap, respawn-guarded, or refused by
    the K-A1 contract preflight (missing workspace / no test command) — cannot
    consume the reservation, so it must not withhold capacity from an
    otherwise ready task (one such row would pin ``ready_budget`` to 0).
    Same for the K-A4 availability cooldown: a review card whose assignee is
    cooled down is refreshed by no spawn this tick, so it must not reserve.
    """
    if not review_rows:
        return False
    profile_exists = _profile_exists_fn()
    running = per_profile_running or {}
    for row in review_rows:
        assignee = row["assignee"]
        if not assignee:
            continue
        if profile_exists is not None and not profile_exists(assignee):
            continue
        if availability_for is not None and availability_for(assignee) is not None:
            continue
        cap = per_profile_cap_for(assignee) if per_profile_cap_for is not None else None
        if cap is not None and running.get(assignee, 0) >= cap:
            continue
        if check_respawn_guard(conn, row["id"], lane="review") is None:
            if _preflight_check(row["body"], row["workspace_kind"], row["workspace_path"]) is None:
                return True
    return False


def _resolve_default_assignee(default_assignee: Optional[str]) -> Optional[str]:
    """``kanban.default_assignee`` when it names a real profile this home may
    claim (``kanban.dispatch_profiles`` gated, same predicate as the spawn
    gate). Otherwise ``None`` so an unassigned shared-board card is never
    written to. Profiles unimportable: trust the config if no allowlist is set
    (the downstream check still buckets a missing profile as nonspawnable),
    else ``None`` — the fail-closed gate claims nothing (#147531)."""
    name = (default_assignee or "").strip() or None
    if name:
        profile_exists = _profile_exists_fn()
        if profile_exists is not None and not profile_exists(name):
            return None
    return name


def _profile_configured_cap(assignee: str) -> Optional[int]:
    """``kanban.max_in_progress_per_profile`` as set in the ASSIGNEE profile's own
    config.yaml, or ``None`` when unset/unreadable (S1).

    The cap exists to protect THAT profile's local model / API quota /
    browser pool, so its own config is the authority — the dispatcher-level
    ``max_in_progress_per_profile`` (read once from the dispatching home's
    config) is only the operator-wide fallback. Fail-open: a profile whose
    home or config cannot be read yields ``None`` and the dispatcher-level
    value applies; a cap absent everywhere means no cap (the documented
    default). Read under the profile's bound scope, exactly like
    :func:`_resolve_worker_cli_toolsets`.

    ``ConfigBackendUnavailable`` is caught explicitly: it is a ``SystemExit``
    the way tick code must treat it (``except Exception`` would not stop it),
    and a cap READ must never be what kills the whole board's tick — the
    outage degrades to the dispatcher-level fallback, and the spawn path
    still reports the plane-outage as its own infrastructure deferral.
    """
    try:
        from hermes_cli.profiles import normalize_profile_name, resolve_profile_env

        home = resolve_profile_env(normalize_profile_name(assignee))
    except Exception:
        return None
    try:
        from hermes_cli.config import load_config
        from hermes_cli.config_backend import ConfigBackendUnavailable
    except Exception:
        return None
    try:
        with _worker_profile_scope(home):
            raw = ((load_config() or {}).get("kanban") or {}).get("max_in_progress_per_profile")
    except ConfigBackendUnavailable:
        # A SystemExit-class outage (the AGENTS.md tick rule): degrade to the
        # dispatcher-level fallback instead of killing the board's tick.
        _kb._log.debug(
            "kanban: per-profile cap read for %s hit a config-backend outage; "
            "using the dispatcher-level cap", assignee,
        )
        return None
    except Exception:
        return None
    if raw is None:
        return None
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return None
    return value if value >= 1 else None


class _PerProfileCapResolver:
    """Per-tick effective per-profile caps, memoized per assignee.

    Precedence (S1): the assignee's own ``kanban.max_in_progress_per_profile``
    wins; the dispatcher-level value is the fallback; ``None`` everywhere means
    no cap. One config read per distinct assignee per tick bounds the IO, and
    every failure degrades to the fallback — a broken profile read must never
    gate dispatch shut.
    """

    def __init__(self, dispatcher_cap: Optional[int]) -> None:
        self._dispatcher_cap = (
            dispatcher_cap if isinstance(dispatcher_cap, int) and dispatcher_cap > 0 else None
        )
        self._cache: dict[str, Optional[int]] = {}

    def cap_for(self, assignee: Optional[str]) -> Optional[int]:
        if not assignee:
            return None
        if assignee not in self._cache:
            own = _profile_configured_cap(assignee)
            self._cache[assignee] = own if own is not None else self._dispatcher_cap
        return self._cache[assignee]

    def any_cap(self) -> bool:
        """True when any resolved cap (or the dispatcher-level one) gates a spawn."""
        return self._dispatcher_cap is not None or any(
            cap is not None for cap in self._cache.values()
        )


# The dispatch lock has been released here. Fire the tick observer strictly OUTSIDE the single-writer
# critical section (#56066 sweeper finding / #64231 disposition): a slow subscriber must never extend the
# lock hold and stall a sibling dispatcher's tick.
def _dispatch_once_locked(
    conn: sqlite3.Connection,
    *,
    spawn_fn=None,
    ttl_seconds: Optional[int] = None,
    dry_run: bool = False,
    max_spawn: Optional[int] = None,
    max_in_progress: Optional[int] = None,
    failure_limit: int = DEFAULT_FAILURE_LIMIT,
    stale_timeout_seconds: int = 0,
    board: Optional[str] = None,
    default_assignee: Optional[str] = None,
    max_in_progress_per_profile: Optional[int] = None,
    reconcile_orphans: bool = True,
    profile_availability: Optional[Mapping[str, Any]] = None,
) -> DispatchResult:
    """One dispatcher tick: reclaim stale/crashed running tasks, promote
    todo -> ready, then atomically claim each spawnable ready/review row and
    call ``spawn_fn(task, workspace_path, board=board) -> Optional[int]``, recording
    the PID so later ticks catch crashes before the TTL. Cap semantics:
    :func:`_tick_spawn_budget`."""
    result = DispatchResult()
    _run_reclaim_phase(
        conn, result, stale_timeout_seconds=stale_timeout_seconds,
        failure_limit=failure_limit, reconcile_orphans=reconcile_orphans, board=board,
    )
    may_spawn, spawn_budget = _tick_spawn_budget(
        conn, result, max_spawn=max_spawn, max_in_progress=max_in_progress, board=board,
    )
    if not may_spawn:
        return result

    ready_rows = _lane_rows(conn, "ready")
    # Review rows are enumerated up front so the budget split can see whether
    # review work exists at all.
    review_rows = _lane_rows(conn, "review") if review_dispatch_enabled() else []
    default_assignee = _resolve_default_assignee(default_assignee)
    # Per-profile concurrency cap (#21582, S1). Resolved BEFORE the review
    # reservation so the reservation can see which review rows the lane loop
    # would refuse this tick. The effective cap for an assignee is read from
    # THAT profile's own config, with the dispatcher-level
    # ``max_in_progress_per_profile`` as the operator-wide fallback; absent
    # everywhere means no cap (documented default, never a block).
    cap_resolver = _PerProfileCapResolver(max_in_progress_per_profile)
    for assignee in {row["assignee"] for row in ready_rows if row["assignee"]} | {
        row["assignee"] for row in review_rows if row["assignee"]
    } | ({default_assignee} if default_assignee else set()):
        cap_resolver.cap_for(assignee)  # pre-warm: one config read per assignee per tick
    # The cap is host-wide per profile: this board's running workers PLUS every
    # other board's count against the same budget, else N boards multiply the
    # cap by N and one profile runs N workers (the S1 finding).
    per_profile_running: dict[str, int] = {}
    if cap_resolver.any_cap():
        per_profile_running.update(count_running_tasks_by_profile_other_boards(board))
        for prow in conn.execute(
            "SELECT assignee, COUNT(*) AS n FROM tasks "
            "WHERE status = 'running' AND assignee IS NOT NULL "
            "GROUP BY assignee"
        ):
            per_profile_running[prow["assignee"]] = (
                per_profile_running.get(prow["assignee"], 0) + int(prow["n"])
            )
    # K-A4 availability cooldowns: parsed ONCE per tick (pure, fail-safe -
    # parse_availability drops an entry it cannot fully read). None when
    # nothing is held, so the gate below is skipped entirely and unknown
    # profiles / absent config / expired instants behave exactly as before.
    availability_for = _availability_resolver(profile_availability)
    # Review-lane reservation: the ready loop runs first and would otherwise
    # consume the ENTIRE shared budget, starving reviews under a sustained ready
    # backlog. When spawnable review work exists and there is any budget, hold
    # one slot back.
    ready_budget = spawn_budget
    if spawn_budget is not None and spawn_budget > 0 and _any_spawnable_review(
        conn, review_rows,
        per_profile_cap_for=cap_resolver.cap_for, per_profile_running=per_profile_running,
        availability_for=availability_for,
    ):
        ready_budget = max(spawn_budget - 1, 0)
    # K-O1: per-tick memo of repo-root probes shared by the writer gate's
    # candidate and running-row lookups — one git probe per distinct
    # workspace path per tick, never carried across ticks.
    writer_probe_memo: dict[str, Optional[str]] = {}
    lane_kwargs: dict[str, Any] = dict(
        dry_run=dry_run, ttl_seconds=ttl_seconds, board=board,
        failure_limit=failure_limit, spawn_fn=spawn_fn,
        per_profile_cap_for=cap_resolver.cap_for, per_profile_running=per_profile_running,
        availability_for=availability_for, writer_probe_memo=writer_probe_memo,
    )
    spawned = 0
    for row in ready_rows:
        if ready_budget is not None and spawned >= ready_budget:
            break
        row_assignee = row["assignee"]
        if not row_assignee:
            row_assignee = _kbda.fill_default_assignee(conn, row["id"], default_assignee, result, dry_run=dry_run)
            if not row_assignee:
                continue
        if _dispatch_lane_task(conn, row, row_assignee, result, lane="ready", **lane_kwargs):
            spawned += 1

    # A review agent (sdlc-review) approves (→ done) or requests changes
    # (→ ready/todo). Review spawns share max_spawn with ready tasks. The loop
    # checks the FULL shared ``spawn_budget`` — the reservation above caps the
    # ready lane, it grants no extra capacity here.
    for row in review_rows:
        if spawn_budget is not None and spawned >= spawn_budget:
            break
        if not row["assignee"]:
            result.skipped_unassigned.append(row["id"])
            continue
        if _dispatch_lane_task(conn, row, row["assignee"], result, lane="review", **lane_kwargs):
            spawned += 1
    return result


def _positive_int(value: Any, default: int, *, minimum: int = 1) -> int:
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed >= minimum else default


def _module_hermes_argv() -> list[str]:
    """Interpreter-bound Hermes CLI invocation (``hermes_cli.main`` is the
    console-script target — there is no top-level ``hermes`` package)."""
    return [sys.executable, "-m", "hermes_cli.main"]


def _absolute_hermes_path(path: str) -> str:
    """Return an absolute filesystem path for a resolved Hermes shim."""
    expanded = os.path.expanduser(path)
    return expanded if os.path.isabs(expanded) else os.path.abspath(expanded)


def _looks_like_path(value: str) -> bool:
    """Return true when a command override is an explicit path, not a name."""
    expanded = os.path.expanduser(value)
    return (
        expanded.startswith("~")
        or os.path.isabs(expanded)
        or bool(os.path.dirname(expanded))
        or "\\" in expanded
        or bool(re.match(r"^[A-Za-z]:", expanded))
    )


def _is_windows_batch_shim(path: str) -> bool:
    """Return true for Windows shell/batch shims that should not be argv[0]."""
    return path.lower().endswith((".cmd", ".bat"))


def _path_search_names(command: str) -> list[str]:
    """Return executable names to try for an unqualified command."""
    if not _kb._IS_WINDOWS or os.path.splitext(command)[1]:
        return [command]
    raw = os.environ.get("PATHEXT") or ".COM;.EXE;.BAT;.CMD"
    return [command + ext for ext in raw.split(";") if ext]


def _safe_which_no_cwd(command: str) -> Optional[str]:
    """Resolve a bare command from PATH without implicit current-dir search.

    On Windows ``shutil.which`` may search the current directory before PATH
    for bare names — unsafe for a dispatcher. Only explicit PATH entries are
    considered; empty / ``.`` entries are skipped.
    """
    for raw_dir in os.environ.get("PATH", "").split(os.pathsep):
        if not raw_dir or raw_dir == ".":
            continue
        directory = os.path.expanduser(raw_dir)
        for name in _path_search_names(command):
            candidate = os.path.join(directory, name)
            if os.path.isfile(candidate) and (_kb._IS_WINDOWS or os.access(candidate, os.X_OK)):
                return candidate
    return None


def _hermes_path_argv(path: str) -> list[str]:
    """argv for a resolved Hermes executable path. Windows batch shims
    (``.cmd``/``.bat``) are unsafe as argv[0] because the argument vector
    includes task-derived values; prefer the module form."""
    if _kb._IS_WINDOWS and _is_windows_batch_shim(path):
        return _module_hermes_argv()
    return [_absolute_hermes_path(path)]


def _resolve_hermes_argv() -> list[str]:
    """Resolve the ``hermes`` invocation as argv for ``Popen``: ``$HERMES_BIN``
    (path-like -> absolute; bare names keep PATH semantics, never a
    same-directory file), then the running interpreter's ``sys.executable -m
    hermes_cli.main`` (exactly this install; also covers shim-less cron,
    systemd ``User=``, launchd), then ``which("hermes")`` (Windows: safe PATH
    search, batch shims fall back to the module form) only when ``hermes_cli``
    is not importable. The module argv must win over PATH: a PATH-first lookup
    lets an attacker-planted ``hermes`` shadow the running install (#111569).
    Mirrors ``gateway.run._resolve_hermes_bin``; local because ``hermes_cli``
    sits below ``gateway`` in the dependency order.
    """
    import importlib.util
    import shutil

    env_bin = os.environ.get("HERMES_BIN", "").strip()
    if env_bin:
        if _looks_like_path(env_bin):
            return _hermes_path_argv(env_bin)
        resolved_env_bin = _safe_which_no_cwd(env_bin)
        if resolved_env_bin:
            return _hermes_path_argv(resolved_env_bin)
        return _module_hermes_argv()

    try:
        if importlib.util.find_spec("hermes_cli") is not None:
            return _module_hermes_argv()
    except Exception:
        pass

    hermes_bin = _safe_which_no_cwd("hermes") if _kb._IS_WINDOWS else shutil.which("hermes")
    if hermes_bin:
        return _hermes_path_argv(hermes_bin)
    return _module_hermes_argv()


def _worker_terminal_timeout_env(
    max_runtime_seconds: Optional[int],
    current_timeout: Optional[str],
) -> Optional[str]:
    """Return a worker-scoped TERMINAL_TIMEOUT override, if needed.

    When ``max_runtime_seconds`` exceeds the terminal tool's default timeout,
    raise only the child's default so a long command isn't killed by the
    generic terminal default first.
    """
    if max_runtime_seconds is None:
        return None
    try:
        runtime = int(max_runtime_seconds)
    except (TypeError, ValueError):
        return None
    if runtime <= 0:
        return None

    desired = max(1, runtime - KANBAN_TERMINAL_TIMEOUT_GRACE_SECONDS)
    try:
        existing = int(str(current_timeout).strip()) if current_timeout else 0
    except (TypeError, ValueError):
        existing = 0
    if existing >= desired:
        return None
    return str(desired)


@contextlib.contextmanager
def _worker_profile_scope(hermes_home: str):
    """Bind an assigned profile's whole runtime scope (home, secrets, terminal policy) for one
    dispatch-side read or spawn-env build.

    The dispatcher runs detached from any turn, so nothing binds a profile for it: ``load_config``,
    the toolset probes' ``get_secret`` reads and ``build_subprocess_env``'s passthrough resolution
    all fall back to the LAUNCH profile's ambient ``os.environ`` / ``TERMINAL_*``. Binding was
    previously conditional on ``is_multiplex_active()``, so on a single-profile host a worker for
    profile B was built entirely from the dispatcher's own environment.

    Home, secrets and terminal policy always move together: the spawned child only submits the
    claim to the assignee's own gateway, which runs the turn (and, if the child starts it, gets
    the assignee's own secrets from ``served_profile_child_env``).

    The secret mapping is never widened: a profile that is not this process's own home gets its own
    ``.env`` + external sources ONLY, while the launch home keeps its established
    env-over-``.env`` precedence (``launch_secret_scope``) so systemd / ``op run`` injection still
    resolves for a standalone dispatcher.
    """
    from agent.runtime_scope import bind_profile_scope
    with bind_profile_scope(hermes_home, hydrate_secrets=False):
        yield


def _resolve_worker_cli_toolsets(hermes_home: Optional[str]) -> Optional[list[str]]:
    """Return the assigned profile's effective CLI toolsets for a worker.

    Resolved at dispatch time and passed as an explicit ``--toolsets`` pin so
    worker startup cannot fall back to a stale root/active-profile config or a
    profile whose top-level ``toolsets`` is only the kanban orchestrator
    surface. ``model_tools`` still appends the task-scoped kanban lifecycle
    tools when ``HERMES_KANBAN_TASK`` is set.
    """
    if not hermes_home:
        return None
    try:
        from hermes_cli.config import load_config
        from tools.toolsets import _get_platform_tools

        with _worker_profile_scope(hermes_home):
            cfg = load_config()
            toolsets = sorted(_get_platform_tools(cfg, "cli"))
        return toolsets or None
    except Exception as exc:
        _kb._log.debug(
            "kanban worker: could not resolve CLI toolsets for HERMES_HOME=%r (%s)",
            hermes_home,
            exc,
        )
        return None


_retagged_workspace_roots: set[str] = set()

def _retag_legacy_worker_sessions(workspaces_root_path: str) -> None:
    """Reclaim pre-tag worker rows in state.db so they leave the session lists.

    Best-effort: the durable gate is ``state_meta`` in
    ``retag_worker_sessions``; the in-process set avoids reopening
    state.db on every spawn. A tick must never fail because a session DB was
    busy or missing.
    """
    if workspaces_root_path in _retagged_workspace_roots:
        return
    try:
        from persistence_assembly import open_persistence, profile_scope

        # Inside the gateway the dispatcher shares the process's store for the profile, not one more
        # writer connection on the same state.db (#100896).
        store = open_persistence(profile_scope())
        try:
            store.sessions.retag_worker_sessions(workspaces_root_path)
        finally:
            store.close()
        _retagged_workspace_roots.add(workspaces_root_path)
    except Exception as exc:
        _kb._log.debug("kanban worker: legacy session retag skipped (%s)", exc)


def _worker_argv(task: Task, profile_arg: str, hermes_home: Optional[str]) -> list[str]:
    """The profile owner executes; this subprocess only waits for its receipt. ``-P``: cwd is the
    task workspace, and a Hermes worktree there must not shadow the tree pinned on PYTHONPATH."""
    return [sys.executable, "-P", "-m", "hermes_cli.kanban_worker_client"]


def _restart_safe_worker_argv(task: Task, command: list[str]) -> list[str]:
    """Wrap a systemd-hosted dispatcher's worker in the shared restart-safe scope.

    Kanban workers are long-lived agentic runs that outlive the dispatcher
    tick, so they never take cron's degraded mode under the managed gateway:
    ``require_restart_safe_scope=True`` makes the helper raise
    ``RestartSafeScopeUnavailable`` there (an infrastructure spawn failure the
    dispatcher does not charge to the card). Under any other systemd unit
    (``Type=oneshot`` dispatch timers, #113612) ``outlives_parent=True`` gets the
    worker its own scope so the unit's cgroup teardown cannot kill it.
    """
    from gateway.systemd_scope import restart_safe_gateway_child_argv

    if task.current_run_id is None:
        # Outside managed systemd this is harmless, but a managed dispatch must
        # never mint an untraceable worker.  Check topology through the shared
        # helper first, using a placeholder suffix that cannot be launched.
        dispatch = restart_safe_gateway_child_argv(
            command,
            unit_suffix=f"kanban-{task.id}-run-missing",
            require_restart_safe_scope=True,
            outlives_parent=True,
        )
        if dispatch.mode != "in_process":
            raise RuntimeError(
                "cannot create restart-safe systemd scope for Kanban worker: "
                "the claimed task has no current run id"
            )
        return command

    return restart_safe_gateway_child_argv(
        command,
        unit_suffix=f"kanban-{task.id}-run-{task.current_run_id}",
        require_restart_safe_scope=True,
        outlives_parent=True,
    ).argv


def _default_spawn(task: Task, workspace: str, *, board: Optional[str] = None) -> Optional[int]:
    """Fire-and-forget worker client (``-m hermes_cli.kanban_worker_client``) for the claim.

    Returns the child's PID so the dispatcher can detect crashes before the
    claim TTL expires; completion is still observed via the worker's own
    ``complete`` / ``block`` transitions. ``board`` pins the child's
    ``HERMES_KANBAN_DB`` / ``HERMES_KANBAN_BOARD`` / workspaces_root to the
    board the task was claimed from, so workers cannot see other boards.
    """
    if not task.assignee:
        raise ValueError(f"task {task.id} has no assignee")
    from hermes_cli.kanban_worker_preflight import refuse_unresolved_model
    refuse_unresolved_model(task, workspace, board)  # raises before a worker exists when no model can

    from hermes_cli.profiles import normalize_profile_name, resolve_profile_env

    profile_arg = normalize_profile_name(task.assignee)

    from agent.secret_scope import is_multiplex_active
    from hermes_cli.kanban_worker_env import worker_client_env
    from terminal_backends.local import _is_routed_home, build_subprocess_env

    try:
        profile_home = resolve_profile_env(profile_arg)
    except FileNotFoundError:
        # No profile dir (isolated test fixtures) — the CLI resolves it from
        # HERMES_PROFILE (set below) instead.
        profile_home = None

    # Scrub for a ROUTED home, not only under multiplex: the authority test is "does this worker act
    # for another profile", exactly as served_profile_child_env decides it (terminal_backends/local.py).
    # Gating on the gateway-wide flag left B's worker inheriting the dispatcher's own OPENAI_API_KEY and
    # systemd-injected tokens on every single-profile host.
    routed = bool(profile_home) and _is_routed_home(profile_home)
    # build_subprocess_env's secret scrub resolves terminal.env_passthrough vars through get_secret(),
    # which without a bound scope reads the LAUNCH profile's ambient environment for a worker spawned
    # on B's behalf (and raises under multiplex) — so bind B's whole scope around the build.
    with (_worker_profile_scope(profile_home) if profile_home
          else contextlib.nullcontext()):
        env = build_subprocess_env(
            scrub_secrets=is_multiplex_active() or routed,
            inherit_profile_home=True,
        )
    # For another profile, host plumbing only: a gateway the client cold-starts gets this env plus the
    # assignee's secrets, which replace values but never remove one (kanban_worker_env).
    if routed:
        env = worker_client_env(env, profile_home)
    # The dispatcher is detached from every conversation; its worker must never
    # inherit routing mirrored by a previous gateway turn.
    from gateway.session_context import _VAR_MAP
    for key in _VAR_MAP:
        env.pop(key, None)

    # Inject HERMES_HOME so the worker reads the profile-scoped config.yaml:
    # without it the child's get_hermes_home() falls back to the DEFAULT
    # profile root because `hermes -p` applies its override before
    # hermes_constants is imported.
    if profile_home:
        env["HERMES_HOME"] = profile_home
    if task.tenant:
        env["HERMES_TENANT"] = task.tenant
    env["HERMES_KANBAN_TASK"] = task.id
    env["HERMES_KANBAN_WORKSPACE"] = workspace
    # Tag the session `kanban` so session-browsing surfaces filter it out by
    # source instead of rendering one sidebar row per attempt.
    env["HERMES_SESSION_SOURCE"] = "kanban"
    # TERMINAL_CWD takes precedence over process cwd in file_tools and
    # build_context_files_prompt; without it relative writes land in the gateway
    # user's home and workers load the gateway's AGENTS.md. file_tools rejects
    # relative / sentinel values, so only set a real absolute directory.
    # Pin TERMINAL_CWD to the task's workspace so the worker's file tools and context-file loader anchor on
    # the workspace, not whatever cwd the dispatching gateway happened to export. The worker subprocess is
    # already launched with cwd=workspace, but TERMINAL_CWD takes precedence over the process cwd in both
    # file_tools._resolve_base_dir (#41312 — relative write_file paths were landing in the gateway user's
    # home) and build_context_files_prompt (#34619 — workers loaded the dispatching gateway's AGENTS.md
    # instead of the task's). Setting it to the workspace fixes both: the workspace is where the task's work
    # actually happens.
    if workspace and os.path.isabs(workspace) and os.path.isdir(workspace):
        env["TERMINAL_CWD"] = workspace
    if task.branch_name:
        env["HERMES_KANBAN_BRANCH"] = task.branch_name
    if task.current_run_id is not None:
        env["HERMES_KANBAN_RUN_ID"] = str(task.current_run_id)
    if task.claim_lock:
        env["HERMES_KANBAN_CLAIM_LOCK"] = task.claim_lock
    # Goal-loop mode (Ralph-style /goal judge loop in cli.py quiet-mode path).
    # Only set when enabled so non-goal tasks keep a clean env.
    if task.goal_mode:
        env["HERMES_KANBAN_GOAL_MODE"] = "1"
        if task.goal_max_turns is not None:
            env["HERMES_KANBAN_GOAL_MAX_TURNS"] = str(int(task.goal_max_turns))
    for var in ("TERMINAL_TIMEOUT", "TERMINAL_MAX_FOREGROUND_TIMEOUT"):
        override = _worker_terminal_timeout_env(task.max_runtime_seconds, env.get(var))
        if override is not None:
            env[var] = override
    # Pin the board DB + workspaces root so the worker's kanban paths still
    # match after `hermes -p` rewrites HERMES_HOME (symlink / Docker layouts).
    env["HERMES_KANBAN_DB"] = str(_kb.kanban_db_path(board=board))
    env["HERMES_KANBAN_WORKSPACES_ROOT"] = str(_kb.workspaces_root(board=board))
    # Board slug — defense-in-depth pin if a path is resolved without the
    # DB / workspaces env vars.
    env["HERMES_KANBAN_BOARD"] = _kb._normalize_board_slug(board) or _kb.get_current_board()
    # kanban_comment reads HERMES_PROFILE for its default author; `-p` alone
    # doesn't set the env var.
    env["HERMES_PROFILE"] = profile_arg
    # This is the grant boundary: the dispatcher assigned this new worker's task. HERMES_TUI: older
    # hermes builds on PATH predate `--cli`'s precedence.
    from agent.delegation_context import DELEGATED_CHILD_ENV_MARKER
    env.pop(DELEGATED_CHILD_ENV_MARKER, None)
    env.pop("HERMES_TUI", None)

    cmd = _worker_argv(task, profile_arg, env.get("HERMES_HOME"))
    # The worker is `-m hermes_cli.kanban_worker_client` with no console-script bootstrap, and the scrub
    # above strips our PYTHONPATH entries, so a PYTHONPATH-launched dispatcher's child died on
    # `No module named 'hermes_cli'` (#112729). Pinned last, after every other env decision.
    from cron.scheduler_worker_env import anchor_pythonpath, pin_hermes_tree_on_pythonpath
    env = anchor_pythonpath(pin_hermes_tree_on_pythonpath(env, Path(project_root_str())))
    # A worker spawned by a managed systemd gateway must leave the gateway's
    # cgroup before startup; otherwise restarting the service kills the worker
    # that is performing the handoff.
    cmd = _restart_safe_worker_argv(task, cmd)
    from gateway.systemd_scope import systemd_user_bus_env
    env = systemd_user_bus_env(env)
    log_f = _open_worker_log(task, board)
    try:
        proc = subprocess.Popen(
            cmd,
            cwd=workspace if os.path.isdir(workspace) else None,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,  # detached-spawn: ok — restart-safe kanban worker, must survive the dispatcher
            creationflags=subprocess.CREATE_NO_WINDOW if _kb._IS_WINDOWS else 0,
        )
    except FileNotFoundError:
        log_f.close()
        raise RuntimeError(
            "`hermes` executable not found on PATH. "
            "Install Hermes Agent or activate its venv before running the kanban dispatcher."
        )
    # Intentionally NOT closing log_f: the child keeps writing after return;
    # the OS-level FD stays open in the child until it exits.
    if _kb._IS_WINDOWS:
        _live_worker_procs[proc.pid] = proc
    return proc.pid


# ---------------------------------------------------------------------------
# Long-lived dispatcher daemon
# ---------------------------------------------------------------------------

def run_daemon(
    *,
    interval: float = 60.0,
    max_spawn: Optional[int] = None,
    failure_limit: int = DEFAULT_FAILURE_LIMIT,
    stop_event=None,
    on_tick=None,
) -> None:
    """Run the dispatcher in a loop until interrupted.

    Calls :func:`dispatch_once` every ``interval`` seconds; exits cleanly on
    SIGINT / SIGTERM so it is systemd-friendly. ``stop_event`` and ``on_tick``
    are test hooks. Each tick resolves every ``kanban.*`` cap exactly like
    the gateway dispatcher and ``hermes kanban dispatch`` — the standalone
    daemon must not be the one uncapped entry point.
    """
    import threading

    if stop_event is None:
        stop_event = threading.Event()

    def _handle(_signum, _frame):
        stop_event.set()

    # Install handlers only on the main thread — tests call this inline from
    # worker threads and signal() would raise there.
    if threading.current_thread() is threading.main_thread():
        for sig_name in ("SIGINT", "SIGTERM"):
            sig = getattr(signal, sig_name, None)
            if sig is not None:
                with contextlib.suppress(ValueError, OSError):
                    signal.signal(sig, _handle)

    while not stop_event.is_set():
        try:
            # Re-resolved every tick (config load is mtime-cached) so operator
            # edits apply without a restart.
            caps = resolve_dispatch_caps(max_spawn)
            with contextlib.closing(_kbc.connect()) as conn:
                res = dispatch_once(conn, failure_limit=failure_limit, **caps)
            if on_tick is not None:
                with contextlib.suppress(Exception):
                    on_tick(res)
        except Exception:
            # Don't let any single tick kill the daemon.
            import traceback
            traceback.print_exc()
        stop_event.wait(timeout=interval)


# Late-bound origin namespace (see module docstring); imported LAST so this
# module is fully populated before ``kanban_db`` imports from it.
from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_connect as _kbc
from hermes_cli import kanban_db_default_assignee as _kbda
from hermes_cli import kanban_db_workspace as _kbw
from hermes_cli import kanban_card_isolation as _kci
# Sibling import is last too: ``kanban_db_respawn_guard`` defers its own
# ``_kb`` import, so this binds even while ``kanban_db`` is mid-import, and it
# keeps ``kanban_db_dispatch.check_respawn_guard`` patchable for tests.
from hermes_cli.kanban_db_respawn_guard import check_respawn_guard
