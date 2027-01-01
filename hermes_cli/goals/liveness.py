"""Liveness of what a parked goal waits on outside this interpreter: a worker's checkpointed process
and the durable delegation ledger. The in-process counts stay in ``manager``; these read what a
restart left behind, so a wait is never lifted while the work it waits for is still alive elsewhere.
"""
from __future__ import annotations

import json
from typing import Any


def _pid_alive(pid: int) -> bool:
    """Liveness via ``gateway.status._pid_exists`` (psutil + ctypes/POSIX fallback). Never uses
    ``os.kill(pid, 0)``: on Windows that routes to CTRL_C_EVENT and hard-kills the target's console
    group (bpo-14484)."""
    if not pid or pid <= 0:
        return False
    try:
        from gateway.status import _pid_exists

        return bool(_pid_exists(int(pid)))
    except Exception:
        pass
    try:
        import psutil  # type: ignore

        return bool(psutil.pid_exists(int(pid)))
    except Exception:
        return False


def checkpoint_session_waiting(session_id: str) -> bool:
    """Whether the profile's ``processes.json`` checkpoint names *session_id*'s live host process.

    A managed worker's jobs live in ITS registry, never this interpreter's, so the owner's
    ``process_registry`` cannot answer for them. The checkpoint every interpreter sharing the profile
    writes still names the session, its host PID and its output log: a recorded exit ends the wait,
    and otherwise the host PID must still be this job's (never a recycled one). Fail-safe False."""
    try:
        from terminal_backends.process_registry import _checkpoint_path, process_registry
        from terminal_backends.process_registry_output_log import _exit_path, adoptable_log

        entries = json.loads(_checkpoint_path().read_text(encoding="utf-8-sig"))
    except Exception:  # health: allow BLE001 -- an unreadable checkpoint proves no live process
        return False
    for entry in entries if isinstance(entries, list) else []:
        if not isinstance(entry, dict) or str(entry.get("session_id") or "") != session_id:
            continue
        if entry.get("pid_scope", "host") != "host":
            continue  # an in-sandbox PID means nothing to this host
        log = adoptable_log(entry.get("output_log"))
        if log and _exit_path(log).exists():
            return False  # the recorded exit landed: the wait may lift
        # No exit file (a SIGKILLed job never writes one) still needs its host PID: a log outliving the
        # process is not proof the work is alive.
        return process_registry._detached_host_fate(
            entry.get("pid"), entry.get("host_start_time")) == "running"
    return False


def durable_delegation_count(session_id: str) -> int:
    """Running delegation rows *session_id* still owns in the profile's ledger (fail-safe 0).

    A restarted profile holds none of a worker's records: the row outlives the process and still owes
    its result, so the wait stays parked until it completes. A unit whose result this process already
    delivered is not owed even while its row still reads running (a failed completion write)."""
    from hermes_cli.goals.manager import _get_session_db

    try:
        db = _get_session_db()
        rows: Any = db.coordination.list_inflight_delegations() if db is not None else ()
    except Exception:  # health: allow BLE001 -- an unreadable ledger owes nothing it can prove
        return 0
    try:
        from agent.subagents.background import published_delegation_ids
        published = published_delegation_ids()
    except Exception:  # health: allow BLE001 -- no tracker here: nothing was published by this process
        published = frozenset()
    return sum(1 for row in rows
               if str(getattr(row, "parent_session_id", "") or "") == str(session_id)
               and str(getattr(row, "delegation_id", "") or "") not in published)
