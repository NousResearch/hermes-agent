"""Numeric live worker telemetry carried by the existing Kanban heartbeat.

No session store or transcript reads. A publication is accepted only from the
exact dispatcher-pinned task, run, board DB, profile and process incarnation.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Optional

# The normal auto-heartbeat is once per minute; never show an old sample as live.
MAX_SAMPLE_AGE_SECONDS = 120
_SOURCES = {"provider_usage", "local_estimate", "provider_usage_plus_estimate"}


def normalize_sample(value: Any) -> Optional[dict[str, Any]]:
    if not isinstance(value, dict):
        return None
    used, maximum = value.get("context_used"), value.get("context_max")
    source = value.get("context_source")
    if (type(used) is not int or type(maximum) is not int or
            not 0 < used <= maximum or not isinstance(source, str) or source not in _SOURCES):
        return None
    return {"context_used": used, "context_max": maximum,
            "context_source": source, "context_estimated": source != "provider_usage"}


def verified_worker_sample(conn: sqlite3.Connection, task_id: str, run_id: int,
                           owner: tuple[str, str, str], snapshot: Any, *,
                           now: int, fingerprint: Optional[str]) -> tuple[bool, Optional[dict]]:
    """Called under the board writer transaction; no independent mutation."""
    claim, profile, path = owner
    if not claim or not profile or not path or not fingerprint:
        return False, None
    try:
        db = next(row for row in conn.execute("PRAGMA database_list") if row[1] == "main")
        if not db[2] or Path(db[2]).resolve() != Path(path).resolve():
            return False, None
        row = conn.execute(
            "SELECT t.assignee, r.profile FROM tasks t JOIN task_runs r ON r.id=t.current_run_id "
            "WHERE t.id=? AND t.status='running' AND r.id=? AND r.task_id=t.id "
            "AND t.claim_lock=? AND r.claim_lock=? AND t.claim_expires>=? AND r.claim_expires>=? "
            "AND r.ended_at IS NULL AND t.worker_pid=? AND r.worker_pid=? "
            "AND t.worker_started_at=? AND r.worker_started_at=?",
            (task_id, run_id, claim, claim, now, now, os.getpid(), os.getpid(), fingerprint, fingerprint),
        ).fetchone()
        if row is None:
            return False, None
        from hermes_cli.profiles import normalize_profile_name
        if not row[0] or not row[1] or any(normalize_profile_name(p) != profile for p in row):
            return False, None
        return True, normalize_sample(snapshot)
    except (OSError, sqlite3.Error, TypeError, ValueError):
        return False, None


def current_worker_sample(conn: sqlite3.Connection, task_id: str, run_id: int, worker_pid: int, *, now: int) -> dict:
    """Read only the current run's recent heartbeat sample on the already selected board."""
    # The JOIN and run predicate are one snapshot, so a reclaimed or closed run
    # cannot lend its occupancy to a successor. Bound the work on a noisy card.
    rows = conn.execute(
        "SELECT e.payload, e.created_at, t.worker_pid, t.worker_started_at FROM tasks t "
        "JOIN task_runs r ON r.id=t.current_run_id "
        "JOIN task_events e ON e.task_id=t.id AND e.run_id=r.id "
        "WHERE t.id=? AND t.status='running' AND r.id=? AND r.task_id=t.id "
        "AND r.ended_at IS NULL AND t.claim_lock=r.claim_lock AND lower(t.assignee)=lower(r.profile) "
        "AND t.claim_expires>=? AND r.claim_expires>=? "
        "AND t.worker_pid=? AND t.worker_pid=r.worker_pid AND t.worker_started_at=r.worker_started_at "
        "AND e.kind='heartbeat' AND e.created_at BETWEEN ? AND ? "
        "ORDER BY e.created_at DESC, e.id DESC LIMIT 32",
        (task_id, run_id, now, now, worker_pid, now - MAX_SAMPLE_AGE_SECONDS, now),
    )
    for row in rows:
        try:
            payload = json.loads(row[0] or "null")
        except (ValueError, TypeError):
            continue
        if isinstance(payload, dict) and "context_usage" in payload:
            if (payload.get("context_worker_pid") != row[2] or
                    payload.get("context_worker_started_at") != row[3]):
                # Same run id is insufficient if a process incarnation changed.
                continue
            sample = normalize_sample(payload["context_usage"])
            if sample:
                from hermes_cli.kanban_db_dispatch import _process_fingerprint
                try:
                    if row[3] and _process_fingerprint(int(row[2])) == row[3]:
                        return {"available": True, **sample, "reported_at": int(row[1])}
                except Exception:
                    pass
            break
    return {"available": False}
