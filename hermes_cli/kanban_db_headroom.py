"""Headroom guard for the Kanban dispatcher: a tick starts only the workers free memory holds.

The pressure levels in ``kanban_db_dispatch._tick_spawn_budget`` compare free memory with fixed
thresholds. Free memory above them is still not room for every ready task: a 2 GiB host with
700 MB free reads ``ok`` and has room for one worker. A worker that just died gave its memory
back, so its retry passes the same test as any ready task.

Split out of ``hermes_cli.kanban_db_dispatch``; its helpers are reached late-bound via ``_kbd``
(import-cycle breaking) so monkeypatching ``kanban_db_dispatch._system_memory_sample`` keeps working.
"""

from __future__ import annotations

import sqlite3
from typing import Any
from typing import Mapping
from typing import Optional


def room_for_workers(sample: Optional[Mapping[str, Any]] = None) -> Optional[int]:
    """How many more workers fit in free memory at ``MEMORY_GUARD_MB_PER_WORKER`` each.

    ``None`` when free memory is unknown (non-Linux, read failure): no limit, like an unknown
    pressure level.
    """
    if sample is None:
        sample = _kbd._system_memory_sample()
    available_kib = sample.get("mem_available_kib") if sample else None
    if isinstance(available_kib, bool) or not isinstance(available_kib, int) or available_kib < 0:
        return None
    return (available_kib // 1024) // _kbd.MEMORY_GUARD_MB_PER_WORKER


def live_local_workers(conn: sqlite3.Connection) -> int:
    """Worker processes of this board that are alive on this host.

    A card claimed by hand (``hermes kanban claim``), by a control-plane lane or from another host
    is ``running`` too, but holds none of this host's memory. A worker that completed or blocked
    its card is off the card and still holds its memory until it exits: its pid stays on the closed
    run (what ``reap_terminal_workers`` reads), counted only with a fingerprint that proves the pid
    is still that worker. Fails open to 0 like the cap counts.
    """
    try:
        rows = conn.execute(
            "SELECT worker_pid, worker_started_at, claim_lock FROM tasks "
            "WHERE status = 'running' AND worker_pid IS NOT NULL "
            "UNION "
            "SELECT worker_pid, worker_started_at, claim_lock FROM task_runs "
            "WHERE ended_at IS NOT NULL AND worker_pid IS NOT NULL "
            "AND worker_started_at IS NOT NULL AND worker_started_at != ?",
            (_kbd.UNVERIFIED_WORKER_FINGERPRINT,),
        ).fetchall()
        host_prefix = _kb._host_prefix()
        return sum(
            1 for row in rows
            if str(row["claim_lock"] or "").startswith(host_prefix)
            and _kbd._worker_alive(row["worker_pid"], _kb._row_get(row, "worker_started_at"))
        )
    except (sqlite3.Error, OSError):
        return 0


def _startable(conn, ready_rows, review_rows, default_assignee, lane_kwargs, *, limit: int) -> int:
    """How many waiting cards pass the dispatcher's own gates, counted up to ``limit``.

    Each card goes through ``_dispatch_lane_task`` as a dry run against a scratch result and copies
    of the tick's counters: nothing is claimed, no event is written, the real tick is unchanged.
    """
    kwargs: dict[str, Any] = dict(lane_kwargs)
    kwargs.update(dry_run=True, preview_dirs=set(), per_profile_running=dict(lane_kwargs["per_profile_running"]))
    scratch = _kbd.DispatchResult()
    lanes = (("review", review_rows, None), ("ready", ready_rows, default_assignee))
    found = 0
    for lane, rows, fallback in lanes:
        for row in rows:
            assignee = row["assignee"] or fallback
            if assignee and _kbd._dispatch_lane_task(conn, row, assignee, scratch, lane=lane, **kwargs):
                found += 1
                if found >= limit:
                    return found
    return found


def limit_to_memory_room(
    conn: sqlite3.Connection, result: Any, spawn_budget: Optional[int],
    ready_rows, review_rows, default_assignee: Optional[str], lane_kwargs: Mapping[str, Any],
) -> Optional[int]:
    """The tick's spawn budget once it is held to what free memory fits (``None`` = uncapped).

    While this host's workers run and no more fit, the budget is 0: they hold the memory, so the
    cards wait for one to finish (deferred, not dropped). With none running, waiting frees nothing
    and one worker still starts: the smallest host must keep making progress. The hold is reported
    as ``result.memory_pressure = "low_headroom"`` only when it keeps back a card the tick would
    otherwise have started, so a card waiting on a person, a profile cap, a respawn guard, a busy
    directory or an assignee is never blamed on memory.
    """
    room = room_for_workers()
    if room is None or (spawn_budget is not None and spawn_budget <= room):
        return spawn_budget
    if room == 0:
        board = lane_kwargs.get("board")
        workers = live_local_workers(conn) + _kbd.count_running_tasks_other_boards(board, live_local_workers)
        room = 0 if workers else 1
    if _startable(conn, ready_rows, review_rows, default_assignee, lane_kwargs, limit=room + 1) > room:
        result.memory_pressure = result.memory_pressure or "low_headroom"
    return room


# Late-bound origin namespace (see module docstring); imported LAST so this module is fully
# populated before ``kanban_db_dispatch`` imports from it.
from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_dispatch as _kbd
