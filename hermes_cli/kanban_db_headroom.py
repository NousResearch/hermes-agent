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


def limit_to_memory_room(
    conn: sqlite3.Connection, result: Any, spawn_budget: Optional[int], board: Optional[str],
) -> tuple[bool, Optional[int]]:
    """``(may_spawn, spawn_budget)`` once the tick's budget is held to what free memory fits.

    While other workers run and no more fit, nothing starts: they hold the memory, so the tasks
    wait for one to finish (deferred, not dropped). With nothing running, waiting frees nothing
    and one worker still starts: the smallest host must keep making progress. A hold that keeps
    work waiting is reported as ``result.memory_pressure = "low_headroom"``.
    """
    room = room_for_workers()
    if room is None or (spawn_budget is not None and spawn_budget <= room):
        return True, spawn_budget
    if room == 0:
        running = _kbd.count_running_tasks(conn) + _kbd.count_running_tasks_other_boards(board)
        room = 0 if running else 1
    waiting = conn.execute(
        "SELECT COUNT(*) FROM tasks WHERE status IN ('ready', 'review') AND claim_lock IS NULL"
    ).fetchone()[0]
    if waiting > room:
        result.memory_pressure = result.memory_pressure or "low_headroom"
    return (True, room) if room else (False, None)


# Late-bound origin namespace (see module docstring); imported LAST so this module is fully
# populated before ``kanban_db_dispatch`` imports from it.
from hermes_cli import kanban_db_dispatch as _kbd
