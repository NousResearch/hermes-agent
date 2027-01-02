"""The dispatcher's side of a board pool: which free member gets an open card this tick.

Not a second dispatcher: ``kanban_db_dispatch`` still walks the ready cards in its order and applies
its own caps, guards and spawn. This only answers "as whom?" for a card nobody is named on.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Optional

if TYPE_CHECKING:
    from hermes_cli.kanban_db_dispatch import DispatchResult


@dataclass
class PoolTick:
    """One board's pool during one dispatch tick."""

    conn: sqlite3.Connection
    members: dict[str, dict[str, Any]]
    cap: Optional[int]
    dry_run: bool

    def member_for(self, task_id: str, result: DispatchResult) -> Optional[str]:
        """The free member to run ``task_id`` as, or None (the card waits; the reason is on ``result``)."""
        row = self.conn.execute("SELECT model_override, skills FROM tasks WHERE id = ?", (task_id,)).fetchone()
        fitting = [name for name, caps in self.members.items() if row is not None and _kbsc.card_fits(row, caps)]
        if not fitting:
            result.skipped_unassigned.append(task_id)
            return None
        free = [name for name in fitting if self._free(name, result)]
        if not free:
            result.pool_waiting.append(task_id)
            return None
        # A member that already failed this card goes last, so one broken agent cannot use up its retries.
        return min(free, key=lambda name: (self._failures(task_id, name), self._running(name, result), name))

    def _running(self, name: str, result: DispatchResult) -> int:
        previewed = sum(who == name for _tid, who, _ws in result.spawned) if self.dry_run else 0
        return _kbsc.running_count(self.conn, name) + previewed

    def _free(self, name: str, result: DispatchResult) -> bool:
        slots = self.members[name]["slots"]
        limit = slots if self.cap is None else min(slots, self.cap)
        return self._running(name, result) < limit and not _out_of_service(self.conn, name)

    def _failures(self, task_id: str, name: str) -> int:
        return int(self.conn.execute(
            "SELECT COUNT(*) FROM task_runs WHERE task_id = ? AND profile = ? "
            "AND outcome IN ('crashed', 'timed_out', 'stale', 'reclaimed', 'spawn_failed', 'gave_up')",
            (task_id, name)).fetchone()[0])


def open_tick(
    conn: sqlite3.Connection, board: Optional[str], result: DispatchResult, *,
    per_profile_cap: Optional[int], dry_run: bool,
) -> Optional[PoolTick]:
    """This board's pool for one tick, after settling the cards whose runs ended; None without a pool."""
    members = _kbsc.read_pool(board)
    if not members:
        return None
    if not dry_run:
        _kbps.settle(conn, result.auto_blocked)
    exists: Optional[Callable[[str], bool]] = _kbd._profile_exists_fn()
    usable = {name: caps for name, caps in members.items() if exists is None or exists(name)}
    cap = per_profile_cap if isinstance(per_profile_cap, int) and per_profile_cap > 0 else None
    return PoolTick(conn, usable, cap, dry_run)


def route_ready(
    conn: sqlite3.Connection, row: sqlite3.Row, pool: Optional[PoolTick], default_assignee: Optional[str],
    result: DispatchResult, *, dry_run: bool,
) -> tuple[Optional[str], str]:
    """``(assignee, lane)`` for one ready row: its own assignee, else the pool's pick, else the default."""
    if row["assignee"]:
        return row["assignee"], "ready"
    if pool is not None:
        return pool.member_for(row["id"], result), "pool"
    return _kbda.fill_default_assignee(conn, row["id"], default_assignee, result, dry_run=dry_run), "ready"


def _out_of_service(conn: sqlite3.Connection, name: str) -> bool:
    """True while ``name`` would only bounce off the same wall: its last run here hit a usage limit that
    still holds, or a rejected login/model nobody has dealt with (that card is still blocked). Without
    this the one broken agent is always free first and runs through every card on the board."""
    runs = conn.execute(
        "SELECT r.outcome, r.ended_at, r.metadata, t.status FROM task_runs r JOIN tasks t ON t.id = r.task_id "
        "WHERE r.profile = ? AND r.ended_at IS NOT NULL ORDER BY r.ended_at DESC, r.id DESC LIMIT 12", (name,),
    ).fetchall()
    if not runs:
        return False
    last = _kb._json_dict(runs[0]["metadata"])
    if last.get("terminal_provider"):
        return runs[0]["status"] == "blocked"
    if runs[0]["outcome"] != "rate_limited":
        return False
    route = last.get("rate_limit_agent_route")
    if route is not None and _kbrg._agent_route_fingerprint(name) not in (None, route):
        return False  # its model settings changed since
    ended, hold = _kb._to_epoch(runs[0]["ended_at"]) or 0, _kb._resolve_rate_limit_cooldown_seconds()
    resets_at = _kbrg._finite_positive_float(last.get("quota_resets_at"))
    if resets_at is not None:
        return time.time() < max(resets_at, ended + hold)
    if last.get("failure_reason") in (None, *_kbrg._QUOTA_BACKOFF_REASONS):
        streak = next((i for i, run in enumerate(runs) if run["outcome"] != "rate_limited"), len(runs))
        hold = min(hold * 2 ** (streak - 1), _kbrg._resolve_rate_limit_max_cooldown_seconds())
    return time.time() < ended + hold


# Late-bound origin namespace (import-cycle breaking, as the sibling kanban_db_* modules).
from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_default_assignee as _kbda
from hermes_cli import kanban_db_dispatch as _kbd
from hermes_cli import kanban_db_pool_settle as _kbps
from hermes_cli import kanban_db_respawn_guard as _kbrg
from hermes_cli import kanban_db_self_claim as _kbsc
