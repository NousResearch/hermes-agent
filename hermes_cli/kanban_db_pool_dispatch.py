"""The dispatcher's side of a board pool: which free member gets an open card this tick.

Not a second dispatcher: ``kanban_db_dispatch`` still walks the ready cards in its order and applies
its own caps, guards and spawn. This only answers "as whom?" for a card nobody is named on.
"""

from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Optional

from hermes_cli.auth_nous import NOUS_SHARED_STORE_FILENAME, _nous_shared_auth_dir
from hermes_cli.profiles import get_profile_dir
from hermes_constants import get_default_hermes_root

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
    if not _kbsc.read_pool(board):
        return None
    if not dry_run:
        _kbps.settle(conn)
    cap = per_profile_cap if isinstance(per_profile_cap, int) and per_profile_cap > 0 else None
    return PoolTick(conn, _kbsc.usable_pool(board), cap, dry_run)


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


def keeps_slot(
    conn: sqlite3.Connection, row: sqlite3.Row, *, board: Optional[str], per_profile_cap: Optional[int],
    running: dict[str, int],
) -> bool:
    """In the look between two regular ticks, a ready card that has an agent is not started, but one that could
    start now keeps its slot: a steady flow of open cards would otherwise take every slot before its turn."""
    exists = _kbd._profile_exists_fn()
    return ((exists is None or exists(row["assignee"])) and _kbw.workspace_holder(conn, row["id"]) is None
            and _kbcg.start_refusal(conn, row["id"], lane="ready", board=board, per_profile_cap=per_profile_cap,
                                    running=running.get(row["assignee"], 0)) is None)


def _login_changed(conn: sqlite3.Connection, name: str, run: sqlite3.Row) -> bool:
    """Whether ``name``'s settings or login were saved after ``run`` was refused: its own config, keys and logins,
    or a login it shares with the other agents (only the store that holds the refused provider, so another
    agent's sign-in does not count)."""
    result, reported_at, _ = _kbrg._run_worker_result(conn, run["task_id"], run["id"])
    failed_at = reported_at or _kb._to_epoch(run["ended_at"]) or 0
    home, root, provider = get_profile_dir(name), get_default_hermes_root(), result.get("provider")
    files = [home / "config.yaml", home / ".env", home / "auth.json"]
    if provider in (None, "nous"):
        files.append(_nous_shared_auth_dir() / NOUS_SHARED_STORE_FILENAME)
    if provider is None or _holds_login(root / "auth.json", str(provider)):
        files.append(root / "auth.json")
    # Whole-second stamps: the refused run's own last write may share its second.
    return any(path.is_file() and path.stat().st_mtime >= failed_at + 1  # config-reader: ok — save time only, no value
               for path in files)


def _holds_login(store: Path, provider: str) -> bool:
    try:
        data = json.loads(store.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return False
    sections = [data.get(key) for key in ("providers", "credential_pool")] if isinstance(data, dict) else []
    return any(isinstance(section, dict) and section.get(provider) for section in sections)


def _out_of_service(conn: sqlite3.Connection, name: str) -> bool:
    """True while ``name`` would only bounce off the same wall: its last run here hit a usage limit that
    still holds, or a rejected login/model nobody has dealt with (that card is still blocked and no setting or
    login was saved since). Without this the one broken agent is always free first and runs through every
    card on the board. Any other newer run, a successful one above all, clears it."""
    runs = conn.execute(
        "SELECT r.id, r.task_id, r.outcome, r.ended_at, r.metadata, t.status FROM task_runs r JOIN tasks t ON t.id = r.task_id "
        "WHERE r.profile = ? AND r.ended_at IS NOT NULL ORDER BY r.ended_at DESC, r.id DESC LIMIT 12", (name,),
    ).fetchall()
    if not runs:
        return False
    last = _kb._json_dict(runs[0]["metadata"])
    if last.get("terminal_provider"):
        return runs[0]["status"] == "blocked" and not _login_changed(conn, name, runs[0])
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
from hermes_cli import kanban_db_claim_gate as _kbcg
from hermes_cli import kanban_db_default_assignee as _kbda
from hermes_cli import kanban_db_dispatch as _kbd
from hermes_cli import kanban_db_pool_settle as _kbps
from hermes_cli import kanban_db_respawn_guard as _kbrg
from hermes_cli import kanban_db_self_claim as _kbsc
from hermes_cli import kanban_db_workspace as _kbw
