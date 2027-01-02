"""Opt-in, board-scoped team self-claim: who is in a board's pool, and taking one open card.

A board may name a pool of approved profiles in ``board.json`` under
``self_claim_pool``. An open (ready, unassigned, unlocked) card then goes to a
member with a free slot that declares the card's pinned model and skills, in ONE
write transaction: dependency re-check, assignee CAS and claim CAS together, so
two members racing for one card yield exactly one owner. The dispatcher picks the
member (``kanban_db_pool_dispatch``); ``claim_next`` lets one ask for itself.
Boards without a pool, profiles outside it, and already-assigned cards are never touched.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional

POOL_KEY = "self_claim_pool"


@dataclass
class SelfClaimOutcome:
    task: Optional[_kb.Task]
    reason: str  # claimed, not_in_pool, profile_not_dispatchable, no_free_slot or no_eligible_card


def _canonical(profile: str) -> str:
    """The assignee spelling every Kanban path stores (``kanban_db::_canonical_assignee``)."""
    return _kb._canonical_assignee(profile) or ""


def read_pool(board: Optional[str] = None) -> dict[str, dict[str, Any]]:
    """``{profile: {"models": [...], "skills": [...], "slots": N}}`` for ``board`` (default: the
    current one); ``{}`` = no pool.
    ``slots`` is how many cards the member works on at once."""
    raw = _kbb.read_board_metadata(board or _kb.get_current_board()).get(POOL_KEY)
    if not isinstance(raw, dict):
        return {}
    pool: dict[str, dict[str, Any]] = {}
    for name, caps in raw.items():
        try:
            canon = _canonical(str(name))
        except ValueError:
            continue
        caps = caps if isinstance(caps, dict) else {}
        pool[canon] = {
            key: [str(v) for v in caps.get(key) or [] if v] for key in ("models", "skills")
        }
        slots = caps.get("slots")
        pool[canon]["slots"] = slots if type(slots) is int and slots > 0 else 1
    return pool


def set_pool_member(
    board: Optional[str], profile: str, *,
    models: Iterable[str] = (), skills: Iterable[str] = (), slots: int = 1,
) -> dict:
    """Add or replace one pool member with the models and skills it may take on."""
    if slots < 1:
        raise ValueError("slots must be at least 1")
    pool = read_pool(board)
    pool[_canonical(profile)] = {"models": sorted(set(models)), "skills": sorted(set(skills)), "slots": int(slots)}
    return _kbb.write_board_metadata(board, self_claim_pool=pool)


def remove_pool_member(board: Optional[str], profile: str) -> dict:
    pool = read_pool(board)
    pool.pop(_canonical(profile), None)
    return _kbb.write_board_metadata(board, self_claim_pool=pool)


def usable_pool(board: Optional[str] = None) -> dict[str, dict[str, Any]]:
    """The members this Hermes can run. Empty although ``read_pool`` is not: the pool takes no card here."""
    exists = _kbd._profile_exists_fn()
    return {name: caps for name, caps in read_pool(board).items() if exists is None or exists(name)}


def _fits(model: Optional[str], skills: Any, caps: dict[str, Any]) -> bool:
    """A pinned model must be one the member declares; every pinned skill too."""
    pinned_model = (model or "").strip()
    if pinned_model and pinned_model not in caps["models"]:
        return False
    return not isinstance(skills, list) or set(map(str, skills)) <= set(caps["skills"])


def card_fits(row: sqlite3.Row, caps: dict[str, Any]) -> bool:
    return _fits(row["model_override"], _kb._json_or(row["skills"]), caps)


def pool_view(board: Optional[str], tasks: Iterable[_kb.Task]) -> Optional[dict[str, list[str]]]:
    """What a board view says about its open cards: who may take them, and which fit nobody. None: no pool."""
    if not read_pool(board):
        return None
    members = usable_pool(board)
    return {"members": sorted(members), "no_fit": [
        task.id for task in tasks
        if not task.assignee and task.status not in ("done", "archived")
        and not any(_fits(task.model_override, task.skills, caps) for caps in members.values())]}


def running_count(conn: sqlite3.Connection, profile: str) -> int:
    return int(conn.execute(
        "SELECT COUNT(*) FROM tasks WHERE status = 'running' AND assignee = ?", (profile,)).fetchone()[0])


def _try_take(
    conn: sqlite3.Connection, task_id: str, profile: str, board: Optional[str],
    lock: str, expires: int, now: int,
) -> Optional[int]:
    """One atomic attempt on one card. Every mutable eligibility input (pool
    membership, caps and free slots, status, lock, assignee, pinned model and
    skills, parents, directory) is re-read INSIDE the write transaction, so a
    concurrent ``set-model``, assignment, block, new blocker or pool removal
    committed after candidate selection makes this attempt skip the card. Run id or None."""
    with _kb.write_txn(conn):
        caps = read_pool(board).get(profile)
        row = conn.execute(
            "SELECT model_override, skills FROM tasks WHERE id = ? AND status = 'ready' "
            "AND claim_lock IS NULL AND (assignee IS NULL OR assignee = '')",
            (task_id,),
        ).fetchone()
        if caps is None or row is None or not card_fits(row, caps):
            return None
        if running_count(conn, profile) >= caps["slots"]:
            return None
        if not _kb.ready_to_claim(conn, task_id, now) or _kb.refuse_busy_workspace_claim(conn, task_id):
            return None
        conn.execute("UPDATE tasks SET assignee = ? WHERE id = ?", (profile, task_id))
        _kb._append_event(conn, task_id, "self_claimed", {"assignee": profile, "source": POOL_KEY})
        run_id = _kb._claim_and_open_run(conn, task_id, "ready", lock, expires, now, expect_assignee=profile)
        if run_id is None:  # unreachable under the IMMEDIATE txn; never leave a half-claim behind
            raise RuntimeError(f"self-claim of {task_id} lost its claim CAS")
        return run_id


def claim_from_pool(
    conn: sqlite3.Connection, task_id: str, *, expect_assignee: str,
    board: Optional[str] = None, ttl_seconds: Optional[int] = None,
) -> Optional[_kb.Task]:
    """Give one open card to pool member ``expect_assignee``; None when either is no longer free.
    Same call shape as ``kanban_db.claim_task``, so the dispatcher can use it as a lane's claim."""
    now = int(time.time())
    run_id = _try_take(conn, task_id, expect_assignee, board, _kb._claimer_id(),
                       now + _kb._resolve_claim_ttl_seconds(ttl_seconds), now)
    if run_id is None:
        return None
    claimed = _kb.get_task(conn, task_id)
    _kb._fire_task_hook("kanban_task_claimed", claimed, task_id, run_id)
    return claimed


def claim_next(
    conn: sqlite3.Connection, profile: str, *,
    board: Optional[str] = None, ttl_seconds: Optional[int] = None,
) -> SelfClaimOutcome:
    """Claim the first open ready card (priority, then age) ``profile`` may take on ``board``.

    ``profile`` is canonicalized like every other Kanban assignee path, so
    ``Alice`` and ``alice`` are one pool member and one stored assignee."""
    try:
        profile = _canonical(profile)
    except ValueError:
        return SelfClaimOutcome(None, "not_in_pool")
    caps = read_pool(board).get(profile)
    if caps is None:
        return SelfClaimOutcome(None, "not_in_pool")
    profile_ok = _kbd._profile_exists_fn()
    if profile_ok is not None and not profile_ok(profile):
        return SelfClaimOutcome(None, "profile_not_dispatchable")
    if running_count(conn, profile) >= caps["slots"]:
        return SelfClaimOutcome(None, "no_free_slot")
    for row in open_cards(conn):
        if card_fits(row, caps):
            claimed = claim_from_pool(conn, row["id"], expect_assignee=profile, board=board, ttl_seconds=ttl_seconds)
            if claimed is not None:
                return SelfClaimOutcome(claimed, "claimed")
    return SelfClaimOutcome(None, "no_eligible_card")


def open_cards(conn: sqlite3.Connection) -> list[sqlite3.Row]:
    """Ready cards nobody is named on, in the dispatcher's order."""
    return conn.execute(
        "SELECT id, title, model_override, skills FROM tasks WHERE status = 'ready' "
        "AND claim_lock IS NULL AND (assignee IS NULL OR assignee = '') "
        "ORDER BY priority DESC, created_at ASC, id ASC"
    ).fetchall()


# Late-bound origin namespace (import-cycle breaking, as the sibling kanban_db_* modules).
from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_boards as _kbb
from hermes_cli import kanban_db_dispatch as _kbd
