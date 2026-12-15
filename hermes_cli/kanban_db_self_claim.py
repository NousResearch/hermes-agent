"""Opt-in, board-scoped team self-claim.

A board may name a pool of approved profiles in ``board.json`` under
``self_claim_pool``. A pool member can then take the next free (ready,
unassigned, unlocked) card whose pinned model and skills it declares, in ONE
write transaction: dependency re-check, assignee CAS and claim CAS together, so
two members racing for one card yield exactly one owner. Boards without a pool,
profiles outside it, and already-assigned cards are never touched; the
dispatcher's own routing (assignees, ``kanban.default_assignee``) is unchanged.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from typing import Iterable, Optional

POOL_KEY = "self_claim_pool"


@dataclass
class SelfClaimOutcome:
    task: Optional[_kb.Task]
    reason: str  # "claimed" | "not_in_pool" | "profile_not_dispatchable" | "no_eligible_card"


def _canonical(profile: str) -> str:
    """The assignee spelling every Kanban path stores (``kanban_db::_canonical_assignee``)."""
    return _kb._canonical_assignee(profile) or ""


def read_pool(board: Optional[str] = None) -> dict[str, dict[str, list[str]]]:
    """``{profile: {"models": [...], "skills": [...]}}`` for ``board``; ``{}`` = opt-out."""
    raw = _kbb.read_board_metadata(board).get(POOL_KEY)
    if not isinstance(raw, dict):
        return {}
    pool: dict[str, dict[str, list[str]]] = {}
    for name, caps in raw.items():
        try:
            canon = _canonical(str(name))
        except ValueError:
            continue
        caps = caps if isinstance(caps, dict) else {}
        pool[canon] = {
            key: [str(v) for v in caps.get(key) or [] if v] for key in ("models", "skills")
        }
    return pool


def set_pool_member(
    board: Optional[str], profile: str, *,
    models: Iterable[str] = (), skills: Iterable[str] = (),
) -> dict:
    """Add or replace one pool member with the models and skills it may take on."""
    pool = read_pool(board)
    pool[_canonical(profile)] = {"models": sorted(set(models)), "skills": sorted(set(skills))}
    return _kbb.write_board_metadata(board, self_claim_pool=pool)


def remove_pool_member(board: Optional[str], profile: str) -> dict:
    pool = read_pool(board)
    pool.pop(_canonical(profile), None)
    return _kbb.write_board_metadata(board, self_claim_pool=pool)


def card_fits(row: sqlite3.Row, caps: dict[str, list[str]]) -> bool:
    """A pinned model must be one the member declares; every pinned skill too."""
    pinned_model = (row["model_override"] or "").strip()
    if pinned_model and pinned_model not in caps["models"]:
        return False
    skills = _kb._json_or(row["skills"])
    if isinstance(skills, list) and not set(map(str, skills)) <= set(caps["skills"]):
        return False
    return True


def _try_take(
    conn: sqlite3.Connection, task_id: str, profile: str, board: Optional[str],
    lock: str, expires: int, now: int,
):
    """One atomic attempt on one card. Every mutable eligibility input (pool
    membership and caps, status, lock, assignee, pinned model and skills,
    parents) is re-read INSIDE the write transaction, so a concurrent
    ``set-model``, assignment, block, new blocker or pool removal committed after
    candidate selection makes this attempt skip the card. Run id or None."""
    with _kb.write_txn(conn):
        caps = read_pool(board).get(profile)
        row = conn.execute(
            "SELECT model_override, skills FROM tasks WHERE id = ? AND status = 'ready' "
            "AND claim_lock IS NULL AND (assignee IS NULL OR assignee = '')",
            (task_id,),
        ).fetchone()
        if caps is None or row is None or not card_fits(row, caps):
            return None
        if not _kb._parents_satisfied(conn, task_id):
            return None
        took = conn.execute(
            "UPDATE tasks SET assignee = ? WHERE id = ? AND status = 'ready' "
            "AND claim_lock IS NULL AND (assignee IS NULL OR assignee = '')",
            (profile, task_id),
        )
        if took.rowcount != 1:
            return None
        _kb._append_event(conn, task_id, "self_claimed", {"assignee": profile, "source": POOL_KEY})
        run_id = _kb._claim_and_open_run(conn, task_id, "ready", lock, expires, now, expect_assignee=profile)
        if run_id is None:  # unreachable under the IMMEDIATE txn; never leave a half-claim behind
            raise RuntimeError(f"self-claim of {task_id} lost its claim CAS")
        return run_id


def claim_next(
    conn: sqlite3.Connection, profile: str, *,
    board: Optional[str] = None, ttl_seconds: Optional[int] = None,
) -> SelfClaimOutcome:
    """Claim the oldest free ready card ``profile`` may take on ``board``.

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
    rows = conn.execute(
        "SELECT id, model_override, skills FROM tasks WHERE status = 'ready' "
        "AND claim_lock IS NULL AND (assignee IS NULL OR assignee = '') "
        "ORDER BY priority DESC, created_at ASC, id ASC"
    ).fetchall()
    now = int(time.time())
    lock = _kb._claimer_id()
    expires = now + _kb._resolve_claim_ttl_seconds(ttl_seconds)
    for row in rows:
        if not card_fits(row, caps):
            continue
        run_id = _try_take(conn, row["id"], profile, board, lock, expires, now)
        if run_id is not None:
            claimed = _kb.get_task(conn, row["id"])
            _kb._fire_task_hook("kanban_task_claimed", claimed, row["id"], run_id)
            return SelfClaimOutcome(claimed, "claimed")
    return SelfClaimOutcome(None, "no_eligible_card")


# Late-bound origin namespace (import-cycle breaking, as the sibling kanban_db_* modules).
from hermes_cli import kanban_db as _kb
from hermes_cli import kanban_db_boards as _kbb
from hermes_cli import kanban_db_dispatch as _kbd
