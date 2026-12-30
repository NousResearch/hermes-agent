"""Reading and writing one session's goal row, with the outcome of each stated precisely.

Split out of ``manager.py``: these are the persistence facts the manager's settlement logic rests
on, and keeping them apart is what lets a caller tell "no goal" from "could not read the row" and a
landed write from a refused one.
"""

from __future__ import annotations

import logging
import time
from enum import Enum
from typing import Any, Callable, Optional

logger = logging.getLogger(__name__)


def meta_key(session_id: str) -> str:
    """The ``state_meta`` key one session's goal lives under."""
    return f"goal:{session_id}"


class GoalRowStatus(Enum):
    """What a strict read established about the stored row.

    ``load_goal`` answers "is there a goal?" for presentation and returns ``None`` for both a
    missing row and a row it could not read. Mutation settlement cannot use that answer: a
    reconciliation that cannot read the row must not conclude the goal is gone, because the
    next write would then be judged against nothing.
    """
    PRESENT = "present"
    ABSENT = "absent"
    UNAVAILABLE = "unavailable"
    INVALID = "invalid"


class WriteOutcome:
    """Terminal settlement of one logical write, as the store reported it.

    Two signals exist and they answer different questions:

    * ``rolled_back`` is PER-ATTEMPT. A retry loop that contended once and then committed fires it,
      and that firing is truthful about that attempt but false about the operation. It is kept for
      consumers that only need to know an attempt happened.
    * ``settled`` is TERMINAL. The store calls it once, for the attempt whose outcome the caller
      sees, so a rollback that a later retry overwrote cannot survive as evidence the write stored
      nothing.

    A caller that classifies from ``rolled_back`` alone reports a committed operation as a refusal.
    """

    __slots__ = ("certain_noncommit", "settled")

    def __init__(self) -> None:
        self.certain_noncommit = False
        self.settled: Optional[bool] = None

    def rolled_back(self) -> None:
        self.certain_noncommit = True

    def attempt_settled(self, stored_nothing: bool) -> None:
        self.settled = stored_nothing

    @property
    def terminal_noncommit(self) -> bool:
        """Whether the store proved the FINAL attempt stored nothing."""
        return self.settled is True


def read_goal_strict(session_id: str, get_db: Callable[[], Any], decode: Callable[[str], Any],
                     ) -> tuple[GoalRowStatus, Optional[Any]]:
    """``(status, state)`` for one session's row, distinguishing unreadable from absent.

    ``PRESENT`` carries the state. ``ABSENT`` means the store answered that no row exists.
    ``UNAVAILABLE`` means the store could not be reached or the read failed; ``INVALID`` means
    the row exists but does not parse. The last two leave the caller unable to authorize
    persistence-sensitive work until a later read succeeds.
    """
    if not session_id:
        return GoalRowStatus.ABSENT, None
    db = get_db()
    if db is None:
        return GoalRowStatus.UNAVAILABLE, None
    try:
        raw = db.state_meta.get(meta_key(session_id))
    except Exception as exc:  # health: allow BLE001 -- any read failure is an unavailable row, not an absent one
        logger.debug("GoalManager: strict read failed: %s", exc, exc_info=True)
        return GoalRowStatus.UNAVAILABLE, None
    if not raw:
        return GoalRowStatus.ABSENT, None
    try:
        return GoalRowStatus.PRESENT, decode(raw)
    except Exception as exc:  # health: allow BLE001 -- an unparseable row is invalid, not absent
        logger.warning("GoalManager: could not parse stored goal for %s: %s", session_id, exc,
                       exc_info=True)
        return GoalRowStatus.INVALID, None


def write_goal(db: Any, key: str, state: Any, new_blocker: bool, *, expected: Optional[str] = None,
               outcome: Optional[WriteOutcome] = None) -> bool:
    """Store ``state`` as ``key``, optionally only over ``expected``.

    ``outcome`` receives BOTH signals: the per-attempt rollback report and the terminal settlement.
    Only the terminal one describes the operation the caller performed; a retry that contended once
    and then committed reports a rollback that must not survive as a refusal. A ``False`` return is
    itself a certain noncommit (the comparison wrote nothing).
    """
    rolled_back = outcome.rolled_back if outcome is not None else None
    attempt_settled = outcome.attempt_settled if outcome is not None else None
    if new_blocker:
        def encode(seq: int) -> str:
            state.blocker_since, state.blocker_seq = time.time(), seq
            return state.to_json()
        return db.state_meta.set_at_admission_boundary(
            key, encode, expected=expected, on_rolled_back=rolled_back,
            on_attempt_settled=attempt_settled)
    if expected is not None:
        return db.state_meta.replace(key, expected, state.to_json(),
                                     on_rolled_back=rolled_back,
                                     on_attempt_settled=attempt_settled)
    db.state_meta.set(key, state.to_json(), on_rolled_back=rolled_back,
                      on_attempt_settled=attempt_settled)
    return True


def adopt_lineage(row: Any, held: Any) -> Any:
    """Lay a manager's own unpersisted advances back on the row it just adopted.

    The IDENTITY the guard compares must equal the STORED row exactly, or the conditional write can
    never match; the WORKING state then gets these advances back, or a turn already spent is lost.

    Turn accounting belongs to a ROUND: when the stored row is already in a later round, another
    writer reset the budget, so these older counts would un-spend the new round.
    """
    if row.round == getattr(held, "round", row.round):
        row.turns_used = max(row.turns_used, held.turns_used)
        row.last_turn_at = max(row.last_turn_at or 0.0, held.last_turn_at or 0.0)
    return row


__all__ = [
    "GoalRowStatus",
    "WriteOutcome",
    "adopt_lineage",
    "meta_key",
    "read_goal_strict",
    "write_goal",
]
