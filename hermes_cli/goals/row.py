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
    """Whether the store proved a write stored nothing.

    The holder calls ``rolled_back`` only for an attempt whose transaction was still open when it
    failed, which is the store's own proof of a noncommit. Every other failure leaves the flag
    unset, because an error raised after the commit is indistinguishable from one raised before it.
    """

    __slots__ = ("certain_noncommit",)

    def __init__(self) -> None:
        self.certain_noncommit = False

    def rolled_back(self) -> None:
        self.certain_noncommit = True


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
               on_rolled_back: Optional[Callable[[], None]] = None) -> bool:
    """Store ``state`` as ``key``, optionally only over ``expected``.

    ``on_rolled_back`` carries the store's proof that an attempt stored nothing; a ``False``
    return is itself a certain noncommit (the comparison wrote nothing).
    """
    if new_blocker:
        def encode(seq: int) -> str:
            state.blocker_since, state.blocker_seq = time.time(), seq
            return state.to_json()
        return db.state_meta.set_at_admission_boundary(
            key, encode, expected=expected, on_rolled_back=on_rolled_back)
    if expected is not None:
        return db.state_meta.replace(key, expected, state.to_json(),
                                     on_rolled_back=on_rolled_back)
    db.state_meta.set(key, state.to_json(), on_rolled_back=on_rolled_back)
    return True


__all__ = [
    "GoalRowStatus",
    "WriteOutcome",
    "meta_key",
    "read_goal_strict",
    "write_goal",
]
