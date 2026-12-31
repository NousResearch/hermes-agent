"""Wait-barrier evaluation and conditional auto-expiry for ``GoalManager``."""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

from hermes_cli.goals import rotation
from persistence.core.errors import PersistenceError

logger = logging.getLogger(__name__)

_MAX_EXPIRY_RETRIES = 4


def barrier_holding(
    state: Any,
    session_id: str,
    *,
    session_waiting: Callable[[str], bool],
    pid_alive: Callable[[int], bool],
    active_delegations: Callable[[Optional[str]], int],
    max_barrier_wait_s: float,
    now: float,
) -> Optional[bool]:
    """``None`` when inactive or unparked, ``True`` while the barrier holds, ``False`` once expired."""
    if state.status != "active":
        return None
    if state.waiting_on_session is not None:
        still = session_waiting(state.waiting_on_session)
    elif state.waiting_on_pid is not None:
        still = pid_alive(state.waiting_on_pid)
    elif state.waiting_until:
        still = now < state.waiting_until
        if still and state.waiting_on_delegations > 0 and active_delegations(session_id) < state.waiting_on_delegations:
            still = False
    else:
        return None
    if still and state.waiting_since and state.waiting_until == 0.0 and now - state.waiting_since > max_barrier_wait_s:
        logger.info("goal %s: wait barrier on %s exceeded %ds; resuming judging",
                    session_id, state.waiting_on_session or state.waiting_on_pid, max_barrier_wait_s)
        return False
    return still


def _expire_if_unchanged(
    mgr: Any,
    *,
    get_db: Callable[[], Any],
    meta_key: Callable[[str], str],
    decode: Callable[[str], Any],
    write_goal: Callable[..., bool],
    snapshot: Callable[[Any], dict[str, Any]],
) -> bool:
    """Clear an expired barrier only if the stored row still matches this manager's snapshot.

    Returns ``True`` when the clear landed (or no DB exists outside ``unless_replaced``),
    ``False`` when another writer modified the stored row first.
    """
    state = mgr._state
    expected = mgr._judged if mgr._judged is not None else mgr._persisted
    db = get_db()
    if not mgr.session_id or db is None or expected is None:
        if mgr._judged is not None:
            mgr.superseded = True
            return False
        # Keep in-memory expiry local. Reopening the store here could overwrite
        # a pause or a replacement wait without checking the saved snapshot.
        state.clear_wait()
        mgr._persisted = snapshot(state)
        return True
    cleared = decode(state.to_json())
    cleared.clear_wait()
    landed = rotation.claimed_write(
        db, mgr.session_id, meta_key,
        rotation.matches_snapshot(decode, expected),
        lambda sid, raw: write_goal(db, meta_key(sid), cleared, False, expected=raw),
    )
    if landed is None:
        if mgr._judged is not None:
            mgr.superseded = True
        return False
    state.clear_wait()
    mgr.session_id = landed
    mgr._persisted = snapshot(state)
    if mgr._judged is not None:
        mgr._judged = mgr._persisted
        mgr.superseded = False
    return True


def check_waiting(
    mgr: Any,
    *,
    resuming: bool,
    session_waiting: Callable[[str], bool],
    pid_alive: Callable[[int], bool],
    active_delegations: Callable[[Optional[str]], int],
    max_barrier_wait_s: float,
    get_db: Callable[[], Any],
    meta_key: Callable[[str], str],
    decode: Callable[[str], Any],
    write_goal: Callable[..., bool],
    snapshot: Callable[[Any], dict[str, Any]],
) -> bool:
    """Evaluate ``mgr``'s wait barrier and lazily clear it only if SQLite still matches the snapshot.

    On a compare-and-set conflict, refresh ``mgr`` from SQLite and honor the newer persisted state:
    inside ``unless_replaced()`` mark ``superseded`` without writing over the changed row; outside
    it, re-evaluate so a replacement wait stays parked, a pause/clear/replacement is preserved, and
    a newer already-expired wait clears cleanly against its own snapshot.
    """
    for _ in range(_MAX_EXPIRY_RETRIES):
        state = mgr._state
        if state is None or state.status != "active":
            return False
        if resuming and active_delegations(mgr.session_id):
            return True  # a CLI reminder must not run ahead of the results
        holding = barrier_holding(
            state, mgr.session_id,
            session_waiting=session_waiting, pid_alive=pid_alive,
            active_delegations=active_delegations,
            max_barrier_wait_s=max_barrier_wait_s, now=time.time(),
        )
        if holding is not False:
            return bool(holding)
        try:
            expired = _expire_if_unchanged(
                mgr, get_db=get_db, meta_key=meta_key, decode=decode,
                write_goal=write_goal, snapshot=snapshot,
            )
        except PersistenceError:
            # The store could not confirm the clear. Stay parked until the next check.
            logger.debug("goal %s: cannot confirm wait expiry", mgr.session_id, exc_info=True)
            return True
        if expired:
            return False
        mgr.refresh()
        if mgr._judged is not None:
            break
    state = mgr._state
    if state is None or state.status != "active":
        return False
    if resuming and active_delegations(mgr.session_id):
        return True
    return barrier_holding(
        state, mgr.session_id,
        session_waiting=session_waiting, pid_alive=pid_alive,
        active_delegations=active_delegations,
        max_barrier_wait_s=max_barrier_wait_s, now=time.time(),
    ) is True
