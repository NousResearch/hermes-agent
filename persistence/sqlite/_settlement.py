"""What a failed write attempt proves about whether anything was stored.

``StoreHolder._execute_write`` retries a locked/busy attempt, so one logical write is many physical
attempts. These helpers keep the two signals apart:

* ``settle_failed_attempt`` reports what ONE attempt proved (its rollback is per-attempt).
* ``report_terminal`` carries the LAST attempt's verdict, which is the only one that describes the
  operation the caller performed.

The distinction is load-bearing: a retry that contended once and then committed must not leave its
earlier rollback looking like the operation's outcome, and a rollback that itself fails proves
nothing either way — SQLite's teardown may have committed, so the settlement stays unknown rather
than denying a write that may have landed.
"""
from __future__ import annotations

import sqlite3
from typing import Callable, Optional

__all__ = ["report_terminal", "settle_failed_attempt"]


def settle_failed_attempt(conn: sqlite3.Connection,
                          on_rolled_back: Optional[Callable[[], None]],
                          ) -> tuple[bool, bool, bool]:
    """Roll back a failed attempt and report what it proved.

    Returns ``(stored_nothing, reported, unprovable)``. A COMMIT that ended the transaction itself
    may have landed, so the transaction being still open is the only proof of a noncommit — and only
    if the rollback then succeeds. A rollback that FAILS settles nothing either way.
    """
    if not conn.in_transaction:
        # Nothing to roll back and nothing stored: the write never opened a transaction.
        return False, False, False
    # The rollback is unconditional — a failed attempt must never leave its transaction open for
    # the next writer — but a rollback that FAILS proves nothing, so nothing is reported.
    try:
        conn.rollback()
    except Exception:  # health: allow BLE001 -- blind by design; a failed rollback proves nothing
        # Unprovability is a fact about the TRANSACTION, not about who is listening: a rollback that
        # failed settled nothing either way, whether or not a reporter was registered. Deriving it
        # from ``on_rolled_back`` made the classification depend on an optional observer, so a caller
        # with no reporter read a failed rollback as a proved noncommit and a retry then reported
        # that earlier doubt as its own terminal verdict.
        return False, False, True
    if on_rolled_back is not None:
        on_rolled_back()
        return True, True, False
    # Rolled back with no reporter: it certainly stored nothing, but nobody asked to be told.
    return True, False, False


def report_terminal(callback: Optional[Callable[[bool], None]], stored_nothing: bool) -> None:
    """Tell the caller what the FINAL attempt of this logical write settled."""
    if callback is not None:
        callback(bool(stored_nothing))
