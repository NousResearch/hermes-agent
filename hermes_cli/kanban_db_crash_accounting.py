"""Crash accounting: how a dead worker's crash is charged against the breaker.

Split out of ``hermes_cli.kanban_db_dispatch`` (that module is over the
repo's file-size cap, so it may not grow); the breaker itself stays there.

The policy lives in one place:

  * a transport interruption — the owner's ledger says the attempt was cut
    short from outside — is not a work failure, so it never counts toward
    the systemic same-fingerprint group;
  * three or more interruptions in ONE crash sweep are one shared host event
    (a reboot, a container restart, a deploy): the cards are requeued with no
    charge, because the host failed, not the cards;
  * a LONE interruption still charges the breaker, so the ``failure_limit``
    budget keeps covering that class;
  * a wave of genuine work failures still trips the systemic rule;
  * a protocol violation and a revoked credential keep their own books (the
    first is the card's own doing, the second cannot be healed by a retry).

This module deliberately imports nothing from ``hermes_cli``: the dispatcher
passes in the primitives it owns (the failure recorder and the
protocol-violation streak), so neither side has to import the other.
"""

from __future__ import annotations

import logging
import re
import sqlite3

# The dispatcher's own logger, by name: the same stream, without an import
# cycle back into the dispatcher.
_log = logging.getLogger("hermes_cli.kanban_db")

# How many transport interruptions in ONE crash sweep make a shared event (a host
# reboot, a container restart, a deploy) rather than N independent losses. At that
# size the cards are requeued without a charge: the host, not the cards, failed.
# Below it a lone interruption still charges the breaker, so the ``failure_limit``
# budget keeps covering that class.
SHARED_INTERRUPTION_THRESHOLD = 3


def error_fingerprint(error_text: str) -> str:
    """Normalize an error message (strip PIDs, timestamps) so same-root-cause errors group."""
    fp = re.sub(r'\bpid \d+\b', 'pid N', error_text[:80])
    fp = re.sub(r'\b\d{10,}\b', '<TS>', fp)
    return fp.lower().strip()


def is_transport_interruption(dead) -> bool:
    """True when the owner's ledger says the attempt was cut short from outside.

    A host reboot, a container restart, a deploy or a lost managed execution
    interrupts the turn: the card's work never failed, so the host did. Only the
    owner's own ledger can tell that apart from a work failure, so this reads the
    verdict ``apply_attempt_note`` carried onto the crash payload.
    """
    return dead.event_payload.get("admission_outcome") == "interrupted"


def _partition(crash_details: list) -> tuple[dict[str, int], list[str]]:
    """Split the sweep into work-failure fingerprints and transport interruptions."""
    fingerprints: dict[str, int] = {}
    interruptions: list[str] = []
    for tid, _, _, dead in crash_details:
        if is_transport_interruption(dead):
            interruptions.append(tid)
            continue
        fp = error_fingerprint(dead.error_text)
        fingerprints[fp] = fingerprints.get(fp, 0) + 1
    return fingerprints, interruptions


def _book_protocol_violation(conn, tid, pid, claimer, dead, record_failure, streak_of, violation_limit) -> bool:
    """Book a clean-exit protocol violation against the violation-only budget."""
    streak = streak_of(conn, tid)
    trow = conn.execute("SELECT max_retries FROM tasks WHERE id = ?", (tid,)).fetchone()
    if trow is None:
        return False  # task deleted mid-loop
    task_override = trow["max_retries"] if "max_retries" in trow.keys() else None
    limit = int(task_override) if task_override is not None else violation_limit
    if streak < limit:
        # Below budget: already back at ``ready`` with the error stamped.
        # No failure recorded — must not consume the unified budget.
        return False
    # ``force_trip``: the decision (incl. per-task ``max_retries``) was
    # already made against the violation streak above.
    return record_failure(
        conn, tid,
        error=dead.error_text,
        outcome="crashed",
        failure_limit=limit,
        force_trip=True,
        release_claim=False,
        end_run=False,
        event_payload_extra={
            "pid": pid,
            "claimer": claimer,
            "protocol_violations": streak,
            "protocol_violation_limit": limit,
        },
    )


def _book_terminal_provider(conn, tid, pid, claimer, dead, record_failure) -> bool:
    """Book an unrecoverable provider fault (revoked credential, missing model)."""
    # A retry cannot heal a revoked credential or a missing model, so the whole
    # ``failure_limit`` budget would be spent on identical failures.
    # ``force_trip`` blocks now, sticky: ``recompute_ready`` must not
    # auto-resume it before the operator fixes the provider.
    return record_failure(
        conn, tid,
        error=dead.error_text,
        outcome="crashed",
        force_trip=True,
        release_claim=False,
        end_run=False,
        event_payload_extra={"pid": pid, "claimer": claimer, "terminal_provider": True},
    )


def _book_work_failure(conn, tid, pid, claimer, dead, fingerprints, record_failure) -> bool:
    """Book a genuine work failure against the ordinary breaker budget."""
    is_systemic = fingerprints.get(error_fingerprint(dead.error_text), 0) >= 3
    extra = {"pid": pid, "claimer": claimer}
    if is_systemic:
        # Trips at 1, below any ``failure_limit``: hold it for an operator.
        extra["sticky"] = True
    return record_failure(
        conn, tid,
        error=dead.error_text,
        outcome="crashed",
        failure_limit=1 if is_systemic else None,
        release_claim=False,
        end_run=False,
        event_payload_extra=extra,
    )


def account_crashes(
    conn: sqlite3.Connection,
    crash_details: list,
    *,
    record_failure,
    violation_streak,
    violation_limit,
) -> list[str]:
    """Count each crash against the breaker; returns the task ids it tripped.

    Protocol violations get a BOUNDED violation-only budget independent of
    ``consecutive_failures`` (per-task ``max_retries`` takes precedence);
    systemic same-error crashes (>= 3 identical fingerprints this tick) and
    terminal provider errors (credential revoked, model gone — a retry cannot
    heal them) trip immediately.

    A transport interruption is not a work failure, so it never counts toward the
    systemic group: a shared kill (host reboot, container restart, a deploy) must
    not trip the breaker for work the cards never got to do. When such
    interruptions arrive together they are requeued WITHOUT a charge at all —
    the host failed, not the cards — whatever their exit code looked like.

    ``record_failure`` and ``violation_streak`` are the dispatcher's own
    primitives, passed in so this module never has to import the dispatcher.
    """
    fingerprints, interruptions = _partition(crash_details)
    shared_kill = len(interruptions) >= SHARED_INTERRUPTION_THRESHOLD
    if shared_kill:
        _log.warning(
            "kanban dispatch: %d workers were cut short in the same tick (shared kill) "
            "— requeued without charging a failure: %s",
            len(interruptions), ", ".join(sorted(interruptions)),
        )
    auto_blocked: list[str] = []
    for tid, pid, claimer, dead in crash_details:
        if dead.protocol_violation:
            tripped = _book_protocol_violation(
                conn, tid, pid, claimer, dead, record_failure, violation_streak, violation_limit,
            )
        elif dead.terminal_provider:
            tripped = _book_terminal_provider(conn, tid, pid, claimer, dead, record_failure)
        elif shared_kill and is_transport_interruption(dead):
            # The host failed, not the card: this worker was cut short together
            # with the rest of the wave. Requeue it and charge it nothing — a
            # mass kill must not take live work off the board, and the ordinary
            # counter must not reach the breaker on the cards that were already
            # carrying failures.
            record_failure(
                conn, tid,
                error=dead.error_text,
                outcome="crashed",
                infrastructure=True,
                release_claim=False,
                end_run=False,
            )
            tripped = False
        else:
            tripped = _book_work_failure(
                conn, tid, pid, claimer, dead, fingerprints, record_failure,
            )
        if tripped:
            auto_blocked.append(tid)
    return auto_blocked
