"""Block routing for :func:`hermes_cli.kanban_db.block_task`.

Split out of ``hermes_cli.kanban_db``: the routing decision and the ledger
evidence behind it, so the stored-counter question has one home. Reached from
``kanban_db`` late (the module imports this one at the bottom and re-exports
``BLOCK_RECURRENCE_LIMIT`` / ``_route_block``), and helpers here are looked up
on ``kanban_db`` at call time, so monkeypatching ``kanban_db.<name>`` keeps
working for both.
"""

from __future__ import annotations

import sqlite3
import time
from typing import Any, Optional

import hermes_cli.kanban_db as _kb

# Same-reason block -> unblock -> re-block cycles before the card is escalated.
# Counts unblock recurrences, NOT dispatcher failures (``DEFAULT_FAILURE_LIMIT``).
# A recurrence needs a *cycle*: see :func:`_block_loop_evidence` -- a card that has
# never been unblocked cannot be looping, whatever the stored counter says.
BLOCK_RECURRENCE_LIMIT = 2

# Block kinds whose next actor is a human by design (the card's own acceptance
# says "stop here and ask"). A loop on one of these stays in the human bucket
# (``blocked``, badged with ``block_kind``); it is never routed to ``triage``,
# because ``triage`` means "this card is malformed" and is a sink no verb
# moves a card back out of.
OWNER_GATED_BLOCK_KINDS = {"needs_input"}


def _block_loop_evidence(
    conn: sqlite3.Connection, task_id: str, kind: Optional[str], *, now: Optional[int] = None,
) -> dict:
    """Ledger evidence for a block -> unblock -> re-block cycle of ``kind``.

    The stored ``block_recurrences`` column cannot tell a loop from a designed
    hand-off, because it is only compared against the stored ``block_kind`` and
    that survives every unblock (deliberately — see :func:`kanban_db.unblock_task`).
    So a card blocked once, unblocked once (or woken from ``scheduled``) and then
    blocked once for a first-time owner decision reads as a recurrence it never
    had. The cycle is therefore established from ``task_events``: a block is
    only recurring if an ``unblocked`` event follows it. A card that has never
    been unblocked has no cycles and cannot be looping.

    Returns the evidence as a payload-shaped dict, so the escalation event can
    be audited from the record instead of from someone's recollection:
    prior block event ids, the unblock events between them, the elapsed time,
    and whether any run finished in between (progress is reported, not
    required — a re-block for the same cause is a loop either way).
    """
    now = int(time.time()) if now is None else int(now)
    rows = conn.execute(
        "SELECT id, kind, payload, created_at FROM task_events WHERE task_id = ? "
        "AND kind IN ('blocked', 'block_loop_detected', 'unblocked') ORDER BY id",
        (task_id,),
    ).fetchall()
    blocks: list[dict] = []
    open_block: Optional[dict] = None
    for row in rows:
        if row["kind"] == "unblocked":
            if open_block is not None:
                open_block["unblocks"].append(
                    {"event_id": int(row["id"]), "created_at": int(row["created_at"])}
                )
            continue
        payload = _kb._json_dict(row["payload"])
        # Only events that name this kind count. A legacy block event carried no
        # kind, so it cannot prove a loop of any particular kind — evidence of
        # nothing, which is the safe direction: an absent record never escalates.
        if payload.get("kind") != kind:
            continue
        open_block = {
            "event_id": int(row["id"]),
            "created_at": int(row["created_at"]),
            "recurrences": payload.get("recurrences"),
            "unblocks": [],
        }
        blocks.append(open_block)
    cycles = [block for block in blocks if block["unblocks"]]
    matched = cycles[-1] if cycles else None
    evidence: dict[str, Any] = {
        "detector": "unblock_cycle",
        "prior_block_event_ids": [block["event_id"] for block in blocks],
        "unblock_event_ids": [
            event["event_id"] for block in blocks for event in block["unblocks"]
        ],
        "cycles": len(cycles),
        "matched_block_event_id": matched["event_id"] if matched else None,
        "matched_unblock_event_ids": (
            [event["event_id"] for event in matched["unblocks"]] if matched else []
        ),
        "elapsed_since_matched_block_s": (now - matched["created_at"]) if matched else None,
    }
    if matched:
        first_unblock = matched["unblocks"][0]["created_at"]
        evidence["elapsed_since_matched_unblock_s"] = now - first_unblock
        evidence["runs_finished_since_matched_unblock"] = int(
            conn.execute(
                "SELECT COUNT(*) FROM task_runs WHERE task_id = ? AND started_at >= ? "
                "AND status IN ('completed', 'review')",
                (task_id, first_unblock),
            ).fetchone()[0]
        )
    return evidence


def _route_block(
    conn: sqlite3.Connection, task_id: str, kind: Optional[str], reason: Optional[str],
    source_status: str, *, requested_kind: Optional[str] = None,
) -> tuple[str, str, str, tuple, dict]:
    """``(new_status, event_kind, set_sql, params, payload)`` for :func:`kanban_db.block_task`.

    ``dependency`` never enters the human ``blocked`` bucket: it waits in
    ``todo`` for ``recompute_ready``, so a cron never sees a dependency-wait
    as something to "unblock". Callers that pass ``dependency`` with no
    incomplete parent are re-kinded to ``needs_input`` before this runs
    (see :func:`kanban_db.block_task`). Every other kind counts unblock-loop
    cycles, taken from the event ledger by :func:`_block_loop_evidence` — never
    from the stored counter, which cannot distinguish "re-blocked after an
    unblock" from "blocked once, long after an unrelated block of the same kind".

    At ``BLOCK_RECURRENCE_LIMIT`` the card is escalated with a
    ``block_loop_detected`` event that names its evidence. An *owner-gated* kind
    (``needs_input`` with a question attached) is escalated **in place**: it
    stays ``blocked``, badged with its ``block_kind``, because a human is the
    expected next actor and ``triage`` — the "this card is malformed" column,
    which dispatches nothing and which no verb moves a card back out of — would
    hide it from the one person who can act on it.
    """
    payload = {"reason": reason, "kind": kind, "source_status": source_status}
    if kind == "dependency":
        return "todo", "dependency_wait", "block_kind    = ?", (kind,), payload
    evidence = _block_loop_evidence(conn, task_id, kind)
    recurrences = 1 + evidence["cycles"]
    set_sql = "block_kind    = ?,\n                       block_recurrences = ?"
    payload = {
        "reason": reason,
        "kind": kind,
        "recurrences": recurrences,
        "source_status": source_status,
    }
    if recurrences >= BLOCK_RECURRENCE_LIMIT:
        payload.update(evidence)
        payload["limit"] = BLOCK_RECURRENCE_LIMIT
        payload["trigger"] = "unblock_cycle"
        # A hand-off is a typed request *with the question attached*; an empty
        # reason is a worker that stopped without saying why, which is not a
        # designed stop and keeps the ordinary escalation. A ``dependency``
        # block re-kinded because its parents are all terminal is not a question
        # either: nothing can satisfy that wait, so the loop is a worker bug and
        # keeps the ordinary escalation too.
        owner_gated = (
            kind in OWNER_GATED_BLOCK_KINDS
            and _kb._nonblank_str(reason) is not None
            and requested_kind != "dependency"
        )
        payload["escalation_target"] = "blocked" if owner_gated else "triage"
        if owner_gated:
            return "blocked", "block_loop_detected", set_sql, (kind, recurrences), payload
        return "triage", "block_loop_detected", set_sql, (kind, recurrences), payload
    return "blocked", "blocked", set_sql, (kind, recurrences), payload
