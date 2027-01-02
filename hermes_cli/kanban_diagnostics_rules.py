"""Graph-aware kanban diagnostics rules (topic module).

Moved out of ``kanban_diagnostics.py`` to offset the line growth of
``_rule_running_parent_no_children`` under the code-health ratchet: the module
is past its line budget and only its line count may go down.

The rule itself is stateless and read-only like every other rule; it imports
the ``Diagnostic`` / ``DiagnosticAction`` dataclasses and the small field
helpers from the parent module at call time to avoid a cycle.
"""
from __future__ import annotations


def running_parent_no_children(task, events, runs, now, cfg):
    """A ``running`` card that created children but has none linked any more,
    and is only heartbeating: the summary-card deadlock (issue #172347).

    A parent (summary) worker creates child cards, then unlinks them so the
    dispatcher can spawn them, and keeps polling ``kanban_show`` for the results
    instead of finishing. The card stays ``running`` forever, holds a
    ``max_in_progress_per_profile`` slot, and nothing in the dispatcher ever
    re-evaluates it (``recompute_ready`` only scans todo/blocked).

    Fingerprint: graph present, ``children`` empty, ``children_unlinked``
    non-empty (children this card used to parent — the ``unlinked`` event on
    the child survives the link deletion), and the worker still heartbeating
    (``last_heartbeat_at`` within the dispatcher's max-stale window — a wedged
    worker is ``stale_running`` instead). Read-only.
    """
    from hermes_cli import kanban_diagnostics as kd

    if kd._task_field(task, "status") != "running":
        return []
    graph = cfg.get("_graph")
    if not isinstance(graph, dict) or graph.get("children"):
        return []
    unlinked_children = [
        child for child in (graph.get("children_unlinked") or [])
        if isinstance(child, dict) and child.get("id")
    ]
    if not unlinked_children:
        return []
    task_id = str(kd._task_field(task, "id") or "")

    from hermes_cli import kanban_db as kb

    hb = kb._to_epoch(kd._task_field(task, "last_heartbeat_at", None))
    if hb is None or (now - hb) > kb.DEFAULT_CLAIM_HEARTBEAT_MAX_STALE_SECONDS:
        return []

    child_ids = [str(child["id"]) for child in unlinked_children]
    open_children = [c for c in unlinked_children if c.get("status") not in ("done", "archived")]
    started_at = int(kd._task_field(task, "started_at", 0) or 0) or now
    # The graph only proves a past unlink — it does not prove this run is
    # still polling or that the profile cap is saturated. Name the cap as a
    # *possible* wait: the cap is unlimited by default, and the slot could be
    # held by any running card on the same profile (#172347 review).
    detail = (
        "This card is running and heartbeating but has no linked children left: it used to "
        f"parent {len(child_ids)} child card(s) that were unlinked (the unlink event is written "
        "on the CHILD card, so the link graph is empty here). Either the worker is still "
        "polling for their results instead of finishing, or it is simply not done yet — the "
        "unlink alone does not say which. While it runs it may hold a "
        "kanban.max_in_progress_per_profile slot, so a ready child on the same profile may "
        "be waiting for it (the cap is unlimited by default)."
    )
    # Inspection first: a bare ``hermes kanban complete`` on a running card
    # under a live claim is refused (LiveClaimError) unless the caller owns the
    # run or passes ``--force``, and non-review completion also needs evidence
    # (kanban_db.complete_task) — so recommend looking at the card before any
    # completion, not a command that fails for this case.
    actions = [
        kd._cli_hint(
            "Inspect the card before deciding: show its state and event stream",
            f"hermes kanban show {task_id}", suggested=True,
        ),
        kd._cli_hint(
            "Follow the card's event stream while the child work runs",
            f"hermes kanban tail {task_id}",
        ),
    ]
    return [kd.Diagnostic(
        kind="parent_running_no_children", severity="warning",
        title=f"Summary card running with 0 linked children ({len(child_ids)} unlinked)",
        detail=detail,
        actions=actions,
        first_seen_at=started_at, last_seen_at=hb, count=len(child_ids),
        data={"children_unlinked": child_ids, "children_open": [c["id"] for c in open_children],
              "last_heartbeat_at": hb},
    )]
