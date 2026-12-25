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
    actions = [
        kd._cli_hint(
            "Complete the summary card if the child work is done",
            f"hermes kanban complete {task_id}", suggested=True,
        ),
    ]
    # ``link_tasks`` refuses a child that is already running (hermes_cli/kanban_db
    # link_tasks), so hint a child the command would actually accept: a
    # finished one first (re-linking restores the gate without disturbing a
    # live run), otherwise the first idle one, and nothing when every unlinked
    # child is running — the hint must not name a command that raises.
    linkable = [str(c["id"]) for c in unlinked_children
                if c.get("status") in ("todo", "ready", "blocked", "done", "archived")]
    finished = [str(c["id"]) for c in unlinked_children
                if c.get("status") in ("done", "archived")]
    link_target = (finished or linkable or [None])[0]
    if link_target:
        actions.append(kd._cli_hint(
            "Or re-link a child so the dependency gate serialises the work",
            f"hermes kanban link {task_id} {link_target}",
        ))
    return [kd.Diagnostic(
        kind="parent_running_no_children", severity="warning",
        title=f"Summary card running with 0 linked children ({len(child_ids)} unlinked)",
        detail="This card is running and heartbeating but has no linked children left: it used to "
               f"parent {len(child_ids)} child card(s) that were unlinked (the unlink event is written "
               "on the CHILD card, so the link graph is empty here) while the worker keeps polling for "
               "their results instead of finishing. The card holds a kanban.max_in_progress_per_profile "
               "slot the whole time, so a ready child on the same profile cannot spawn — the "
               "deadlock this diagnostic names. Complete the card, or re-link the children.",
        actions=actions,
        first_seen_at=started_at, last_seen_at=hb, count=len(child_ids),
        data={"children_unlinked": child_ids, "children_open": [c["id"] for c in open_children],
              "last_heartbeat_at": hb},
    )]
