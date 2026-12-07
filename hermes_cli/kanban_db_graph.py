"""Task graph initialization and atomic decomposition persistence."""
from __future__ import annotations

import os
import sqlite3
import time
from typing import Any, Optional


def _recovery_actor() -> str:
    """Resolve coordinator authority at recovery time, including direct DB callers."""
    from hermes_cli.kanban_ops import _kanban_config
    from hermes_cli.profiles import current_profile_name

    if os.environ.get("HERMES_KANBAN_TASK"):
        raise PermissionError("recover-triage is coordinator-only; workers must hand off")
    actor = current_profile_name("user") or "user"
    coordinator = str(_kanban_config().get("orchestrator_profile") or "").strip()
    if not coordinator or actor != coordinator:
        raise PermissionError(
            "recover-triage is coordinator-only; active profile must match explicitly "
            "configured kanban.orchestrator_profile"
        )
    return actor


def recover_transient_triage_task(
    conn: sqlite3.Connection, task_id: str, *, expected_assignee: str, reason: str,
) -> tuple[bool, Optional[str]]:
    """Recover one settled transient breaker without rewriting its graph or history."""
    from hermes_cli.kanban_db import _append_event, _json_dict, unsatisfied_parents, write_txn

    actor = _recovery_actor()
    expected = expected_assignee.strip()
    decision = reason.strip()
    if not expected:
        return False, "an expected assignee is required"
    if not decision:
        return False, "a coordinator reason is required"

    with write_txn(conn):
        row = conn.execute(
            "SELECT status, assignee, current_run_id, claim_lock, claim_expires, worker_pid, "
            "block_kind, block_recurrences FROM tasks WHERE id = ?", (task_id,),
        ).fetchone()
        if row is None:
            return False, f"task {task_id} not found"
        if row["status"] != "triage":
            return False, f"task {task_id} is {row['status']!r}; recovery only applies to triage"
        if any(row[field] is not None for field in (
            "current_run_id", "claim_lock", "claim_expires", "worker_pid",
        )):
            return False, f"task {task_id} has an active run"
        open_run = conn.execute(
            "SELECT id FROM task_runs WHERE task_id = ? AND ended_at IS NULL LIMIT 1", (task_id,),
        ).fetchone()
        if open_run is not None:
            return False, f"task {task_id} has an active run"
        if row["assignee"] != expected:
            return False, f"task {task_id} assignee does not match expected assignee {expected!r}"
        if row["block_kind"] != "transient":
            return False, f"task {task_id} was not escalated by a transient block-loop breaker"

        escalation = conn.execute(
            "SELECT id, payload FROM task_events WHERE task_id = ? "
            "AND kind = 'block_loop_detected' ORDER BY id DESC LIMIT 1", (task_id,),
        ).fetchone()
        payload = _json_dict(escalation["payload"]) if escalation is not None else {}
        recurrence = int(row["block_recurrences"] or 0)
        if (
            escalation is None
            or payload.get("kind") != "transient"
            or int(payload.get("recurrences") or 0) != recurrence
            or int(payload.get("limit") or 0) <= 0
            or recurrence < int(payload["limit"])
        ):
            return False, f"task {task_id} has no matching transient block-loop escalation"

        parents = unsatisfied_parents(conn, task_id)
        if parents:
            return False, "unsatisfied parent dependencies: " + ", ".join(
                f"{parent_id} ({status})" for parent_id, status in parents
            )
        changed = conn.execute(
            "UPDATE tasks SET status = 'ready' WHERE id = ? AND status = 'triage' "
            "AND current_run_id IS NULL AND claim_lock IS NULL AND claim_expires IS NULL "
            "AND worker_pid IS NULL AND assignee = ? AND block_kind = 'transient' "
            "AND block_recurrences = ?",
            (task_id, expected, recurrence),
        ).rowcount
        if changed != 1:
            return False, f"task {task_id} changed during recovery"
        _append_event(conn, task_id, "triage_recovered", {
            "actor": actor, "reason": decision, "status": "ready",
            "source_event_id": int(escalation["id"]),
            "block_kind": "transient", "block_recurrences": recurrence,
        })
    return True, None


def inherit_creator_origin(
    conn: sqlite3.Connection, task_id: str, creator_task_id: Optional[str], *,
    created_at: int,
) -> None:
    """Copy durable origin inside creation's transaction, never adding dependencies."""
    if not creator_task_id:
        return
    from hermes_cli.kanban_db import _inherit_notify_subs

    conn.execute(
        "UPDATE tasks SET session_id = COALESCE(session_id, "
        "(SELECT session_id FROM tasks WHERE id = ?)) WHERE id = ?",
        (creator_task_id, task_id),
    )
    _inherit_notify_subs(conn, task_id, (creator_task_id,), created_at=created_at)


def initial_task_state(
    conn: sqlite3.Connection, parents: tuple[str, ...], initial_status: str,
    triage: bool, tenant: Optional[str],
) -> tuple[str, Optional[str]]:
    """Resolve state and tenant under the creator's write transaction.

    Parent order breaks ties in this soft namespace; explicit tenant wins.
    Validate parents even for parked tasks so links never dangle.
    """
    rows = {}
    if parents:
        rows = {row["id"]: row for row in conn.execute(
            "SELECT id, status, tenant FROM tasks WHERE id IN "
            "(" + ",".join("?" * len(parents)) + ")", parents,
        )}
        missing = [pid for pid in parents if pid not in rows]
        if missing:
            raise ValueError(f"unknown parent task(s): {', '.join(missing)}")
        if tenant is None:
            tenant = next((rows[pid]["tenant"] for pid in parents if rows[pid]["tenant"]), None)
    if initial_status == "blocked":
        return "blocked", tenant
    if triage:
        return "triage", tenant
    if any(row["status"] != "done" for row in rows.values()):
        return "todo", tenant
    return "ready", tenant


def _validate_children_graph(children: list) -> None:
    """DB-free shape check + Kahn's cycle check on the sibling graph (a cycle
    would deadlock every involved child in ``todo`` forever)."""
    for idx, child in enumerate(children):
        if not isinstance(child, dict):
            raise ValueError(f"child[{idx}] is not a dict")
        title = child.get("title")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"child[{idx}].title is required")
        parents_idx = child.get("parents") or []
        if not isinstance(parents_idx, list):
            raise ValueError(f"child[{idx}].parents must be a list")
        for p in parents_idx:
            if not isinstance(p, int) or p < 0 or p >= len(children):
                raise ValueError(f"child[{idx}].parents[{p}] is not a valid index into children")
            if p == idx:
                raise ValueError(f"child[{idx}] cannot list itself as a parent")

    in_deg = [0] * len(children)
    adj: list[list[int]] = [[] for _ in children]
    for i, c in enumerate(children):
        for p in (c.get("parents") or []):
            adj[p].append(i)
            in_deg[i] += 1
    queue = [i for i in range(len(children)) if in_deg[i] == 0]
    seen = 0
    while queue:
        seen += 1
        for nb in adj[queue.pop()]:
            in_deg[nb] -= 1
            if in_deg[nb] == 0:
                queue.append(nb)
    if seen != len(children):
        raise ValueError("cyclic dependency detected in decomposed children list")


def decompose_triage_task(
    conn: sqlite3.Connection, task_id: str, *, root_assignee: Optional[str], children: list[dict],
    author: Optional[str] = None, auto_promote: bool = True,
) -> Optional[list[str]]:
    """Fan a triage task out into children and move the root to ``todo``; the root
    waits on every child and wakes (``ready``) when all are done.

    ``children``: dicts of ``title`` (required), ``body``, ``assignee``,
    ``parents`` (indices into this list), optional workspace overrides.
    Returns child ids in input order, or None when the root is missing / not
    in triage, or has already decomposed. Atomic: malformed entries abort fan-out.
    """
    from hermes_cli.kanban_db import (
        _canonical_assignee, _link, _append_event, _insert_comment,
        write_txn, recompute_ready,
    )

    if not children:
        return None
    if root_assignee is not None:
        root_assignee = _canonical_assignee(root_assignee)
    _validate_children_graph(children)

    # ONE txn so the fan-out is atomic; helpers that open their own write_txn
    # (create_task, link_tasks, add_comment) must not be called in here.
    now = int(time.time())
    with write_txn(conn):
        root_row = conn.execute(
            "SELECT id, status, tenant, workspace_kind, workspace_path "
            "FROM tasks WHERE id = ?", (task_id,),
        ).fetchone()
        if root_row is None or root_row["status"] != "triage":
            return None
        # Dependency links alone do not imply lineage. The completion event is
        # committed with the graph, and survives re-triage or unlinking.
        if conn.execute(
            "SELECT 1 FROM task_events WHERE task_id = ? AND kind = 'decomposed' LIMIT 1",
            (task_id,),
        ).fetchone():
            return None
        child_ids = [
            _insert_decomposed_child(conn, task_id, root_row, child, author, now)
            for child in children
        ]
        # Sibling edges within the decomposed graph.
        for idx, child in enumerate(children):
            for p_idx in child.get("parents") or []:
                parent_id, child_id = child_ids[p_idx], child_ids[idx]
                _link(conn, parent_id, child_id)
                _append_event(conn, child_id, "linked", {"parent": parent_id, "child": child_id})
        # Root waits for the whole graph: link it under EVERY child (simpler
        # than computing leaves; cycle-free since the root is only ever a child).
        for cid in child_ids:
            _link(conn, cid, task_id)
        # Flip the root triage -> todo, assignee -> orchestrator.
        sets = ["status = 'todo'"]
        params: list[Any] = []
        if root_assignee is not None:
            sets.append("assignee = ?")
            params.append(root_assignee)
        params.append(task_id)
        conn.execute(f"UPDATE tasks SET {', '.join(sets)} WHERE id = ?", tuple(params))
        if author and author.strip():
            _insert_comment(
                conn, task_id, author.strip(),
                "Decomposed into " + ", ".join(child_ids)
                + ". Root will wake when all children complete.",
                now,
            )
        _append_event(
            conn, task_id, "decomposed", {"child_ids": child_ids, "root_assignee": root_assignee},
        )
    # Outside the txn (own IMMEDIATE txn). ``auto_promote=False`` leaves the
    # children in ``todo`` for manual-review-first workflows.
    if auto_promote:
        recompute_ready(conn)
    return child_ids


def _insert_decomposed_child(
    conn: sqlite3.Connection, root_id: str, root_row: sqlite3.Row, child: dict,
    author: Optional[str], now: int,
) -> str:
    """Insert one decomposed child as ``todo`` (linked under the root later so
    the dispatcher only ever sees a coherent graph); returns its id.

    Workspace: per-child override wins, else inherit the root's kind. Path
    inherits only when kinds match (a 'dir' child must not point at the
    root's worktree) and NEVER for worktrees — siblings dispatch concurrently
    and one shared checkout would put them all on the first sibling's branch
    with no lock; leaving it unset makes dispatch materialize a fresh
    ``<repo>/.worktrees/<child-id>`` per child from the board anchor.
    """
    from hermes_cli.kanban_db import (
        _new_task_id, _canonical_assignee, _append_event,
    )

    root_ws_kind = root_row["workspace_kind"] or "scratch"
    child_ws_kind = child.get("workspace_kind") or root_ws_kind
    if child.get("workspace_path"):
        child_ws_path = child.get("workspace_path")
    elif child_ws_kind == "worktree":
        child_ws_path = None
    elif child_ws_kind == root_ws_kind:
        child_ws_path = root_row["workspace_path"]
    else:
        child_ws_path = None
    new_id = _new_task_id()
    body = child.get("body")
    conn.execute(
        "INSERT INTO tasks "
        "(id, title, body, assignee, status, workspace_kind, "
        " workspace_path, tenant, created_at, created_by) "
        "VALUES (?, ?, ?, ?, 'todo', ?, ?, ?, ?, ?)",
        (
            new_id, child["title"].strip(), body if isinstance(body, str) else None,
            _canonical_assignee(child.get("assignee")), child_ws_kind, child_ws_path,
            root_row["tenant"], now, (author or "decomposer"),
        ),
    )
    _append_event(
        conn, new_id, "created", {"by": author or "decomposer", "from_decompose_of": root_id},
    )
    inherit_creator_origin(conn, new_id, root_id, created_at=now)
    return new_id
