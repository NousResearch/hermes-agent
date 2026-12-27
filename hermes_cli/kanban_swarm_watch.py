"""Quiet-swarm check run on every dispatcher tick (no model calls).

A swarm is *quiet* when its synthesizer is unfinished and no node of its graph
can advance on its own: nothing is ready, running or scheduled, and no ``todo``
card has all parents done. Each verifier's ``swarm_gate_contract`` event
(:mod:`hermes_cli.kanban_swarm_gate`) names the graph, so unfinished swarms are
found without scanning blackboard prose.

Expected waits stay quiet: a card in ``review`` is an approval pause (a person
or reviewer decides), and a card parked behind a provider quota or rate limit
heals on its own. Otherwise one ``swarm_stalled`` event lands on the swarm
root per graph revision, naming each blocking edge, its owner, and the swarm
owner to contact; the same revision never alerts twice.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
from typing import Any

from hermes_cli.kanban_db_respawn_guard import _RESPAWN_BLOCKER_RE
from hermes_cli.kanban_swarm_gate import CONTRACT_EVENT

STALL_EVENT = "swarm_stalled"
_ADVANCING = frozenset({"ready", "running", "scheduled"})
_EXPECTED_WAIT = frozenset({"review"})
_REASON_LIMIT = 200


def _open_swarms(conn: sqlite3.Connection) -> dict[str, dict[str, Any]]:
    """``root_id -> {"owner", "nodes"}`` for swarms whose synthesizer is open."""
    swarms: dict[str, dict[str, Any]] = {}
    rows = conn.execute(
        "SELECT e.task_id AS verifier, e.payload FROM task_events e "
        "JOIN tasks s ON s.id = json_extract(e.payload, '$.synthesizer_id') "
        "WHERE e.kind = ? AND s.status NOT IN ('done', 'archived') ORDER BY e.id",
        (CONTRACT_EVENT,),
    ).fetchall()
    for row in rows:
        try:
            contract = json.loads(row["payload"] or "{}")
        except ValueError:
            continue
        root = str(contract.get("root_id") or "")
        if not root:
            continue
        entry = swarms.setdefault(root, {"owner": contract.get("owner"), "nodes": []})
        for node in [*(contract.get("worker_ids") or []), row["verifier"], contract.get("synthesizer_id")]:
            if node and node not in entry["nodes"]:
                entry["nodes"].append(str(node))
    return swarms


def _node_rows(conn: sqlite3.Connection, nodes: list[str]) -> dict[str, sqlite3.Row]:
    marks = ",".join("?" for _ in nodes)
    rows = conn.execute(
        "SELECT id, title, status, assignee, block_kind, current_run_id, last_failure_error "
        f"FROM tasks WHERE id IN ({marks})", nodes,
    ).fetchall()
    return {r["id"]: r for r in rows}


def _open_parents(conn: sqlite3.Connection, task_id: str) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT p.id FROM task_links l JOIN tasks p ON p.id = l.parent_id "
        "WHERE l.child_id = ? AND p.status NOT IN ('done', 'archived') ORDER BY p.id", (task_id,),
    )]


def _block_reason(conn: sqlite3.Connection, task_id: str) -> str:
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = 'blocked' ORDER BY id DESC LIMIT 1",
        (task_id,),
    ).fetchone()
    try:
        reason = (json.loads(row["payload"] or "{}") or {}).get("reason") if row else None
    except ValueError:
        reason = None
    return str(reason or "")[:_REASON_LIMIT]


def _blocking_edges(conn: sqlite3.Connection, rows: dict[str, sqlite3.Row]) -> list[dict[str, Any]] | None:
    """Blocking edges of a quiet graph, or ``None`` when something can still move
    (or is an expected approval/quota wait)."""
    edges: list[dict[str, Any]] = []
    for task_id, row in rows.items():
        status = row["status"]
        if status in _ADVANCING or status in _EXPECTED_WAIT:
            return None
        if status == "blocked" and _RESPAWN_BLOCKER_RE.search(row["last_failure_error"] or ""):
            return None
        if status in ("done", "archived"):
            continue
        edge: dict[str, Any] = {"task": task_id, "title": row["title"], "status": status,
                                "owner": row["assignee"]}
        if status == "todo":
            waiting = _open_parents(conn, task_id)
            if not waiting:
                return None  # Promotable this tick.
            edge["waiting_on"] = waiting
        else:
            edge["kind"] = row["block_kind"]
            edge["reason"] = _block_reason(conn, task_id)
        edges.append(edge)
    # Lead with root causes: cards not merely waiting on other open cards of this graph.
    open_ids = {e["task"] for e in edges}
    causes = [e for e in edges if "waiting_on" not in e or not set(e["waiting_on"]) <= open_ids]
    return causes or edges


def _revision(rows: dict[str, sqlite3.Row]) -> str:
    material = json.dumps(sorted(
        (tid, r["status"], r["block_kind"], r["current_run_id"]) for tid, r in rows.items()
    ))
    return hashlib.sha256(material.encode()).hexdigest()[:16]


def _already_alerted(conn: sqlite3.Connection, root_id: str, revision: str) -> bool:
    row = conn.execute(
        "SELECT payload FROM task_events WHERE task_id = ? AND kind = ? ORDER BY id DESC LIMIT 1",
        (root_id, STALL_EVENT),
    ).fetchone()
    if row is None:
        return False
    try:
        return (json.loads(row["payload"] or "{}") or {}).get("revision") == revision
    except ValueError:
        return False


def flag_quiet_swarms(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Record one ``swarm_stalled`` event per newly quiet graph revision; returns them."""
    from hermes_cli import kanban_db as _kb
    alerts: list[dict[str, Any]] = []
    for root_id, swarm in _open_swarms(conn).items():
        rows = _node_rows(conn, swarm["nodes"])
        edges = _blocking_edges(conn, rows)
        if not edges:
            continue
        revision = _revision(rows)
        if _already_alerted(conn, root_id, revision):
            continue
        alert = {"root": root_id, "owner": swarm["owner"], "revision": revision, "blocking": edges}
        with _kb.write_txn(conn):
            _kb._append_event(conn, root_id, STALL_EVENT, alert)
        alerts.append(alert)
    return alerts


def describe(alert: dict[str, Any], *, reasons: bool = False) -> str:
    """One line: the swarm, who to contact, and what each blocking card waits on.

    Ids, profile names and states only by default, because gateway logs reach
    debug uploads; ``reasons=True`` (local CLI output) adds each block reason."""
    parts = []
    for edge in alert["blocking"]:
        why = ("waiting on " + ", ".join(edge["waiting_on"])) if edge.get("waiting_on") else (
            f"{edge['status']}:{edge['kind']}" if edge.get("kind") else edge["status"])
        if reasons and edge.get("reason"):
            why += f": {edge['reason']}"
        parts.append(f"{edge['task']} ({edge.get('owner') or 'unassigned'}, {why})")
    return (f"swarm {alert['root']} is quiet with work unfinished; contact {alert.get('owner') or 'its owner'}; "
            f"blocking: {'; '.join(parts)}")
