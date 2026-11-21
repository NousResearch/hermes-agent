"""``dag`` tool: define and drive a DAG of subagent tasks (dag-ulw port).

Ported from oh-my-hermes (MIT, pin
1a7c861182e8e377a1ce1b8a6e18afd08914682e, 2026-11-21): the graph logic is
``tools/dag_core.py`` (verbatim upstream port); the run records and child
bindings live in ``tools/dag_store.py``; the write-scope enforcement on the
children's file writes lives in ``tools/dag_scope_guard.py``.

Actions:
  define  — create a run from nodes [{id, goal, parents?, write_scope?, read_only?, role?}].
            Refuses unknown/self dependencies, cycles, read_only+write_scope, and two
            nodes sharing a write scope with no dependency edge between them.
  ready   — hand out the nodes whose parents are all done, skipping any that shares a
            write scope with a currently-claimed node; each handed-out node gets an open
            attempt (claimed). Returns the "dag": "<run>/<node>" value to pass to
            delegate_task so the child session is bound to the node.
  settle  — close a node's open attempt as done/failed.
  status  — counts, layers, critical path, bottlenecks, shared-scope pairs, open attempts.
  cancel  — cancel the run (lifts the write-scope guard for its children).
"""

from __future__ import annotations

import os
import time
import uuid
from typing import Any, Optional

from tools import dag_core, dag_store
from tools.registry import registry, tool_error

DAG_SCHEMA = {
    "name": "dag",
    "description": (
        "Define and drive a DAG of subagent tasks. action=define creates a run from nodes with "
        "parents and per-node write_scope; action=ready hands out dependency-free nodes (marked "
        "claimed) — pass the returned \"dag\": \"<run>/<node>\" on the delegate_task task so the "
        "child's write_file/patch calls are confined to that node's write scope; action=settle "
        "records done/failed for a node; action=status summarizes the run; action=cancel aborts it."
    ),
    "parameters": {
        "type": "object",
        "properties": {
            "action": {"type": "string", "enum": ["define", "ready", "settle", "status", "cancel"]},
            "run": {"type": "string", "description": "Run id. On define: optional (auto-generated). On the other actions: defaults to this session's single active run."},
            "goal": {"type": "string", "description": "define: the run's goal."},
            "nodes": {
                "type": "array",
                "description": "define: the nodes.",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "goal": {"type": "string", "description": "What the node's child must accomplish."},
                        "parents": {"type": "array", "items": {"type": "string"}, "description": "Node ids this node depends on."},
                        "write_scope": {"type": "array", "items": {"type": "string"}, "description": "Paths (relative to workspace_root, globs allowed) this node's child may write. Empty + read_only=false means unconstrained."},
                        "read_only": {"type": "boolean", "description": "Review/verify node: its child may change no file in the workspace, only its handoff report."},
                        "role": {"type": "string", "description": "Optional label (implement/verify/review...). Informational."},
                    },
                    "required": ["id", "goal"],
                },
            },
            "node": {"type": "string", "description": "settle: the node id."},
            "outcome": {"type": "string", "enum": ["done", "failed"], "description": "settle: outcome of the node's open attempt."},
            "note": {"type": "string", "description": "settle: optional note recorded on the attempt."},
            "workspace_root": {"type": "string", "description": "define: root the write scopes are judged against (default: current working directory)."},
        },
        "required": ["action"],
    },
}

OUTCOMES = ("done", "failed")


def _err(msg: str) -> str:
    return tool_error(msg)


def _resolve_run(args: dict, session: str) -> tuple[Optional[dict], Optional[str], Optional[str]]:
    run_id = str(args.get("run") or "").strip()
    if run_id:
        rec = dag_store.read_run(session, run_id)
        return rec, run_id, None if rec else _err(f"dag: no run {run_id!r} for this session.")
    rec = dag_store.active_run(session)
    if rec is None:
        return None, None, _err("dag: no single active run for this session; pass run=<id>.")
    return rec, str(rec["run"]), None


def _validate_nodes(raw_nodes: Any) -> tuple[Optional[list[dict]], Optional[str]]:
    if not isinstance(raw_nodes, list) or not raw_nodes:
        return None, "dag define: nodes must be a non-empty array."
    nodes: list[dict] = []
    ids: list[str] = []
    for raw in raw_nodes:
        if not isinstance(raw, dict):
            return None, "dag define: each node must be an object."
        nid = str(raw.get("id") or "").strip()
        goal = str(raw.get("goal") or "").strip()
        if not nid or not goal:
            return None, "dag define: every node needs a non-empty id and goal."
        if nid in ids:
            return None, f"dag define: duplicate node id {nid!r}."
        ids.append(nid)
        parents = [str(p) for p in raw.get("parents") or []]
        scope = [str(s) for s in raw.get("write_scope") or []]
        read_only = raw.get("read_only") is True
        if read_only and scope:
            return None, f"dag define: node {nid!r} is read_only and also declares a write_scope."
        nodes.append({
            "id": nid, "goal": goal, "parents": parents, "write_scope": scope,
            "read_only": read_only, "role": str(raw.get("role") or ""),
            "state": "pending", "attempts": [],
        })
    known = set(ids)
    parents_map = {n["id"]: n["parents"] for n in nodes}
    for n in nodes:
        problem = dag_core.edge_problem(n["id"], n["parents"], known)
        if problem is not None:
            kind, parent = problem
            return None, f"dag define: node {n['id']!r} has {kind} {parent!r}."
    if dag_core.layers(ids, parents_map) is None:
        return None, "dag define: the dependency graph has a cycle."
    scopes = [(n["id"], n["write_scope"]) for n in nodes if n["write_scope"] or n["read_only"]]
    if scopes:
        pairs = dag_core.shared_scope_pairs(scopes, parents_map, as_paths=True)
        unjoined = [p for p in pairs if not p[3]]
        if unjoined:
            detail = "; ".join(f"{a}/{b} share {c}" for a, b, c, _ in unjoined)
            return None, ("dag define: nodes share a write scope with no dependency edge between them "
                          f"(serialize them with parents): {detail}.")
    return nodes, None


def _define(args: dict, session: str) -> str:
    nodes, err = _validate_nodes(args.get("nodes"))
    if err:
        return err
    run = str(args.get("run") or "").strip() or f"{time.strftime('%Y%m%d_%H%M%S')}-{uuid.uuid4().hex[:8]}"
    if dag_store.read_run(session, run) is not None:
        return _err(f"dag define: run {run!r} already exists for this session.")
    record = {
        "schema": "hermes-dag/v1",
        "run": run,
        "owner_session": session,
        "goal": str(args.get("goal") or ""),
        "workspace_root": os.path.realpath(str(args.get("workspace_root") or os.getcwd())),
        "created_at": time.time(),
        "cancelled_at": None,
        "state": "active",
        "nodes": nodes,
    }
    dag_store.write_run(session, run, record)
    ids = [n["id"] for n in nodes]
    parents_map = {n["id"]: n["parents"] for n in nodes}
    layers = dag_core.layers(ids, parents_map) or []
    cp = dag_core.critical_path(ids, parents_map)
    return (
        f"dag run {run!r} defined: {len(nodes)} nodes, {len(layers)} layers, "
        f"critical path {' -> '.join(cp) if cp else '(none)'}.\n"
        f"Call dag action=ready to hand out the first wave."
    )


def _node_map(record: dict) -> dict[str, dict]:
    return {str(n["id"]): n for n in record.get("nodes", [])}


def _parents_map(record: dict) -> dict[str, list[str]]:
    return {str(n["id"]): [str(p) for p in n.get("parents") or []] for n in record.get("nodes", [])}


def _busy_ids(record: dict) -> set[str]:
    """Nodes with an open (claimed, unsettled) attempt."""
    busy = set()
    for n in record.get("nodes", []):
        attempts = n.get("attempts") or []
        if attempts and attempts[-1].get("outcome") is None:
            busy.add(str(n["id"]))
    return busy


def _ready(args: dict, session: str) -> str:
    record, run, err = _resolve_run(args, session)
    if err:
        return err
    assert record is not None
    if record.get("cancelled_at"):
        return _err(f"dag: run {run!r} is cancelled.")
    nodes = _node_map(record)
    parents_map = _parents_map(record)
    done = {nid for nid, n in nodes.items() if n.get("state") == "done"}
    busy = _busy_ids(record)
    pending = [nid for nid, n in nodes.items() if n.get("state") == "pending"]
    candidates = dag_core.ready(pending, parents_map, done)
    # Never hand out a node that shares a write scope with a busy node.
    if busy:
        scopes = [(nid, nodes[nid].get("write_scope") or []) for nid in candidates + list(busy)
                  if nodes[nid].get("write_scope")]
        pairs = dag_core.shared_scope_pairs(scopes, parents_map, as_paths=True)
        blocked = {b for a, b, _c, joined in pairs if not joined and (a in busy or b in busy)
                   for b in (a, b) if b not in busy}
        candidates = [c for c in candidates if c not in blocked]
    if not candidates:
        states = ", ".join(f"{nid}={nodes[nid].get('state')}" for nid in nodes)
        return f"dag run {run!r}: no node ready ({states}). settle the open attempts or cancel."
    now = time.time()
    offered = []
    for nid in candidates:
        node = nodes[nid]
        node["attempts"].append({"claimed_at": now, "by": session, "outcome": None, "note": ""})
        node["state"] = "claimed"
        offered.append({
            "node": nid,
            "goal": node["goal"],
            "write_scope": node.get("write_scope") or [],
            "read_only": node.get("read_only") is True,
            "dag": f"{run}/{nid}",
            "handoff": str(dag_store.handoff_path(session, run, nid)),
        })
    dag_store.write_run(session, run, record)
    lines = [f"dag run {run!r}: {len(offered)} node(s) handed out — dispatch each via delegate_task with "
             f"its \"dag\" value so the child is scope-bound:"]
    for o in offered:
        scope = ", ".join(o["write_scope"]) or ("READ-ONLY (handoff report only)" if o["read_only"] else "unconstrained")
        lines.append(f"  - node {o['node']!r} [{o['dag']}] scope: {scope}")
        lines.append(f"    goal: {o['goal'][:200]}")
        lines.append(f"    handoff report: {o['handoff']}")
    lines.append("Then dag action=settle node=<id> outcome=done|failed when each child returns.")
    return "\n".join(lines)


def _settle(args: dict, session: str) -> str:
    record, run, err = _resolve_run(args, session)
    if err:
        return err
    assert record is not None
    if record.get("cancelled_at"):
        return _err(f"dag: run {run!r} is cancelled.")
    nid = str(args.get("node") or "").strip()
    outcome = str(args.get("outcome") or "").strip()
    if outcome not in OUTCOMES:
        return _err("dag settle: outcome must be 'done' or 'failed'.")
    nodes = _node_map(record)
    node = nodes.get(nid)
    if node is None:
        return _err(f"dag settle: no node {nid!r} in run {run!r}.")
    attempts = node.get("attempts") or []
    if not attempts or attempts[-1].get("outcome") is not None:
        return _err(f"dag settle: node {nid!r} has no open attempt (hand it out with action=ready first).")
    attempts[-1]["outcome"] = outcome
    attempts[-1]["note"] = str(args.get("note") or "")
    attempts[-1]["settled_at"] = time.time()
    node["state"] = outcome
    states = [str(n.get("state")) for n in record.get("nodes", [])]
    if "failed" in states:
        record["state"] = "blocked"
    elif all(s == "done" for s in states):
        record["state"] = "complete"
    dag_store.write_run(session, run, record)
    return (f"dag run {run!r}: node {nid!r} settled as {outcome}; run state={record['state']} "
            f"({states.count('done')}/{len(states)} done).")


def _status(args: dict, session: str) -> str:
    record, run, err = _resolve_run(args, session)
    if err:
        return err
    assert record is not None
    nodes = _node_map(record)
    parents_map = _parents_map(record)
    ids = list(nodes)
    layers = dag_core.layers(ids, parents_map) or []
    cp = dag_core.critical_path(ids, parents_map)
    bn = dag_core.bottlenecks(ids, parents_map)
    scopes = [(nid, n.get("write_scope") or []) for nid, n in nodes.items() if n.get("write_scope")]
    pairs = dag_core.shared_scope_pairs(scopes, parents_map, as_paths=True) if scopes else []
    counts: dict[str, int] = {}
    for n in nodes.values():
        counts[str(n.get("state"))] = counts.get(str(n.get("state")), 0) + 1
    lines = [
        f"dag run {run!r} — state={record.get('state')} goal={str(record.get('goal'))[:120]}",
        f"  counts: {counts}; layers: {layers}; critical path: {' -> '.join(cp) if cp else '(none)'}",
        f"  bottlenecks: {bn or 'none'}",
        f"  shared-scope pairs: {[(a, b, c, joined) for a, b, c, joined in pairs] or 'none'}",
        f"  cancelled_at: {record.get('cancelled_at')}",
    ]
    for nid, n in nodes.items():
        attempts = n.get("attempts") or []
        open_att = attempts[-1].get("outcome") is None if attempts else False
        lines.append(f"  node {nid!r}: state={n.get('state')} open_attempt={open_att} "
                     f"scope={n.get('write_scope') or ('READ-ONLY' if n.get('read_only') else [])}")
    return "\n".join(lines)


def _cancel(args: dict, session: str) -> str:
    record, run, err = _resolve_run(args, session)
    if err:
        return err
    assert record is not None
    record["cancelled_at"] = time.time()
    record["state"] = "cancelled"
    dag_store.write_run(session, run, record)
    return f"dag run {run!r} cancelled; the write-scope guard no longer binds its children."


def _handle_dag(args: dict, **kw: Any) -> str:
    session = str(kw.get("session_id") or kw.get("task_id") or "default")
    action = str(args.get("action") or "").strip()
    if action == "define":
        return _define(args, session)
    if action == "ready":
        return _ready(args, session)
    if action == "settle":
        return _settle(args, session)
    if action == "status":
        return _status(args, session)
    if action == "cancel":
        return _cancel(args, session)
    return _err("dag: action must be one of define/ready/settle/status/cancel.")


registry.register(
    name="dag",
    toolset="delegation",
    schema=DAG_SCHEMA,
    handler=_handle_dag,
    check_fn=lambda: True,
    emoji="🕸️",
)
