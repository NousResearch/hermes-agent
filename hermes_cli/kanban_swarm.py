"""Kanban Swarm v1: thin swarm topology helpers on top of Kanban.

Deliberately no second scheduler — a small task graph written into the
existing Kanban kernel:

    planning root (completed immediately)
        ├─ parallel specialist workers (ready)
        └─ verifier (todo until all workers done)
             └─ synthesizer (todo until verifier done)

The shared blackboard is structured JSON comments on the root task, so all
state lives in existing task_comments/task_events rows and the dashboard,
notifier, slash command and dispatcher keep working without a new service.
"""

from __future__ import annotations

import dataclasses
from dataclasses import asdict, dataclass, field
import json
import sqlite3
import time
from typing import Any, Iterable, Optional

from hermes_cli import kanban_db as kb
from hermes_cli.swarm_board import ownership

BLACKBOARD_PREFIX = "[swarm:blackboard] "


@dataclass(frozen=True)
class SwarmWorkerSpec:
    """A single parallel worker card in a swarm."""

    profile: str
    title: str
    body: str
    skills: list[str] = field(default_factory=list)
    priority: int = 0
    max_runtime_seconds: Optional[int] = None
    # Ownership contract (``hermes_cli.swarm_board.ownership``): paths this
    # worker writes / only reads, its definition of done, the worker titles it
    # runs after (an approved serial dependency) and an optional post group.
    owns: tuple[str, ...] = ()
    reads: tuple[str, ...] = ()
    done_when: str = ""
    after: tuple[str, ...] = ()
    group: str = ""


@dataclass(frozen=True)
class SwarmCreated:
    """IDs produced by :func:`create_swarm`."""

    root_id: str
    worker_ids: list[str]
    verifier_id: str
    synthesizer_id: str

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


def _require_text(value: str, field_name: str) -> str:
    text = (value or "").strip()
    if not text:
        raise ValueError(f"{field_name} is required")
    return text


def _swarm_context(root_id: str, goal: str, acceptance: str = "") -> str:
    accept = f"- Acceptance test: {acceptance.strip()}\n" if acceptance.strip() else ""
    return (
        f"\n\n## Swarm protocol\n- Swarm root / shared blackboard: `{root_id}`.\n- Read "
        f"sibling/parent handoffs from Kanban context before working.\n- Put machine-readable "
        f"facts in completion metadata.\n- Put cross-worker notes on the root task using "
        f"structured comments.\n- Read posts addressed to you with `hermes kanban swarm-inbox "
        f"{root_id} --ack`; address others with `hermes kanban swarm-post {root_id} --to <card|@group>`; "
        f"when you can only continue after an answer, run `hermes kanban swarm-wait {root_id}` "
        f"and end your turn.\n- Goal: {goal.strip()}\n{accept}"
    )


def _worker_names(specs: list[SwarmWorkerSpec]) -> list[str]:
    """Worker titles are the names ownership contracts and ``after`` use."""
    names = [spec.title.strip() for spec in specs]
    declared = any(s.owns or s.reads or s.after for s in specs)
    if declared and len(set(names)) != len(names):
        raise ValueError("worker titles must be unique when workers declare ownership or ordering")
    return names


def check_ownership(specs: Iterable[SwarmWorkerSpec], *, shared_writes: Iterable[str] = ()) -> list[str]:
    """Human-readable ownership conflicts; empty when the workers may launch."""
    spec_list = list(specs)
    names = _worker_names(spec_list)
    conflicts = ownership.find_conflicts(
        {n: s.owns for n, s in zip(names, spec_list)},
        after={n: s.after for n, s in zip(names, spec_list)},
        shared_writes=shared_writes,
    )
    return [c.describe() for c in conflicts]


def _activate_root_inline(
    conn: sqlite3.Connection,
    root_id: str,
    *,
    summary: str,
    metadata: dict[str, Any],
) -> bool:
    """Inline blocked→done CAS flip + event insert for the swarm root.

    Runs INSIDE create_swarm's write_txn, so it must not call
    ``kb.complete_task`` (own transaction + post-commit side effects that
    would run while the outer txn can still roll back). The caller runs
    ``recompute_ready`` after the outer commit.
    """
    cur = conn.execute(
        """
        UPDATE tasks
           SET status       = 'done',
               completed_at = ?,
               claim_lock   = NULL,
               claim_expires= NULL,
               worker_pid   = NULL
         WHERE id = ?
           AND status = 'blocked'
        """,
        (int(time.time()), root_id),
    )
    if cur.rowcount != 1:
        return False
    run_id = kb._synthesize_ended_run(conn, root_id, outcome="completed", summary=summary, metadata=metadata)
    kb._append_event(
        conn, root_id, "completed", {"result_len": 0, "summary": summary[:400] or None}, run_id=run_id,
    )
    return True


def create_swarm(
    conn: sqlite3.Connection,
    *,
    goal: str,
    workers: Iterable[SwarmWorkerSpec],
    verifier_assignee: str,
    synthesizer_assignee: str,
    root_title: Optional[str] = None,
    verifier_title: str = "Verify swarm outputs",
    synthesizer_title: str = "Synthesize swarm outputs",
    tenant: Optional[str] = None,
    created_by: str = "swarm-orchestrator",
    workspace_kind: Optional[str] = None,
    workspace_path: Optional[str] = None,
    priority: int = 0,
    idempotency_key: Optional[str] = None,
    acceptance: str = "",
    shared_writes: Iterable[str] = (),
) -> SwarmCreated:
    """Atomically create a durable, immediately dispatchable Kanban swarm.

    Raises ``ValueError`` before any write when two workers may write the same
    path concurrently (see :func:`check_ownership`)."""
    workers = list(workers)
    shared_writes = list(shared_writes)
    conflicts = check_ownership(workers, shared_writes=shared_writes)
    if conflicts:
        raise ValueError("ownership conflicts: " + "; ".join(conflicts))
    activation_summary = "Swarm topology planned; root remains the shared blackboard."
    activated = False
    with kb.write_txn(conn):
        created = _create_swarm_uncommitted(
            conn, goal=goal, workers=workers, verifier_assignee=verifier_assignee,
            synthesizer_assignee=synthesizer_assignee, root_title=root_title,
            verifier_title=verifier_title, synthesizer_title=synthesizer_title, tenant=tenant,
            created_by=created_by, workspace_kind=workspace_kind, workspace_path=workspace_path,
            priority=priority, idempotency_key=idempotency_key, acceptance=acceptance,
            shared_writes=shared_writes,
        )
        root = kb.get_task(conn, created.root_id)
        if root is not None and root.status == "blocked":
            if not _activate_root_inline(
                conn,
                created.root_id,
                summary=activation_summary,
                metadata={
                    "kind": "kanban_swarm_v1",
                    "goal": goal.strip(),
                    "worker_count": len(created.worker_ids),
                },
            ):
                raise RuntimeError("could not activate the completed swarm topology")
            activated = True
    if activated:
        # After commit: recompute_ready opens its own txn and must never run
        # under an open write_txn.
        kb.recompute_ready(conn)
        root = kb.get_task(conn, created.root_id)
        run = kb.latest_run(conn, created.root_id)
        kb._fire_kanban_lifecycle_hook(
            "kanban_task_completed",
            created.root_id,
            board=kb.get_current_board(),
            assignee=root.assignee if root else None,
            run_id=run.id if run else None,
            summary=activation_summary,
        )
    return created


def _create_swarm_uncommitted(
    conn: sqlite3.Connection, *, goal: str, workers: Iterable[SwarmWorkerSpec],
    verifier_assignee: str, synthesizer_assignee: str, root_title: Optional[str],
    verifier_title: str, synthesizer_title: str, tenant: Optional[str], created_by: str,
    workspace_kind: Optional[str], workspace_path: Optional[str], priority: int, idempotency_key: Optional[str],
    acceptance: str = "", shared_writes: Iterable[str] = (),
) -> SwarmCreated:
    """Create the swarm graph inside the caller's transaction: planning root
    (``blocked`` until the caller activates it), parallel workers, a verifier
    waiting on every worker, and a synthesizer waiting on the verifier."""
    goal = _require_text(goal, "goal")
    verifier_assignee = _require_text(verifier_assignee, "verifier_assignee")
    synthesizer_assignee = _require_text(synthesizer_assignee, "synthesizer_assignee")
    worker_specs = list(workers)
    if not worker_specs:
        raise ValueError("at least one worker is required")
    for i, spec in enumerate(worker_specs, start=1):
        _require_text(spec.profile, f"workers[{i}].profile")
        _require_text(spec.title, f"workers[{i}].title")
    names = _worker_names(worker_specs)
    shared = sorted({ownership.normalize_path(p) for p in shared_writes})

    common = dict(
        created_by=created_by, tenant=tenant,
        workspace_kind=workspace_kind, workspace_path=workspace_path,
    )
    root = kb.create_task(
        conn,
        title=root_title or f"Swarm: {goal.splitlines()[0][:80]}",
        body="Kanban Swarm v1 planning/root card. This card is completed "
             "immediately so parallel workers can start while it remains the "
             f"shared blackboard and audit anchor.\n\nGoal:\n{goal}"
             + (f"\n\nAcceptance test:\n{acceptance.strip()}" if acceptance.strip() else ""),
        assignee=created_by,
        priority=priority,
        idempotency_key=idempotency_key,
        initial_status="blocked",
        **common,
    )

    # Idempotency may return an existing root: recover its topology from the
    # blackboard instead of duplicating the graph.
    existing = latest_blackboard(conn, root).get("topology")
    if isinstance(existing, dict):
        worker_ids = [str(x) for x in existing.get("worker_ids", []) if x]
        verifier_id = existing.get("verifier_id")
        synthesizer_id = existing.get("synthesizer_id")
        if worker_ids and verifier_id and synthesizer_id:
            return SwarmCreated(root, worker_ids, str(verifier_id), str(synthesizer_id))

    context_suffix = _swarm_context(root, goal, acceptance)
    contracts = [
        ownership.WorkerContract(
            name=name, owns=tuple(spec.owns), reads=tuple(spec.reads), done_when=spec.done_when,
            after=tuple(spec.after), group=spec.group,
        )
        for name, spec in zip(names, worker_specs)
    ]
    declared = bool(shared) or any(c.owns or c.reads or c.done_when or c.after or c.group for c in contracts)
    rows = ownership.scope_map(contracts, shared_writes=shared)["workers"] if declared else []
    # ``after`` may name a later worker: create in dependency order so every
    # serial parent exists before its child.
    order = ownership.serial_order({c.name: list(c.after) for c in contracts})
    ids_by_name: dict[str, str] = {}
    created_ids: dict[int, str] = {}
    pending = list(range(len(worker_specs)))
    while pending:
        idx = next(i for i in pending if all(dep in ids_by_name for dep in order[names[i]]))
        pending.remove(idx)
        spec = worker_specs[idx]
        body = (spec.body or "") + context_suffix
        if rows:
            body += ownership.contract_text(rows[idx], shared)
        created_ids[idx] = kb.create_task(
            conn,
            title=spec.title,
            body=body,
            assignee=spec.profile,
            parents=[root, *(ids_by_name[d] for d in spec.after)],
            priority=spec.priority or priority,
            skills=spec.skills or None,
            max_runtime_seconds=spec.max_runtime_seconds,
            **common,
        )
        ids_by_name[names[idx]] = created_ids[idx]
    worker_ids = [created_ids[i] for i in range(len(worker_specs))]
    verifier = kb.create_task(
        conn,
        title=verifier_title,
        body=(
            "Review every worker handoff and blackboard update. Gate the swarm: "
            "complete only with metadata {\"gate\": \"pass\"} when evidence is "
            "sufficient; otherwise block with exact missing work."
            + context_suffix
        ),
        assignee=verifier_assignee,
        parents=worker_ids,
        priority=priority,
        skills=["requesting-code-review"],
        **common,
    )
    synthesizer = kb.create_task(
        conn,
        title=synthesizer_title,
        body=(
            "Synthesize the verified worker outputs into the final deliverable. "
            "Do not start until the verifier has passed the gate."
            + context_suffix
        ),
        assignee=synthesizer_assignee,
        parents=[verifier],
        priority=priority,
        skills=["humanizer"],
        **common,
    )

    created = SwarmCreated(root, worker_ids, verifier, synthesizer)
    post_blackboard_update(conn, root, author=created_by, key="topology", value=created.as_dict() | {"goal": goal})
    if declared:
        published = [dataclasses.replace(c, task_id=tid) for c, tid in zip(contracts, worker_ids)]
        post_blackboard_update(
            conn, root, author=created_by, key="scope_map",
            value=ownership.scope_map(published, shared_writes=shared),
        )
    return created


def post_blackboard_update(conn: sqlite3.Connection, root_id: str, *, author: str, key: str, value: Any) -> int:
    """Append one structured update to the swarm root blackboard."""
    _require_text(root_id, "root_id")
    author = _require_text(author, "author")
    key = _require_text(key, "key")
    payload = json.dumps({"key": key, "value": value}, ensure_ascii=False, sort_keys=True)
    return kb.add_comment(conn, root_id, author=author, body=BLACKBOARD_PREFIX + payload)


def latest_blackboard(conn: sqlite3.Connection, root_id: str) -> dict[str, Any]:
    """Merge structured blackboard comments on a root card. Later comments
    replace earlier values for the same key; ``_authors`` records the author
    of the winning value for traceability."""
    merged: dict[str, Any] = {}
    authors: dict[str, str] = {}
    for comment in kb.list_comments(conn, root_id):
        body = comment.body or ""
        if not body.startswith(BLACKBOARD_PREFIX):
            continue
        try:
            payload = json.loads(body[len(BLACKBOARD_PREFIX):])
        except json.JSONDecodeError:
            continue
        key = payload.get("key")
        if not isinstance(key, str) or not key:
            continue
        merged[key] = payload.get("value")
        authors[key] = comment.author
    if authors:
        merged["_authors"] = authors
    return merged


def parse_worker_arg(raw: str) -> SwarmWorkerSpec:
    """Parse CLI ``--worker profile:title[:skill,skill]`` values."""
    parts = [p.strip() for p in raw.split(":", 2)]
    if len(parts) < 2:
        raise ValueError("worker must be profile:title or profile:title:skill,skill")
    skills = [s.strip() for s in parts[2].split(",") if s.strip()] if len(parts) == 3 and parts[2] else []
    return SwarmWorkerSpec(profile=parts[0], title=parts[1], body=parts[1], skills=skills)
