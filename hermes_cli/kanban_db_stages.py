"""Intra-task stage pipelines for Kanban cards (the ``task_stages`` rows).

A card may declare an ordered pipeline of stages (``name::prompt``). Each worker run does the
first stage not yet ``done``; completing it flips the card back to ``ready`` for the next stage
in the same workspace. Tasks without rows here behave exactly as before.

Split out of :mod:`hermes_cli.kanban_db` (which re-exports these names) so that module keeps
its size budget. Shared helpers reach ``kanban_db`` late-bound via ``_kb`` (import-cycle
breaking), mirroring ``kanban_db_respawn_guard``.
"""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass
from typing import Any, Iterable, Optional

STAGE_PENDING, STAGE_ACTIVE, STAGE_DONE = "pending", "active", "done"

# Tail of the kanban schema (``kanban_db.SCHEMA_SQL``): the pipeline table. Kept beside the
# queries that read and write it.
STAGES_DDL = """
-- Ordered pipeline of stages inside one task. Each run of the task does the first
-- stage whose status is not 'done'; completing it flips the task back to 'ready'
-- for the next stage in the same workspace. Tasks without rows here behave as before.
CREATE TABLE IF NOT EXISTS task_stages (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id    TEXT NOT NULL,
    ordinal    INTEGER NOT NULL,
    name       TEXT NOT NULL,
    prompt     TEXT NOT NULL,
    status     TEXT NOT NULL DEFAULT 'pending',
    result     TEXT,
    started_at INTEGER,
    ended_at   INTEGER,
    UNIQUE (task_id, ordinal)
);
"""


@dataclass
class Stage:
    """One step of a task's stage pipeline (``task_stages`` row)."""

    task_id: str
    ordinal: int
    name: str
    prompt: str
    status: str
    result: Optional[str] = None
    started_at: Optional[int] = None
    ended_at: Optional[int] = None

    @classmethod
    def from_row(cls, row: sqlite3.Row) -> Stage:
        return cls(task_id=row["task_id"], ordinal=int(row["ordinal"]), name=row["name"],
                   prompt=row["prompt"], status=row["status"], result=row["result"],
                   started_at=_kb._to_epoch(row["started_at"]), ended_at=_kb._to_epoch(row["ended_at"]))


def list_stages(conn: sqlite3.Connection, task_id: str) -> list[Stage]:
    rows = conn.execute(
        "SELECT * FROM task_stages WHERE task_id = ? ORDER BY ordinal", (task_id,)
    ).fetchall()
    return [Stage.from_row(r) for r in rows]


def current_stage(conn: sqlite3.Connection, task_id: str) -> Optional[Stage]:
    """The first stage not yet ``done`` — the one the next worker run belongs to."""
    row = conn.execute(
        "SELECT * FROM task_stages WHERE task_id = ? AND status != ? ORDER BY ordinal LIMIT 1",
        (task_id, STAGE_DONE),
    ).fetchone()
    return Stage.from_row(row) if row else None


def worker_goal_text(conn: sqlite3.Connection, task: Any) -> str:
    """``title + body``, plus the active stage's prompt when the task has a pipeline."""
    parts = [p for p in (task.title, task.body) if p]
    stage = current_stage(conn, task.id)
    if stage is not None:
        total = len(list_stages(conn, task.id))
        parts.append(f"[Stage {stage.ordinal + 1}/{total}: {stage.name}]\n{stage.prompt}")
    return "\n\n".join(parts)


def _normalize_stages(stages: Optional[Iterable[Any]]) -> list[tuple[str, str]]:
    """``["name::prompt", …]`` or ``[(name, prompt), …]`` -> validated pairs, order kept."""
    out: list[tuple[str, str]] = []
    for i, item in enumerate(stages or (), start=1):
        if isinstance(item, str):
            if "::" not in item:
                raise ValueError(f"stage {i}: expected 'name::prompt', got {item!r}")
            name, prompt = item.split("::", 1)
        else:
            name, prompt = item
        name, prompt = str(name).strip(), str(prompt).strip()
        if not name or not prompt:
            raise ValueError(f"stage {i}: both a name and a prompt are required")
        out.append((name, prompt))
    return out


def insert_task_stages(conn: sqlite3.Connection, task_id: str,
                       stage_rows: list[tuple[str, str]]) -> None:
    """Write a new card's pipeline rows: the first stage active, the rest pending."""
    for ordinal, (stage_name, stage_prompt) in enumerate(stage_rows):
        conn.execute(
            "INSERT INTO task_stages (task_id, ordinal, name, prompt, status)"
            " VALUES (?, ?, ?, ?, ?)",
            (task_id, ordinal, stage_name, stage_prompt,
             STAGE_ACTIVE if ordinal == 0 else STAGE_PENDING),
        )


def _advance_stage_on_complete(conn: sqlite3.Connection, task_id: str, *,
                               result: Optional[str], summary: Optional[str]) -> bool:
    """Mark the active stage done; when a later stage follows, park the card back to
    ``ready`` for it and return True so the caller skips normal completion.

    False on the last stage or a task with no stages — normal completion proceeds.
    The workspace is deliberately NOT cleaned up: the next stage runs in it.
    """
    stages = list_stages(conn, task_id)
    if not stages:
        return False
    stage = next((s for s in stages if s.status != STAGE_DONE), None)
    if stage is None:
        return False
    evidence = (summary or result or "").strip() or "(no summary)"
    now = int(time.time())
    following = [s for s in stages if s.ordinal > stage.ordinal]
    if not following:
        # Last stage: record it and let the normal completion path finish the task.
        with _kb.write_txn(conn):
            conn.execute(
                "UPDATE task_stages SET status = ?, result = ?, ended_at = ?"
                " WHERE task_id = ? AND ordinal = ?",
                (STAGE_DONE, evidence, now, task_id, stage.ordinal),
            )
        return False
    with _kb.write_txn(conn):
        conn.execute(
            "UPDATE task_stages SET status = ?, result = ?, ended_at = ?"
            " WHERE task_id = ? AND ordinal = ?",
            (STAGE_DONE, evidence, now, task_id, stage.ordinal),
        )
        conn.execute(
            "UPDATE task_stages SET status = ?, started_at = ?"
            " WHERE task_id = ? AND ordinal = ?",
            (STAGE_ACTIVE, now, task_id, following[0].ordinal),
        )
        conn.execute(
            "UPDATE tasks SET status = 'ready', result = NULL, claim_lock = NULL,"
            " claim_expires = NULL, worker_pid = NULL, block_kind = NULL"
            " WHERE id = ? AND status IN ('running', 'ready')",
            (task_id,),
        )
        run_id = _kb._end_run(conn, task_id, outcome="completed", status="done", summary=evidence,
                              metadata={"stage": stage.name, "stage_ordinal": stage.ordinal,
                                        "advanced_to": following[0].name})
        _kb._append_event(
            conn, task_id, "stage_completed",
            {"stage": stage.name, "ordinal": stage.ordinal, "next": following[0].name,
             "summary": _kb._first_line(evidence, 400)},
            run_id=run_id,
        )
    return True


from hermes_cli import kanban_db as _kb
