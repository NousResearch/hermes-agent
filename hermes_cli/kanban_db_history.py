"""Run queries and ID-based paging for Kanban task history."""

from __future__ import annotations

import sqlite3
from typing import TYPE_CHECKING, Any, Iterable, Optional

if TYPE_CHECKING:
    from hermes_cli.kanban_db import Run


def list_task_history_page(
    conn: sqlite3.Connection, task_id: str, *, kind: str, before_id: Optional[int] = None,
    limit: Optional[int] = None,
) -> tuple[list[Any], dict[str, Optional[int]]]:
    """Read one structural-ID page without materializing the full task history.

    New rows always receive larger IDs. A client paging with ``before_id``
    therefore sees each older record exactly once; a later fresh compact read
    exposes any intervening new correction at the tail.
    """
    specs = {
        "comments": ("task_comments", _kb.Comment.from_row),
        "runs": ("task_runs", _kb.Run.from_row),
        "events": ("task_events", _kb.Event.from_row),
    }
    try:
        table, factory = specs[kind]
    except KeyError as exc:
        raise ValueError(f"unknown task history kind {kind!r}") from exc
    if before_id is not None and (isinstance(before_id, bool) or not isinstance(before_id, int) or before_id < 1):
        raise ValueError("before_id must be a positive integer")
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit < 1):
        raise ValueError("limit must be a positive integer")
    where = "task_id = :task_id" + (" AND id < :before_id" if before_id is not None else "")
    # Keep the count and the page in one SQLite snapshot. The uncorrelated
    # count can use the index without loading every comment body or run payload.
    query = (
        f"SELECT *, (SELECT COUNT(*) FROM {table} WHERE {where}) AS page_total "
        f"FROM {table} WHERE {where} ORDER BY id DESC"
    )
    if limit is not None:
        query += " LIMIT :limit"
    rows = conn.execute(query, {"task_id": task_id, "before_id": before_id, "limit": limit}).fetchall()
    count = rows[0]["page_total"] if rows else 0
    items = [factory(row) for row in reversed(rows)]
    return items, {
        "returned": len(items), "total": count,
        "next_before_id": items[0].id if items and len(items) < count else None,
        "latest_id": items[-1].id if items else None,
    }


def list_runs(
    conn: sqlite3.Connection, task_id: str, *, include_active: bool = True,
    state_type: Optional[str] = None, state_name: Optional[str] = None,
) -> list[Run]:
    """Runs in start order; ``include_active=False`` = closed only; ``state_type``
    (``status``/``outcome``) + ``state_name`` filter together."""
    if (state_type is None) ^ (state_name is None):
        raise ValueError("state_type and state_name must both be set or both omitted")
    if state_type is not None and state_type not in ("status", "outcome"):
        raise ValueError("state_type must be 'status' or 'outcome'")
    q = "SELECT * FROM task_runs WHERE task_id = ?"
    params: list[Any] = [task_id]
    if not include_active:
        q += " AND ended_at IS NOT NULL"
    if state_type is not None:
        q += f" AND {state_type} = ?"
        params.append(state_name)
    q += " ORDER BY started_at ASC, id ASC"
    rows = conn.execute(q, params).fetchall()
    return [_kb.Run.from_row(r) for r in rows]


def get_run(conn: sqlite3.Connection, run_id: int) -> Optional[Run]:
    row = conn.execute("SELECT * FROM task_runs WHERE id = ?", (int(run_id),)).fetchone()
    return _kb.Run.from_row(row) if row else None


def latest_run(conn: sqlite3.Connection, task_id: str) -> Optional[Run]:
    """Return the most recent run regardless of outcome (active or closed)."""
    row = conn.execute(
        "SELECT * FROM task_runs WHERE task_id = ? "
        "ORDER BY started_at DESC, id DESC LIMIT 1", (task_id,),
    ).fetchone()
    return _kb.Run.from_row(row) if row else None


def latest_summary(conn: sqlite3.Connection, task_id: str) -> Optional[str]:
    """Newest non-empty run summary, or None. Workers hand off via ``summary`` and
    leave ``tasks.result`` NULL, so views need this or a done task looks empty."""
    row = conn.execute(
        "SELECT summary FROM task_runs "
        "WHERE task_id = ? AND summary IS NOT NULL AND summary != '' "
        "ORDER BY COALESCE(ended_at, started_at) DESC, id DESC LIMIT 1", (task_id,),
    ).fetchone()
    return row["summary"] if row else None


def latest_summaries(conn: sqlite3.Connection, task_ids: Iterable[str]) -> dict[str, str]:
    """``{task_id: newest non-empty run summary}`` in one query (window function,
    SQLite >= 3.25); tasks without a summary are omitted."""
    ids = list(task_ids)
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        f"""
        SELECT task_id, summary FROM (
            SELECT task_id, summary,
                   ROW_NUMBER() OVER (
                       PARTITION BY task_id
                       ORDER BY COALESCE(ended_at, started_at) DESC, id DESC
                   ) AS rn
              FROM task_runs
             WHERE task_id IN ({placeholders})
               AND summary IS NOT NULL AND summary != ''
        ) WHERE rn = 1
        """,
        ids,
    ).fetchall()
    return {r["task_id"]: r["summary"] for r in rows}


def current_run_started_ats(conn: sqlite3.Connection, task_ids: Iterable[str]) -> dict[str, int]:
    """``{task_id: started_at of the run ``tasks.current_run_id`` points at}``
    in one query; tasks with no active run (NULL or dangling pointer) are omitted."""
    ids = list(task_ids)
    if not ids:
        return {}
    placeholders = ",".join("?" for _ in ids)
    rows = conn.execute(
        "SELECT t.id AS task_id, r.started_at AS started_at FROM tasks t "
        "JOIN task_runs r ON r.id = t.current_run_id "
        f"WHERE t.id IN ({placeholders})",
        ids,
    ).fetchall()
    return {r["task_id"]: r["started_at"] for r in rows}


# Import last because kanban_db exposes the run queries and owns the row types.
from hermes_cli import kanban_db as _kb
