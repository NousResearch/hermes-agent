"""Board-scoped completion check: named evidence a board requires before ``done``.

A board opts in through ``board.json``::

    "completion_check": {"required_metadata": ["dataset_receipt"]}

The rule is declarative and bounded (at most ``MAX_REQUIRED_KEYS`` key names,
checked by lookup in the completion ``metadata``; no code runs). It is consulted
at :func:`hermes_cli.kanban_db.complete_task`, the write seam every completion
surface (CLI, dashboard, worker tool) reaches, so a refusal leaves the card and
its dependents exactly where they were. Review approvals stay exempt, matching
the empty-completion gate: the approving human is the record.
"""
from __future__ import annotations

import re
import sqlite3
from pathlib import Path
from typing import Any, Optional

MAX_REQUIRED_KEYS = 8
_KEY_RE = re.compile(r"[A-Za-z][A-Za-z0-9_.-]{0,63}")


class BoardCompletionCheckError(ValueError):
    """The board's completion check found required evidence missing.

    A ``ValueError`` so the dashboard (400), CLI and worker tool surface the
    message as a recoverable refusal; the task row is untouched."""

    def __init__(self, task_id: str, board: str, missing: list[str]):
        self.task_id, self.board, self.missing = task_id, board, list(missing)
        super().__init__(
            f"completion blocked: board {board!r} requires completion metadata "
            f"{', '.join(self.missing)} for {task_id}"
        )


def normalize_rule(raw: Any) -> tuple[str, ...]:
    """``completion_check`` value -> required key names (malformed entries dropped)."""
    keys = raw.get("required_metadata") if isinstance(raw, dict) else None
    if not isinstance(keys, list):
        return ()
    out: list[str] = []
    for key in keys:
        key = key.strip() if isinstance(key, str) else ""
        if _KEY_RE.fullmatch(key) and key not in out:
            out.append(key)
    return tuple(out[:MAX_REQUIRED_KEYS])


def connection_board(conn: sqlite3.Connection) -> str:
    """Board that owns *conn*'s database file; the current board when the file
    is pinned outside the board layout (``HERMES_KANBAN_DB``)."""
    from hermes_cli import kanban_db as kb
    from hermes_cli.kanban_db_connect import _main_db_file

    file = _main_db_file(conn)
    if file:
        path = Path(file).resolve()
        if path == (kb.kanban_home() / "kanban.db").resolve():
            return kb.DEFAULT_BOARD
        if path.name == "kanban.db" and path.parent.parent == kb.boards_root().resolve():
            return path.parent.name
    return kb.get_current_board()


def _required(board: str) -> tuple[str, ...]:
    from hermes_cli.kanban_db import read_board_metadata

    return normalize_rule(read_board_metadata(board).get("completion_check"))


def _missing(required: tuple[str, ...], metadata: Optional[dict]) -> list[str]:
    md = metadata if isinstance(metadata, dict) else {}
    return [k for k in required if md.get(k) in (None, "", [], {}) or (
        isinstance(md.get(k), str) and not md[k].strip())]


def _run_and_status(conn: sqlite3.Connection, task_id: str):
    row = conn.execute("SELECT current_run_id, status FROM tasks WHERE id = ?", (task_id,)).fetchone()
    return (row["current_run_id"], row["status"]) if row else (None, None)


def prepare(conn: sqlite3.Connection, task_id: str, metadata: Optional[dict]):
    """Pre-check BEFORE the completion txn. ``None`` for a review approval, else the
    ``(board, run_id)`` that :func:`recheck` must still see at commit. Missing
    evidence records ``completion_blocked_board_check`` and raises."""
    from hermes_cli.kanban_db import _append_event
    from hermes_cli.kanban_db_connect import write_txn

    run_id, status = _run_and_status(conn, task_id)
    if status in (None, "review"):
        return None
    board = connection_board(conn)
    missing = _missing(_required(board), metadata)
    if missing:
        with write_txn(conn):
            _append_event(conn, task_id, "completion_blocked_board_check",
                          {"board": board, "missing": missing}, run_id=run_id)
        raise BoardCompletionCheckError(task_id, board, missing)
    return board, run_id


def recheck(conn: sqlite3.Connection, task_id: str, checked, metadata: Optional[dict]) -> bool:
    """Under ``complete_task``'s write txn: ``False`` when the task moved to another
    run since :func:`prepare`; raises when the board's CURRENT rule is unmet (the
    txn rolls back), so a rule added or tightened mid-flight still holds."""
    if checked is None:
        return True
    board, run_id = checked
    if _run_and_status(conn, task_id)[0] != run_id:
        return False
    missing = _missing(_required(board), metadata)
    if missing:
        raise BoardCompletionCheckError(task_id, board, missing)
    return True
