"""Invariant: one task row with an undecodable text field cannot take down the
board listing (issue #111743).

A ``body`` stored as TEXT holding invalid UTF-8 made sqlite3 abort the whole
``fetchall`` ("Could not decode to UTF-8 column 'body'"), so ``hermes kanban list``
failed for every card until the row was deleted by hand; a BLOB-typed body came
back as ``bytes`` and crashed ``--json``. Board connections now decode lossily
(U+FFFD) and the ``from_row`` constructors (task, comment, event, run) coerce
BLOB cells the same way, so ``show --json`` survives a BLOB comment too.
"""

from __future__ import annotations

import dataclasses
import json
import sqlite3
from pathlib import Path

import pytest

from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_db_dispatch as kbd


@pytest.fixture
def board(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    db_path = kb.kanban_db_path(board="default")
    kb._INITIALIZED_PATHS.discard(str(db_path.resolve()))
    kb.init_db()
    return db_path


def test_list_survives_undecodable_and_blob_text_cells(board):
    with kbc.connect() as conn:
        good = kb.create_task(conn, title="good card", assignee="coder")
        conn.execute(
            "INSERT INTO tasks (id, title, body, assignee, status, priority, created_by, created_at) "
            "VALUES ('t_text_bad', 'text invalid', CAST(X'FFFEABCD00' AS TEXT), 'coder', 'ready', 0, 'user', 1000)"
        )
        conn.execute(
            "INSERT INTO tasks (id, title, body, assignee, status, priority, created_by, created_at) "
            "VALUES ('t_blob_bad', 'blob body', X'FFFEABCD00', 'coder', 'ready', 0, 'user', 1000)"
        )

    with kbc.connect() as conn:
        tasks = {t.id: t for t in kb.list_tasks(conn, status="ready")}
        assert {good, "t_text_bad", "t_blob_bad"} <= set(tasks)
        for tid in ("t_text_bad", "t_blob_bad"):
            body = tasks[tid].body
            assert isinstance(body, str) and "\ufffd" in body
            json.dumps(dataclasses.asdict(tasks[tid]))  # the --json path
        assert kb.get_task(conn, "t_text_bad").title == "text invalid"


def test_show_json_survives_blob_cells_in_sibling_tables(board):
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="coder")
        conn.execute(
            "INSERT INTO task_comments (task_id, author, body, created_at) "
            "VALUES (?, 'user', X'FFFEABCD00', 1000)", (tid,),
        )
        conn.execute(
            "INSERT INTO task_events (task_id, kind, payload, created_at) "
            "VALUES (?, 'note', X'FFFEABCD00', 1000)", (tid,),
        )

    with kbc.connect() as conn:
        comments = kb.list_comments(conn, tid)
        assert isinstance(comments[-1].body, str) and "\ufffd" in comments[-1].body
        events = kb.list_events(conn, tid)
        json.dumps([dataclasses.asdict(c) for c in comments] + [dataclasses.asdict(e) for e in events])


def test_respawn_guard_survives_blob_comment_body_and_failure_error(board):
    """A BLOB-typed ``task_comments.body`` or ``tasks.last_failure_error`` must not
    abort ``check_respawn_guard`` (issue #116473). Both raw reads previously handed
    ``bytes`` to a ``str`` regex, raising ``TypeError`` and killing the whole
    dispatch pass after the poisoned row."""
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="card", assignee="worker")
        kb.add_comment(conn, tid, author="worker", body="placeholder")
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_comments SET body = ? WHERE task_id = ?",
                (sqlite3.Binary(b"no pr url here"), tid),
            )
        # BLOB comment body within the PR guard window: no PR URL, so no guard.
        assert kbd.check_respawn_guard(conn, tid) is None
        # The whole pass must not abort on the poisoned row.
        kbd.dispatch_once(conn, dry_run=True)

        with kb.write_txn(conn):
            conn.execute(
                "UPDATE tasks SET last_failure_error = ? WHERE id = ?",
                (sqlite3.Binary(b"429 quota exceeded"), tid),
            )
        # BLOB last_failure_error still matches the quota/auth blocker pattern.
        assert kbd.check_respawn_guard(conn, tid) == "blocker_auth"

        # Once a run ended, ITS error is the evidence: a BLOB there decodes too.
        kb.claim_task(conn, tid)
        run_id = kb.get_task(conn, tid).current_run_id
        with kb.write_txn(conn):
            conn.execute(
                "UPDATE task_runs SET outcome='spawn_failed', status='failed', ended_at=?, error=? WHERE id=?",
                (1000, sqlite3.Binary(b"429 quota exceeded"), run_id),
            )
            conn.execute(
                "UPDATE tasks SET status='ready', current_run_id=NULL, claim_lock=NULL, claim_expires=NULL, "
                "worker_pid=NULL WHERE id=?", (tid,),
            )
        assert kbd.check_respawn_guard(conn, tid) == "blocker_auth"
